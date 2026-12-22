"""omniphyl annotate — sliding-window genome annotation.

Implements docs/inference-plan.md §3: strided windows -> raised-cosine
per-bin aggregation (with the contig-global frame coordinate transform)
-> optional LexicMap RNA-seq evidence fusion -> Stage-2 base-exact
ORF / splice-junction decoding -> GFF3 + bedGraph tracks + a whole
genome report.
"""
from __future__ import annotations

import json
import math
import os
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .encode import (STOPS, STARTS, GCODE_STOPS, GCODE_STARTS,
                     GCODE_LUTS, _CODON_STRS)
from .io import (ContigEvidence, iter_sequences, load_lexicmap_evidence,
                 revcomp, write_gff3)
from .model import (BatchPredictions, OmniPhylPredictor, RANKS,
                    REPLICON_CLASSES, entropy_window_weights)

REGION_NAMES = ("coding", "intron", "rna", "intergenic")
FLAG_NAMES = ("start", "stop", "donor", "acceptor")
# Max windows fused per predict_sequences call. Bounds peak RAM from
# the per-residue heads AND the per-window taxonomy logits (the model
# emits logp + p_ood over ~52k classes -> ~3.4 GB per 8192-window
# group); genome-wide prediction OOM'd on >20 Mb genomes and
# metagenomes.
WINDOW_GROUP_MAX = 8192

# predict_sequences is sub-batched inside a flush group so no
# [n_windows x n_classes] logp matrix exceeds this many rows. The
# group cap is only enforced BETWEEN contigs (a 7.5 Mb chrX would
# otherwise put ~75k windows into one call: ~16 GB of species-rank
# logp, ~2x transient during concatenate -> the observed ~31 GB
# OOM). 4096 rows x ~52k classes x 4B ~= 0.85 GB per rank.
PRED_SUBBATCH = 4096

# Genetic-code inference: stop-reassigned codes are scored by LLR over
# in-frame codons pooled from confident coding bins; codes that keep the
# standard stops are stop-indistinguishable and come from a
# taxon/replicon lookup. See infer_gcode below.
STOP_REASSIGNED = (2, 4, 5, 6, 25)
STANDARD_STOP_LOOKUP = (11, 12)

# Evidence streams that --ablate can disable to audit each head's
# contribution to decoded output. Track streams are zeroed on the fused
# ContigResult post-aggregation (the decoder then falls back to simpler
# signals, e.g. p_region[:,0] -> p_coding); "evidence" skips LexicMap
# loading entirely and "domains" skips per-gene domain assignment.
ABLATE_FIELDS = {
    "frame": ("p_frame",),
    "flags": ("b_tracks",),
    "region": ("p_region",),
    "coding": ("p_coding",),
    "boundary": ("p_boundary",),
    "evidence": (),
    "domains": (),
}


@dataclass
class ContigResult:
    contig: str
    length: int
    n_bins: int
    bin_width: int
    p_region: np.ndarray          # [nbins, 4]
    p_frame: np.ndarray           # [nbins, 8]
    b_tracks: np.ndarray          # [nbins, 4]  unstranded boundary impulse
    p_boundary: np.ndarray        # [nbins]
    p_coding: np.ndarray          # [nbins]
    dtilde: np.ndarray            # [nbins] fused evidence coverage
    e_lex: np.ndarray             # [nbins] evidence endpoint impulses
    taxon: object = None          # TaxonCall
    n_windows: int = 0
    genes: list = field(default_factory=list)
    replicon: str = "nuclear_or_chrom"
    gcode: int = 1


def _window_starts(L: int, W: int, S: int) -> list[int]:
    if L <= W:
        return [0]
    starts = list(range(0, L - W + 1, S))
    if starts[-1] != L - W:
        starts.append(L - W)
    return starts


def _gcode_stops(gcode: int) -> set:
    return GCODE_STOPS.get(gcode, GCODE_STOPS[1])


def _scan_codon_counts(seq: str, res: ContigResult) -> tuple:
    """(Counter of in-frame ACGT triplets, total) over INTERIOR bins of
    each maximal run of confidently-coding bins (p_coding > 0.8).

    The LLR model treats every observed stop-in-code-1 triplet as sense
    evidence for the candidate code. But the terminal stop of every
    gene lives inside the run's boundary bins (the coding track ends
    at the gene), at ~N_genes/3 per triplet -- orders of magnitude
    above the eps the 'stop' hypothesis assigns. Counting those bins
    therefore hands any reassigned code a huge fake +gain *
    n_terminal_stops signal (code 6 wins euks, 4/25 win bacteria).
    Skipping the first and last bin of each run excludes terminal
    stops on both strands; a genuinely reassigned codon is still
    present at sense-codon rate throughout the interior.
    """
    B = res.bin_width
    counts: Counter = Counter()
    total = 0
    # p_frame channel g (0-5) encodes the GLOBAL frame x % 3 == g
    # (channels 0-2 = plus strand, 3-5 = minus; 6-7 = no committed
    # frame). build_refiner_inputs rotates channels by lo % 3 for the
    # same reason. The bin-local codon offset is therefore
    # (g - b*B) % 3 -- treating g itself as the local offset only works
    # when B % 3 == 0; on the ToL eval (B=50) it misaligns ~2/3 of bins,
    # turning the counted triplets into shifted-frame noise at ~5% stop
    # density and handing every reassigned code a fake +gain signal
    # (all panels inferred code 6). Verified on Vista: argmax over
    # channels 0-2 matches the true plus-strand frame at 0.985 and
    # 3-5 the true minus frame at 0.990.
    gstar = res.p_frame[:, :8].argmax(1)
    conf = res.p_coding > 0.8
    for b in range(res.n_bins):
        # interior bins only: boundary bins of a confident run hold
        # terminal stops (left edge for minus-strand genes, right edge
        # for plus) -- counting them fabricates reassignment evidence
        if (not conf[b] or b == 0 or b == res.n_bins - 1
                or not conf[b - 1] or not conf[b + 1]):
            continue
        g = int(gstar[b])
        if g >= 6:
            # no frame class wins -> no reliable codon alignment here
            continue
        off = (g - b * B) % 3
        for x in range(b * B + off,
                       min((b + 1) * B, res.length) - 2, 3):
            # minus frame: codon occupies genomic [x, x+3) with
            # x % 3 == (g-3); read the triplet on the transcript strand
            tri = (seq[x:x + 3] if g < 3
                   else revcomp(seq[x:x + 3])).upper()
            if len(tri) == 3 and set(tri) <= set("ACGT"):
                counts[tri] += 1
                total += 1
    return counts, total


def _binom_llr(obs: int, n: int, p1: float, p0: float) -> float:
    """log-likelihood ratio of binomial rate p1 vs p0 for obs of n."""
    return (obs * math.log(p1 / p0)
            + (n - obs) * math.log((1 - p1) / (1 - p0)))


def _sense_freq(counts: Counter, total: int, codon: str, g: int) -> float:
    """Expected frequency of `codon` if it is sense under code g: the
    empirical frequency of its most-used synonymous codon in this
    contig's own data (excluding the codon itself so the evidence is
    independent). Max-not-mean keeps skewed codon usage from
    understating the expectation, i.e. stays generous to the 'sense'
    hypothesis. 1e-4 = the stop-rate eps: no synonym evidence means no
    evidence either way.
    """
    lut = GCODE_LUTS[g]
    aa = lut[_CODON_STRS.index(codon)]
    n = max(total, 1)
    syn = (counts[_CODON_STRS[i]] for i, a in enumerate(lut)
           if a == aa and _CODON_STRS[i] != codon)
    return max(max(syn, default=0) / n, 1e-4)


def _gcode_llr(counts: Counter, total: int, g: int) -> float:
    """LLR of genetic code g vs code 1 from stop-codon evidence.

    A codon reassigned to sense (stop in 1, sense in g) supports g
    only if its in-frame rate beats this contig's own STOP FLOOR: the
    empirical rate of the codons that stay stops under g. Real contigs
    leak genuine stops into coding regions (opposite-strand genes,
    readthrough, track bleed) at ~0.1-0.5%, orders above any fixed
    eps; a fixed-eps null therefore credited every leaky contig (TGA
    counts identical to TAA/TAG counts still called 4/25 on moss,
    anole, elegans). A sense codon reassigned to stop under g can only
    argue AGAINST (obs at synonymous rate -> negative): rarity alone
    is equally explained by ordinary codon bias, so it must never
    count FOR a code (AGR-depleted C. briggsae chromosomes called the
    vertebrate-mito code 2 on that credit alone). Driven entirely by
    GCODE_STOPS / GCODE_LUTS so new tables need no bespoke logic.
    """
    eps = 1e-4
    s1, sg = GCODE_STOPS[1], GCODE_STOPS[g]
    kept = s1 & sg
    floor = max(sum(counts.get(c, 0) for c in kept)
                / (len(kept) * max(total, 1)), eps) if kept else eps
    llr = 0.0
    for c in s1 - sg:                # stop in 1 -> sense expected in g
        llr += _binom_llr(counts.get(c, 0), total,
                          _sense_freq(counts, total, c, g), floor)
    for c in sg - s1:                # sense in 1 -> stop expected in g
        llr += min(0.0, _binom_llr(counts.get(c, 0), total, floor,
                                 _sense_freq(counts, total, c, 1)))
    return llr


def _gcode_prior(taxon_names: dict, replicon: str) -> dict:
    """log-priors over LLR-scored codes from taxon + replicon context.

    Stop evidence alone cannot separate codes with identical stop sets
    (4 vs 25 both reassign only TGA; both bacterial). Priors break the
    tie toward the biologically attested host lineage; a strong LLR
    still overrides them -- EXCEPT codes that are unattested for the
    clade/replicon, which get -inf. A finite penalty is not a safe
    stand-in for exclusion: contextual recoding (e.g. UAG->Pyl in
    methanogens) produces sense-rate stop signal strong enough to
    swamp any finite prior (M. jannaschii scored llr6=+2690, decoding
    an archaeal chromosome under the ciliate-nuclear code).
    """
    names = " ".join(n.lower() for n in taxon_names.values())
    p = {g: -math.inf for g in STOP_REASSIGNED}
    if replicon == "mitochondrion":
        # metazoan mt codes: chordates -> 2, other metazoa -> 5;
        # protist/algal mito occasionally use 4, never 6/25 here
        p[2] = p[5] = -0.5
        p[2 if ("chordata" in names or "vertebrata" in names)
          else 5] = 0.0
        p[4] = -2.0
    elif replicon == "plasmid_or_viral":
        p[4] = p[25] = -1.0
    elif "bacteria" in names or "archaea" in names:
        # Mollicutes -> 4, SR1/Gracilibacteria -> 25; absent lineage
        # detail, 25 is the generic bacterial TGA code. 2/5/6 are
        # mt/ciliate-nuclear codes and are unattested on prokaryotic
        # chromosomes, so they are excluded outright.
        p[4] = (-0.5 if any(k in names for k in
                            ("mollicutes", "mycoplasma", "spiroplasma"))
                else -1.5)
        p[25] = -1.0
    else:
        # eukaryotic nuclear (and unknown-taxonomy contigs): ciliate
        # nuclear code 4 / 6 are the only attested reassignments.
        # Unknown-taxonomy contigs land here too, so the bacterial/mt
        # codes stay reachable at a penalty rather than excluded --
        # positive clade evidence is required for hard exclusion.
        p[2] = p[5] = p[25] = -3.0
        p[4] = p[6] = -0.5
    return p


# CTG clade (code 12) lineage keys, matched as substrings of the
# joined lowercase rank names; 'candida' is matched as a whole token
# separately in _gcode_lookup because it is also a common species
# epithet outside the clade.
_CTG_CLADE_KEYS = ("debaryomycet", "scheffersomyces", "lodderomyces",
                   "meyerozyma", "metschnikowia", "clavispora",
                   "spathaspora", "wickerhamomyces")


def _gcode_lookup(taxon_names: dict, replicon: str) -> int:
    """Standard-stop code from taxon/replicon when LLR cannot run.

    Codes 11 (Bacteria/Archaea/plastid incl. plasmid & phage contigs)
    and 12 (CUG->Ser yeasts) share the standard stop set, so codon
    counts cannot detect them -- they are assigned by lineage.
    """
    names = " ".join(n.lower() for n in taxon_names.values())
    if replicon == "plastid":
        return 11
    # code 12 = CUG->Ser reassignment, attested only in the
    # Debaryomycetaceae / CTG clade. 'saccharomyc' substring-matched
    # Saccharomycetes/-tales/-taceae/Saccharomyces itself, assigning
    # code 12 to S. cerevisiae (which is standard code 1); restrict to
    # explicit CTG-clade lineages instead.
    if ("candida" in names.split()
            or any(k in names for k in _CTG_CLADE_KEYS)):
        return 12
    if (replicon == "plasmid_or_viral"
            or "bacteria" in names or "archaea" in names):
        return 11
    return 1


def infer_gcode(taxon_names: dict, replicon: str,
                counts: Counter, total: int) -> int:
    """Pick the genetic code for one contig.

    With >=1000 scorable in-frame codons the LLR over stop-reassigned
    candidates decides (code-1 baseline wins ties); below that the
    taxon/replicon lookup provides a prior-only call.
    """
    if total < 1000:
        return _gcode_lookup(taxon_names, replicon)
    prior = _gcode_prior(taxon_names, replicon)
    best, best_v = 1, 0.0
    for g in STOP_REASSIGNED:
        v = _gcode_llr(counts, total, g) + prior.get(g, -3.0)
        if v > best_v:
            best, best_v = g, v
    if best != 1:
        return best
    return _gcode_lookup(taxon_names, replicon)


def _n_frac(seq: str) -> float:
    return sum(1 for b in seq if b.upper() not in "ACGT") / max(len(seq), 1)


def _merge_preds(parts: list) -> BatchPredictions:
    """Concatenate the small per-window heads of sub-batched
    BatchPredictions into one object, in window order.

    logp/p_ood are absent (the taxonomy sums consumed them inside the
    sub-batch loop) and domains were distributed to per-contig
    buckets, so nothing O(n_windows x n_classes) survives here."""
    if len(parts) == 1:
        return parts[0]

    def cat(field):
        vals = [getattr(p, field) for p in parts]
        return np.concatenate(vals) if vals[0] is not None else None

    return BatchPredictions(
        logp={}, p_ood={},
        coding_frac=np.concatenate([p.coding_frac for p in parts]),
        boundary=np.concatenate([p.boundary for p in parts]),
        offset=np.concatenate([p.offset for p in parts]),
        region_fracs=cat("region_fracs"),
        active_frame=cat("active_frame"),
        struct_flags=cat("struct_flags"),
        domains=None,
        replicon=cat("replicon"))


def run_annotate(model_path, fasta_path, out_prefix: Path,
                 window: int = 500, stride: int = 100,
                 bin_width: int = 0,
                 batch_size: int = 256, device: str = "auto",
                 flat_prior_tau: float | None = None,
                 lexicmap_bed=None, lexicmap_bedgraph=None,
                 lexicmap_tsv=None, lexicmap_source: str = "rnaseq",
                 lexicmap_min_score: float = 150.0,
                 lexicmap_min_len: int = 60,
                 lexicmap_min_single_score: float = 300.0,
                 lexicmap_min_intron_support: int = 1,
                 lexicmap_max_per_run: int = 2,
                 evidence_weight: float = 0.25,
                 kingdom: str = "auto", genetic_code: str = "auto",
                 min_cds_len: int = 90, coding_threshold: float = 0.45,
                 boundary_threshold: float = 0.25,
                 domain_threshold: float = 0.5,
                 conf_tau: float = 0.5, anc_tau: float = 0.2,
                 pool_weighting: str = "uniform",
                 min_intron: int = 35, max_intron: int | None = None,
                 ablate: str = "", tracks_only: bool = False,
                 refiner_path=None, no_refiner: bool = False,
                 verbose: bool = True) -> dict:
    """Full annotate pipeline; writes all outputs, returns report dict."""
    out_prefix = Path(out_prefix)
    pred = OmniPhylPredictor(model_path, device=device,
                             flat_prior_tau=flat_prior_tau,
                             verbose=verbose)
    W, S = int(window), int(stride)
    # bin width: 50 bp at defaults; finer B upsamples the same smooth
    # aggregate (per-window votes are spread over the ~W they cover) but
    # resolves boundary impulses and run edges more sharply.
    B = int(bin_width) if bin_width else math.gcd(S, 50)
    w_ev = float(evidence_weight)
    abl = {s.strip() for s in ablate.split(",") if s.strip()}
    unknown = abl - ABLATE_FIELDS.keys()
    if unknown:
        raise ValueError(
            f"unknown ablate stream(s) {sorted(unknown)}; "
            f"choose from {sorted(ABLATE_FIELDS)}")

    contigs = [(i, s, c) for i, s, c in iter_sequences(Path(fasta_path))]
    if verbose:
        print(f"omniphyl annotate: {len(contigs)} contigs, "
              f"{sum(len(s) for _, s, _ in contigs):,} bp")
    contig_seqs = {i: s for i, s, _ in contigs}

    # ---------------- Step 3 (early load): LexicMap evidence ---------------
    evidence: dict[str, ContigEvidence] = {}
    if ((lexicmap_bed or lexicmap_bedgraph or lexicmap_tsv)
            and "evidence" not in abl):
        evidence = load_lexicmap_evidence(
            bed_path=lexicmap_bed, bedgraph_path=lexicmap_bedgraph,
            tsv_path=lexicmap_tsv, source=lexicmap_source,
            min_score=lexicmap_min_score, min_len=lexicmap_min_len,
            min_single_score=lexicmap_min_single_score,
            min_intron_support=lexicmap_min_intron_support,
            max_per_run=lexicmap_max_per_run, bin_width=B,
            contig_seqs=contig_seqs)
        if verbose:
            print(f"omniphyl annotate: lexicmap evidence ({lexicmap_source}) "
                  f"on {len(evidence)} contigs")

    # ------ Steps 1+2: windowed inference fused in bounded-size groups -----
    # predict_sequences materializes per-residue head outputs for EVERY
    # window it is handed (~60 KB/window at W=500); feeding a whole
    # genome at once scales RAM with total bp and SIGKILLs on 20+ Mb
    # genomes / metagenomes. Groups capped at WINDOW_GROUP_MAX keep the
    # peak at ~2.5 GB regardless of input size; fusion is identical.
    results: list[ContigResult] = []
    n_win = 0
    g_meta: list[tuple] = []       # (contig_idx, a_w, win_len)
    g_seqs: list[str] = []
    g_cis: list[int] = []
    # The taxonomy calls below need a weighted MEAN of prior-free
    # per-window log-probs (product-of-experts; the flat prior enters
    # once per contig, not M times per window -- I1 fix) -- so we
    # accumulate O(n_class) weighted logp sums per contig instead of
    # the full n_windows x n_class matrix (~98 GB at Pf3D7's 236k x
    # ~52k). Kept running under tracks_only too: cached res.pkl files
    # feed the refiner's clade-conditioning vector, which needs taxon.
    tax_by_contig: dict[int, dict] = {}
    dom_by_contig: list[list] = [[] for _ in contigs]
    wmeta_by_contig: list[list] = [[] for _ in contigs]
    has_af = [False]

    def _flush_group():
        if not g_seqs:
            return
        # Sub-batch the predictor so the only O(n_windows x n_classes)
        # arrays (logp, and domains when present) never exceed
        # PRED_SUBBATCH rows. logp's ONLY consumer is the taxonomy
        # sums below; domains/wmeta likewise go straight to their
        # per-contig buckets, so each sub-batch's class matrices die
        # with the loop iteration and _fuse_contig sees just the small
        # per-window heads merged in window order.
        fused = []
        for i0 in range(0, len(g_seqs), PRED_SUBBATCH):
            i1 = min(len(g_seqs), i0 + PRED_SUBBATCH)
            bp_i = pred.predict_sequences(g_seqs[i0:i1],
                                          batch_size=batch_size,
                                          apply_prior=False)
            for ci in dict.fromkeys(m[0] for m in g_meta[i0:i1]):
                wi = [i - i0 for i in range(i0, i1)
                      if g_meta[i][0] == ci]
                d = tax_by_contig.setdefault(
                    ci, {"logp": {}, "w": {}, "pood": {}, "n": 0})
                d["n"] += len(wi)
                for t in pred.cls_targets:
                    # weighted logp sums (float64 accumulation) over
                    # window slices: pooled evidence = product of
                    # experts, optional entropy weighting suppresses
                    # near-uniform windows (P0.2b); ~3.4 GB transient
                    # cap per 2048-window block at species-rank class
                    # counts
                    lp = bp_i.logp[t]
                    for j0 in range(0, len(wi), 2048):
                        blk = lp[wi[j0:j0 + 2048]]
                        w = (entropy_window_weights(blk)
                             if pool_weighting == "entropy"
                             else np.ones(blk.shape[0]))
                        d["logp"][t] = (d["logp"].get(t, 0.0) +
                                        (blk.astype(np.float64)
                                         * w[:, None]).sum(0))
                        d["w"][t] = (d["w"].get(t, 0.0) +
                                     float(w.sum()))
                    d["pood"][t] = (d["pood"].get(t, 0.0) +
                                    bp_i.p_ood[t][wi].astype(
                                        np.float64).sum())
                if bp_i.replicon is not None:
                    # 4-way replicon head: pooled per contig alongside
                    # the taxonomy sums (feeds the gcode prior below)
                    d["rep"] = (d.get("rep", 0.0) +
                                bp_i.replicon[wi].sum(
                                    0, dtype=np.float64))
                if not tracks_only:
                    if bp_i.domains is not None:
                        dom_by_contig[ci].append(bp_i.domains[wi])
                    wmeta_by_contig[ci].extend(
                        g_meta[i][1:] for i in range(i0, i1)
                        if g_meta[i][0] == ci)
            has_af[0] = (has_af[0]
                         or bp_i.active_frame is not None)
            bp_i.logp = {}
            bp_i.p_ood = {}
            bp_i.domains = None
            fused.append(bp_i)
        bp = _merge_preds(fused)
        for ci in g_cis:
            cid, seq, _cov = contigs[ci]
            wi = [i for i, m in enumerate(g_meta) if m[0] == ci]
            res = _fuse_contig(cid, len(seq), wi, g_meta, bp, B,
                               evidence.get(cid), lexicmap_source)
            res.n_windows = len(wi)
            results.append(res)
        g_meta.clear()
        g_seqs.clear()
        g_cis.clear()

    for ci, (cid, seq, _cov) in enumerate(contigs):
        wins = []
        for a in _window_starts(len(seq), W, S):
            w = seq[a:a + W]
            if _n_frac(w) <= 0.5:
                wins.append((a, len(w)))
        if g_seqs and len(g_seqs) + len(wins) > WINDOW_GROUP_MAX:
            _flush_group()
        for a, wl in wins:
            g_meta.append((ci, a, wl))
            g_seqs.append(seq[a:a + wl])
        g_cis.append(ci)
        n_win += len(wins)
        if len(g_seqs) > WINDOW_GROUP_MAX:
            _flush_group()
    _flush_group()
    if verbose:
        print(f"omniphyl annotate: {n_win} windows "
              f"(W={W}, S={S}, batch={batch_size})")
    # ablation: zero fused tracks so the decoder falls back to simpler
    # signals (ABLATE_FIELDS). "evidence"/"domains" were handled above
    # and below, not by zeroing a track.
    _apply_ablate(results, abl)

    # ---------------- Step 4a: taxonomy calls -------------------------------
    def _pooled_call(tax, n):
        # Pooled log-probs from accumulated weighted logp sums:
        # mean_logp = sum(w * logp) / sum(w) -- product-of-experts
        # evidence on PRIOR-FREE per-window likelihoods (the flat prior
        # enters reconciliation once, not M times -- I1 fix).
        # Renormalized over the known classes (cols 1..) so a pooled
        # unit keeps ~1 total probability mass. p_ood is a plain mean.
        if not n:
            return None
        pooled = {}
        for t in pred.cls_targets:
            w = max(tax["w"].get(t, n), 1e-9)
            v = (tax["logp"][t] / w).copy()
            # flat prior enters ONCE per contig (user_flat_tau), not
            # M times per window (I1); tau=0 = prior-balanced
            lp0 = pred.flat_lp.get(t)
            if lp0 is not None and pred.user_flat_tau:
                v = v + pred.user_flat_tau * lp0.numpy()
            v[0] = -1e9
            m = v.max()
            v = v - (m + np.log(np.exp(v - m).sum()))
            pooled[t] = v[None].astype(np.float32)
        pod = {t: (tax["pood"][t] / n)[None].astype(np.float32)
               for t in pred.cls_targets}
        calls = pred.call(pooled, conf_tau=conf_tau, anc_tau=anc_tau,
                          p_ood=pod)
        return calls[0]

    gen_tax = {"logp": {}, "w": {}, "pood": {}}
    for d in tax_by_contig.values():
        for t in pred.cls_targets:
            gen_tax["logp"][t] = (gen_tax["logp"].get(t, 0.0) +
                                  d["logp"].get(t, 0.0))
            gen_tax["w"][t] = (gen_tax["w"].get(t, 0.0) +
                               d["w"].get(t, 0.0))
            gen_tax["pood"][t] = (gen_tax["pood"].get(t, 0.0) +
                                  d["pood"].get(t, 0.0))
    genome_call = _pooled_call(
        gen_tax, sum(d["n"] for d in tax_by_contig.values()))
    for ci, res in enumerate(results):
        d = tax_by_contig.get(ci)
        res.taxon = _pooled_call(d, d["n"]) if d else None
        if d is not None and d.get("rep") is not None:
            res.replicon = REPLICON_CLASSES[int(np.argmax(d["rep"]))]

    # ---------------- Step 4b: per-contig genetic-code inference ----------
    # LLR over stop-reassigned codes {2,4,5,6,25} on the fused coding
    # tracks (see infer_gcode); standard-stop codes {11,12} come from a
    # taxon/replicon lookup. Contigs without an active-frame track or
    # with <1000 scorable codons use the lookup / pooled call. `gcode`
    # stays the genome-level pooled code for reports and res.pkl dumps.
    gcode = 1
    if str(genetic_code) != "auto":
        gcode = int(genetic_code)
        for res in results:
            res.gcode = gcode
    else:
        tot_counts: Counter = Counter()
        tot_n = 0
        pooled_names = genome_call.names if genome_call else {}
        gcode = None
        for ci, res in enumerate(results):
            names = res.taxon.names if res.taxon else pooled_names
            if has_af[0]:
                counts, total = _scan_codon_counts(
                    contig_seqs[res.contig], res)
                res.gcode = infer_gcode(names, res.replicon,
                                        counts, total)
                tot_counts.update(counts)
                tot_n += total
            else:
                res.gcode = _gcode_lookup(names, res.replicon)
        gcode = (infer_gcode(pooled_names, "nuclear_or_chrom",
                             tot_counts, tot_n)
                 if results else 1)
    if verbose:
        seen = Counter(r.gcode for r in results)
        print(f"omniphyl annotate: genetic code = {gcode} "
              f"(per-contig: {dict(sorted(seen.items()))})")

    stops = _gcode_stops(gcode)

    # ---------------- Step 4c: Stage-2 gene decoding -------------------------
    # tracks_only skips ORF/splice decoding entirely: the bin-grid
    # tracks (coding_regions.bed, frame/coding/boundary bedGraphs) are
    # written from the fused Stage-1 signals alone.
    refiner = None
    if not tracks_only and not no_refiner:
        # a bundled "refiner" key in the Stage-1 ckpt, or an explicit
        # --refiner .pt file
        src = refiner_path or getattr(pred, "refiner_ckpt", None)
        if src is not None:
            from .refiner import load_refiner
            refiner = load_refiner(src, device=pred.device)
            if verbose:
                print("omniphyl annotate: neural refiner enabled")
    if not tracks_only:
        for ci, res in enumerate(results):
            seq = contig_seqs[res.contig]
            dom = (res.taxon.names.get("domain", "")
                   if res.taxon else "")
            euk = (kingdom == "eukaryote"
                   or (kingdom == "auto" and dom == "Eukaryota"))
            prok = (kingdom == "prokaryote" or kingdom == "viral"
                    or (kingdom == "auto" and dom in
                        ("Bacteria", "Archaea", "Viruses")))
            hints = (evidence.get(res.contig).intron_candidates
                     if res.contig in evidence else [])
            # per-contig code: the replicon-aware stops/starts for THIS
            # contig (a mitochondrion inside a euk assembly decodes
            # under its own code, not the nuclear majority)
            c_stops = _gcode_stops(res.gcode)
            mt = res.replicon == "mitochondrion"
            plastid = res.replicon == "plastid"
            # B18: intronless animal mitochondria (codes 2/5) decode
            # prokaryote-style so same-strand overlapping genes
            # (ATP8/ATP6, ND4L/ND4) use the operon overlap allowance
            # instead of the zero-overlap eukaryotic rule.
            mt_intronless = mt and res.gcode in (2, 5)
            if refiner is not None:
                from .refiner import decode_with_refiner
                res.genes = decode_with_refiner(
                    refiner, seq, res, stops=c_stops,
                    euk=euk and not prok and not mt_intronless,
                    gcode=res.gcode, w_ev=w_ev,
                    min_cds_len=min_cds_len,
                    coding_threshold=coding_threshold,
                    min_intron=min_intron, max_intron=max_intron,
                    intron_hints=hints,
                    # prokaryotic contigs legitimately initiate at
                    # GTG/TTG; mitochondria also use expanded start
                    # sets (ATA/ATT/ATC/GTG under codes 2/5)
                    starts=(GCODE_STARTS.get(res.gcode, STARTS)
                            if prok or mt or plastid else ("ATG",)),
                    device=pred.device)
            else:
                res.genes = _decode_genes(
                    seq, res, stops=c_stops, euk=euk and not prok,
                    w_ev=w_ev, min_cds_len=min_cds_len,
                    coding_threshold=coding_threshold,
                    boundary_threshold=boundary_threshold,
                    min_intron=min_intron,
                    max_intron=max_intron or 5000,
                    intron_hints=hints)
            # per-gene Pfam assignment
            if pred.domain_vocab and dom_by_contig[ci]:
                doms = np.concatenate(dom_by_contig[ci])
                id2dom = {i: d for d, i in pred.domain_vocab.items()}
                for g in res.genes:
                    s, e, strand = g["start"], g["end"], g["strand"]
                    pool = [doms[k] for k, (a, wl)
                            in enumerate(wmeta_by_contig[ci])
                            if a < e and a + wl > s]
                    if pool:
                        mean_p = np.mean(pool, axis=0)
                        g["domains"] = [
                            id2dom[i] for i in np.argsort(-mean_p)
                            if mean_p[i] >= domain_threshold]
                    else:
                        g["domains"] = []

    # ---------------- Step 4d: chimeric contig flagging ----------------------
    consensus_deep = {}
    if genome_call and genome_call.deepest_rank:
        for r in ("phylum", "class"):
            if RANKS.index(r) <= RANKS.index(genome_call.deepest_rank):
                consensus_deep[r] = genome_call.names.get(r)
    for res in results:
        res.chimeric = False
        if (res.taxon and res.length >= 1500
                and res.taxon.deepest_rank
                and RANKS.index(res.taxon.deepest_rank)
                >= RANKS.index("class")
                and res.taxon.path_conf.get(res.taxon.deepest_rank, 0)
                >= 0.6):
            for r in ("phylum", "class"):
                if (r in consensus_deep
                        and res.taxon.names.get(r) not in
                        (None, "", "<unknown>")
                        and res.taxon.names.get(r) != consensus_deep[r]):
                    res.chimeric = True

    # ---------------- outputs ----------------------------------------------
    # Opt-in dump of the aggregated per-contig tracks + sequences; used
    # to iterate on Stage-2 decode parameters without re-running window
    # inference (decode-only benchmarks, debugging).
    if os.environ.get("OMNIPHYL_DUMP_RES"):
        with open(str(out_prefix) + ".res.pkl", "wb") as fh:
            pickle.dump({"results": results, "contig_seqs": contig_seqs,
                         "stops": stops, "gcode": gcode}, fh)
    report = _write_outputs(out_prefix, results, contigs, genome_call,
                            gcode, w_ev, coding_threshold,
                            lexicmap_source, verbose)
    return report


# ------------------------------------------------------- aggregation ----


def _fuse_contig(cid: str, L: int, win_idx: list[int],
                 win_meta: list[tuple], bp, B: int, ev,
                 lexicmap_source: str) -> ContigResult:
    """Fuse per-window head outputs onto fixed-width contig bins.

    Raised-cosine weights u(x) spread each window's votes over the span
    it covers; window-local active-frame classes are remapped to
    contig-global frame ids (fwd f -> (a+f)%3; rev r ->
    3+((a+wl-r)%3), matching the label convention in
    fetch_refseq_corpus.cds_frame); struct_flags are placed as
    gaussian impulses at the predicted boundary offset xhat. Optional
    LexicMap evidence adds a normalized coverage track (dtilde) and
    endpoint impulses on the splice tracks.
    """
    nbins = max(1, math.ceil(L / B))
    wsum = np.full(nbins, 1e-9, np.float64)
    p_region = np.zeros((nbins, 4), np.float64)
    p_frame = np.zeros((nbins, 8), np.float64)
    p_coding = np.zeros(nbins, np.float64)
    p_boundary = np.zeros(nbins, np.float64)
    b_tracks = np.zeros((nbins, 4), np.float64)
    for wi in win_idx:
        _ci, a, wl = win_meta[wi]
        x = (np.arange(nbins) * B + B / 2 - a) / wl
        u = 0.1 + 0.9 * np.sin(np.pi * np.clip(x, 0, 1)) ** 2
        u = np.where((x >= 0) & (x <= 1), u, 0.0)
        if not u.any():
            continue
        wsum += u
        p_coding += u * bp.coding_frac[wi]
        p_boundary += u * bp.boundary[wi]
        if bp.region_fracs is not None:
            p_region += u[:, None] * bp.region_fracs[wi]
        else:
            p_region[:, 0] += u * bp.coding_frac[wi]
            p_region[:, 3] += u * (1 - bp.coding_frac[wi])
        if bp.active_frame is not None:
            # window-local frames -> contig-global frame ids.
            # fwd f: g = (a + f) % 3
            # rev f: g = 3 + ((a + wl - (f-3)) % 3)
            row = bp.active_frame[wi]
            gmap = [(a + f) % 3 for f in range(3)] + [
                3 + ((a + wl - r) % 3) for r in range(3)]
            for f, g in enumerate(gmap):
                p_frame[:, g] += u * row[f]
            p_frame[:, 6] += u * row[6]
            p_frame[:, 7] += u * row[7]
            if bp.struct_flags is not None:
                fl = bp.struct_flags[wi]
                xhat = a + bp.offset[wi] * wl
                # gaussian impulse, sigma=35 bp. Strand-awareness lives
                # at decode time: track idx 2 is the splice donor on +
                # and the acceptor on - (and vice-versa for idx 3).
                dist = np.arange(nbins) * B + B / 2 - xhat
                imp = (np.exp(-0.5 * (dist / 35.0) ** 2)
                       * bp.boundary[wi])
                b_tracks += imp[:, None] * fl
    p_region /= wsum[:, None]
    p_frame /= wsum[:, None]
    p_coding /= wsum
    p_boundary /= wsum
    # evidence fusion
    dtilde = np.zeros(nbins, np.float64)
    e_lex = np.zeros(nbins, np.float64)
    if ev is not None:
        d = ev.density[:nbins]
        if len(d) < nbins:
            d = np.pad(d, (0, nbins - len(d)))
        l1p = np.log1p(d)
        p90 = np.percentile(l1p[l1p > 0], 90) if (l1p > 0).any() else 1
        dtilde = np.minimum(1.0, l1p / max(p90, 1.0))
        # repeat damper: high depth + low model evidence -> cap
        med = np.median(d[d > 0]) if (d > 0).any() else 0
        if med > 0:
            p_crna = (p_region[:, 0]
                      + (p_region[:, 2] if bp.region_fracs is not None
                         else 0.0))
            damp = (d > 10 * med) & (p_crna < 0.35)
            dtilde = np.where(damp, np.minimum(dtilde, 0.15), dtilde)
        if lexicmap_source == "rnaseq" and ev.endpoints is not None:
            e_lex = ev.endpoints[:nbins]
            if len(e_lex) < nbins:
                e_lex = np.pad(e_lex, (0, nbins - len(e_lex)))
            # transcript endpoints are junction candidates on both
            # splice tracks; motif+phase validation sorts out which
            # side is donor vs acceptor
            b_tracks[:, 2] += e_lex
            b_tracks[:, 3] += e_lex
    return ContigResult(
        contig=cid, length=L, n_bins=nbins, bin_width=B,
        p_region=p_region, p_frame=p_frame,
        b_tracks=b_tracks, p_boundary=p_boundary,
        p_coding=p_coding, dtilde=dtilde, e_lex=e_lex)


def _apply_ablate(results: list[ContigResult], abl: set):
    """Zero fused tracks for each ablated stream (ABLATE_FIELDS)."""
    for res in results:
        for s in abl:
            for attr in ABLATE_FIELDS[s]:
                getattr(res, attr)[:] = 0.0


# ------------------------------------------------ fused coding score ---


def _coding_track(res: ContigResult) -> np.ndarray:
    """Model coding probability per bin; region head when present."""
    return res.p_region[:, 0] if res.p_region[:, 0].sum() > 0 \
        else res.p_coding


def _fused_cscore(res: ContigResult, w_ev: float,
                  coding: np.ndarray | None = None) -> np.ndarray:
    """Coding score fused with evidence coverage (plan §3.2).

    log-space boost w_ev * UTR_gate * d~(x); the UTR gate keeps
    coverage over noncoding RNA / UTR sequence from manufacturing
    coding mass where the model sees none. Shared by the Stage-2
    decoder and the coarse browser tracks."""
    if coding is None:
        coding = _coding_track(res)
    utr_gate = np.minimum(1.0, coding / 0.25)
    return np.exp(np.log(np.clip(coding, 1e-6, 1.0))
                  + w_ev * utr_gate * res.dtilde)


# ---------------------------------------------------------- Stage-2 ------


def _scan_codons(seq: str, frame: int, kind: str, lo: int, hi: int,
                 stops: set) -> list[int]:
    """All canonical triplet edges of `kind` in [lo, hi) for global frame.

    frame 0..2 = forward (codon0 = i, frame = i%3);
    frame 3..5 = reverse (codon0 = i+3 exclusive end; frame = (i+3)%3+3).
    kind start/stop matches scan_transition edge conventions.

    The contig-global grid keys a reverse codon [x, x+3) to
    3 + x % 3 (genomic start residue), matching the window->global
    gmap and gcode inference. In revcomp coordinates a codon at index
    i occupies genomic [L-i-3, L-i), so x = L-i-3 and the required
    residue is i ~ L - off, NOT i ~ off -- iterating revcomp residue
    `off` directly would apply the per-fragment label convention
    globally and scan the wrong codon positions (labels 4/5 swap when
    L % 3 == 0, all three shift otherwise).
    """
    cands = STARTS if kind == "start" else stops
    rev = frame >= 3
    s2 = revcomp(seq) if rev else seq
    L = len(s2)
    off = (frame - 3) if rev else frame
    out = []
    i0 = (L - off) % 3 if rev else off
    for i in range(i0, L - 2, 3):
        if s2[i:i + 3] not in cands:
            continue
        edge = (L - i if kind == "start" else L - i - 3) if rev \
            else (i if kind == "start" else i + 3)
        if lo <= edge < hi:
            out.append(edge)
    return sorted(out)


def _orf_extends(seq: str, frame: int, edge: int, direction: int,
                 stops: set, max_scan: int = 30000):
    """Walk codons from a start edge until an in-frame stop; return stop edge."""
    rev = frame >= 3
    s2 = revcomp(seq) if rev else seq
    L = len(s2)
    if rev:
        # edge is genomic coord of transcript start (stop side = lower coord)
        i2 = L - edge
        rng = range(i2, min(i2 + max_scan, L - 2), 3)
    else:
        i2 = edge
        rng = range(i2, min(i2 + max_scan, L - 2), 3)
    for i in rng:
        if s2[i:i + 3] in stops:
            return (L - i - 3) if rev else (i + 3)
    return None


def _region_of(p_row) -> int:
    return int(np.argmax(p_row))


def _decode_genes(seq: str, res: ContigResult, stops: set, euk: bool,
                  w_ev: float, min_cds_len: int,
                  coding_threshold: float, boundary_threshold: float,
                  min_intron: int, max_intron: int,
                  intron_hints: list) -> list:
    """Segment bins -> ORF/splice-snapped gene models on both strands.

    Two-pass design: pass 1 (here + _emit_orfs) finds coding blocks and
    emits ATG->stop ORFs; pass 2 (euk mode) treats each motif-validated
    splice candidate as a scored edge and selects excision subsets via
    top-K DP (_intron_sets), so intron-vs-intergenic is an explicit
    per-junction evidence decision rather than a window-level class.
    A taxon-conditioned intron-length prior (_intron_prior) biases edge
    scores; ORF scans on each subset validate phase/junction implicitly.
    """
    # softmasked (lowercase) sequence is biologically identical to its
    # uppercase form -- all codon/motif comparisons below are exact-
    # string matches, so normalize once here instead of sprinkling
    # .upper() through every scanner
    seq = seq.upper()
    L = res.length
    B = res.bin_width
    genes = []
    coding = _coding_track(res)
    cscore = _fused_cscore(res, w_ev, coding)
    have_frames = res.p_frame[:, :6].sum() > 0
    in_coding = cscore >= coding_threshold
    runs = []
    b = 0
    while b < res.n_bins:
        if not in_coding[b]:
            b += 1
            continue
        b2 = b
        while b2 + 1 < res.n_bins and in_coding[b2 + 1]:
            b2 += 1
        runs.append((b, b2))
        b = b2 + 1
    # decode each run independently AND (euk) fused with adjacent
    # same-dominant-strand runs across gaps <= max_intron: an intron
    # whose bins all dip below the coding threshold splits one gene
    # into separate runs, which per-run decoding can never re-join
    # (chr1 benchmark: 15 of 208 RefSeq introns do this). The fused
    # span is an ADDITIONAL decode -- each interior gap is seeded into
    # _splice_candidates as an intron proposal and _score_orf /
    # _better_shared_stop arbitrate merged vs split calls, so close
    # tandem same-strand genes only fuse when a valid phased ORF
    # actually reads through.
    hint_xy = [(iv[0], iv[1]) for iv in intron_hints if len(iv) == 2]
    # a run that crosses the coding threshold ONLY through fused
    # evidence (raw model coding < threshold on every bin) is usually
    # UTR/ncRNA coverage masquerading as a CDS: decode it standalone
    # only when it also carries concentrated single-frame support. It
    # still participates in chained / hint-linked super-runs below.
    if have_frames:
        def _standalone_ok(b0, b1):
            return bool(coding[b0:b1 + 1].max() >= coding_threshold
                        or res.p_frame[b0:b1 + 1, :6].max(1).mean()
                        >= 0.40)
    else:
        def _standalone_ok(b0, b1):
            return True
    spans = [(b0 * B, min((b1 + 1) * B, L), [])
             for b0, b1 in runs if _standalone_ok(b0, b1)]
    if euk and have_frames and len(runs) > 1:
        def _run_strand(rr):
            b0, b1 = rr
            sp = float(res.p_frame[b0:b1 + 1, :3].sum())
            sn = float(res.p_frame[b0:b1 + 1, 3:6].sum())
            return "+" if sp >= sn else "-"
        i = 0
        while i < len(runs):
            j = i
            seeds = []
            while (j + 1 < len(runs)
                   and _run_strand(runs[j]) == _run_strand(runs[j + 1])
                   and 0 < (runs[j + 1][0] - runs[j][1] - 1) * B
                   <= max_intron):
                seeds.append(((runs[j][1] + 1) * B,
                              runs[j + 1][0] * B,
                              min(150, 3 * B)))
                j += 1
            if j > i:
                spans.append((runs[i][0] * B,
                              min((runs[j][1] + 1) * B, L), seeds))
            i = j + 1
    # hint-linked expansion: a split-alignment intron with exactly one
    # junction inside a coding run pins a partner exon beyond the local
    # search margin -- widen the span so the splice scan reaches it.
    # Junctions bridging two runs merge them even when their gap does
    # not satisfy the generic chain conditions; a hint fully outside
    # all runs has no anchor and cannot be decoded anyway.
    if euk and hint_xy:
        def _run_of(x):
            for i, (b0, b1) in enumerate(runs):
                if b0 * B <= x < min((b1 + 1) * B, L):
                    return i
            return -1
        for hd, ha in hint_xy:
            i, j = _run_of(hd), _run_of(ha)
            if i == j:
                continue
            if 0 <= i < j:
                if ha - hd <= max_intron:
                    spans.append((runs[i][0] * B,
                                  min((runs[j][1] + 1) * B, L), []))
            elif i >= 0 and ha - min((runs[i][1] + 1) * B, L) <= max_intron:
                spans.append((runs[i][0] * B, min(L, ha + 300), []))
            elif j >= 0 and runs[j][0] * B - hd <= max_intron:
                spans.append((max(0, hd - 300),
                              min((runs[j][1] + 1) * B, L), []))
    # a wider span (chained super-run or hint-linked expansion) fully
    # contains the standalone spans inside it. Decoding a contained
    # span separately would only re-emit sub-fragments that compete
    # with -- and can outscore and suppress -- the full-length spliced
    # call arbitration produces in the wider context; every candidate
    # of the narrow span is re-scanned inside the wider one anyway.
    # Identical bounds from chaining vs hint-merging collapse too.
    spans = [(a, b, tuple(s)) for a, b, s in dict.fromkeys(
        (lo, hi, tuple(gs)) for lo, hi, gs in spans)]
    spans = [(lo, hi, list(gs)) for lo, hi, gs in spans
             if not any(olo <= lo and hi <= ohi
                        and (olo, ohi) != (lo, hi)
                        for olo, ohi, _ in spans)]
    iprior = _intron_prior(res)
    for lo, hi, gap_seeds in spans:
        # Both strands are always decoded: strand dominance is enforced
        # per-ORF inside _score_orf (over the candidate's own exonic
        # bins) rather than across the whole run -- a whole-run gate
        # would suppress a short gene adjacent to a long opposite-
        # strand gene merged into the same coding run.
        for strand in ("+", "-"):
            g_lo, g_hi = (0, 3) if strand == "+" else (3, 6)
            if have_frames:
                # decode every frame dominant in >=2 bins of the run:
                # adjacent genes (and exons across non-multiple-of-3
                # introns) can occupy different genomic frames within
                # a single merged coding run
                b, b2 = lo // B, (hi - 1) // B
                dom = res.p_frame[b:b2 + 1, g_lo:g_hi].argmax(1)
                cnt = np.bincount(dom, minlength=3)
                frames = [g_lo + i for i in range(3) if cnt[i] >= 2]
                if not frames:
                    fm = res.p_frame[b:b2 + 1, g_lo:g_hi].mean(0)
                    frames = [g_lo + int(fm.argmax())]
            else:
                frames = list(range(g_lo, g_hi))
            # spliced ORF scan is frame-free; run it once per strand
            for g in frames[:1] if euk else frames:
                genes += _emit_orfs(
                    seq, g, lo, hi, res, stops, strand,
                    min_cds_len, euk, min_intron, max_intron,
                    intron_hints + gap_seeds, in_coding,
                    boundary_threshold, cscore, coding_threshold,
                    iprior)
    # dedupe identical CDS intervals (different frame bins and chained
    # vs per-run decodes can collide); score-first ordering keeps the
    # better-supported variant, e.g. a spliced call over an identical
    # unspliced span
    seen, uniq = set(), []
    for g in sorted(genes, key=lambda x: -x.get("score", 0.0)):
        key = (g["start"], g["end"], g["strand"])
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    # Even with frame evidence, bin-runs decoded per-strand can emit
    # overlapping ORFs (adjacent runs, snapping drift, shadow ORFs on
    # the opposite strand). Greedy best-score keep: drop ORFs
    # overlapping a kept one by >50% of their span -- same strand
    # unconditionally, opposite strand unless the weaker call carries
    # independent strand evidence of its own.
    uniq = _nonoverlap_select(uniq)
    return sorted(uniq, key=lambda g: (g["start"], g["end"]))


def _nonoverlap_select(genes, max_overlap_frac: float = 0.5) -> list:
    # B13: overlap is measured over CDS exon intervals, not whole-gene
    # genomic spans, so nested opposite-strand intronic genes in
    # eukaryotes are preserved (an intronic gene's exons do not overlap
    # the host gene's exons even though spans overlap completely).
    def _cds_len(g):
        return sum(ee - es + 1 for es, ee in _exon_bounds(g))

    def _cds_overlap(g, k):
        ov = 0
        for gs, ge in _exon_bounds(g):
            for ks, ke in _exon_bounds(k):
                ov += max(0, min(ge, ke) - max(gs, ks) + 1)
        return ov

    kept = []
    for g in sorted(genes,
                    key=lambda x: -x.get("score", x["end"] - x["start"])):
        span = _cds_len(g)
        drop = False
        for k in kept:
            ov = _cds_overlap(g, k)
            if ov <= max_overlap_frac * span:
                continue
            if k["strand"] == g["strand"]:
                drop = True
                break
            # cross-strand overlap: a stop-poor opposite-strand ORF can
            # shadow a real gene's entire span. Suppress it unless it
            # carries independent strand evidence (strand_share = the
            # fraction of frame mass on ITS exonic bins that agrees
            # with its strand) and a competitive score -- those are the
            # signatures of a real nested antisense gene.
            if not (g.get("strand_share", 0.0) >= 0.45
                    and g.get("score", 0.0)
                    >= 0.8 * k.get("score", 0.0)):
                drop = True
                break
        if not drop:
            kept.append(g)
    return kept


def _exon_frames(g, res):
    """Global frame id (0..5) implied for each exon of a gene dict.

    An intron whose length is not a multiple of 3 shifts the genomic
    frame of downstream exons, so each exon's frame is derived from the
    cumulative transcript length of the exons before it rather than
    taken from a single run-dominant frame. For '-' strand, exons are
    walked in transcript order (descending genomic) and a codon's
    global frame is keyed on its transcript-exclusive end coordinate,
    matching the convention used by _scan_codons/gcode inference.
    Returns a list of (g_ex, b0, b1) per exon: frame id and covered
    bins [b0, b1).
    """
    B = res.bin_width
    strand = g["strand"]
    exons = sorted(_exon_bounds(g), reverse=(strand == "-"))
    prev_len = 0
    out = []
    for es, ee in exons:
        phase = (3 - prev_len % 3) % 3
        if strand == "+":
            g_ex = (es + phase) % 3
        else:
            g_ex = 3 + ((ee + 1 - phase) % 3)
        b0 = es // B
        b1 = min(res.n_bins, ee // B + 1)
        out.append((g_ex, b0, b1))
        prev_len += ee - es + 1
    return out


def _score_orf(seq, res, cscore, have_frames, g):
    """Model-posterior support score for one candidate gene dict.

    Replaces length-only arbitration (longest-ORF and longest-first
    overlap selection), which systematically over-extends 5' ends
    through stop-poor non-coding sequence and lets spurious readthrough
    ORFs suppress real shorter genes.

    Components:
      * body  - mean support over EXONIC bins. With a frame head this
        is p_frame at each exon's IMPLIED genomic frame (which shifts
        across non-multiple-of-3 introns), so a real multi-exon gene
        scores well while a false splice join yields downstream exons
        whose implied frame mismatches the model's per-bin frame and
        is penalised. Without frames, the fused coding score is used.
      * start - start-codon impulse at the start edge plus the coding
        step-up across it (a true start sits at the 5' edge of the
        coding signal; a spurious upstream ATG inside non-coding
        sequence has ~zero step).
      * prior - 0 for ATG, -0.15 for GTG/TTG so alternative starts
        need supporting signal to win (prokaryotic only; euk spliced
        scans emit ATG only).

    Local strand dominance is enforced per-ORF here (>=25% of frame
    mass on exonic bins must lie on the gene's strand) instead of
    gating the whole bin-run: a short gene adjacent to a long
    opposite-strand gene in one merged coding run would otherwise be
    suppressed across its entire span.

    Returns the score, or -1.0 to reject outright.
    """
    B = res.bin_width
    a, bnd, strand = g["start"], g["end"], g["strand"]
    ex_bins = _exon_frames(g, res)
    n_bins_tot = sum(b1 - b0 for _g, b0, b1 in ex_bins)
    if n_bins_tot <= 0:
        return -1.0
    mask = np.zeros(res.n_bins, dtype=bool)
    for _g, b0, b1 in ex_bins:
        mask[b0:b1] = True
    if have_frames:
        raw_body = float(sum(res.p_frame[b0:b1, gx].sum()
                             for gx, b0, b1 in ex_bins)) / n_bins_tot
        s_pos = float(res.p_frame[mask, :3].sum())
        s_neg = float(res.p_frame[mask, 3:6].sum())
        own = s_pos if strand == "+" else s_neg
        if own < 0.25 * (s_pos + s_neg):
            return -1.0
        # fraction of exonic-bin frame mass on this strand; recorded
        # for cross-strand overlap arbitration in _nonoverlap_select
        g["strand_share"] = own / max(1e-9, s_pos + s_neg)
        # RNA-seq coverage corroborates an exon only in proportion to
        # its own-strand frame mass: unstranded depth cannot rescue
        # the minority strand, and a weak-exon frame vote backed by
        # coverage is worth more than the same vote in empty coverage
        dt = res.dtilde
        ev_cov = (float(dt[mask].mean())
                  if dt is not None and len(dt) >= res.n_bins else 0.0)
        body = raw_body + 0.15 * g["strand_share"] * ev_cov
    else:
        body = float(cscore[mask].mean())
        g["strand_share"] = 1.0
    se = a if strand == "+" else bnd
    edge_bin = se // B if strand == "+" else (se - 1) // B
    edge_bin = max(0, min(res.n_bins - 1, edge_bin))
    imp = float(res.b_tracks[edge_bin, 0])
    if strand == "+":
        inside = cscore[edge_bin:min(res.n_bins, edge_bin + 2)]
        outside = cscore[max(0, edge_bin - 2):edge_bin]
    else:
        inside = cscore[max(0, edge_bin - 1):edge_bin + 1]
        outside = cscore[edge_bin + 1:min(res.n_bins, edge_bin + 3)]
    step = (float(inside.mean()) - float(outside.mean())
            if len(inside) and len(outside) else 0.0)
    codon = (seq[a:a + 3].upper() if strand == "+"
             else revcomp(seq[max(0, bnd - 3):bnd]).upper())
    prior = 0.0 if codon == "ATG" else -0.15
    cds_len = sum(ee - es + 1 for es, ee in _exon_bounds(g))
    # short unspliced ORFs need clearly-above-noise support: in
    # stop-poor sequence a sub-200 bp intergenic ORF can pass the
    # 50%-coding-bin gate on a handful of weak bins. The 0.35 body
    # floor sits above the non-coding per-bin frame-mass baseline
    # (~0.2 on the chr1 benchmark) so such calls must carry real
    # signal. Spliced calls are exempt -- a short gene with a
    # motif-validated intron already passed structural scrutiny.
    if (have_frames and not g.get("introns") and cds_len < 180
            and body < 0.35):
        return -1.0
    g["body"] = body
    # each intron corroborated by a split-alignment hint is a direct
    # structural vote for the full-length spliced call over its own
    # sub-fragments
    g["score"] = (body * math.log1p(cds_len)
                  + 0.5 * (imp + step) + prior
                  + 0.4 * g.get("n_hint_introns", 0))
    return g["score"]


def _better_shared_stop(a, b, res, cscore, have_frames,
                        coding_threshold):
    """Choose between two ORFs sharing a stop edge (alt. starts).

    Whether the longer ORF is real reduces to one local question: is
    its 5' extension coding *on the ORF's own reading frame*? Support
    is measured at the extension's implied frame (same global frame as
    the ORF -- extension codons continue its phase) against half the
    shared gene body's own-frame support, so the rule is scale-free
    and strand-aware: sequence coding only in another frame or on the
    opposite strand does not justify extending the CDS. Without a
    frame head the fused coding score is used against the same
    relative threshold. Bins fully inside the longer ORF's introns are
    excluded -- introns are expected to be non-coding.
    """
    if a["strand"] == "+":
        lng, sht = (a, b) if a["start"] <= b["start"] else (b, a)
        ext_lo, ext_hi = lng["start"], sht["start"]
    else:
        lng, sht = (a, b) if a["end"] >= b["end"] else (b, a)
        ext_lo, ext_hi = sht["end"], lng["end"]
    B = res.bin_width
    ext_bins = [x for x in range(ext_lo // B,
                                 min(res.n_bins, (ext_hi - 1) // B + 1))
                if not any(d <= x * B and (x + 1) * B <= acc
                           for d, acc in lng["introns"])]
    if not ext_bins or ext_lo == ext_hi:
        return lng if lng["score"] >= sht["score"] else sht
    if have_frames:
        if a["strand"] == "+":
            g_orf = lng.get("frame")
            if g_orf is None:
                g_orf = ext_lo % 3
        else:
            g_orf = lng.get("frame")
            if g_orf is None:
                g_orf = 3 + (lng["end"] % 3)
        sup = float(res.p_frame[ext_bins, g_orf].mean())
        # a split-alignment intron inside the longer ORF's extension
        # corroborates a short partner exon whose window-averaged
        # frame mass alone falls below the extension gate
        if (lng.get("n_hint_introns", 0) > sht.get("n_hint_introns", 0)
                and res.dtilde is not None
                and len(res.dtilde) >= res.n_bins):
            sup += 0.25 * float(res.dtilde[ext_bins].mean())
    else:
        sup = float(cscore[ext_bins].mean())
    ref = sht.get("body", 0.0) if have_frames else \
        float(cscore[sht["start"] // B:(sht["end"] - 1) // B + 1].mean())
    return lng if sup >= 0.5 * ref else sht


def _intron_sets(scored, iprior, K=8):
    """Top-K intron excision sets from scored splice candidates.

    Replaces blind all/singles/adjacent-pairs subset enumeration: the
    set of candidates a transcript should excise is a PATH decision
    problem -- each candidate is an edge, excision sets are subsets in
    position order (candidates arrive as a non-overlapping chain), and
    the evidence score decides which edges belong. A spurious junction
    scores below zero after the taxon-conditioned length penalty
    `alpha * |len - mu| / sigma`, so it is skipped by every
    high-scoring subset instead of mis-framing an excise-all scan.

    The empty set (unspliced) and every singleton are always returned:
    a weak-scoring intron that is nevertheless real still gets an
    ORF-scan emission and score arbitration decides. K-best subsets
    are found by keep/skip DP in position order.
    """
    mu, sigma, alpha = iprior
    adj = [sc - alpha * abs((a - d) - mu) / sigma
           for sc, d, a in scored]
    best = [(0.0, ())]
    for i, sc in enumerate(adj):
        best += [(s + sc, st + (i,)) for s, st in best]
        best = sorted(best, key=lambda x: -x[0])[:K]
    idx_sets = {st for _s, st in best} | {(i,)
                                        for i in range(len(scored))}
    return [[(scored[i][1], scored[i][2]) for i in st]
            for st in idx_sets]


# Taxon-conditioned intron-length prior (mu, sigma, alpha), matched on
# the deepest annotated rank name. Values are soft penalties -- alpha
# scales how strongly a candidate's deviation from the clade's typical
# intron length counts against its edge score. Chosen from reported
# clade medians (e.g. ~100-180 bp in Apicomplexa, ~80 bp in fungi,
# kb-scale in metazoa); the generic fallback is deliberately wide so
# unknown taxa are barely constrained.
_INTRON_LENGTH_PRIORS = {
    "apicomplexa": (150.0, 100.0, 0.6),
    "kinetoplast": (40.0, 30.0, 0.8),
    "ascomycota": (80.0, 50.0, 0.8),
    "basidiomycota": (80.0, 50.0, 0.8),
    "microsporidia": (50.0, 40.0, 0.8),
    "chordata": (1000.0, 1500.0, 0.25),
    "arthropoda": (500.0, 800.0, 0.3),
    "nematoda": (300.0, 400.0, 0.3),
    "streptophyta": (300.0, 500.0, 0.3),
}
_INTRON_PRIOR_DEFAULT = (200.0, 600.0, 0.4)


def _intron_prior(res):
    """(mu, sigma, alpha) intron-length prior from the contig's pooled
    taxonomy call; generic eukaryote fallback when unclassified."""
    tax = getattr(res, "taxon", None)
    names = getattr(tax, "names", None) or {}
    blob = " ".join(str(names.get(r, "")).lower() for r in RANKS)
    for key, prior in _INTRON_LENGTH_PRIORS.items():
        if key in blob:
            return prior
    return _INTRON_PRIOR_DEFAULT


def _emit_orfs(seq, g, lo, hi, res, stops, strand, min_cds_len,
               euk, min_intron, max_intron, intron_hints, in_coding,
               boundary_threshold, cscore, coding_threshold, iprior):
    """Within one coding bin-run, emit ORFs that overlap the run;
    alternative starts sharing a stop are collapsed to the longest.

    in_coding is the fused per-bin coding mask; an ORF must have >=50%
    of its span inside coding bins, not merely clip a run's edge.

    euk mode: ORFs are additionally scanned on spliced transcripts
    (candidate introns excised) so an intronic in-frame stop cannot
    truncate a gene; junction codons/phase are then literal transcript
    bases. Each candidate intron is also tried alone and in adjacent
    pairs -- excising the whole candidate set at once would let a
    single false intron mis-frame the entire downstream transcript.

    All arbitration is by _score_orf (model-posterior support), not
    span length: candidates sharing a stop edge keep the best score.
    """
    out = []
    L = len(seq)
    B = res.bin_width
    have_frames = res.p_frame[:, :6].sum() > 0
    hint_xy = [iv for iv in intron_hints if len(iv) == 2]
    # euk gets a wider transcript-5' margin: short terminal exons can
    # sit an intron away from the first bin-run that crosses the
    # coding threshold, so the splice scan must reach further on the
    # side where a leader exon could be hiding.
    m5 = min(max_intron, 600) if euk else 300
    s_lo = max(0, lo - (m5 if strand == "+" else 300))
    s_hi = min(L, hi + (m5 if strand == "-" else 300))
    by_stop: dict = {}
    for start_edge in _scan_codons(seq, g, "start", s_lo, s_hi, stops):
        stop_edge = _orf_extends(seq, g, start_edge, +1, stops)
        if stop_edge is None:
            continue
        if strand == "+":
            a, bnd = start_edge, stop_edge
        else:
            a, bnd = stop_edge, start_edge
        if bnd - a < min_cds_len or a >= hi or bnd <= lo:
            continue
        # ORF-body support: >= half of covered bins must be coding
        b0, b1 = a // B, min(res.n_bins, (bnd - 1) // B + 1)
        if b1 > b0 and in_coding[b0:b1].mean() < 0.5:
            continue
        cand = {"start": a, "end": bnd, "strand": strand, "frame": g,
                "introns": [], "domains": []}
        # Key on the shared stop edge (upper coord on +, lower on -),
        # NOT `bnd`: on the minus strand bnd is the start edge, so each
        # alternative start keyed a distinct entry and never collapsed.
        if _score_orf(seq, res, cscore, have_frames, cand) < 0:
            continue
        prev = by_stop.get(stop_edge)
        if prev is None:
            by_stop[stop_edge] = cand
        else:
            by_stop[stop_edge] = _better_shared_stop(
                prev, cand, res, cscore, have_frames, coding_threshold)
    if euk:
        scored = _splice_candidates(
            seq, res, s_lo, s_hi, strand, min_intron, max_intron,
            intron_hints, boundary_threshold, in_coding, cscore,
            have_frames, coding_threshold)
        cands = [(d, a) for _sc, d, a in scored]
        # excision subsets come from the top-K scored paths over the
        # candidate chain (empty set + all singletons guaranteed); ORF
        # scans on each set validate phase/junction implicitly.
        subsets = _intron_sets(scored, iprior)
        for sub in subsets:
            seq_s, pos = _spliced(seq, s_lo, s_hi, sub)
            for o in _emit_spliced_orfs(
                    seq_s, pos, lo, hi, res, stops, strand,
                    min_cds_len, sub, in_coding, seq, cscore,
                    have_frames, coding_threshold, hint_xy):
                if o["score"] < 0:
                    continue
                se = o["end"] if strand == "+" else o["start"]
                prev = by_stop.get(se)
                if prev is None:
                    o["frame"] = g
                    by_stop[se] = o
                else:
                    by_stop[se] = _better_shared_stop(
                        prev, o, res, cscore, have_frames,
                        coding_threshold)
        # stop-rescue splice walk: a per-ATG codon walk that excises a
        # proposed intron only when an in-frame stop falls fully inside
        # it. The subset enumeration above cannot assemble multi-intron
        # transcripts when >2 introns are needed or when any single
        # false junction in [cands] mis-frames the excise-all variant;
        # here each start builds its own excision set, so a wrong
        # candidate elsewhere in the span cannot pollute the call.
        for o in _rescued_spliced_orfs(
                seq, s_lo, s_hi, cands, strand, res, stops,
                min_cds_len, lo, hi, in_coding, cscore,
                have_frames, coding_threshold, hint_xy):
            if o["score"] < 0:
                continue
            se = o["end"] if strand == "+" else o["start"]
            prev = by_stop.get(se)
            if prev is None:
                o["frame"] = g
                by_stop[se] = o
            else:
                by_stop[se] = _better_shared_stop(
                    prev, o, res, cscore, have_frames,
                    coding_threshold)
    out.extend(by_stop.values())
    return out


def _splice_candidates(seq, res, lo, hi, strand, min_intron,
                       max_intron, hints, boundary_threshold, in_coding,
                       cscore, have_frames, coding_threshold):
    """Motif-validated intron candidates inside [lo, hi), one strand.

    Proposal sources:
      * evidence split-alignment hints (exact coords, snapped +-12 bp);
      * model dips: a coding sag or local coding minimum linked to
        donor/acceptor impulse mass in neighbouring bins;
      * frame-shift transitions: consecutive coding bins on this
        strand whose dominant same-strand frame differs -- a short
        intron that never dips a whole bin below the coding threshold
        still shifts the downstream reading frame. This is the primary
        detector for introns shorter than ~1-2 bins.

    Model proposals carry bin-center quantization error of up to B/2,
    so they snap to canonical splice motifs within +-B; evidence hints
    snap within +-12 bp. Candidate pairs are scored by motif class
    (canonical GT-AG / CT-AC preferred over GC-AG / AC-GC) plus
    donor/acceptor impulse mass, then filtered to a greedy
    non-overlapping chain in score order. Fully-interior bins
    that still look coding (candidate carved out of an exon) or that
    carry a gene-boundary impulse (candidate fusing two genes across
    an intergenic gap) are rejected. Junction codon/phase checks are
    deliberately absent -- they are implicit once the accepted set is
    excised and ORFs are scanned on the spliced transcript.
    Returns an ordered list of (score, donor_end, acceptor_start)
    triples; the score is the junction evidence used by _intron_sets
    to rank excision subsets.
    """
    B = res.bin_width
    coding = res.p_region[:, 0]
    d_track = res.b_tracks[:, 2] if strand == "+" else res.b_tracks[:, 3]
    a_track = res.b_tracks[:, 3] if strand == "+" else res.b_tracks[:, 2]
    # (d0, a0, snap_radius): 2-tuple hints are evidence proposals and
    # snap +-12 bp; 3-tuples carry their own radius (chained-run gap
    # seeds and other structural proposals).
    cand = [(iv[0], iv[1], iv[2] if len(iv) > 2 else 12)
            for iv in hints
            if lo < iv[0] < iv[1] < hi]
    hint_xy = [(iv[0], iv[1]) for iv in hints if len(iv) == 2]
    b_lo = max(1, lo // B)
    b_hi = min(res.n_bins - 1, (hi - 1) // B + 1)
    for b in range(b_lo, b_hi):
        dip = (coding[b] <= 0.35
               and coding[b - 1] >= 0.5 and coding[b + 1] >= 0.5)
        local_min = (coding[b] < coding[b - 1] - 0.1
                     and coding[b] < coding[b + 1] - 0.1)
        if not (dip or local_min):
            continue
        d_lo = max(0, b - 3)
        a_hi = min(res.n_bins - 1, b + 3)
        dpos = int(np.argmax(d_track[d_lo:b + 1]) + d_lo)
        apos = int(np.argmax(a_track[b:a_hi + 1]) + b)
        cand.append((dpos * B + B // 2, apos * B + B // 2, B))
    domf = None
    if have_frames:
        g_lo = 0 if strand == "+" else 3
        domf = res.p_frame[:, g_lo:g_lo + 3].argmax(1)
        strong = np.nonzero(cscore >= coding_threshold)[0]
        strong = strong[(strong >= b_lo) & (strong < b_hi)]
        for bi, bj in zip(strong, strong[1:]):
            if (bj - bi) * B > max_intron:
                continue
            if domf[bi] != domf[bj]:
                cand.append((bi * B + B // 2, bj * B + B // 2, B))
        # weak-signal terminal-exon seeds: a non-coding bin in the
        # transcript-5' margin carrying real same-strand frame mass can
        # be a short terminal exon that never reached the coding
        # threshold. 0.35 sits between the non-coding baseline (median
        # ~0.23 on the chr1 benchmark) and genuine exonic signal; a
        # lower cutoff proposes from pure noise, and purely structural
        # proposals cannot win arbitration anyway because
        # _better_shared_stop requires extension support on the ORF's
        # own frame.
        sm = res.p_frame[:, g_lo:g_lo + 3].sum(1)
        for bm in range(b_lo, b_hi):
            if cscore[bm] >= coding_threshold or sm[bm] < 0.35:
                continue
            if strand == "+":
                right = strong[strong > bm]
                if len(right):
                    cand.append((bm * B + B // 2,
                                 int(right[0]) * B + B // 2, B))
            else:
                left = strong[strong < bm]
                if len(left):
                    cand.append((int(left[-1]) * B + B // 2,
                                 bm * B + B // 2, B))
    hint_set = {(iv[0], iv[1]) for iv in hints if len(iv) == 2}
    scored = []
    for d0, a0, rad in cand:
        # a literal split-alignment hint outranks motif/impulse
        # heuristics: it gets a score bonus, a tighter snap radius, and
        # a stronger pull back toward the observed junction
        is_hint = (d0, a0) in hint_set
        best = None
        for d in range(max(lo + 3, d0 - rad),
                       min(hi - min_intron, d0 + rad + 1)):
            if strand == "+":
                d_canon = seq[d:d + 2] == "GT"
                if seq[d:d + 2] not in ("GT", "GC"):
                    continue
            else:
                # minus strand: transcript acceptor AG -> genomic "CT"
                # at the intron's LEFT (5'-genomic) end
                d_canon = seq[d:d + 2] == "CT"
                if seq[d:d + 2] != "CT":
                    continue
            for acc in range(max(a0 - rad, d + min_intron),
                             min(a0 + rad, d + max_intron, hi) + 1):
                if strand == "+":
                    if seq[acc - 2:acc] != "AG":
                        continue
                    a_canon = True
                else:
                    # minus strand: transcript donor GT -> genomic "AC"
                    # at the RIGHT (3'-genomic) end; the non-canonical
                    # GC donor appears as "GC"
                    a_canon = seq[acc - 2:acc] == "AC"
                    if seq[acc - 2:acc] not in ("AC", "GC"):
                        continue
                # canonicality is per-PAIR (donor AND acceptor); the
                # donor flag must not be folded into a loop-mutated
                # variable that leaks between acceptor iterations
                sc = (2.0 if (d_canon and a_canon) else 1.0)
                sc += 1.5 if is_hint else 0.0
                sc += float(d_track[min(res.n_bins - 1, d // B)])
                sc += float(a_track[min(res.n_bins - 1, acc // B)])
                # break ties toward the un-snapped proposal; hints pull
                # harder so every valid acceptor in the snap window is
                # compared, not just the leftmost
                sc -= (0.02 if is_hint else 0.001) * (
                    abs(d - d0) + abs(acc - a0))
                if best is None or sc > best[0]:
                    best = (sc, d, acc)
        if best:
            scored.append(best)
    # greedy non-overlapping chain in quality order: a higher-scored
    # junction outranks a conflicting neighbour
    scored.sort(key=lambda x: -x[0])
    chain = []
    for _sc, d, acc in scored:
        if not all(acc <= od or d >= oa for _os, od, oa in chain):
            continue
        ib0, ib1 = (d + B - 1) // B, acc // B
        if ib1 > ib0:
            # A real intron's interior codes WEAKER than its flanking
            # exonic bins; a candidate whose interior codes as
            # strongly as its flanks is carving a continuous exon in
            # two -- reject unless evidence says otherwise. (A hard
            # in_coding vote cannot work: candidates are scanned
            # inside coding runs, so their interior bins are in_coding
            # by construction and the old check rejected everything.)
            has_hint = any(abs(d - hd) <= 12 and abs(acc - ha) <= 12
                           for hd, ha in hint_xy)
            f_shift = (domf is not None
                       and int(domf[min(res.n_bins - 1, d // B)])
                       != int(domf[min(res.n_bins - 1, acc // B)]))
            if not (has_hint or f_shift):
                int_c = float(cscore[ib0:ib1].mean())
                flank = 0.5 * (float(cscore[min(res.n_bins - 1,
                                               d // B)])
                               + float(cscore[min(res.n_bins - 1,
                                                  acc // B)]))
                if int_c > max(0.75, flank - 0.05):
                    continue
            # a strong start/stop impulse inside the candidate marks a
            # gene boundary, not a splice junction. Splice sites
            # themselves fire p_boundary (any CDS/non-CDS transition),
            # so p_boundary cannot discriminate -- compare structural
            # head mass in the fully-interior bins directly. A split-
            # alignment hint overrides this veto: observed RNA-seq
            # reads spanning the junction are direct evidence the two
            # sides join, whatever the impulse tracks say.
            if (not has_hint
                    and res.b_tracks[ib0:ib1, :2].max()
                    > res.b_tracks[ib0:ib1, 2:4].max()):
                continue
        chain.append((_sc, d, acc))
        chain.sort(key=lambda t: t[1])
    return chain


def _spliced(seq, lo, hi, introns):
    """Excise intron interiors [d, acc) from seq[lo:hi).

    Returns (spliced_seq, pos) where pos[t] is the genomic coordinate
    of spliced base t (absolute, 0-based).
    """
    parts, pos = [], []
    cur = lo
    for d, acc in introns:
        parts.append(seq[cur:d])
        pos.extend(range(cur, d))
        cur = acc
    parts.append(seq[cur:hi])
    pos.extend(range(cur, hi))
    return "".join(parts), pos


def _emit_spliced_orfs(seq_s, pos, lo, hi, res, stops, strand,
                       min_cds_len, cands, in_coding, seq, cscore,
                       have_frames, coding_threshold, hint_xy):
    """Start->stop ORFs on the spliced transcript, mapped to genomic.

    Exon-chain phase and junction codons need no explicit check: a
    wrong intron choice produces an in-frame stop and the ORF simply
    truncates. For the minus strand the transcript is revcomp(seq_s)
    with pos reversed, so tpos[t] is the genomic coordinate of
    transcript base t on that strand's reading direction.

    Each emitted dict carries "score" from _score_orf; because the
    score sums per-exon support at each exon's IMPLIED genomic frame,
    a false splice join (mis-phased downstream exons) scores below the
    intact genomic ORF in the caller's shared-stop arbitration.
    """
    B = res.bin_width
    if strand == "+":
        tseq, tpos = seq_s, pos
    else:
        tseq, tpos = revcomp(seq_s), pos[::-1]
    n = len(tseq)
    by_stop: dict = {}
    # next in-frame stop codon per start position, O(n) backwards per
    # reading frame. t advances by 1 across ALL three frames, so a
    # start with no downstream stop must skip (continue), never break
    # -- the old `break` aborted the whole scan the first time any
    # frame ran out of stops, silently dropping every later gene.
    next_stop = [-1] * n
    for f in range(3):
        last = -1
        # largest codon start <= n - 3 with index % 3 == f
        end_i = n - 3 - ((n - 3 - f) % 3)
        for i in range(end_i, -1, -3):
            if tseq[i:i + 3] in stops:
                last = i
            next_stop[i] = last
    for t in range(n - 2):
        if tseq[t:t + 3] != "ATG":
            continue
        u = next_stop[t + 3] if t + 3 <= n - 3 else -1
        if u < 0:
            continue
        if strand == "+":
            a, bnd = tpos[t], tpos[u + 2] + 1
        else:
            a, bnd = tpos[u + 2], tpos[t] + 1
        if bnd - a < min_cds_len or a >= hi or bnd <= lo:
            continue
        ivs = [iv for iv in cands if a < iv[0] and iv[1] <= bnd]
        # ORF-body support over EXONIC bins only: a bin fully inside an
        # intron is transcribed but not coding, so it must not count
        # against the >=50% coding-support gate
        exonic = [b for b in range(a // B,
                                   min(res.n_bins, (bnd - 1) // B + 1))
                  if not any(d <= b * B and (b + 1) * B <= acc
                             for d, acc in ivs)]
        if exonic and in_coding[exonic].mean() < 0.5:
            continue
        n_hint = sum(1 for d, acc in ivs
                     if any(abs(d - hd) <= 12 and abs(acc - ha) <= 12
                            for hd, ha in hint_xy))
        cand = {"start": a, "end": bnd, "strand": strand, "frame": None,
                "introns": ivs, "n_hint_introns": n_hint, "domains": []}
        if _score_orf(seq, res, cscore, have_frames, cand) < 0:
            continue
        stop_edge = bnd if strand == "+" else a
        prev = by_stop.get(stop_edge)
        if prev is None:
            by_stop[stop_edge] = cand
        else:
            by_stop[stop_edge] = _better_shared_stop(
                prev, cand, res, cscore, have_frames, coding_threshold)
    return list(by_stop.values())


def _rescued_spliced_orfs(seq, s_lo, s_hi, cands, strand, res, stops,
                          min_cds_len, lo, hi, in_coding, cscore,
                          have_frames, coding_threshold, hint_xy):
    """ATG->stop ORF walk with stop-rescue splicing, per strand.

    Reads codons linearly on the strand's transcript; when an in-frame
    stop falls fully inside an un-excised candidate intron, the intron
    is excised -- already-consumed intronic positions are dropped from
    the transcript, preserving codon phase across the junction -- and
    the walk resumes at the acceptor. Only introns whose excision is
    forced by a stop get spliced, so a false proposal never enters a
    call; candidates without in-frame stops still rely on the subset
    enumeration and score arbitration in the caller.

    Returns the same candidate dict shape as _emit_spliced_orfs.
    """
    B = res.bin_width
    if strand == "+":
        tseq = seq[s_lo:s_hi]
        t2g = [s_lo + t for t in range(s_hi - s_lo)]
        cand_t = sorted((d - s_lo, a - s_lo) for d, a in cands
                        if s_lo < d < a < s_hi)
    else:
        tseq = revcomp(seq[s_lo:s_hi])
        t2g = [s_hi - 1 - t for t in range(s_hi - s_lo)]
        cand_t = sorted((s_hi - a, s_hi - d) for d, a in cands
                        if s_lo < d < a < s_hi)
    n = len(tseq)
    out = []
    for t0 in range(n - 2):
        if tseq[t0:t0 + 3] != "ATG":
            continue
        # tx = transcript indices consumed, in reading order; a rescue
        # pops the intronic tail so triplet assembly across the
        # junction is automatic (len(tx) mod 3 is the phase).
        jump, excised = {}, []
        tx = [t0]
        p = t0
        while True:
            nxt = jump.get(p + 1, p + 1)
            if nxt >= n:
                tx = None
                break
            tx.append(nxt)
            p = nxt
            if len(tx) % 3:
                continue
            cod = tseq[tx[-3]] + tseq[tx[-2]] + tseq[tx[-1]]
            if cod not in stops:
                continue
            # a stop codon overlapping an un-excised intron is not a
            # real transcript codon -- any intronic base in it is
            # replaced by splicing. Excise the intron and continue;
            # a false proposal yields a mis-phased continuation that
            # loses score arbitration downstream.
            hit = next(((d, a) for d, a in cand_t
                        if (d, a) not in excised
                        and d <= tx[-1] and tx[-3] < a), None)
            if hit is None:
                break
            d, a = hit
            excised.append((d, a))
            jump[d] = a
            while tx and tx[-1] >= d:
                tx.pop()
            p = tx[-1] if tx else d - 1
        if tx is None:
            continue
        if strand == "+":
            a, bnd = t2g[tx[0]], t2g[tx[-1]] + 1
            ivs = [(s_lo + d, s_lo + ac) for d, ac in excised]
        else:
            a, bnd = t2g[tx[-1]], t2g[tx[0]] + 1
            ivs = [(s_hi - ac, s_hi - d) for d, ac in excised]
        if bnd - a < min_cds_len or a >= hi or bnd <= lo:
            continue
        # ORF-body support over EXONIC bins only (same gate as
        # _emit_spliced_orfs: intronic bins are transcribed, not coding)
        exonic = [b for b in range(a // B,
                                   min(res.n_bins, (bnd - 1) // B + 1))
                  if not any(d <= b * B and (b + 1) * B <= ac
                             for d, ac in ivs)]
        if exonic and in_coding[exonic].mean() < 0.5:
            continue
        n_hint = sum(1 for d, ac in ivs
                     if any(abs(d - hd) <= 12 and abs(ac - ha) <= 12
                            for hd, ha in hint_xy))
        cand = {"start": a, "end": bnd, "strand": strand, "frame": None,
                "introns": ivs, "n_hint_introns": n_hint, "domains": []}
        if _score_orf(seq, res, cscore, have_frames, cand) < 0:
            continue
        out.append(cand)
    return out


# ---------------------------------------------------------- outputs ------


def _lineage_str(call) -> str:
    prefixes = {"domain": "d", "phylum": "p", "class": "c", "order": "o",
                "family": "f", "genus": "g", "species": "s"}
    parts = []
    for r in RANKS:
        nm = call.names.get(r, "") if call else ""
        if not nm or nm in ("<unknown>", "unclassified"):
            nm = ""
        parts.append(f"{prefixes[r]}__{nm}")
    return ";".join(parts)


# ---------------------------------------------- coarse browser tracks --


# dominant global frame -> UCSC itemRgb. Distinct hues per frame make
# frame shifts across a locus visible at a glance.
_FRAME_RGB = ("31,119,180", "44,160,44", "23,190,207",   # +0 +1 +2
              "214,39,40", "255,127,14", "148,103,189")  # -0 -1 -2
_FRAME_RGB_NONE = "127,127,127"


def _signed_frame_signal(res: ContigResult, w_ev: float) -> np.ndarray:
    """Signed per-bin coding score for the .frame.bedGraph track.

    Bins whose frame mass favors the + strand score +cscore and -
    strand bins -cscore, so the track renders as a two-sided wiggle
    (viewLimits -1:1). Without a frame head the unsigned fused score
    is emitted."""
    cscore = np.clip(_fused_cscore(res, w_ev), 0.0, 1.0)
    if res.p_frame[:, :6].sum() <= 0:
        return cscore
    p_plus = res.p_frame[:, :3].sum(axis=1)
    p_minus = res.p_frame[:, 3:6].sum(axis=1)
    strand_dir = (p_plus - p_minus) / np.maximum(p_plus + p_minus, 1e-9)
    return cscore * strand_dir


def _coarse_coding_blocks(res: ContigResult, coding_threshold=0.45,
                          w_ev=0.25, min_block_bp=100,
                          max_gap_bins=1) -> list[dict]:
    """BED9 coarse coding blocks from the fused bin tracks.

    Contiguous runs of bins with fused coding score >=
    coding_threshold, closed across <= max_gap_bins dips sharing a
    dominant strand so one noisy bin does not split a locus. These
    are visual intervals, not gene calls -- no ORF/splice logic runs
    here, so a block can span a whole multi-exon locus or overlap
    adjacent genes.
    """
    B, L = res.bin_width, res.length
    cscore = _fused_cscore(res, w_ev)
    in_coding = cscore >= coding_threshold
    have_frames = res.p_frame[:, :6].sum() > 0

    def _dom_strand(b0, b1):
        sp = float(res.p_frame[b0:b1 + 1, :3].sum())
        sn = float(res.p_frame[b0:b1 + 1, 3:6].sum())
        return "+" if sp >= sn else "-"

    runs = []
    b = 0
    while b < res.n_bins:
        if not in_coding[b]:
            b += 1
            continue
        b2 = b
        while b2 + 1 < res.n_bins and in_coding[b2 + 1]:
            b2 += 1
        runs.append((b, b2))
        b = b2 + 1
    if max_gap_bins > 0 and len(runs) > 1:
        merged = [runs[0]]
        for r in runs[1:]:
            prev = merged[-1]
            same_strand = (not have_frames
                           or _dom_strand(*prev) == _dom_strand(*r))
            if r[0] - prev[1] - 1 <= max_gap_bins and same_strand:
                merged[-1] = (prev[0], r[1])
            else:
                merged.append(r)
        runs = merged

    blocks = []
    for idx, (b0, b1) in enumerate(runs):
        start, end = b0 * B, min((b1 + 1) * B, L)
        if end - start < min_block_bp:
            continue
        mean_c = float(cscore[b0:b1 + 1].mean())
        score = int(round(min(1000.0, max(0.0, mean_c * 1000.0))))
        if have_frames:
            f_mean = res.p_frame[b0:b1 + 1, :6].mean(axis=0)
            p_plus, p_minus = float(f_mean[:3].sum()), \
                float(f_mean[3:].sum())
            strand = "+" if p_plus >= p_minus else "-"
            g_dom = (int(f_mean[:3].argmax()) if strand == "+"
                     else 3 + int(f_mean[3:].argmax()))
            frame_label = f"{'+' if g_dom < 3 else '-'}{g_dom % 3}"
            frame_conf = float(f_mean[g_dom]
                               / max(p_plus + p_minus, 1e-9))
            rgb = _FRAME_RGB[g_dom]
        else:
            strand, frame_label, frame_conf = ".", "none", 0.0
            rgb = _FRAME_RGB_NONE
        # thick region = high-confidence core of the block
        hi_thr = max(coding_threshold + 0.15, 0.65)
        core = np.flatnonzero(cscore[b0:b1 + 1] >= hi_thr)
        if len(core):
            t0 = start + int(core[0]) * B
            t1 = min(start + int(core[-1] + 1) * B, end)
        else:
            t0, t1 = start, end
        blocks.append({
            "start": start, "end": end, "strand": strand,
            "score": score, "thick": (t0, t1), "rgb": rgb,
            "name": f"cblock_{idx}|f={frame_label}"
                    f"|p={mean_c:.2f}|fc={frame_conf:.2f}"})
    return blocks


def _write_outputs(out_prefix: Path, results: list[ContigResult],
                   contigs, genome_call, gcode, w_ev, coding_threshold,
                   lexicmap_source, verbose) -> dict:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    gid = 0
    features = []
    contig_rows = []
    n_genes = n_multi = 0
    dom_count: dict[str, int] = {}
    for res in results:
        feats = []
        for g in res.genes:
            gid += 1
            n_genes += 1
            introns = g.get("introns", [])
            n_ex = 1 + len(introns)
            if n_ex > 1:
                n_multi += 1
            exons = sorted(_exon_bounds(g))
            gene_id = f"g{gid}"
            strand = g["strand"]
            attrs = {"ID": gene_id,
                     "frame_global": g["frame"],
                     "domains": ",".join(g.get("domains", [])) or "."}
            feats.append({"seqid": res.contig, "type": "gene",
                          "start": g["start"] + 1, "end": g["end"],
                          "strand": strand, "score": ".",
                          "attributes": dict(attrs)})
            feats.append({"seqid": res.contig, "type": "mRNA",
                          "start": g["start"] + 1, "end": g["end"],
                          "strand": strand, "score": ".",
                          "attributes": {"ID": f"{gene_id}.t1",
                                         "Parent": gene_id}})
            # CDS phase: bases to skip from feature start to the next
            # codon boundary, measured in transcript order. For minus
            # strand the feature's transcript-5' end is its genomic end.
            ex_sorted = (sorted(exons) if strand == "+"
                         else sorted(exons, reverse=True))
            for ei, (es, ee) in enumerate(ex_sorted):
                prev_len = sum(x2 - x1 + 1 for x1, x2 in ex_sorted[:ei])
                cds_phase = (3 - prev_len % 3) % 3 if ei else 0
                feats.append({"seqid": res.contig, "type": "exon",
                              "start": es + 1, "end": ee + 1,
                              "strand": strand,
                              "score": ".",
                              "attributes": {"ID": f"{gene_id}.e{ei+1}",
                                             "Parent": f"{gene_id}.t1"}})
                feats.append({"seqid": res.contig, "type": "CDS",
                              "start": es + 1, "end": ee + 1,
                              "strand": strand,
                              "score": ".", "phase": cds_phase,
                              "attributes": {"ID": f"{gene_id}.c{ei+1}",
                                             "Parent": f"{gene_id}.t1"}})
            for d in g.get("domains", []):
                dom_count[d] = dom_count.get(d, 0) + 1
        features.extend(feats)
        tn = res.taxon
        contig_rows.append({
            "contig": res.contig, "length": res.length,
            "n_windows": res.n_windows, "n_genes": len(res.genes),
            "coding_density": round(
                float((res.p_region[:, 0] > 0.5).mean()), 4),
            "deepest_rank": tn.deepest_rank if tn else None,
            "lineage": _lineage_str(tn) if tn else "",
            "chimeric_flag": bool(getattr(res, "chimeric", False))})
    write_gff3(str(out_prefix) + ".gff3", iter(features))

    # bedGraph tracks (concatenated across contigs, one track section each)
    with open(str(out_prefix) + ".coding.bedGraph", "w") as f:
        f.write("track type=bedGraph name=omniphyl_coding\n")
        for res in results:
            _write_bg(f, res.contig, _coding_track(res),
                      res.bin_width, res.length)
    with open(str(out_prefix) + ".boundary.bedGraph", "w") as f:
        f.write("track type=bedGraph name=omniphyl_boundary\n")
        for res in results:
            _write_bg(f, res.contig, res.p_boundary, res.bin_width,
                      res.length)
    with open(str(out_prefix) + ".frame.bedGraph", "w") as f:
        f.write('track type=bedGraph name=omniphyl_frame '
                'description="OmniPhyl signed strand coding score '
                '(+strand > 0, -strand < 0)" viewLimits=-1:1 '
                'autoScale=off\n')
        for res in results:
            _write_bg(f, res.contig, _signed_frame_signal(res, w_ev),
                      res.bin_width, res.length)

    # BED9 coarse coding blocks, colored by dominant global frame
    n_blocks = 0
    with open(str(out_prefix) + ".coding_regions.bed", "w") as f:
        f.write('track name="omniphyl_coding_regions" '
                'description="OmniPhyl coarse coding regions (colored '
                'by global frame)" itemRgb="On"\n')
        for res in results:
            for blk in _coarse_coding_blocks(
                    res, coding_threshold=coding_threshold, w_ev=w_ev):
                n_blocks += 1
                t0, t1 = blk["thick"]
                f.write("\t".join(map(str, (
                    res.contig, blk["start"], blk["end"], blk["name"],
                    blk["score"], blk["strand"], t0, t1,
                    blk["rgb"]))) + "\n")

    # contig summary
    with open(str(out_prefix) + ".contig_summary.tsv", "w") as f:
        f.write("contig\tlength\tn_windows\tn_genes\tcoding_density\t"
                "deepest_rank\tlineage\tchimeric_flag\n")
        for r in contig_rows:
            f.write("\t".join(str(r[k]) for k in
                              ("contig", "length", "n_windows", "n_genes",
                               "coding_density", "deepest_rank", "lineage",
                               "chimeric_flag")) + "\n")

    # whole-genome report
    total_bp = sum(len(s) for _, s, _ in contigs)
    lens = sorted((len(s) for _, s, _ in contigs), reverse=True)
    acc = 0
    n50 = 0
    for L in lens:
        acc += L
        if acc >= total_bp / 2:
            n50 = L
            break
    gc = (sum(s.upper().count("G") + s.upper().count("C")
              for _, s, _ in contigs) / max(total_bp, 1))
    comp = np.zeros(4)
    for res in results:
        comp += res.p_region.sum(0) * res.bin_width
    comp /= max(comp.sum(), 1e-9)
    n_chimeras = sum(bool(r.get("chimeric_flag")) for r in contig_rows)
    top_doms = sorted(dom_count.items(), key=lambda x: -x[1])[:20]
    report = {
        "taxonomy": {
            "deepest_rank": genome_call.deepest_rank if genome_call else None,
            "lineage": _lineage_str(genome_call) if genome_call else "",
            "per_rank_confidence": (genome_call.path_conf
                                    if genome_call else {}),
            "p_ood": (genome_call.p_ood if genome_call else {}),
        },
        "assembly": {
            "total_bp": total_bp, "n_contigs": len(contigs), "n50": n50,
            "gc": round(gc, 4), "genetic_code": gcode,
            "composition": dict(zip(REGION_NAMES, comp.round(4).tolist())),
        },
        "features": {
            "n_genes": n_genes, "n_multi_exon": n_multi,
            "n_single_exon": n_genes - n_multi,
            "n_coding_blocks": n_blocks,
            "n_chimeric_contigs": n_chimeras,
            "top_domains": top_doms,
        },
        "lexicmap": {"source": lexicmap_source, "weight": w_ev},
    }
    (Path(str(out_prefix) + ".report.json")).write_text(
        json.dumps(report, indent=1))
    md = _report_md(report, contig_rows)
    (Path(str(out_prefix) + ".report.md")).write_text(md)
    if verbose:
        print(md)
        print(f"omniphyl annotate: wrote {out_prefix}.{{gff3,report.md,"
              f"report.json,coding.bedGraph,boundary.bedGraph,"
              f"frame.bedGraph,coding_regions.bed,"
              f"contig_summary.tsv}}")
    return report


def _exon_bounds(g):
    """Exon (start, end-inclusive) pairs for a gene's intron chain.

    _find_introns already guarantees an ordered, non-overlapping chain;
    non-positive exons are skipped defensively rather than emitted as
    inverted intervals.
    """
    a, bnd = g["start"], g["end"]
    exons, cur = [], a
    for d, acc in sorted(g.get("introns", [])):
        if d - 1 >= cur:
            exons.append((cur, d - 1))
        cur = max(cur, acc)
    if bnd - 1 >= cur:
        exons.append((cur, bnd - 1))
    return exons


def _write_bg(f, seqid, values, bin_width, length=None):
    """Run-length-encode per-bin values into bedGraph rows.

    `length` clamps interval ends to the contig: when the contig is
    not a multiple of bin_width the last bin would otherwise overhang,
    which bedGraphToBigWig/bedToBigBed reject as out of bounds."""
    i, n = 0, len(values)
    while i < n:
        v = float(values[i])
        j = i + 1
        while j < n and float(values[j]) == v:
            j += 1
        end = j * bin_width
        if length is not None:
            end = min(end, length)
        if end > i * bin_width:
            f.write(f"{seqid}\t{i * bin_width}\t{end}\t{v:.3f}\n")
        i = j


def _report_md(report, contig_rows) -> str:
    tx, asm, ft = report["taxonomy"], report["assembly"], report["features"]
    lines = [
        "# OmniPhyl annotation report", "",
        "## Whole-genome taxonomic identity",
        f"- **Deepest confident rank:** {tx['deepest_rank'] or 'none'}",
        f"- **Lineage:** `{tx['lineage']}`",
        "- **Per-rank path confidence:** " + ", ".join(
            f"{r}={v:.3f}" for r, v in tx["per_rank_confidence"].items()),
        "", "## Assembly",
        f"- **Total bp:** {asm['total_bp']:,}",
        f"- **Contigs:** {asm['n_contigs']}  (N50 = {asm['n50']:,} bp)",
        f"- **GC:** {asm['gc']:.1%}   **Genetic code:** {asm['genetic_code']}",
        "- **Composition:** " + ", ".join(
            f"{k} {v:.1%}" for k, v in asm["composition"].items()),
        "", "## Features",
        f"- **Genes:** {ft['n_genes']} "
        f"({ft['n_single_exon']} single-exon / {ft['n_multi_exon']} multi-exon)",
        f"- **Chimeric/discordant contigs flagged:** {ft['n_chimeric_contigs']}",
    ]
    if ft["top_domains"]:
        lines += ["- **Top Pfam domains:** " + ", ".join(
            f"{d} (n={c})" for d, c in ft["top_domains"])]
    disc = [r for r in contig_rows if r["chimeric_flag"]]
    if disc:
        lines += ["", "## Discordant contigs", "",
                  "| contig | length | lineage |", "|---|---|---|"]
        for r in disc:
            lines.append(f"| {r['contig']} | {r['length']:,} | "
                         f"{r['lineage']} |")
    return "\n".join(lines) + "\n"
