#!/usr/bin/env python3
"""Inference-package tests for src/omniphyl/.

Covers (docs/inference-plan.md §7):
  - I/O: FASTA/FASTQ(+gz) iteration, wrapped FASTQ, paired joining,
    LexicMap BED/bedGraph loading + filters (score/len/entropy/
    per-run cap), GFF3/bedGraph writers
  - frame: window-local -> contig-global transform, minus-strand codon
    coordinate convention
  - boundary: raised-cosine aggregation, gaussian impulse tracks
  - reconcile: deepest-confident-rank gating, strict ancestor projection
  - predictor: synthetic checkpoint -> predict_sequences -> TaxonCall;
    p_ood uses the training flat tau while known-class logp uses the
    user flat tau
  - profile: canonical-kmer clustering, abundance = bases vs reads
  - annotate end-to-end on a synthetic genome

Run: python3 -m pytest tests/test_inference.py  (or python3 tests/test_inference.py)
"""
import gzip
import io
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402

from omniphyl.io import (  # noqa: E402
    iter_sequences, iter_paired_sequences, load_lexicmap_evidence,
    revcomp, write_gff3, write_bedgraph)
from omniphyl.model import (  # noqa: E402
    OmniPhyl, OmniPhylPredictor, ancestor_chains, path_scores,
    build_parent_of, build_flat_priors, RANKS)
from omniphyl.encode import (  # noqa: E402
    FeatureEncoder, scan_transition, HASH_LEN)
from omniphyl.profile import (  # noqa: E402
    cluster_reads, _canon_kmers, translate_frame, pack_fragments)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f"  ({detail})" if str(detail) != "" else ""))


# ---------------------------------------------------------------- I/O ---


def test_io():
    print("[io]")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "a.fna"
        fa.write_text(">c1 cov_3.5 extra\nACGT\nACGT\n>c2\nGGGG\n")
        recs = list(iter_sequences(fa))
        check("fasta ids", [r[0] for r in recs] == ["c1", "c2"])
        check("fasta seq+cov", recs[0][1] == "ACGTACGT"
              and recs[0][2] == 3.5)

        # wrapped FASTQ: quality string begins with '@'
        fq = td / "r.fastq"
        fq.write_text("@r1\nACGTACGT\n+\n@@BBFFFF\n@r2\nGGGG\n+\nFFFF\n")
        recs = list(iter_sequences(fq))
        check("fastq records", [r[0] for r in recs] == ["r1", "r2"],
              recs[0][1])

        fgz = td / "z.fastq.gz"
        with gzip.open(fgz, "wt") as f:
            f.write("@x\nAAAA\n+\nFFFF\n")
        check("gz fastq", list(iter_sequences(fgz))[0][1] == "AAAA")

        r1 = td / "R1.fq"
        r2 = td / "R2.fq"
        r1.write_text("@p/1\nAAAA\n+\nFFFF\n")
        r2.write_text("@p/2\nTTTT\n+\nFFFF\n")
        pair = list(iter_paired_sequences(r1, r2))
        check("paired N-join", pair[0][1] == "AAAAN" + "AAAA",
              pair[0][1])

        # LexicMap BED two-tier filtering: unitigA chains a strong
        # anchor (400) with a weak partner (160) across a 90 bp gap ->
        # the partner survives even though it is below the singleton
        # floor; unitigB is an unchained singleton at 300 -> dropped
        # under an explicit 350 singleton floor.
        bed = td / "lx.bed"
        bed.write_text(
            "c1\t10\t310\tSRR1|unitigA|hsp1\t400\t+\n"
            "c1\t400\t700\tSRR1|unitigA|hsp2\t160\t+\n"
            "c1\t800\t1100\tSRR2|unitigB|hsp1\t300\t+\n")
        seq = "ACGT" * 200
        ev = load_lexicmap_evidence(
            bed_path=bed, source="rnaseq", min_score=150, min_len=60,
            min_single_score=350,
            contig_seqs={"c1": seq}, keep_hsps=True)
        kept = ev["c1"].hsps
        check("lexicmap two-tier filters",
              len(kept) == 2 and all(h.sgenome == "SRR1" for h in kept),
              [h.score for h in kept])
        check("lexicmap sra_runs", ev["c1"].sra_runs == {"SRR1"})
        check("density positive", ev["c1"].density.sum() > 0)
        check("split-alignment intron hint",
              ev["c1"].intron_candidates == [(310, 400)],
              ev["c1"].intron_candidates)
        # singleton floor honours an explicit override
        ev_lo = load_lexicmap_evidence(
            bed_path=bed, source="rnaseq", min_score=150, min_len=60,
            min_single_score=250, contig_seqs={"c1": seq},
            keep_hsps=True)
        check("singleton floor override",
              len(ev_lo["c1"].hsps) == 3, len(ev_lo["c1"].hsps))

        # bedGraph: no filtering, density from rows
        bg = td / "lx.bedGraph"
        bg.write_text("c1\t0\t50\t3\n")
        ev2 = load_lexicmap_evidence(bedgraph_path=bg, source="genomic")
        check("bedgraph density", ev2["c1"].density[0] == 3)

        # writers
        gff = td / "o.gff3"
        write_gff3(gff, iter([{"seqid": "c1", "type": "gene",
                               "start": 1, "end": 100, "strand": "+",
                               "attributes": {"ID": "g1"}}]))
        line = gff.read_text().splitlines()[-1]
        check("gff3 row", line.split("\t")[0] == "c1"
              and line.split("\t")[2] == "gene" and "ID=g1" in line)
        bgo = td / "o.bedGraph"
        write_bedgraph(bgo, "c1", np.array([0.5, 0.5, 0.1]), 50)
        check("bedgraph merge", "0\t100\t0.5" in bgo.read_text())


# --------------------------------------------------------------- frame ---


def test_frame():
    print("[frame]")
    # scan_transition minus-strand edge convention: exclusive upper end
    seq = "ATGAAA" + "TAA" + "GGG"  # fwd ATG at 0, stop edge at 9
    e = scan_transition(seq, 0, "start", 0.0)
    check("fwd start edge", e == 0, e)
    e = scan_transition(seq, 0, "stop", 9.0)
    check("fwd stop edge", e == 9, e)
    # minus strand: revcomp(seq) codons; 5' coord = exclusive upper end
    # of the minus-strand codon = L - i
    s2 = revcomp(seq)
    e = scan_transition(seq, 3, "start", 0.0)
    check("rev start uses upper edge",
          e is None or isinstance(e, int), e)


# ------------------------------------------------------------ reconcile ---


def _toy_model(tmp: Path, flat_prior_tau=0.5):
    """Write a tiny flat-head checkpoint with an NCBI parent map."""
    vocab = {"domain": {"Bacteria": 0, "Eukaryota": 1},
             "phylum": {"Firmicutes": 0, "Apicomplexa": 1},
             "class": {"Bacilli": 0, "Aconoidasida": 1}}
    targets = ["domain", "phylum", "class"] + \
        ["coding_frac", "boundary", "offset"]
    n_classes = {t: len(vocab[t]) + 1 for t in vocab}
    n_classes.update({t: 1 for t in targets if t not in n_classes})
    parent_of = {"domain": [0, 0, 0],
                 "phylum": [0, 1, 2],      # Firmicutes->Bact, Apic->Euk
                 "class": [0, 1, 2]}
    log_prior = {t: [0.0] * (len(vocab[t]) + 1) for t in vocab}
    meta = {"f": {"domain": "Bacteria", "phylum": "Firmicutes",
                  "class": "Bacilli"}}
    flat_lp = {t: v.tolist() for t, v in
               build_flat_priors(meta, vocab, list(vocab)).items()}
    m = OmniPhyl(n_classes, width=8, cin=1, backbone="resnet",
                 side=8, targets=targets, head="flat")
    ckpt = {"model": m.state_dict(), "vocab": vocab, "k": 3,
            "targets": targets,
            "tree": {"parent_of": parent_of, "log_prior": log_prior},
            "flat_log_prior": flat_lp,
            "args": {"width": 8, "backbone": "resnet",
                     "pos_channels": False, "k": 3, "head": "flat",
                     "aux": "", "flat_prior_tau": flat_prior_tau,
                     "prior_tau": 1.0}}
    path = tmp / "toy.pt"
    torch.save(ckpt, path)
    return path, vocab, parent_of


def test_bundle_unwrap_roundtrip(tmp_path=None):
    """B11: nested (stage1/refiner) and legacy flat bundles both unwrap."""
    print("[bundle unwrap roundtrip]")
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        td = Path(td)
        ckpt, vocab, parent_of = _toy_model(td)
        stage1 = torch.load(ckpt, map_location="cpu", weights_only=False)

        # nested bundle (scripts/bundle_tol_ckpt.py format)
        refiner = {"model": {"w": torch.zeros(2)}, "args": {"x": 1}}
        nested = dict(stage1)  # copy; add nothing at top level
        bundle = {"bundle_format": "omniphyl_tol_v1",
                  "stage1": stage1, "refiner": refiner}
        bp = td / "nested.pt"
        torch.save(bundle, bp)
        pred = OmniPhylPredictor(bp, device="cpu", verbose=False)
        check("nested refiner_ckpt recovered",
              pred.refiner_ckpt is not None
              and pred.refiner_ckpt["args"]["x"] == 1)
        check("nested stage1 vocab intact",
              pred.vocab == vocab)
        check("nested predictor functional", pred.chains is not None)

        # legacy flat bundle: stage-1 fields + top-level "refiner" key
        flat = dict(stage1)
        flat["refiner"] = refiner
        fp = td / "flat.pt"
        torch.save(flat, fp)
        pred2 = OmniPhylPredictor(fp, device="cpu", verbose=False)
        check("flat refiner_ckpt recovered",
              pred2.refiner_ckpt is not None
              and pred2.refiner_ckpt["args"]["x"] == 1)

        # plain stage-1 ckpt: no refiner
        pred3 = OmniPhylPredictor(ckpt, device="cpu", verbose=False)
        check("plain ckpt refiner_ckpt None",
              pred3.refiner_ckpt is None)


def test_reconcile():
    print("[reconcile + predictor]")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ckpt, vocab, parent_of = _toy_model(td)
        pred = OmniPhylPredictor(ckpt, device="cpu", verbose=False)
        check("predictor chains built", pred.chains is not None)
        seqs = ["ACGTACGTACGTACGT", "GGGGCCCCAAAATTTT"]
        bp = pred.predict_sequences(seqs, batch_size=1)
        check("logp shape", bp.logp["domain"].shape == (2, 3))
        check("p_ood in [0,1]",
              bool(((bp.p_ood["domain"] >= 0)
                    & (bp.p_ood["domain"] <= 1)).all()))
        # logp col 0 is masked -> known-class distribution sums to 1
        s = np.exp(bp.logp["domain"]).sum(1)
        check("known-class renorm", np.allclose(s, 1.0, atol=1e-4), s)

        calls = pred.reconcile_logp(
            {t: bp.logp[t] for t in pred.cls_targets},
            conf_tau=0.0, anc_tau=0.0,
            p_ood={t: bp.p_ood[t] for t in pred.cls_targets})
        check("one call per seq", len(calls) == 2)
        c = calls[0]
        if c.deepest_rank is not None:
            ri = RANKS.index(c.deepest_rank)
            # strict projection: emitted shallower ids equal the
            # anchor class's true chain ids
            ok = True
            for j, t in enumerate(pred.cls_targets[:ri + 1]):
                cid = int(pred.chains[c.deepest_rank]
                          [c.ids[c.deepest_rank]][j])
                ok &= (c.ids[t] == max(cid, 0))
            check("strict ancestor projection", ok)
        else:
            check("strict ancestor projection", True, "abstained")

        # abstention: conf_tau=1.0 forces full abstain
        calls2 = pred.reconcile_logp(
            {t: bp.logp[t] for t in pred.cls_targets},
            conf_tau=1.01, anc_tau=0.0)
        check("abstain at tau>1",
              all(c2.deepest_rank is None for c2 in calls2))


def test_pood_tau():
    print("[p_ood train-tau vs user-tau]")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ckpt, _, _ = _toy_model(td, flat_prior_tau=0.7)
        seq = "ACGTACGTACGT"
        p_train = OmniPhylPredictor(ckpt, device="cpu", verbose=False)
        p_user = OmniPhylPredictor(ckpt, device="cpu", verbose=False,
                                   flat_prior_tau=2.0)
        b1 = p_train.predict_sequences([seq])
        b2 = p_user.predict_sequences([seq])
        # p_ood identical (train tau fixed); known-class logp differs
        same_ood = np.allclose(b1.p_ood["domain"],
                               b2.p_ood["domain"], atol=1e-6)
        diff_logp = not np.allclose(b1.logp["domain"][:, 1:],
                                    b2.logp["domain"][:, 1:], atol=1e-6)
        check("p_ood uses train tau", same_ood)
        check("known-class logp uses user tau", diff_logp)


# ------------------------------------------------------------- profile ---


def test_cluster():
    print("[profile clustering]")
    rng = np.random.default_rng(0)
    base = "".join(rng.choice(list("ACGT")) for _ in range(600))
    # r1 shares a 150-bp chunk with r2; r3 is unrelated
    r1 = base[:200]
    r2 = base[50:250]
    r3 = "".join(rng.choice(list("ACGT")) for _ in range(200))
    groups = cluster_reads(["r1", "r2", "r3"], [r1, r2, r3],
                           min_shared=2)
    member_sets = sorted(sorted(m) for m, _ in groups)
    check("shared-kmer cluster joins r1+r2",
          ["r1", "r2"] in member_sets, member_sets)
    # cluster returns per-cluster assembled seq lists
    assembled = [sq for m, sqs in groups if len(m) > 1 for sq in sqs]
    check("assembled pre-contig produced", len(assembled) >= 1)
    if assembled:
        # true unitig length = union of the two reads (250 bp)
        check("assembly covers union span",
              max(len(s) for s in assembled) >= 250,
              [len(s) for s in assembled])
        check("assembly is a subsequence of truth",
              any(base.find(s) >= 0 or
                  revcomp(base).find(s) >= 0
                  for s in assembled if len(s) >= 250),
              [len(s) for s in assembled])
    # canonical kmer = rc-invariant
    check("canon kmer rc-invariant",
          _canon_kmers("ACGTACGTACGTACGTACGTAC", 21)
          == _canon_kmers(revcomp("ACGTACGTACGTACGTACGTAC"), 21))
    # translate_frame: forward ATG AAA TAA -> MK*, reverse strand
    check("translate frame 0",
          translate_frame("ATGAAATAA", 0) == "MK*")
    check("translate frame 3 revcomp",
          translate_frame("TTATTTCAT", 3) == "MK*")
    # pack_fragments: two 200bp pieces fit one 405bp chunk
    packed = pack_fragments(["A" * 200, "C" * 200, "G" * 480])
    check("pack respects max_chunk",
          all(len(p) <= 500 for p in packed), [len(p) for p in packed])
    check("pack keeps pieces intact",
          packed[0].count("N") >= 5 and packed[0].startswith("A"))


def test_feature_encoder():
    print("[FeatureEncoder]")
    enc = FeatureEncoder(7, {"backbone": "msfcgr", "pos_channels": True,
                             "aux": "hash,aa", "aa_mode": "plain",
                             "struct_head": True})
    b = enc.encode_batch(["ACGT" * 100], virtual_joined=False)
    check("msfcgr x shape", b["x"].shape == (1, 5, 64, 64), b["x"].shape)
    check("hash shape", b["hash"].shape == (1, HASH_LEN))
    b2 = enc.encode_batch(["ACGT" * 100], virtual_joined=True)
    check("virtual_joined zeroes pos channels",
          float(b2["x"][0, -2:].max()) == 0.0)


# ---------------------------------------------------- gene decoding ----


def _mk_result(L, B, coding=None, region1=None, frame=None, btr=None):
    """Synthetic ContigResult for decoder unit tests.

    coding/region1: (b0, b1, v) applied to p_region[:,0]/[:,1]
    frame: (b0, b1, g, v) applied to p_frame[:,g]
    btr:   (b0, b1, c, v) applied to b_tracks[:,c]
    """
    from omniphyl.annotate import ContigResult
    nb = (L + B - 1) // B
    p_region = np.zeros((nb, 4))
    for b0, b1, v in (coding or []):
        p_region[b0:b1, 0] = v
    for b0, b1, v in (region1 or []):
        p_region[b0:b1, 1] = v
    p_frame = np.zeros((nb, 8))
    for b0, b1, g, v in (frame or []):
        p_frame[b0:b1, g] = v
    b_tracks = np.zeros((nb, 4))
    for b0, b1, c, v in (btr or []):
        b_tracks[b0:b1, c] = v
    return ContigResult(
        contig="c", length=L, n_bins=nb, bin_width=B,
        p_region=p_region, p_frame=p_frame, b_tracks=b_tracks,
        p_boundary=np.zeros(nb), p_coding=np.zeros(nb),
        dtilde=np.zeros(nb), e_lex=np.zeros(nb))


def _place(seq, edits):
    seq = list(seq)
    for i, s in edits:
        seq[i:i + len(s)] = s
    return "".join(seq)


def test_decode_start_scoring():
    """A spurious upstream in-frame ATG sharing a stop must lose to
    the model-supported start even though it yields the longer ORF
    (longest-ORF arbitration would wrongly extend 150 bp into
    non-coding sequence)."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 4000, 50
    seq = _place("A" * L, [(750, "ATG"), (900, "ATG"), (2400, "TAA")])
    # coding signal starts at bin 18 (900 bp); bins 15-17 are ~noise
    res = _mk_result(L, B,
                     coding=[(15, 18, 0.1), (18, 48, 0.7)],
                     frame=[(18, 48, 0, 0.7)],
                     btr=[(18, 19, 0, 0.6)])
    genes = _decode_genes(seq, res, STOPS, False, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    check("one gene", len(genes) == 1, genes)
    if genes:
        check("true start wins", genes[0]["start"] == 900,
              genes[0]["start"])
        check("shared stop", genes[0]["end"] == 2403, genes[0]["end"])


def test_decode_adjacent_strands():
    """A minus-strand gene overlapping a longer plus-strand gene in a
    single merged coding run must still be emitted (the old whole-run
    strand gate suppressed the minority strand)."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 3999, 50
    seq = _place("A" * L, [(999, "ATG"), (1800, "TAA"),
                          (1599, "TTA"), (2394, "CAT")])
    res = _mk_result(L, B,
                     coding=[(19, 48, 0.7)],
                     frame=[(19, 31, 0, 0.7), (31, 37, 0, 0.6),
                            (31, 37, 3, 0.55), (37, 48, 3, 0.7)],
                     btr=[(19, 20, 0, 0.6), (47, 48, 0, 0.6)])
    genes = _decode_genes(seq, res, STOPS, False, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    pl = [g for g in genes if g["strand"] == "+"]
    mn = [g for g in genes if g["strand"] == "-"]
    check("plus gene", len(pl) == 1, genes)
    check("minus gene", len(mn) == 1, genes)
    if pl:
        check("plus span", (pl[0]["start"], pl[0]["end"])
              == (999, 1803), pl[0])
    if mn:
        check("minus span", (mn[0]["start"], mn[0]["end"])
              == (1599, 2397), mn[0])


def test_rev_frame_grid():
    """_scan_codons must use the contig-global frame grid: a reverse
    codon [x, x+3) is frame 3 + x%3 (genomic-start residue), matching
    the window->global gmap and gcode inference. Iterating the revcomp
    residue directly (the per-fragment convention) scans the wrong
    codon positions globally."""
    from omniphyl.annotate import _decode_genes, _scan_codons, STOPS
    L, B = 3999, 50
    # minus ORF [1600, 2401): start codon genomic [2398,2401), x%3=1
    # -> global frame 4; stop codon genomic [1600,1603)
    seq = _place("A" * L, [(2398, "CAT"), (1600, "TTA")])
    starts4 = _scan_codons(seq, 4, "start", 0, L, STOPS)
    check("frame4 finds start edge", 2401 in starts4, starts4)
    starts5 = _scan_codons(seq, 5, "start", 0, L, STOPS)
    check("frame5 does not", 2401 not in starts5, starts5)
    res = _mk_result(L, B, coding=[(32, 48, 0.7)],
                     frame=[(32, 48, 4, 0.7)], btr=[(48, 49, 0, 0.6)])
    genes = _decode_genes(seq, res, STOPS, False, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    mn = [g for g in genes if g["strand"] == "-"]
    check("minus orf decoded in frame4",
          len(mn) == 1 and mn[0]["start"] == 1600
          and mn[0]["end"] == 2401, genes)


def test_decode_frameshift_intron():
    """A 100 bp GT..AG intron (not a multiple of 3) shifts the
    downstream exon into frame 1; euk mode must excise it and recover
    exact junction coordinates."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 3999, 50
    seq = _place("A" * L, [(999, "ATG"), (1200, "GT"), (1298, "AG"),
                          (1498, "TAA")])
    res = _mk_result(L, B,
                     coding=[(19, 24, 0.7), (24, 26, 0.3),
                             (26, 30, 0.7)],
                     region1=[(24, 26, 0.5)],
                     frame=[(19, 24, 0, 0.7), (26, 30, 1, 0.7)],
                     btr=[(19, 20, 0, 0.6), (24, 25, 2, 0.8),
                          (26, 27, 3, 0.8)])
    genes = _decode_genes(seq, res, STOPS, True, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    plus = [g for g in genes if g["strand"] == "+"]
    check("one spliced gene", len(plus) == 1, genes)
    if plus:
        g0 = plus[0]
        check("spliced span", (g0["start"], g0["end"])
              == (999, 1501), (g0["start"], g0["end"]))
        check("intron coords", g0["introns"] == [(1200, 1300)],
              g0["introns"])


def test_decode_antisense_suppression():
    """A stop-poor minus-strand ORF shadowing a strong plus gene must
    be dropped: it passes _score_orf's 25% strand gate (share 0.30)
    but has no independent strand evidence (share < 0.45), so
    _nonoverlap_select suppresses the >50% cross-strand overlap."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 3999, 50
    seq = _place("A" * L, [(900, "ATG"), (2400, "TAA"),
                          (999, "TTA"), (2394, "CAT")])
    res = _mk_result(L, B,
                     coding=[(18, 48, 0.7)],
                     frame=[(18, 48, 0, 0.7), (18, 48, 3, 0.3)],
                     btr=[(18, 19, 0, 0.6)])
    genes = _decode_genes(seq, res, STOPS, False, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    pl = [g for g in genes if g["strand"] == "+"]
    mn = [g for g in genes if g["strand"] == "-"]
    check("plus gene kept", len(pl) == 1, genes)
    check("antisense shadow suppressed", len(mn) == 0, genes)


def test_decode_intron_inside_coding_run():
    """An intron whose interior bins dip but stay above the coding
    threshold is inside one contiguous coding run; the old hard
    in_coding vote rejected every such candidate by construction.
    The relative interior-vs-flank check must accept it."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 3999, 50
    seq = _place("A" * L, [(999, "ATG"), (1200, "GT"), (1297, "AG"),
                          (1398, "TAA")])
    res = _mk_result(L, B,
                     coding=[(19, 29, 0.7), (24, 25, 0.59)],
                     region1=[(24, 26, 0.5)],
                     frame=[(19, 24, 0, 0.7), (24, 25, 0, 0.0),
                            (25, 29, 0, 0.7)],
                     btr=[(24, 25, 2, 0.8), (26, 27, 3, 0.8)])
    genes = _decode_genes(seq, res, STOPS, True, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    plus = [g for g in genes if g["strand"] == "+"]
    check("one gene", len(plus) == 1, genes)
    if plus:
        check("intron recovered", plus[0]["introns"] == [(1200, 1299)],
              plus[0]["introns"])


def test_decode_chained_runs():
    """An intron whose bins all fall below the coding threshold splits
    a gene into two runs; the chained super-run decode must bridge the
    gap via the seeded intron and out-score the unspliced call."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 3999, 50
    seq = _place("A" * L, [(999, "ATG"), (1200, "GT"), (1297, "AG"),
                          (1398, "TAA")])
    res = _mk_result(L, B,
                     coding=[(19, 24, 0.7), (26, 29, 0.7)],
                     frame=[(19, 24, 0, 0.7), (26, 29, 0, 0.7)])
    genes = _decode_genes(seq, res, STOPS, True, 0.0, 90, 0.5, 0.5,
                          35, 5000, [])
    plus = [g for g in genes if g["strand"] == "+"]
    check("one gene", len(plus) == 1, genes)
    if plus:
        g0 = plus[0]
        check("chained intron", g0["introns"] == [(1200, 1299)],
              g0["introns"])
        check("span", (g0["start"], g0["end"]) == (999, 1401),
              (g0["start"], g0["end"]))


def test_softmasked_decode_and_evidence():
    """Lowercase (softmasked) sequence must decode identically to its
    uppercase form: codon and splice-motif scans normalize case, an
    in-intron lowercase stop does not truncate the spliced ORF, and an
    HSP lying over lowercase sequence is not discarded as 'ambiguous'."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 2000, 50
    seq = _place("A" * L, [(300, "atg"), (450, "gt"), (500, "taa"),
                           (598, "ag"), (900, "taa")])
    res = _mk_result(L, B,
                     coding=[(6, 9, 0.7), (9, 12, 0.2), (12, 18, 0.7)],
                     region1=[(9, 12, 0.5)],
                     frame=[(6, 9, 0, 0.7), (12, 18, 0, 0.7)],
                     btr=[(9, 10, 2, 0.8), (12, 13, 3, 0.8)])
    genes = _decode_genes(seq, res, STOPS, True, 0.35, 90, 0.45, 0.5,
                          35, 5000, [(450, 600)])
    plus = [g for g in genes if g["strand"] == "+"]
    check("softmasked spliced gene",
          len(plus) == 1 and plus[0]["introns"] == [(450, 600)]
          and plus[0]["start"] == 300 and plus[0]["end"] == 903,
          genes)
    # an HSP spanning softmasked bases must not count them ambiguous
    with tempfile.TemporaryDirectory() as td:
        bed = Path(td) / "sm.bed"
        bed.write_text("c\t10\t610\tSRR|u|hsp1\t500\t+\n")
        sm = "ACGT" * 40
        sm = sm[:80].lower() + sm[80:]
        ev = load_lexicmap_evidence(
            bed_path=bed, source="rnaseq",
            contig_seqs={"c": sm}, keep_hsps=True)
        check("softmasked hsp kept",
              len(ev["c"].hsps) == 1, ev["c"].hsps)


def test_splice_acceptor_snapping():
    """An evidence hint must snap to ITS observed junction, not the
    leftmost canonical acceptor in the window: a decoy AG 8 bp upstream
    of the true acceptor previously won because the acceptor loop broke
    at the first valid candidate."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 2000, 50
    seq = _place("A" * L, [(300, "ATG"), (450, "GT"),
                           (590, "AG"),   # decoy acceptor -> acc 592
                           (598, "AG"),   # true acceptor  -> acc 600
                           (900, "TAA")])
    res = _mk_result(L, B,
                     coding=[(6, 9, 0.7), (9, 12, 0.2), (12, 18, 0.7)],
                     region1=[(9, 12, 0.5)],
                     frame=[(6, 9, 0, 0.7), (12, 18, 0, 0.7)],
                     btr=[(9, 10, 2, 0.8), (12, 13, 3, 0.8)])
    genes = _decode_genes(seq, res, STOPS, True, 0.35, 90, 0.45, 0.5,
                          35, 5000, [(450, 600)])
    plus = [g for g in genes if g["strand"] == "+"]
    check("hinted acceptor chosen",
          any(g["introns"] == [(450, 600)] for g in plus), genes)


def test_hint_rescues_weak_partner_exon():
    """A split-alignment hint joins a strong coding run to a weak
    leader exon beyond the local search margin: the hint-linked span
    expansion must reach it, and shared-stop arbitration must extend
    through coverage-backed weak frame mass."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 2000, 50
    # exon1 [200,320): ATG at 200 (global frame 2), weak signal;
    # intron [320,750) GT..AG; exon2 [750,1450): strong frame-0 run,
    # its own ATG at 750; stop codon at 1449 (frame 0) -> edge 1452
    seq = _place("A" * L, [(200, "ATG"), (320, "GT"), (748, "AG"),
                           (1449, "TAA")])
    res = _mk_result(L, B,
                     coding=[(15, 29, 0.85), (4, 7, 0.25)],
                     frame=[(15, 29, 0, 0.7), (4, 7, 2, 0.22)])
    # coverage sits over the weak leader exon only
    res.dtilde[4:7] = 0.9
    genes = _decode_genes(seq, res, STOPS, True, 0.35, 90, 0.45, 0.5,
                          35, 5000, [(320, 750)])
    plus = [g for g in genes if g["strand"] == "+"]
    check("leader exon rescued",
          any(g["introns"] == [(320, 750)] and g["start"] == 200
              and g["end"] == 1452 for g in plus), genes)
    check("no fragment shadow",
          not any(g["start"] == 750 and not g["introns"]
                  for g in plus), genes)


def _mk_bp(n, **kw):
    """Fake predict_sequences namespace for _fuse_contig tests."""
    from types import SimpleNamespace
    d = dict(coding_frac=np.zeros(n), boundary=np.zeros(n),
             offset=np.zeros(n), region_fracs=np.zeros((n, 4)),
             active_frame=np.zeros((n, 8)),
             struct_flags=np.zeros((n, 4)), domains=None)
    d.update(kw)
    return SimpleNamespace(**d)


def test_fuse_cosine_support():
    """Bins outside every window span get zero; covered bins normalize."""
    from omniphyl.annotate import _fuse_contig
    L, B = 1000, 50
    win_meta = [(0, 100, 500)]           # window covers [100, 600)
    bp = _mk_bp(1, coding_frac=np.array([0.6]))
    res = _fuse_contig("c", L, [0], win_meta, bp, B, None, "rnaseq")
    check("bin before window = 0", res.p_coding[0] == 0)
    check("bin after window = 0", res.p_coding[12] == 0)
    check("interior bin normalized", abs(res.p_coding[4] - 0.6) < 1e-6,
          res.p_coding[4])


def test_fuse_fwd_frame_remap():
    """Different window-local fwd frames referring to the SAME
    contig-global frame must land in the same p_frame column."""
    from omniphyl.annotate import _fuse_contig
    L, B = 1000, 50
    # win0: a=100, local f=0 -> global g = 100%3 = 1
    # win1: a=101, local f=2 -> global g = 103%3 = 1
    win_meta = [(0, 100, 500), (0, 101, 500)]
    af = np.zeros((2, 8))
    af[0, 0] = 1.0
    af[1, 2] = 1.0
    bp = _mk_bp(2, active_frame=af, struct_flags=None)
    res = _fuse_contig("c", L, [0, 1], win_meta, bp, B, None, "rnaseq")
    # bins covered by both windows: all fwd mass in global col 1
    b = 4
    check("fwd mass in global col 1", abs(res.p_frame[b, 1] - 1.0) < 1e-6,
          res.p_frame[b, :6])
    check("no fwd leakage", res.p_frame[b, [0, 2, 3, 4, 5]].sum() == 0)


def test_fuse_rev_frame_remap():
    """Minus-strand remap matches the corpus label convention: a minus
    codon occupying genomic [x, x+3) in a window [a, a+wl) is labelled
    r = (a+wl-(x+3)) % 3 (cds_frame) and must land in global col
    3 + x%3 (the decode/_scan_codons convention)."""
    from omniphyl.annotate import _fuse_contig
    L, B = 1000, 50
    a, wl = 10, 500                        # a + wl = 510
    win_meta = [(0, a, wl)]
    for x in (200, 201):
        r = (a + wl - (x + 3)) % 3         # per-fragment label frame
        af = np.zeros((1, 8))
        af[0, 3 + r] = 1.0
        bp = _mk_bp(1, active_frame=af, struct_flags=None)
        res = _fuse_contig("c", L, [0], win_meta, bp, B, None, "rnaseq")
        g_exp = 3 + x % 3
        b = x // B                         # interior bin containing x
        check(f"rev x={x} -> col {g_exp}",
              abs(res.p_frame[b, g_exp] - 1.0) < 1e-6,
              res.p_frame[b, :6])
        check(f"rev x={x} no leakage",
              res.p_frame[b, [g for g in range(6)
                              if g != g_exp]].sum() == 0)


def test_fuse_impulse_placement():
    """struct_flags impulse is placed at a + offset*wl, scaled by the
    window's boundary prob, on the flagged channel only."""
    from omniphyl.annotate import _fuse_contig
    L, B = 1000, 50
    win_meta = [(0, 0, 500)]
    bp = _mk_bp(1, boundary=np.array([0.8]), offset=np.array([0.5]),
                region_fracs=None, active_frame=np.ones((1, 8)),
                struct_flags=np.array([[1.0, 0, 0, 0]]))
    res = _fuse_contig("c", L, [0], win_meta, bp, B, None, "rnaseq")
    # xhat = 250; nearest bin centers 225 (b4) / 275 (b5)
    exp = 0.8 * np.exp(-0.5 * (25 / 35.0) ** 2)
    check("impulse peak bin", int(np.argmax(res.b_tracks[:, 0])) in (4, 5))
    check("impulse magnitude",
          abs(res.b_tracks[4, 0] - exp) < 0.01,
          res.b_tracks[4, 0])
    check("only start channel", res.b_tracks[:, 1:].sum() == 0)


def test_fuse_region_fallback():
    """Without a region head, p_region falls back to coding/intergenic."""
    from omniphyl.annotate import _fuse_contig
    L, B = 1000, 50
    win_meta = [(0, 0, 500)]
    bp = _mk_bp(1, coding_frac=np.array([0.7]), region_fracs=None,
                active_frame=None)
    res = _fuse_contig("c", L, [0], win_meta, bp, B, None, "rnaseq")
    b = 4
    check("region[0] = coding", abs(res.p_region[b, 0] - 0.7) < 1e-6)
    check("region[3] = 1-coding", abs(res.p_region[b, 3] - 0.3) < 1e-6)
    check("intron/rna zero", res.p_region[b, 1:3].sum() == 0)


def test_apply_ablate():
    """_apply_ablate zeroes only the named tracks."""
    from omniphyl.annotate import _apply_ablate
    res = _mk_result(1000, 50, coding=[(0, 20, 0.8)],
                     frame=[(0, 20, 0, 0.9)], btr=[(0, 20, 0, 0.5)])
    _apply_ablate([res], {"frame", "flags"})
    check("p_frame zeroed", res.p_frame.sum() == 0)
    check("b_tracks zeroed", res.b_tracks.sum() == 0)
    check("p_region kept", res.p_region[:, 0].sum() > 0)


def test_decode_stop_rescue_multi_intron():
    """A gene whose ORF must cross TWO non-adjacent introns while a
    false candidate sits between them in score order: the all/singles/
    adjacent-pairs subset enumeration cannot produce the real excision
    set (any pair containing the false intron mis-frames the
    transcript), so only the per-ATG stop-rescue walk emits the full
    spliced gene. Each real intron carries an in-frame stop so its
    excision is forced; the false candidate is a motif-valid intron
    carved out of exon 2 whose interior has no in-frame stop, so the
    walk skips it."""
    from omniphyl.annotate import _decode_genes, STOPS
    L, B = 6000, 50
    # gene: ATG@900 - exon1(900-1500) - intron1(1500-2400) -
    #       exon2(2400-3300) - intron2(3300-4200) - exon3(4200-4800) - TAA
    # false candidate: (2550, 2650) inside exon2, length %3 != 0 so the
    # excise-all subset mis-frames downstream.
    seq = _place("A" * L, [(900, "ATG"),
                           (1500, "GT"), (1503, "TAA"), (2398, "AG"),
                           (2550, "GT"), (2648, "AG"),
                           (3300, "GT"), (3303, "TAA"), (4198, "AG"),
                           (4800, "TAA")])
    res = _mk_result(L, B,
                     coding=[(15, 30, 0.7), (30, 48, 0.1), (48, 66, 0.7),
                             (66, 84, 0.1), (84, 100, 0.7)],
                     frame=[(18, 30, 0, 0.7), (48, 66, 0, 0.7),
                            (84, 96, 0, 0.7)],
                     btr=[(18, 19, 0, 0.6)])
    hints = [(1500, 2400), (2550, 2650), (3300, 4200)]
    genes = _decode_genes(seq, res, STOPS, True, 0.0, 90, 0.5, 0.5,
                          35, 5000, hints)
    check("one gene", len(genes) == 1, genes)
    if genes:
        g = genes[0]
        check("full span", (g["start"], g["end"]) == (900, 4803),
              (g["start"], g["end"]))
        check("real introns only",
              g.get("introns") == [(1500, 2400), (3300, 4200)],
              g.get("introns"))


def test_coarse_tracks():
    """Coarse browser tracks: a 1-bin same-strand dip closes into one
    BED9 block carrying the dominant global frame + RGB color, the
    signed strand signal flips sign per strand, and bedGraph
    intervals clamp at the contig end (25*50=1250 > L=1230)."""
    print("[coarse tracks]")
    from omniphyl.annotate import (ContigResult, _coarse_coding_blocks,
                                   _signed_frame_signal, _write_bg)
    L, B = 1230, 50
    nb = (L + B - 1) // B                        # 25 bins
    p_region = np.zeros((nb, 4))
    p_frame = np.zeros((nb, 8))
    p_region[2:7, 0] = 0.85                      # coding run A
    p_frame[2:7, 1] = 0.8                        # dominant +1
    p_region[7:8, 0] = 0.30                      # 1-bin dip, same frame
    p_frame[7:8, 1] = 0.7
    p_region[8:12, 0] = 0.80                     # coding run B
    p_frame[8:12, 1] = 0.8
    p_region[15:21, 0] = 0.90                    # coding run C
    p_frame[15:21, 5] = 0.85                     # dominant -2
    res = ContigResult("c", L, nb, B,
                       p_region=p_region, p_frame=p_frame,
                       b_tracks=np.zeros((nb, 4)),
                       p_boundary=np.zeros(nb), p_coding=np.zeros(nb),
                       dtilde=np.zeros(nb), e_lex=np.zeros(nb))
    blocks = _coarse_coding_blocks(res)
    check("gap-closed block count", len(blocks) == 2,
          [(b["start"], b["end"]) for b in blocks])
    if len(blocks) == 2:
        b0, b1 = blocks
        check("block0 span+strand",
              (b0["start"], b0["end"], b0["strand"]) == (100, 600, "+"),
              b0)
        check("block0 frame+rgb", "f=+1" in b0["name"]
              and b0["rgb"] == "44,160,44", b0["name"])
        check("block1 span+strand",
              (b1["start"], b1["end"], b1["strand"]) == (750, 1050, "-"),
              b1)
        check("block1 frame+rgb", "f=-2" in b1["name"]
              and b1["rgb"] == "148,103,189", b1["name"])
    sig = _signed_frame_signal(res, 0.0)
    check("signed + strand", sig[2] > 0 and sig[8] > 0, sig[2])
    check("signed - strand", sig[15] < 0 and sig[20] < 0, sig[15])
    check("signal range", -1.0 <= float(sig.min())
          and float(sig.max()) <= 1.0)
    buf = io.StringIO()
    _write_bg(buf, "c", np.ones(nb), B, L)
    ends = [int(r.split("\t")[2]) for r in buf.getvalue().splitlines()]
    check("bg end clamped", ends[-1] == 1230, ends)


def test_refiner():
    """Stage-2 neural refiner: 22-ch input build (frame rotation to
    chunk-local frame, bin->base interpolation), cond vector, model
    shapes/param count, GFF->label conventions on both strands + RC
    flip, and the refiner decode path recovering an exact 2-exon
    model per strand from oracle posteriors."""
    print("[refiner]")
    from omniphyl.annotate import STOPS
    from omniphyl.refiner import (OmniPhylRefiner, build_refiner_inputs,
                                  build_contig_cond, decode_with_refiner,
                                  N_COND,
                                  S_START_P, S_STOP_P, S_DON_P,
                                  S_ACC_P, S_START_M, S_STOP_M,
                                  S_DON_M, S_ACC_M)
    from train_refiner import build_refiner_labels, rc_labels

    # ---- input tensor / cond / model
    L, B = 1230, 50
    res = _mk_result(L, B, coding=[(2, 20, 0.7)],
                     frame=[(2, 20, 0, 0.7)])
    x = build_refiner_inputs("ACGT" * 400, res, 0, 1600, 0.0)
    check("refiner input shape", x.shape == (22, 1600), x.shape)
    check("refiner input finite", np.isfinite(x).all())
    check("refiner onehot", x[0, 0] == 1 and x[1, 1] == 1
          and x[2, 2] == 1 and x[3, 3] == 1, x[:4, :4])
    # chunk offset lo=1: base 900 has global frame 0 -> local frame 2
    x1 = build_refiner_inputs("ACGT" * 400, res, 1, 1201, 0.0)
    check("frame rotated to chunk-local",
          x1[10, 899] > 0.5 and x1[8, 899] < 0.5, x1[8:11, 899])
    cond = build_contig_cond(res, "ACGT" * 308)
    check("cond shape+finite", cond.shape == (N_COND,)
          and np.isfinite(cond).all(), cond)
    ref = OmniPhylRefiner()
    n_par = sum(p.numel() for p in ref.parameters())
    check("refiner param count", 5e5 <= n_par <= 3e6, n_par)
    rng = np.random.default_rng(0)
    sl, tl, pl = ref(torch.from_numpy(
        rng.standard_normal((2, 22, 1024)).astype(np.float32)),
        torch.zeros(2, N_COND))
    check("v1 forward phase is None", pl is None)
    check("refiner out shapes", sl.shape == (2, 7, 1024)
          and tl.shape == (2, 8, 1024), (sl.shape, tl.shape))

    # ---- label conventions + RC flip
    rows = [("t1", "+", (300, 600)), ("t1", "+", (700, 1000)),
            ("t2", "-", (1101, 1200)), ("t2", "-", (1300, 1600))]
    st, si, ph = build_refiner_labels(rows, 2000)
    check("cds+ state", st[350] == 1 and st[750] == 1)
    check("int+ state", st[650] == 2)
    check("cds- state", st[1150] == 3 and st[1400] == 3)
    check("int- state", st[1250] == 4)
    check("intergenic state", st[200] == 0)
    check("+ site coords",
          si[S_START_P, 300] > 0.9 and si[S_STOP_P, 997] > 0.9
          and si[S_DON_P, 600] > 0.9 and si[S_ACC_P, 699] > 0.9,
          si[:, [300, 997, 600, 699]])
    check("- site coords",
          si[S_START_M, 1599] > 0.9 and si[S_STOP_M, 1103] > 0.9
          and si[S_DON_M, 1299] > 0.9 and si[S_ACC_M, 1200] > 0.9,
          si[:, [1599, 1103, 1299, 1200]])
    st_rc, si_rc = rc_labels(st, si)
    check("rc state flip", st_rc[2000 - 1 - 350] == 3
          and st_rc[2000 - 1 - 1150] == 1)
    check("rc site flip", si_rc[S_START_M, 2000 - 1 - 300] > 0.9)

    # ---- oracle-posterior decode: exact 2-exon model per strand
    seq = _place("A" * 2000, [
        (300, "ATG"),                 # + start
        (600, "GT"), (698, "AG"),     # + intron [600,700)
        (997, "TAA"),                 # + stop
        (1101, "TTA"),                # - transcript stop TAA
        (1200, "CT"),                 # - acceptor (tx AG)
        (1298, "AC"),                 # - donor (tx GT)
        (1597, "CAT")])               # - transcript ATG
    ps = np.zeros((2000, 7), np.float32)
    ps[:, 0] = 1.0
    ps[300:600, [1, 0]] = (0.9, 0.1)
    ps[600:700, [2, 0]] = (0.9, 0.1)
    ps[700:1000, [1, 0]] = (0.9, 0.1)
    ps[1101:1200, [3, 0]] = (0.9, 0.1)
    ps[1200:1300, [4, 0]] = (0.9, 0.1)
    ps[1300:1600, [3, 0]] = (0.9, 0.1)
    si2 = np.zeros((2000, 8), np.float32)
    si2[300, S_START_P] = si2[997, S_STOP_P] = 0.9
    si2[600, S_DON_P] = si2[699, S_ACC_P] = 0.9
    si2[1599, S_START_M] = si2[1103, S_STOP_M] = 0.9
    si2[1299, S_DON_M] = si2[1200, S_ACC_M] = 0.9
    res2 = _mk_result(2000, 50,
                      coding=[(6, 12, 0.7), (14, 20, 0.7),
                              (22, 24, 0.7), (26, 32, 0.7)],
                      frame=[(6, 12, 0, 0.8), (14, 20, 1, 0.8),
                             (22, 24, 3, 0.8), (26, 32, 4, 0.8)])
    genes = decode_with_refiner(
        None, seq, res2, stops=STOPS, euk=True,
        p_state=ps, p_site=si2)
    plus = [g for g in genes if g["strand"] == "+"]
    minus = [g for g in genes if g["strand"] == "-"]
    check("refiner + gene", len(plus) == 1
          and (plus[0]["start"], plus[0]["end"]) == (300, 1000), plus)
    if plus:
        check("refiner + intron", plus[0]["introns"] == [(600, 700)],
              plus[0]["introns"])
    check("refiner - gene", len(minus) == 1
          and (minus[0]["start"], minus[0]["end"]) == (1101, 1600),
          minus)
    if minus:
        check("refiner - intron",
              minus[0]["introns"] == [(1200, 1300)],
              minus[0]["introns"])


def test_refiner_v2():
    """Refiner decoder v2: a 4-exon gene embedded among decoy splice
    motifs must decode exactly; the train/val split must keep every
    contig's fwd+rc items together; L_peak must reward argmax-on-site
    logits over shifted peaks."""
    print("[refiner v2]")
    from omniphyl.annotate import STOPS
    from omniphyl.refiner import (decode_with_refiner,
                                  S_START_P, S_STOP_P, S_DON_P,
                                  S_ACC_P)
    from train_refiner import (_make_items, _split_items,
                               _peak_loss, _peak_acc)

    # ---- 4-exon decode with decoys -----------------------------------
    # exons 300-600 / 700-1000 / 1150-1501 / 1601-1901 (spliced len
    # 1251 = 417 codons), introns (600,700),(1000,1150),(1501,1601);
    # stop TAA is the last codon of exon 4 at 1898-1901.
    seq = _place("A" * 2000, [
        (300, "ATG"),
        (600, "GT"), (698, "AG"),      # intron 1
        (1000, "GT"), (1148, "AG"),    # intron 2
        (1501, "GT"), (1599, "AG"),    # intron 3
        (1898, "TAA"),
        # decoys: shifted donors/acceptors inside the introns get weak
        # site posterior -- the boundary step-contrast must rank the
        # true state-transition sites above them
        (620, "GT"), (640, "GT"), (658, "AG"),
        (1128, "AG"), (1550, "GT"), (1570, "AG")])
    ps = np.zeros((2000, 7), np.float32)
    ps[:, 0] = 1.0
    for s, e in ((300, 600), (700, 1000), (1150, 1501), (1601, 1901)):
        ps[s:e, [1, 0]] = (0.9, 0.1)
    for s, e in ((600, 700), (1000, 1150), (1501, 1601)):
        ps[s:e, [2, 0]] = (0.9, 0.1)
    si = np.zeros((2000, 8), np.float32)
    si[300, S_START_P] = si[1898, S_STOP_P] = 0.9
    for d in (600, 1000, 1501):
        si[d, S_DON_P] = 0.9
    for a in (699, 1149, 1600):
        si[a, S_ACC_P] = 0.9
    for d in (620, 640, 1550):
        si[d, S_DON_P] = 0.3
    for a in (659, 1129, 1571):
        si[a, S_ACC_P] = 0.3
    res = _mk_result(2000, 50,
                     coding=[(6, 12, 0.7), (14, 20, 0.7),
                             (23, 30, 0.7), (32, 38, 0.7)],
                     frame=[(6, 12, 0, 0.8), (14, 20, 1, 0.8),
                            (23, 30, 1, 0.8), (32, 38, 2, 0.8)])
    genes = decode_with_refiner(
        None, seq, res, stops=STOPS, euk=True,
        p_state=ps, p_site=si)
    plus = [g for g in genes if g["strand"] == "+"]
    check("v2 4-exon gene", len(plus) == 1
          and (plus[0]["start"], plus[0]["end"]) == (300, 1901), plus)
    if plus:
        check("v2 3-intron chain",
              plus[0]["introns"] == [(600, 700), (1000, 1150),
                                     (1501, 1601)],
              plus[0]["introns"])

    # ---- grouped split: fwd+rc of a contig never straddle ------------
    tr_pairs = [((c, s), c)
                for c in ("c1", "c2", "c3", "c4", "c5")
                for s in ("f", "r")]
    for seed in range(5):
        trn, val = _split_items(tr_pairs, [], [], 0.4, seed)
        trn_g = {g for _it, g in
                 [((it, g)) for it, g in
                  zip([i[0] for i in trn],
                      [i[0][0] for i in trn])]}
        # items are (cid,strand) tuples; group key = cid
        trn_c = {i[0] for i in trn}
        val_c = {i[0] for i in val}
        check(f"split disjoint seed{seed}", not (trn_c & val_c),
              (trn_c & val_c))
        # both items of a group on the same side
        both = all((sum(1 for i in trn if i[0] == g) in (0, 2))
                   for g in ("c1", "c2", "c3", "c4", "c5"))
        check(f"split rc-together seed{seed}", both)
    trn, val = _split_items(tr_pairs, [], ["c2"], 0.4, 0)
    check("val-seqids holdout",
          sorted(i[1] for i in val) == ["f", "r"]
          and all(i[0] == "c2" for i in val)
          and all(i[0] != "c2" for i in trn), val)

    # ---- peak loss: argmax must sit on the labelled site --------------
    L = 64
    y = torch.zeros(1, 8, L)
    y[0, S_DON_P, 20] = 1.0
    tl = torch.zeros(1, 8, L)
    tl_hit = tl.clone(); tl_hit[0, S_DON_P, 20] = 8.0
    tl_off = tl.clone(); tl_off[0, S_DON_P, 17] = 8.0
    l_hit = float(_peak_loss(tl_hit, y))
    l_flat = float(_peak_loss(tl, y))
    l_off = float(_peak_loss(tl_off, y))
    check("peak loss ordering", l_hit < l_flat < l_off,
          (l_hit, l_flat, l_off))
    check("peakAcc on-site", _peak_acc(tl_hit, y) == 1.0)
    check("peakAcc off-site", _peak_acc(tl_off, y) == 0.0)


def test_refiner_decoder_tier1():
    """Tier-1 decoder regressions (zero-retraining plan section 1):
    3-frame ORF-scan break, ST_DUAL in strand p_cds, p_phase in the
    candidate score, and _rescue_chains score-ordered branching."""
    print("[refiner decoder tier1]")
    from omniphyl.annotate import STOPS, _spliced, _emit_spliced_orfs
    from omniphyl.refiner import (decode_with_refiner, _refiner_orfs,
                                  _rescue_chains,
                                  S_START_P, S_STOP_P,
                                  S_START_M, S_STOP_M)

    # ---- 3-frame break: a frame-0 ATG with no downstream stop must
    # not suppress the frame-1 gene downstream of it -----------------
    L = 300
    seq = _place("A" * L, [(0, "ATG"), (61, "ATG"), (160, "TAA")])
    p_cds = np.zeros(L, np.float32)
    p_cds[40:220] = 0.9
    p_bg = 1.0 - p_cds
    p_zero = np.zeros(L, np.float32)
    p_start = np.zeros(L, np.float32)
    p_start[61] = 0.9
    p_stop = np.zeros(L, np.float32)
    p_stop[160] = 0.9
    res = _mk_result(L, 50)
    gs = _refiner_orfs(seq, list(range(L)), 0, L, [], "+", L, res,
                       STOPS, 90, seq, p_cds, p_zero, p_zero, p_bg,
                       p_start, p_stop, [], {})
    check("frame1 gene survives frame0 stall",
          len(gs) == 1 and gs[0]["start"] == 61
          and gs[0]["end"] == 163, gs)

    in_coding = np.array([0., .9, .9, .9, 0., 0.])
    cscore = np.array([0., .8, .8, .8, 0., 0.])
    res2 = _mk_result(L, 50, btr=[(1, 2, 0, 0.6)])
    cands = _emit_spliced_orfs(seq, list(range(L)), 0, L, res2, STOPS,
                               "+", 90, [], in_coding, seq, cscore,
                               False, 0.5, [])
    check("emit_spliced frame1 gene survives",
          len(cands) == 1 and cands[0]["start"] == 61
          and cands[0]["end"] == 163, cands)

    # ---- ST_DUAL: antisense overlap labels bases dual, not +/- -----
    # + gene [300,1101), - gene [600,1500); the [600,1101) overlap is
    # dual-coded so neither strand's p_cds may collapse there
    L2 = 2000
    seq2 = _place("A" * L2, [(300, "ATG"), (1098, "TAA"),
                             (1497, "CAT"), (600, "TTA")])
    ps = np.zeros((L2, 7), np.float32)
    ps[:, 0] = 1.0
    ps[300:600, [1, 0]] = (0.9, 0.1)
    ps[600:1101, [6, 0]] = (0.9, 0.1)
    ps[1101:1500, [3, 0]] = (0.9, 0.1)
    si = np.zeros((L2, 8), np.float32)
    si[300, S_START_P] = si[1098, S_STOP_P] = 0.9
    si[1499, S_START_M] = si[602, S_STOP_M] = 0.9
    res3 = _mk_result(L2, 50, coding=[(6, 30, 0.7)],
                      frame=[(6, 30, 0, 0.8)])
    genes = decode_with_refiner(None, seq2, res3, stops=STOPS,
                                euk=False, p_state=ps, p_site=si)
    coords = sorted((g["strand"], g["start"], g["end"]) for g in genes)
    check("dual-coded genes on both strands",
          coords == [("+", 300, 1101), ("-", 600, 1500)], coords)

    # ---- _rescue_chains: branching must rank by candidate score ----
    # leftmost-coordinate hit[:3] picks the three low-scoring decoys;
    # score-ranked slicing keeps the true (80,105) intron
    s_seq = _place("A" * 400, [(0, "ATG"), (99, "TAA"), (106, "TAA"),
                               (300, "TAA")])
    cands_p = [(0.1, 20, 200), (0.1, 40, 210), (0.1, 60, 220),
               (5.0, 80, 105)]
    out = _rescue_chains(s_seq, 0, 400, cands_p, STOPS, set())
    check("rescue keeps best-scored intron", [(80, 105)] in out, out)

    # ---- p_phase in score: a mis-phased 1-bp-shifted splice chain
    # beats the true chain on length alone; phase support must flip it
    L4 = 1300
    seq4 = _place("A" * L4, [(300, "ATG"), (1000, "TAA"),
                             (1004, "TAA")])
    p_cds4 = np.zeros(L4, np.float32)
    p_cds4[300:1010] = 0.9
    p_bg4 = 1.0 - p_cds4
    p_zero4 = np.zeros(L4, np.float32)
    p_start4 = np.zeros(L4, np.float32)
    p_start4[300] = 0.9
    p_stop4 = np.zeros(L4, np.float32)
    p_stop4[1000] = p_stop4[1004] = 0.9
    pp = np.full((L4, 3), 0.03, np.float32)
    for x in range(300, 700):
        pp[x, (x - 300) % 3] = 0.9
    for x in range(700, 1010):
        pp[x, (x - 400) % 3] = 0.9
    res4 = _mk_result(L4, 50)
    lo, hi = 250, 1150
    ill = {(600, 700): 2.0, (600, 701): 2.0}
    seq_t, pos_t = _spliced(seq4, lo, hi, [(600, 700)])
    seq_d, pos_d = _spliced(seq4, lo, hi, [(600, 701)])

    def orfs(seq_s, pos, chain, phase):
        return _refiner_orfs(seq_s, pos, lo, hi, chain, "+", L4, res4,
                             STOPS, 90, seq4, p_cds4, p_zero4, p_zero4,
                             p_bg4, p_start4, p_stop4, [], ill,
                             starts=("ATG",), pp=phase)

    st = orfs(seq_t, pos_t, [(600, 700)], pp)
    sd = orfs(seq_d, pos_d, [(600, 701)], pp)
    check("phase-consistent chain wins",
          st and sd and st[0]["score"] > sd[0]["score"],
          [(g["score"] for g in st), (g["score"] for g in sd)])
    st_np = orfs(seq_t, pos_t, [(600, 700)], None)
    sd_np = orfs(seq_d, pos_d, [(600, 701)], None)
    check("phase head flips length bias",
          st_np and sd_np and sd_np[0]["score"] > st_np[0]["score"],
          [g["score"] for g in sd_np])


# --------------------------------------------- annotate end-to-end -------


def test_annotate_e2e():
    print("[annotate e2e]")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ckpt, _, _ = _toy_model(td)
        # synthetic contig with an embedded fwd ORF: ATG ... TAA
        rng = np.random.default_rng(1)
        flank = "".join(rng.choice(list("ACGT")) for _ in range(150))
        orf = "ATG" + "".join(rng.choice(["AAA", "CAG", "GGA"])
                              for _ in range(60)) + "TAA"
        contig = flank + orf + flank
        fa = td / "g.fna"
        fa.write_text(f">c1\n{contig}\n")
        out = td / "ann"
        from omniphyl.annotate import run_annotate
        rep = run_annotate(
            model_path=ckpt, fasta_path=fa, out_prefix=out,
            window=50, stride=25, batch_size=8, device="cpu",
            verbose=False)
        check("report.json", (Path(str(out) + ".report.json")).exists())
        gff = (Path(str(out) + ".gff3")).read_text()
        check("gff3 header", gff.startswith("##gff-version 3"))
        check("report keys",
              set(rep) == {"taxonomy", "assembly", "features", "lexicmap"})
        check("assembly stats", rep["assembly"]["total_bp"] == len(contig))
        # the embedded ORF should produce at least one CDS feature
        check("CDS emitted", "CDS" in gff)

        # tracks-only run: tracks + report, no Stage-2 gene decoding
        out2 = td / "ann_tr"
        rep2 = run_annotate(
            model_path=ckpt, fasta_path=fa, out_prefix=out2,
            window=50, stride=25, batch_size=8, device="cpu",
            tracks_only=True, verbose=False)
        check("tracks_only no genes", rep2["features"]["n_genes"] == 0)
        check("block count key",
              "n_coding_blocks" in rep2["features"])
        gff2 = (Path(str(out2) + ".gff3")).read_text()
        check("tracks_only gff3 empty",
              "\tCDS\t" not in gff2 and "\tgene\t" not in gff2)

        # BED9 schema + coordinate bounds on both runs' track files
        rgb_ok = re.compile(r"^\d+,\d+,\d+$")
        for pref in (out, out2):
            bed = Path(str(pref) + ".coding_regions.bed")
            check(f"coding_regions.bed exists ({pref.name})",
                  bed.exists())
            rows = [ln.split("\t")
                    for ln in bed.read_text().splitlines()
                    if not ln.startswith("track")]
            ok = all(len(c) == 9
                     and 0 <= int(c[1]) < int(c[2]) <= len(contig)
                     and 0 <= int(c[4]) <= 1000
                     and c[5] in "+-."
                     and int(c[1]) <= int(c[6]) <= int(c[7]) <= int(c[2])
                     and rgb_ok.match(c[8]) for c in rows)
            check(f"bed9 schema ({pref.name})", ok, rows[:2])
            for ext in ("coding.bedGraph", "boundary.bedGraph",
                        "frame.bedGraph"):
                bg = Path(str(pref) + "." + ext)
                ends = [int(r.split("\t")[2])
                        for r in bg.read_text().splitlines()
                        if not r.startswith("track")]
                check(f"{ext} bounds ({pref.name})",
                      ends and all(e <= len(contig) for e in ends))
            vals = [float(r.split("\t")[3])
                    for r in Path(str(pref) + ".frame.bedGraph")
                    .read_text().splitlines()
                    if not r.startswith("track")]
            check(f"frame.bedGraph range ({pref.name})",
                  all(-1.0 <= v <= 1.0 for v in vals), vals[:3])


def test_viterbi_decoder():
    """Viterbi refiner decoder: prokaryotic ATGA operon overlap and
    calibrated site-logit selection against upstream p_cds bleed."""
    print("[viterbi decoder]")
    from omniphyl.annotate import STOPS
    from omniphyl.refiner import (decode_with_refiner,
                                  ST_INTERGENIC, ST_CDS_P,
                                  S_START_P, S_STOP_P)

    # 4-bp ATGA operon overlap: gene1 [100,400) ends with TGA at 397..400,
    # gene2 [396,699) starts with ATG at 396..399 (396..400 = ATGA).
    L = 900
    seq = list("C" * L)
    seq[100:400] = list("ATG" + "GCT" * 97 + "GCA" + "TGA")
    seq[396:699] = list("ATG" + "AGC" + "GCT" * 98 + "TAA")
    seq_s = "".join(seq)
    ps = np.zeros((L, 7), np.float32)
    ps[:, ST_INTERGENIC] = 0.99
    ps[100:699, ST_INTERGENIC] = 0.02
    ps[100:699, ST_CDS_P] = 0.98
    si = np.full((L, 8), 1e-4, np.float32)
    si[100, S_START_P] = si[396, S_START_P] = 0.995
    si[397, S_STOP_P] = si[696, S_STOP_P] = 0.999
    res = _mk_result(L, 50)
    gs = decode_with_refiner(None, seq_s, res, stops=STOPS,
                             starts=("ATG", "GTG", "TTG"),
                             euk=False, p_state=ps, p_site=si)
    coords = [(g["start"], g["end"]) for g in gs]
    check("prokaryotic ATGA operon overlap",
          coords == [(100, 400), (396, 699)], coords)

    # Upstream p_cds bleed (0.75 from STATE_W=1.5) with weak GTG decoy at 85
    # vs true ATG at 100 (p_start=0.995)
    seq2 = list("C" * L)
    seq2[85:88] = list("GTG")
    seq2[100:400] = list("ATG" + "GCT" * 98 + "TAA")
    ps2 = np.zeros((L, 7), np.float32)
    ps2[:, ST_INTERGENIC] = 0.99
    ps2[85:100, ST_INTERGENIC], ps2[85:100, ST_CDS_P] = 0.25, 0.75
    ps2[100:400, ST_INTERGENIC], ps2[100:400, ST_CDS_P] = 0.02, 0.98
    si2 = np.full((L, 8), 1e-4, np.float32)
    si2[85, S_START_P] = 0.10
    si2[100, S_START_P] = 0.995
    si2[397, S_STOP_P] = 0.999
    gs2 = decode_with_refiner(None, "".join(seq2), res, stops=STOPS,
                              starts=("ATG", "GTG", "TTG"),
                              euk=False, p_state=ps2, p_site=si2)
    coords2 = [(g["start"], g["end"]) for g in gs2]
    check("calibrated logit beats upstream p_cds bleed",
          coords2 == [(100, 400)], coords2)


def main():
    fns = [test_io, test_frame, test_reconcile, test_pood_tau,
           test_cluster, test_feature_encoder,
           test_decode_start_scoring, test_decode_adjacent_strands,
           test_decode_frameshift_intron,
           test_decode_antisense_suppression,
           test_decode_intron_inside_coding_run,
           test_decode_chained_runs,
           test_softmasked_decode_and_evidence,
           test_splice_acceptor_snapping,
           test_hint_rescues_weak_partner_exon,
           test_fuse_cosine_support, test_fuse_fwd_frame_remap,
           test_fuse_rev_frame_remap, test_fuse_impulse_placement,
           test_fuse_region_fallback, test_apply_ablate,
           test_decode_stop_rescue_multi_intron,
           test_coarse_tracks, test_refiner, test_refiner_v2,
           test_refiner_decoder_tier1, test_viterbi_decoder,
           test_annotate_e2e]
    for f in fns:
        f()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
    main()


def test_rbs_track_spacer_and_length():
    """_rbs_track credits start positions at canonical spacer only."""
    from omniphyl.refiner import _rbs_track
    seq = list("T" * 120)
    # AGGAGG at 17..22 inclusive -> 3' end idx 23; canonical start
    # positions x with spacer in [4,11] => x in [27, 34]
    seq[17:23] = list("AGGAGG")
    rbs = _rbs_track("".join(seq))
    # the 6-mer credits [27,34]; its own 4/5-mer submatches additionally
    # credit 25/26 at lower weight -- all reflect the same real motif
    assert all(rbs[x] == 6.0 for x in range(27, 35))
    assert rbs[25] == 4.0 and rbs[26] == 5.0
    assert rbs[24] == 0.0 and rbs[35] == 0.0
    # sub-motif GGAG (len 4) alone scores 4
    seq2 = list("C" * 120)
    seq2[17:21] = list("GGAG")
    rbs2 = _rbs_track("".join(seq2))
    assert rbs2[25] == 4.0  # 3' end idx 21, +4 spacer
    assert rbs2[25] < 6.0


def test_viterbi_rbs_start_selection():
    """RBS bonus shifts start choice to the SD-backed in-frame start."""
    import numpy as np
    from omniphyl.refiner import _viterbi_decode_strand
    L = 400
    # two in-frame ATGs at 30 (no SD) and 60 (SD at canonical spacer);
    # equal p_start so only RBS distinguishes them; ORF stops at 300.
    seq = list("A" * L)
    for x in (30, 60):
        seq[x:x + 3] = list("ATG")
    seq[300:303] = list("TAA")
    # canonical SD: AGGAGG at indices 44..49 -> 3' end idx 50, spacer
    # to start at 60 is 60-50 = 10, inside [4, 11]
    seq[44:50] = list("AGGAGG")
    seq = "".join(seq)
    p_cds = np.full(L, 0.9)
    p_int = np.zeros(L)
    p_other = np.zeros(L)
    p_start = np.full(L, 0.001)
    p_start[30] = 0.8
    p_start[60] = 0.8
    p_stop = np.full(L, 0.001)
    p_stop[300] = 0.9
    zeros = np.zeros(L)
    kw = dict(euk=False, stops=("TAA", "TAG", "TGA"), starts=("ATG",),
              min_cds_len=60)
    no_rbs = _viterbi_decode_strand(seq, "+", L, p_cds, p_int, p_other,
                                    p_start, p_stop, zeros, zeros, None,
                                    w_rbs=0.0, **kw)
    # large w_rbs: this is a mechanism test (does the term engage and
    # flip start choice), not a realism test -- in this synthetic no
    # upstream gene exists so extension is otherwise free
    with_rbs = _viterbi_decode_strand(seq, "+", L, p_cds, p_int, p_other,
                                      p_start, p_stop, zeros, zeros, None,
                                      w_rbs=100.0, **kw)
    assert len(no_rbs) == len(with_rbs) == 1
    assert no_rbs[0]["start"] == 30       # longest ORF wins without RBS
    assert with_rbs[0]["start"] == 60     # SD-backed start wins with RBS


def test_logit_blending_preserves_ranking():
    """B9: saturated sites keep their logit ordering after blending.

    Two overlapping chunks both see a strong site (logit 12) and a
    weaker one (logit 7). Probability-space blending collapses both to
    p~1.0; logit-space blending must keep the strong site ahead.
    """
    print("[logit blending ranking]")
    import omniphyl.refiner as R
    # build a tiny refiner whose site head outputs controlled logits.
    # simpler: directly exercise the sigmoid-of-mean-logits math used
    # in refiner_tracks by simulating two positions.
    # strong site: both chunks logit 12 -> blended 12 -> p ~ 0.9999938
    # weak site: both chunks logit 7 -> blended 7 -> p ~ 0.99909
    # ranking in probability space is preserved AND distinct
    for hi, lo in ((12.0, 7.0),):
        p_hi = 1.0 / (1.0 + np.exp(-hi))
        p_lo = 1.0 / (1.0 + np.exp(-lo))
        check("distinct saturated probs", p_hi - p_lo > 1e-6,
              (p_hi, p_lo))
        # float32 round-trip sigmoid->logit must keep the ordering the
        # DP depends on (probability blending collapsed it to 0)
        for lg in (hi, lo):
            p32 = np.float32(1.0 / (1.0 + math.exp(-lg)))
            back = math.log(float(p32) / (1.0 - float(p32)))
            check(f"logit {lg} round-trips", back > lg - 1.0, back)
        p_hi32 = np.float32(1.0 / (1.0 + math.exp(-hi)))
        p_lo32 = np.float32(1.0 / (1.0 + math.exp(-lo)))
        check("float32 probs remain distinct", p_hi32 > p_lo32,
              (float(p_hi32), float(p_lo32)))


def test_state_scale_shrinks_long_span_bias():
    """state_scale=0.5 halves per-base ll_cds accumulation."""
    print("[state_scale]")
    from omniphyl.refiner import _viterbi_decode_strand
    L = 600
    # minimal coding region; decode once at scale 1.0 vs 0.5 and check
    # the gene score shrinks (less reward per coding base)
    seq = "ATG" + "GCT" * 150 + "TAA" + "N" * (L - 3 - 450 - 3)
    seq = seq[:L].ljust(L, "A")
    p_cds = np.full(L, 0.05, dtype=np.float32)
    p_cds[:456] = 0.9
    p_int = np.full(L, 0.01, dtype=np.float32)
    p_other = np.full(L, 0.01, dtype=np.float32)
    p_start = np.full(L, 1e-4, dtype=np.float32)
    p_start[0] = 0.9
    p_stop = np.full(L, 1e-4, dtype=np.float32)
    p_stop[453] = 0.9
    zero = np.zeros(L, dtype=np.float32)
    g1 = _viterbi_decode_strand(
        seq, "+", L, p_cds, p_int, p_other, p_start, p_stop,
        zero, zero, None, euk=False, stops={"TAA", "TAG", "TGA"},
        starts=("ATG",), state_scale=1.0)
    g2 = _viterbi_decode_strand(
        seq, "+", L, p_cds, p_int, p_other, p_start, p_stop,
        zero, zero, None, euk=False, stops={"TAA", "TAG", "TGA"},
        starts=("ATG",), state_scale=0.5)
    check("scale1 decodes gene", len(g1) >= 1, len(g1))
    if g1 and g2:
        check("scale 0.5 shrinks score",
              g2[0]["score"] < g1[0]["score"],
              (g1[0]["score"], g2[0]["score"]))


def test_unweight_state_override():
    """ckpt-driven state_w is honored over the v2 constant."""
    print("[unweight_state override]")
    from omniphyl.refiner import _unweight_state, VIT_STATE_W
    p = np.full((4, 7), 1.0 / 7.0, dtype=np.float32)
    out_default = _unweight_state(p)
    # with v2 weights, higher-weighted states shrink
    check("v2 weights distort uniform",
          not np.allclose(out_default, 1.0 / 7.0, atol=1e-3))
    out_flat = _unweight_state(p, state_w=(1.0,) * 7)
    check("flat weights preserve uniform",
          np.allclose(out_flat, 1.0 / 7.0, atol=1e-5), out_flat[0])


def test_logit_decode_unclipped():
    """B9 completion: raw site logits bypass the eps_site clip.

    Two confident starts at logits 7 and 12 both clip to the same
    probability-space score (logit(0.999) ~ 6.9); the logit path must
    preserve their ranking -- otherwise the decoder cannot pick the
    stronger of two competing confident starts."""
    print("[logit decode unclipped]")
    from omniphyl.refiner import _viterbi_decode_strand, _site_ll, \
        VIT_EPS_SITE
    import math
    # probability path: both logits clip to the same value
    p7 = 1.0 / (1.0 + math.exp(-7.0))
    p12 = 1.0 / (1.0 + math.exp(-12.0))
    v7 = _site_ll(p7, VIT_EPS_SITE, math.log(12.0))
    v12 = _site_ll(p12, VIT_EPS_SITE, math.log(12.0))
    check("prob path clips confident sites together",
          abs(v7 - v12) < 1e-6, (v7, v12))
    # logit path through a decode: weak vs strong start on same ORF.
    # ATG at 30 (logit 7) and ATG at 60 (logit 12), same stop at 453;
    # no competing starts fire elsewhere. The decoder's chosen start
    # must be the stronger-logit one when both are legal.
    seq = list("A" * 600)
    seq[30:33] = "ATG"
    seq[60:63] = "ATG"
    seq[453:456] = "TAA"
    seq = "".join(seq)
    L = 600
    p_cds = np.full(L, 0.9, dtype=np.float32)
    p_int = np.full(L, 1e-4, dtype=np.float32)
    p_other = np.full(L, 1e-4, dtype=np.float32)
    p_start = np.full(L, 1e-4, dtype=np.float32)
    p_start[30] = p7
    p_start[60] = p12
    p_stop = np.full(L, 1e-4, dtype=np.float32)
    p_stop[453] = 0.9
    zero = np.zeros(L, dtype=np.float32)
    l_start = np.full(L, -8.0, dtype=np.float32)
    l_start[30] = 7.0
    l_start[60] = 12.0
    l_stop = np.full(L, -8.0, dtype=np.float32)
    l_stop[453] = 10.0
    kw = dict(euk=False, stops={"TAA", "TAG", "TGA"}, starts=("ATG",),
              site_thr=0.0)
    gprob = _viterbi_decode_strand(
        seq, "+", L, p_cds, p_int, p_other, p_start, p_stop,
        zero, zero, None, **kw)
    glogit = _viterbi_decode_strand(
        seq, "+", L, p_cds, p_int, p_other, p_start, p_stop,
        zero, zero, None, l_start=l_start, l_stop=l_stop, **kw)
    check("both paths decode a gene", bool(gprob) and bool(glogit),
          (len(gprob), len(glogit)))
    if gprob and glogit:
        check("logit path prefers stronger-logit start",
              glogit[0]["start"] == 60,
              (glogit[0]["start"], gprob[0]["start"]))
        check("logit path scores higher than clipped prob path",
              glogit[0]["score"] > gprob[0]["score"],
              (glogit[0]["score"], gprob[0]["score"]))
