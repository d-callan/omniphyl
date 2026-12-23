#!/usr/bin/env python3
"""Train the Stage-2 OmniPhylRefiner on (genome, GFF3) pairs.

Two halves per plan docs/neural-refiner-plan.md §5:

  inputs    Stage-1 ContigResult tracks (from a cached .res.pkl or by
            running `omniphyl annotate` stage-1 via OMNIPHYL_DUMP_RES)
            interpolated to per-base + nucleotide one-hot + clade cond
  targets   7-state per-base labels + 8 boundary-site channels (sigma=0.75
            gaussian smoothing + local peak CE) built from reference
            CDS rows

The Stage-1 model is FROZEN -- this script never touches its weights.
v2 chunks are 32768 bp with 24576 stride (config-driven; --v1-arch
reverts to 8192/6144); RC augmentation doubles each contig (labels
are rebuilt on strand-flipped canonical transcripts so codon-phase
targets stay exact, and ContigResult tracks are strand-flipped via
revcomp_result); evidence-dropout augmentation zeros the
dtilde/e_lex channels for 25% of chunks.

  python scripts/train_refiner.py \
      --data genome.fna genes.gff3 [--data ...] \
      --model model.pt --out refiner.pt [--cache-dir cache/] \
      [--bundle-model model.pt --bundle-out model+v2.pt]

  # smoke test on cached Stage-1 results (no model needed):
  python scripts/train_refiner.py \
      --data NC_004325.2.fasta NC_004325.2.gff3 \
      --res-pkl chr1_s100_bauto.res.pkl --out /tmp/refiner.pt --epochs 3
"""

import argparse
import gzip
import json
import math
import os
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import (DataLoader, Dataset, Sampler,
                              WeightedRandomSampler)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omniphyl.refiner import (OmniPhylRefiner, build_refiner_inputs,
                              build_contig_cond, apply_cond_mode,
                              save_refiner, refiner_config, COND_MODES,
                              _stage1_tracks,
                              _chunk_starts, N_STATES, N_SITES,
                              N_COND, N_PHASE, CHUNK, CHUNK_STRIDE,
                              V1_CHUNK, V1_CHUNK_STRIDE,
                              ST_INTERGENIC, ST_CDS_P,
                              ST_INT_P, ST_CDS_M, ST_INT_M, ST_RNA,
                              ST_DUAL,
                              S_START_P, S_STOP_P, S_DON_P, S_ACC_P,
                              S_START_M, S_STOP_M, S_DON_M, S_ACC_M)
from omniphyl.annotate import ContigResult, _gcode_stops
from omniphyl.encode import GCODE_STARTS
from omniphyl.io import iter_sequences, revcomp
from eval_genes import parse_cds, _attrs
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

# Site-target smoothing width. sigma=3 saturated a ~13 bp plateau
# around each boundary, which made shifted decoy sites score as well
# as the true position during decode; sigma=0.75 keeps the impulse
# essentially local (<=1 bp context) so the site heads learn exact
# boundary placement. L_peak then adds the explicit argmax-at-site
# supervision the plateau erased.
# v3 (plan sec 5.2): exact binary site targets + calibrated weights.
# Balanced CDS-stratified sampling fixes class imbalance directly, so
# flat state weights replace v2's distorting 2.5x intron up-weighting;
# pos_weight 4.0 (down from 12.0) matches the true positive mass of
# 1-bp binary impulses. Both travel in the checkpoint config so the
# decoder's Bayes calibration reads the training-time values.
SITE_POS_WEIGHT = 4.0
INTERGENIC_SITE_W = 0.15
# state CE class weights: intergenic, CDS+, int+, CDS-, int-, rna, dual
STATE_W = torch.tensor([1.0] * 7)


# ----------------------------------------------------------- labels ----

# Transcript-level GFF feature types whose Parent links CDS rows to
# genes (isoform grouping) and whose own intervals label ST_RNA.
_TX_FEATURES = {"mRNA", "transcript", "lnc_RNA", "rRNA", "tRNA",
                "ncRNA", "snRNA", "snoRNA", "miRNA", "scRNA",
                "SRP_RNA", "RNase_P_RNA", "telomerase_RNA",
                "vault_RNA", "antisense_RNA", "tmRNA"}
_RNA_FEATURES = _TX_FEATURES - {"mRNA", "transcript"}


def parse_training_gff(path: str) -> dict:
    """{seqid: {"cds": {tx: {"strand": s, "ivs": [(s,e)]}},
                "tx2gene": {tx: gene_id}, "mane": {tx},
                "rna": [(s, e)]}}

    Three facts per seqid beyond eval_genes.parse_cds: tx->gene
    parents (isoform grouping), MANE tags (canonical-transcript
    choice), and noncoding-RNA intervals (ST_RNA state labels)."""
    out = defaultdict(lambda: {"cds": defaultdict(
        lambda: {"strand": "+", "ivs": []}),
        "tx2gene": {}, "mane": set(), "rna": []})
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9:
                continue
            seqid, ftype, strand = c[0], c[2], c[6]
            s, e = int(c[3]) - 1, int(c[4])
            if e <= s:
                continue
            a = _attrs(c[8])
            if ftype == "CDS":
                tx = (a.get("Parent") or "").split(",")[0]
                if tx:
                    rec = out[seqid]["cds"][tx]
                    rec["strand"] = strand
                    rec["ivs"].append((s, e))
            elif ftype in _TX_FEATURES:
                tid = a.get("ID")
                if not tid:
                    continue
                par = (a.get("Parent") or "").split(",")[0]
                if par:
                    out[seqid]["tx2gene"][tid] = par
                if "MANE" in (a.get("Dbxref", "")
                              + a.get("db_xref", "")):
                    out[seqid]["mane"].add(tid)
                if ftype in _RNA_FEATURES:
                    out[seqid]["rna"].append((s, e))
    return out


def canonical_txs(cds: dict, tx2gene: dict, mane: set) -> set:
    """One representative transcript per gene: MANE_Select when the
    annotation carries it, else the longest summed CDS length.
    Transcripts with no resolvable gene parent form their own
    singleton groups."""
    genes = defaultdict(list)
    for tx in cds:
        genes[tx2gene.get(tx, tx)].append(tx)
    keep = set()
    for txs in genes.values():
        mane_hits = [t for t in txs if t in mane]
        if mane_hits:
            keep.add(mane_hits[0])
        else:
            keep.add(max(
                txs,
                key=lambda t: sum(e - s for s, e in cds[t]["ivs"])))
    return keep


def build_refiner_labels(rows, L, rna_ivs=()):
    """(state [L] int64, site [8,L] float32, phase [L] int64) from
    canonical CDS rows of one seqid.

    rows: [(tx_id, strand, (s,e)), ...] 0-based half-open, grouped by
    transcript id so introns come from consecutive exon gaps.
    Site conventions (see plan §3.3):
      +  START at cds_start; STOP at cds_end-3; DONOR at intron_start;
         ACCEPTOR at intron_end-1
      -  START at cds_end-1; STOP at cds_start+2; DONOR at
         intron_end-1; ACCEPTOR at intron_start
    Opposite-strand CDS overlap is labelled ST_DUAL (v1's
    last-write-wins hid antisense genes entirely); noncoding-RNA
    intervals label ST_RNA only where no CDS covers them. phase
    classes are codon phase 0/1/2 (+ strand) and 3/4/5 (- strand),
    -1 off-CDS; minus-strand txs are written first so + wins on dual
    coverage."""
    by_tx = defaultdict(list)
    for tx, strand, (s, e) in rows:
        # clip to the filtered contig: gff coords can overshoot L
        # (max_bp-truncated seqids, fuzzy > ends) -> else the phase
        # broadcast and site writes below go out of bounds
        s, e = max(s, 0), min(e, L)
        if s < e:
            by_tx[(tx, strand)].append((s, e))
    cov = np.zeros((2, L), bool)
    int_ivs = []
    for (_tx, strand), ivs in by_tx.items():
        ivs = sorted(ivs)
        c = cov[0] if strand == "+" else cov[1]
        for i, (s, e) in enumerate(ivs):
            c[s:e] = True
            if i + 1 < len(ivs):
                int_ivs.append((e, ivs[i + 1][0], strand == "+"))
    both = cov[0] & cov[1]
    nocds = ~cov[0] & ~cov[1]
    state = np.zeros(L, np.int64)
    state[cov[0] & ~both] = ST_CDS_P
    state[cov[1] & ~both] = ST_CDS_M
    state[both] = ST_DUAL
    for s, e, plus in int_ivs:
        seg = state[s:e]
        seg[nocds[s:e]] = ST_INT_P if plus else ST_INT_M
    for s, e in rna_ivs:
        # B16: RNA labels only where the base is intergenic -- never
        # overwrite intron states, or intronic snoRNAs/miRNAs/lncRNAs
        # would punch holes inside protein-coding introns
        lo, hi = max(s, 0), min(e, L)
        seg = state[lo:hi]
        seg[(state[lo:hi] == ST_INTERGENIC)] = ST_RNA
    site = np.zeros((N_SITES, L), np.float32)
    phase = np.full(L, -1, np.int64)
    for (_tx, strand), ivs in sorted(
            by_tx.items(), key=lambda kv: kv[0][1] == "+"):
        ivs = sorted(ivs)
        plus = strand == "+"
        s0, e0 = ivs[0][0], ivs[-1][1]
        cum = 0
        for s, e in (ivs if plus else ivs[::-1]):
            if plus:
                phase[s:e] = (cum + np.arange(s, e) - s) % 3
            else:
                phase[s:e] = 3 + (cum + e - 1
                                  - np.arange(s, e)) % 3
            cum += e - s
        if plus:
            site[S_START_P, s0] = 1.0
            site[S_STOP_P, max(e0 - 3, 0)] = 1.0
            for i in range(len(ivs) - 1):
                site[S_DON_P, ivs[i][1]] = 1.0
                site[S_ACC_P, ivs[i + 1][0] - 1] = 1.0
        else:
            site[S_START_M, e0 - 1] = 1.0
            site[S_STOP_M, min(s0 + 2, L - 1)] = 1.0
            for i in range(len(ivs) - 1):
                site[S_DON_M, ivs[i + 1][0] - 1] = 1.0
                site[S_ACC_M, ivs[i][1]] = 1.0
    # exact 1-bp binary site impulses (B5): no Gaussian smoothing --
    # the +-1 bp shoulders fought the peak-localization loss and made
    # logit(p) - log(pos_weight) calibration inexact.
    return state, site.astype(np.float32), phase.astype(np.int8)


def revcomp_result(res: ContigResult) -> ContigResult:
    """ContigResult for the reverse-complemented contig: all bin tracks
    reversed; p_frame strand groups swapped with the genomic-frame
    remap (orig + frame g -> RC - frame 3+(L-g)%3, orig - frame 3+r
    -> RC + frame (L-r)%3); b_tracks donor/acceptor channels swap."""
    L = res.length
    pf = np.zeros_like(res.p_frame)
    for g in range(3):
        pf[:, 3 + (L - g) % 3] = res.p_frame[::-1, g]
        pf[:, (L - g) % 3] = res.p_frame[::-1, 3 + g]
    pf[:, 6] = res.p_frame[::-1, 6]
    pf[:, 7] = res.p_frame[::-1, 7]
    bt = res.b_tracks[::-1].copy()
    bt[:, [2, 3]] = bt[:, [3, 2]]
    return ContigResult(res.contig + "_rc", L, res.n_bins, res.bin_width,
                        p_region=res.p_region[::-1].copy(), p_frame=pf,
                        b_tracks=bt,
                        p_boundary=res.p_boundary[::-1].copy(),
                        p_coding=res.p_coding[::-1].copy(),
                        dtilde=res.dtilde[::-1].copy(),
                        e_lex=res.e_lex[::-1].copy())


def rc_labels(state, site):
    """Strand-flip label maps for the RC-augmented contig."""
    st_swap = {ST_CDS_P: ST_CDS_M, ST_CDS_M: ST_CDS_P,
               ST_INT_P: ST_INT_M, ST_INT_M: ST_INT_P}
    lut = np.array([st_swap.get(i, i) for i in range(N_STATES)],
                   np.int64)
    st = lut[state[::-1]]
    si = site[[S_START_M, S_STOP_M, S_DON_M, S_ACC_M,
               S_START_P, S_STOP_P, S_DON_P, S_ACC_P]][:, ::-1]
    return st.copy(), si.copy()


# ----------------------------------------------------------- dataset ---

def _site_coords(site: np.ndarray) -> list[tuple]:
    """(C, L) site map -> per-channel (pos_i32, val_f32) pairs.

    Site targets are Gaussian-smoothed impulses (sigma=0.75 ramp over
    ~19 positions per site), so positions alone are not enough -- the
    BCE reads the soft values. ~19 nonzeros per site means this costs
    ~nothing vs 32 B/bp for the float32 bitmap."""
    return [(np.flatnonzero(site[c]).astype(np.int32),
             site[c][site[c] != 0].astype(np.float32))
            for c in range(site.shape[0])]


class RefinerChunks(Dataset):
    """(seq, bin_width, state_u8, site_coords, cond, tr) -> chunks.

    Evidence dropout: ~25% of chunks get dtilde/e_lex (output
    channels 20-21) zeroed, so the refiner stays accurate when
    LexicMap evidence is absent. Sites are stored as per-channel
    (pos, val) coordinate lists (sparse Gaussian impulses) and state
    as uint8 -- the full bitmap/int64 forms cost ~40 B/bp/item and
    OOM multi-genome corpora; this form is ~9 B/bp."""

    def __init__(self, items, w_ev=0.25, p_no_ev=0.25, seed=0,
                 cond_aug=False, chunk=CHUNK, chunk_stride=CHUNK_STRIDE,
                 p_drop_s1=0.30, val_mode=False):
        self.items = items
        self.w_ev = w_ev
        self.p_no_ev = p_no_ev
        self.seed = seed
        self.epoch = 0
        self.val_mode = val_mode
        # Stage-1 track dropout (plan sec 5.2.4): on p_drop_s1 of
        # training chunks zero input channels 5..19 + cond dims 4:8 so
        # the refiner learns standalone DNA discrimination and never
        # becomes a passthrough for noisy Stage-1 tracks. 0 on val.
        self.p_drop_s1 = p_drop_s1
        self.chunk = int(chunk)
        # cond_aug: training-only cond regularization ("regularize"
        # cond_mode). Inference/val items see the unmodified vector.
        self.cond_aug = cond_aug
        self.chunks = []
        # item[7] is the genome id used by --balance-genomes; items
        # without one fall back to their own index (never mixed).
        self.chunk_gid = []
        # stratum per chunk for CDS-stratified sampling (B1): cds
        # (>=1 CDS base), intron_only (no CDS, >=1 intron base),
        # intergenic (rest)
        self.chunk_stratum = []
        for i, it in enumerate(items):
            gid = it[7] if len(it) > 7 else i
            state = it[2]
            # B2 span holdout: item index 9 may carry a (s, e) span
            # held out for validation on single-contig genomes. Train
            # mode drops chunks overlapping the span +/- a 1-chunk
            # buffer; val mode keeps only chunks overlapping it.
            vspan = it[9] if len(it) > 9 else None
            for a in _chunk_starts(len(it[0]), self.chunk,
                                   chunk_stride):
                b = min(a + self.chunk, len(it[0]))
                if vspan is not None:
                    vs, ve = vspan
                    overlaps = a < ve and b > vs
                    in_buffer = (a < ve + self.chunk
                                 and b > vs - self.chunk)
                    if self.val_mode and not overlaps:
                        continue
                    if not self.val_mode and in_buffer:
                        continue
                self.chunks.append((i, a, b))
                self.chunk_gid.append(gid)
                seg = state[a:b]
                if ((seg == ST_CDS_P) | (seg == ST_CDS_M)
                        | (seg == ST_DUAL)).any():
                    st = "cds"
                elif ((seg == ST_INT_P) | (seg == ST_INT_M)).any():
                    st = "intron_only"
                else:
                    st = "intergenic"
                self.chunk_stratum.append(st)

    def set_epoch(self, ep):
        """B7: per-epoch reseeding of stochastic augmentations so the
        dropout/cond-jitter draws differ across epochs but stay
        deterministic per (seed, epoch, chunk_idx) regardless of
        DataLoader worker partitioning."""
        self.epoch = ep

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        it, lo, hi = self.chunks[i]
        seq, bw, state, sites, phase, cond, tr = self.items[it][:7]
        extra = (self.items[it][8] if len(self.items[it]) > 8
                 else {"pairs": [], "compete": []})
        # chunk-local coordinates for exact intron pairs and
        # competing-start sets; only fully-inside entries survive
        pairs = [(d - lo, a - lo, plus)
                 for d, a, plus in extra["pairs"]
                 if lo <= d < hi and lo <= a < hi]
        compete = []
        for s0, cands, plus in extra["compete"]:
            inside = [c - lo for c in cands if lo <= c < hi]
            if len(inside) >= 2 and (s0 - lo) in inside:
                compete.append((s0 - lo, inside, plus))
        x = build_refiner_inputs(seq, None, lo, hi, self.w_ev,
                                 tracks=tr, bin_width=bw)
        # per-(epoch, index) RNG: identical decisions regardless of
        # DataLoader worker partitioning; zeroing post-interp is
        # identical to interpolating a zeroed track
        rng = np.random.default_rng(
            (self.seed * 1_000_003) + self.epoch * 65_537 + i)
        if rng.random() < self.p_no_ev:
            x[20:22] = 0.0
        if self.p_drop_s1 > 0.0 and rng.random() < self.p_drop_s1:
            x[5:20] = 0.0
            cond = np.array(cond, dtype=np.float32, copy=True)
            cond[4:8] = 0.0
        if self.cond_aug:
            # regularize mode: prevent FiLM from keying on the exact
            # cond vectors of the small training corpus. p=0.3 fully
            # unconditioned; otherwise independently mask the
            # rank-confidence block (dims 12:20, the genome-identity
            # leak) and jitter the continuous track-stat dims.
            rng = np.random.default_rng(
                self.seed * 7919 + self.epoch * 131 + i + 31)
            cond = np.array(cond, dtype=np.float32, copy=True)
            if rng.random() < 0.30:
                cond[:] = 0.0
            else:
                cond[12:20] *= rng.random(8) >= 0.5
                cond[4:12] += rng.normal(0.0, 0.08, 8)
                cond[20] += rng.normal(0.0, 0.08)
        ys = state[lo:hi].astype(np.int64)
        yt = np.zeros((N_SITES, hi - lo), np.float32)
        for c, (pos, val) in enumerate(sites):
            m = (pos >= lo) & (pos < hi)
            if m.any():
                yt[c, pos[m] - lo] = val[m]
        # phase int8 with -1 off-CDS -> -100 (cross_entropy
        # ignore_index)
        yph = np.where(phase[lo:hi] < 0, -100,
                       phase[lo:hi]).astype(np.int64)
        if hi - lo < self.chunk:
            # tail chunk at a contig end: pad to chunk so batch
            # tensors are uniform (default_collate's shared-storage
            # resize_ and torch.stack both require equal sizes).
            # state pad = intergenic so the site-loss mask stays off
            # the pad; site pad = no sites outside the contig.
            pad = self.chunk - (hi - lo)
            x = np.pad(x, ((0, 0), (0, pad)))
            # B3: pad state with -100 (ignore_index) so the tail mask
            # contributes no gradient anywhere; padded bases are
            # excluded from site/pair/peak/compete losses via the
            # valid mask derived in refiner_loss
            ys = np.pad(ys, (0, pad), constant_values=-100)
            yt = np.pad(yt, ((0, 0), (0, pad)))
            yph = np.pad(yph, (0, pad), constant_values=-100)
        return (torch.from_numpy(x), torch.from_numpy(cond),
                torch.from_numpy(ys), torch.from_numpy(yt),
                torch.from_numpy(yph), pairs, compete)


class DistributedWeightedSampler(Sampler):
    """Per-rank weighted multinomial sampler (B1).

    Same deterministic pattern as train_omniphyl.GroupTempSampler:
    each rank draws n_per_rank indices WITH replacement from a
    per-(epoch, rank) torch.Generator seed, so epochs differ but
    DataLoader worker partitioning cannot change the draw. Active for
    world == 1 as well so single-process and DDP runs share the exact
    same sampling logic.
    """

    def __init__(self, weights, num_replicas=1, rank=0, seed=0):
        self.weights = weights
        self.n = len(weights) // num_replicas
        self.rank, self.seed = rank, seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(
            self.seed + self.epoch * 131 + self.rank * 7919)
        yield from torch.multinomial(
            self.weights, self.n, replacement=True,
            generator=g).tolist()

    def __len__(self):
        return self.n


class RankShardSampler(Sampler):
    """Deterministic strided shard of a dataset for DDP val passes
    (B19): rank r yields indices r, r+world, r+2*world, ... in order.
    No padding or repetition -- metric reduction across ranks after
    the pass tolerates unequal shard sizes, unlike training samplers
    which must keep step counts in lockstep."""

    def __init__(self, n, num_replicas, rank):
        self.idxs = list(range(rank, n, num_replicas))

    def __iter__(self):
        return iter(self.idxs)

    def __len__(self):
        return len(self.idxs)


def _chunk_collate(batch):
    """Uniform torch.stack collate (items are already fixed-size,
    but this avoids default_collate's shared-memory resize path).
    pairs/compete are ragged python structures -> passed through as
    per-batch-item lists."""
    x, cond, ys, yt, yph, pairs, compete = zip(*batch)
    return (torch.stack(x), torch.stack(cond),
            torch.stack(ys), torch.stack(yt), torch.stack(yph),
            list(pairs), list(compete))


def _rc_rows(rows, L):
    """Strand-flipped canonical CDS rows for the RC-augmented contig:
    rebuilding labels on flipped rows (rather than array-splicing
    phase) keeps the codon-phase targets exact -- a reversed phase
    value is not recoverable without the transcript length."""
    flip = {"+": "-", "-": "+"}
    return [(tx, flip.get(strand, strand), (L - e, L - s))
            for tx, strand, (s, e) in rows]



def _intron_pairs(rows):
    """Exact annotated intron (donor, acceptor, plus) triples in label
    site conventions: + donor at intron start, acceptor at intron
    end-1; - donor at intron end-1, acceptor at intron start."""
    by_tx = defaultdict(list)
    for tx, strand, (s, e) in rows:
        by_tx[(tx, strand)].append((s, e))
    out = []
    for (_tx, strand), ivs in by_tx.items():
        ivs = sorted(ivs)
        plus = strand == "+"
        for i in range(len(ivs) - 1):
            d = ivs[i][1] if plus else ivs[i + 1][0] - 1
            a = (ivs[i + 1][0] - 1) if plus else ivs[i][1]
            out.append((d, a, plus))
    return out


def _competing_starts(seq, rows, starts, stops, rad: int = 150):
    """(s0, candidates, plus) start-competition sets per transcript.

    For every annotated start s0, walk in-frame +-rad bp in transcript
    orientation, stopping upstream at the first in-frame stop codon
    and downstream at the first in-frame stop, the first exon's splice
    donor, or contig end. Every valid start codon in that window
    (incl. s0) is a competitor -- exactly the set the decoder's ORF
    scan would compare.
    """
    L = len(seq)
    out = []
    for tx, strand, ivs in sorted(rows_keyed(rows)):
        plus = strand == "+"
        ivs = sorted(ivs)
        s0 = ivs[0][0] if plus else ivs[-1][1] - 1

        def codon_at(x):
            """codon whose transcript-strand start is x."""
            if plus:
                return seq[x:x + 3] if 0 <= x <= L - 3 else ""
            return revcomp(seq[x - 2:x + 1]) if 2 <= x < L else ""

        # first-exon splice donor (multi-exon transcripts only): the
        # transcript-downstream scan stops there -- intronic positions
        # are meaningless as start competitors (plan sec 5.2.2). For +
        # the donor is the first exon's end; for - the last exon's
        # start (transcript downstream = decreasing genomic x on -).
        donor = None
        if len(ivs) > 1:
            donor = ivs[0][1] if plus else ivs[-1][0]
        # scan upstream (transcript orientation)
        lo = s0
        x = s0 - 3
        while x >= max(0, s0 - rad):
            if codon_at(x) in stops:
                break
            if donor is not None and not plus and x < donor:
                break
            lo = x
            x -= 3
        # scan downstream
        hi = s0
        x = s0 + 3
        while x <= min(L - 3, s0 + rad):
            if codon_at(x) in stops:
                break
            if donor is not None and plus and x >= donor:
                break
            hi = x
            x += 3
        cands = [x for x in range(lo, hi + 1, 3)
                 if codon_at(x) in starts]
        if s0 not in cands and codon_at(s0) in starts:
            cands.append(s0)
        out.append((s0, sorted(set(cands)), plus))
    return out


def rows_keyed(rows):
    """(tx, strand, ivs) triples iterable for _competing_starts."""
    by_tx = defaultdict(list)
    for tx, strand, (s, e) in rows:
        by_tx[(tx, strand)].append((s, e))
    return [(tx, strand, ivs) for (tx, strand), ivs in by_tx.items()]

def _make_items(res_pkl: dict, labels_by_seqid: dict, gcode: int,
                w_ev: float = 0.25, include_rc=True,
                cond_mode: str = "full", gid: int = 0):
    """Per-annotated-contig training items: (items, groups).

    items: (seq, bin_width, state_u8, site_coords, phase_i8, cond,
            tracks, gid)
    groups: parallel base-contig seqid for each item -- a contig and
    its reverse-complement partner share a group so a grouped split
    can never leak one strand into train and the other into val.
    gid is the genome id used by --balance-genomes. cond is stored
    with apply_cond_mode already applied; "regularize" stores the
    full vector because its jitter is stochastic per chunk."""
    results = {r.contig: r for r in res_pkl["results"]}
    seqs = res_pkl["contig_seqs"]
    items, groups = [], []
    for cid, lab in labels_by_seqid.items():
        if cid not in results or cid not in seqs:
            continue
        res, seq = results[cid], seqs[cid].upper()
        state, site, phase = build_refiner_labels(
            lab["rows"], len(seq), lab.get("rna", ()))
        # B6: per-contig code -- a mitochondrion/plasmid inside a
        # multi-replicon assembly must condition on its own code,
        # not the majority nuclear one
        cg = getattr(res, "gcode", None) or res_pkl.get("gcode", gcode)
        cond = apply_cond_mode(build_contig_cond(res, seq, cg),
                               cond_mode)
        bw = res.bin_width
        c_stops = _gcode_stops(cg)
        c_starts = set(GCODE_STARTS.get(cg, ("ATG",)))
        pairs = _intron_pairs(lab["rows"])
        compete = _competing_starts(seq, lab["rows"], c_starts,
                                    c_stops)
        items.append((seq, bw, state.astype(np.uint8),
                      _site_coords(site), phase, cond,
                      _stage1_tracks(res, w_ev), gid,
                      {"pairs": pairs, "compete": compete}))
        groups.append(cid)
        if include_rc:
            res_rc = revcomp_result(res)
            rows_rc = _rc_rows(lab["rows"], len(seq))
            st_rc, si_rc, ph_rc = build_refiner_labels(
                rows_rc, len(seq),
                [(len(seq) - e, len(seq) - s)
                 for s, e in lab.get("rna", ())])
            items.append((revcomp(seq), bw, st_rc.astype(np.uint8),
                          _site_coords(si_rc), ph_rc, cond,
                          _stage1_tracks(res_rc, w_ev), gid,
                          {"pairs": _intron_pairs(rows_rc),
                           "compete": _competing_starts(
                               revcomp(seq), rows_rc,
                               c_starts, c_stops)}))
            groups.append(cid)
    return items, groups


# ------------------------------------------------------------- loss ----

def refiner_loss(sl, tl, pl, y_state, y_site, y_phase,
                 pairs=None, compete=None,
                 pos_weight: float = SITE_POS_WEIGHT,
                 intergenic_w: float = INTERGENIC_SITE_W):
    """L = L_state + L_site + 0.5*L_pair + L_peak + 0.5*L_compete
           + 0.5*L_phase_cls.

    ``pairs``: per-batch-item lists of exact annotated intron
    (donor, acceptor, plus) positions in chunk coords (B4). ``compete``:
    per-batch-item lists of (s0, [candidates], plus) competing-start
    sets in chunk coords (B5 unified start loss). When ``pairs`` is
    None the legacy window-max heuristic is used as fallback.
    """
    # B3: padded tail bases carry y_state == -100; they are excluded
    # from every loss term (state CE via ignore_index, the rest via
    # the valid mask)
    valid = (y_state != -100).float()
    L_state = F.cross_entropy(sl, y_state, ignore_index=-100,
                              weight=STATE_W.to(sl.device))
    # soft intergenic negatives: full weight within +-500 bp of
    # annotated sequence, reduced weight (not zero) far from genes so
    # intergenic TEs/decoys get explicit negative site supervision
    near = (y_state != ST_INTERGENIC).float()[:, None, :]
    near = F.max_pool1d(near, 1001, stride=1, padding=500)
    valid_bc = valid[:, None, :]
    m = torch.where(near > 0, torch.ones_like(near),
                    torch.full_like(near, intergenic_w)) * valid_bc
    p = torch.sigmoid(tl)
    pt = p * y_site + (1.0 - p) * (1.0 - y_site)
    bce = F.binary_cross_entropy_with_logits(
        tl, y_site, reduction="none", pos_weight=torch.tensor(
            pos_weight, device=tl.device))
    L_site = (bce * (1.0 - pt).clamp(min=0) ** 2
              * m).sum() / m.sum().clamp(min=1.0) / N_SITES
    L_pair = (_pair_loss_exact(tl, pairs, valid)
              if pairs is not None
              else _phase_loss(tl, y_site, 35, 5000))
    L_peak = _peak_loss(tl, y_site)
    L = L_state + L_site + 0.5 * L_pair + L_peak
    if compete is not None:
        L = L + 0.5 * _orf_start_loss(tl, compete)
    # skip the term when the chunk carries no phase targets at all:
    # CE over an all-ignored batch returns NaN (pure-intergenic chunks
    # are common, and AMP's scaler silently drops the whole update)
    if pl is not None and (y_phase != -100).any():
        L = L + 0.5 * F.cross_entropy(
            pl, y_phase, ignore_index=-100)
    return L


def _pair_loss_exact(tl, pairs, valid):
    """Exact donor-acceptor co-firing on annotated intron pairs (B4).

    Replaces the v2 window-max heuristic: for every true intron
    (d, a) fully inside the chunk, both ends of THE SAME intron must
    fire jointly. Removes the hardcoded max_intron=5000 cap that
    silently skipped long introns.

    B19: batched gather implementation. The v3 loop version sliced
    tl one intron at a time, spawning one autograd node per pair
    (each allocating a full [B, C, L] backward buffer) plus two
    CUDA-CPU syncs per pair for the valid-mask check; on CDS-dense
    batches this cost seconds per batch in backward alone. The
    vectorized form is mathematically identical: pairs whose either
    endpoint is out of chunk bounds are dropped at flatten time
    (python-side), pairs touching padding are zeroed out of the
    masked mean. When every pair is excluded the result is exactly
    0.0 with zero gradient, matching the loop's ``tl.sum() * 0.0``
    fallback (numerator is identically 0, so the clamped denominator
    is never actually divided into anything).
    """
    Lc = tl.shape[-1]
    rows = [(b, S_DON_P if plus else S_DON_M, d,
             S_ACC_P if plus else S_ACC_M, a)
            for b, rs in enumerate(pairs) for d, a, plus in rs
            if 0 <= d < Lc and 0 <= a < Lc]
    if not rows:
        return tl.sum() * 0.0
    idx = torch.tensor(rows, dtype=torch.long, device=tl.device)
    pd = torch.sigmoid(tl[idx[:, 0], idx[:, 1], idx[:, 2]])
    pa = torch.sigmoid(tl[idx[:, 0], idx[:, 3], idx[:, 4]])
    loss = 1.0 - pd * pa
    if valid is None:
        return loss.mean()
    m = valid[idx[:, 0], idx[:, 2]] * valid[idx[:, 0], idx[:, 4]]
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def _flatten_compete(compete):
    """Flatten per-item competing-start rows into device-independent
    (b, channel, sorted_candidates, target_index) tuples, applying
    the len>=2 / s0-in-candidates filters shared by the loss and the
    accuracy metric (B19: single source for both)."""
    flat = []
    for b, rows in enumerate(compete):
        for s0, cands, plus in rows:
            if len(cands) < 2 or s0 not in cands:
                continue
            sc = sorted(cands)
            flat.append((b, S_START_P if plus else S_START_M,
                         sc, sc.index(s0)))
    return flat


def _compete_logits(tl, flat):
    """Batched [M, K] start-logit matrix for flattened competing
    sets; padded columns (sets shorter than the batch max) are
    filled with -1e9 so they can never win the softmax/argmax."""
    K = max(len(f[2]) for f in flat)
    M = len(flat)
    idx = torch.zeros((M, K), dtype=torch.long)
    mlen = torch.zeros(M, dtype=torch.long)
    for i, (_b, _ch, sc, _t) in enumerate(flat):
        idx[i, :len(sc)] = torch.tensor(sc, dtype=torch.long)
        mlen[i] = len(sc)
    dev = tl.device
    bi = torch.tensor([f[0] for f in flat], dtype=torch.long,
                      device=dev)
    ci = torch.tensor([f[1] for f in flat], dtype=torch.long,
                      device=dev)
    idx = idx.to(dev)
    logits = tl[bi[:, None], ci[:, None], idx]
    pad = (torch.arange(K, device=dev)[None, :]
           >= mlen.to(dev)[:, None])
    return logits.masked_fill(pad, -1e9)


def _orf_start_loss(tl, compete):
    """Unified competing-start cross-entropy (B5, all kingdoms).

    For each annotated start s0 with in-ORF competitor set C (len>=2),
    softmax CE over the channel's start logits restricted to C with
    the target index of s0. One term forces the refiner to read
    Shine-Dalgarno, Kozak context, non-ATG starts, and operon
    boundaries end-to-end instead of memorizing organism-specific
    heuristics.

    B19: batched gather. F.cross_entropy over the [M, K] matrix with
    default mean reduction equals the loop's mean of per-gene CEs;
    -1e9 padding columns contribute ~0 to every softmax denominator.
    """
    flat = _flatten_compete(compete)
    if not flat:
        return tl.sum() * 0.0
    logits = _compete_logits(tl, flat)
    tgt = torch.tensor([f[3] for f in flat], dtype=torch.long,
                       device=tl.device)
    return F.cross_entropy(logits, tgt)


def _phase_loss(tl, y_site, min_intron, max_intron):
    """Donor-acceptor co-firing: for each true donor, the best
    acceptor site inside the legal intron-length window should fire
    jointly (penalizes a lone confident donor with no partner).

    The window direction is strand-aware: a minus-strand donor sits
    at the intron's RIGHT edge (transcript runs right-to-left), so
    its partner acceptor is at SMALLER genomic coords. The v1 loop
    applied the forward window to both strands, so the minus-strand
    term never saw the true acceptor."""
    losses = []
    for don_ch, acc_ch, fwd in ((S_DON_P, S_ACC_P, True),
                                (S_DON_M, S_ACC_M, False)):
        pd = torch.sigmoid(tl[:, don_ch])
        pa = torch.sigmoid(tl[:, acc_ch])
        for b in range(tl.shape[0]):
            for d in (y_site[b, don_ch] > 0.5).nonzero()[:, 0]:
                d = int(d)
                if fwd:
                    lo_w = d + min_intron
                    hi_w = min(d + max_intron + 1, pa.shape[-1])
                else:
                    lo_w = max(0, d - max_intron)
                    hi_w = d - min_intron + 1
                pa_max = pa[b, lo_w:hi_w].max() if hi_w > lo_w \
                    else pa[b, d] * 0.0
                losses.append(1.0 - pd[b, d] * pa_max)
    if not losses:
        return tl.sum() * 0.0
    return torch.stack(losses).mean()


def _site_windows(t, nz, half, oob_fill):
    """Batched +-half bp windows of channel t around labelled sites.

    nz: [N, 3] (batch, channel, pos) nonzero index into the site
    tensor. Returns (windows [N, 2*half+1], in_bounds mask [N,
    2*half+1]) where out-of-bounds positions (chunk edges) are filled
    with oob_fill and flagged False. Scanning order within a window
    is strictly increasing absolute position, matching the looped
    implementation's slice order exactly (B19)."""
    L = t.shape[-1]
    b, ch, p = nz[:, 0], nz[:, 1], nz[:, 2]
    offs = torch.arange(-half, half + 1, device=t.device)
    pos = p[:, None] + offs[None, :]
    inb = (pos >= 0) & (pos < L)
    posc = pos.clamp(0, L - 1)
    win = t[b[:, None], ch[:, None], posc]
    return torch.where(inb, win, torch.full_like(win, oob_fill)), inb


def _peak_loss(tl, y_site, half=6):
    """Local peak-localization CE: at each annotated site, softmax over
    the +-half bp window of that channel's logits with the label
    window's argmax as target. BCE alone grades each base
    independently and is satisfied by a bump anywhere near the site;
    this term requires the channel's local argmax to sit exactly on
    the annotated boundary, which is what the decoder's site-maxima
    scan actually reads.

    B19: batched gather. The loop version truncated windows at chunk
    edges; the batched form pads those positions with -1e9 logits
    (~zero softmax weight) and 0 labels, which is exactly equivalent
    since the labelled site itself is always in bounds. argmax tie
    order is unchanged (both scan low-to-high absolute position)."""
    nz = (y_site > 0.5).nonzero(as_tuple=False)
    if nz.shape[0] == 0:
        return tl.sum() * 0.0
    win, inb = _site_windows(tl, nz, half, -1e9)
    lab, _inb2 = _site_windows(y_site, nz, half, 0.0)
    tgt = lab.argmax(dim=1)
    return F.cross_entropy(win, tgt)


def _peak_acc(tl, y_site, half=6):
    """Fraction of annotated sites whose predicted site-probability
    local argmax (+-half bp) sits on the exact labelled position --
    the decode-time quantity the sharp site loss optimizes.

    B19: batched. The labelled position always sits at window offset
    exactly `half` in the fixed-width gather (it is never out of
    bounds), so hit <=> argmax == half; edge masking is identical to
    the loop's truncated windows."""
    nz = (y_site > 0.5).nonzero(as_tuple=False)
    if nz.shape[0] == 0:
        return 0.0
    win, _inb = _site_windows(torch.sigmoid(tl), nz, half, -1e9)
    return float((win.argmax(dim=1) == half).float().mean())


def _nuc_counts(sl, y_state):
    """(tp, fp, fn) for nucleotide CDS prediction incl. ST_DUAL.

    ST_DUAL counts as CDS on both sides -- antisense-overlapped bases
    must not be scored as non-coding (B2). Padded -100 positions are
    excluded.
    """
    pred = sl.argmax(1)
    cds = (ST_CDS_P, ST_CDS_M, ST_DUAL)
    p = torch.zeros_like(pred, dtype=torch.bool)
    t = torch.zeros_like(y_state, dtype=torch.bool)
    for s in cds:
        p = p | (pred == s)
        t = t | (y_state == s)
    t = t & (y_state != -100)
    p = p & (y_state != -100)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return tp, fp, fn


def _nuc_f1(sl, y_state):
    """Nucleotide CDS F1: predicted CDS+/- vs labelled CDS+/-."""
    tp, fp, fn = _nuc_counts(sl, y_state)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    sn = tp / max(tp + fn, 1)
    sp = tp / max(tp + fp, 1)
    return f1, sn, sp


def _start_compete_acc(tl, compete):
    """Fraction of annotated starts whose start-logit argmax within
    the competing set lands exactly on the annotated position.

    B19: batched. Candidate positions are distinct, so position
    equality (loop form) is index equality against the sorted-candidate
    target index; -1e9 padded columns never win the argmax."""
    flat = _flatten_compete(compete)
    if not flat:
        return 0.0
    logits = _compete_logits(tl, flat)
    tgt = torch.tensor([f[3] for f in flat], dtype=torch.long,
                       device=tl.device)
    return float((logits.argmax(dim=1) == tgt).float().mean())


def _split_items(tr_pairs, val_pairs, val_seqids, val_frac, seed):
    """(train, val) item lists from (item, group) pair lists.

    Selection order: --val-data items are already in val_pairs;
    --val-seqids moves whole base-contig groups out of tr_pairs; if
    nothing named a val set, a random val_frac share of distinct
    groups is held out. A group always moves as a unit so a contig's
    forward and reverse-complement items can never straddle the
    split.
    """
    tr_pairs, val_pairs = list(tr_pairs), list(val_pairs)
    val_seqids = set(val_seqids)
    if val_seqids:
        hit = {g for _it, g in tr_pairs} & val_seqids
        missing = val_seqids - hit
        if missing:
            print(f"warning: --val-seqids not in training pool: "
                  f"{sorted(missing)}", flush=True)
        val_pairs += [(it, g) for it, g in tr_pairs if g in val_seqids]
        tr_pairs = [(it, g) for it, g in tr_pairs
                    if g not in val_seqids]
    if not val_pairs:
        # B2: per-genome deterministic holdout -- never hold out a
        # genome's only contig. Multi-contig genomes hold out the
        # smallest contig covering >=10% of the genome's bases (or the
        # largest when none reaches 10%); single-contig genomes hold
        # out one contiguous 10% span whose position is a deterministic
        # hash of the seqid. Span-holdout items enter BOTH pools with
        # the span annotated at index 9; RefinerChunks filters chunks
        # by val_mode so train/val never share a base.
        by_gid = defaultdict(list)
        for it, g in tr_pairs:
            gid = it[7] if len(it) > 7 else 0
            by_gid[gid].append((it, g))
        out_tr, out_val = [], []
        for gid, pairs in sorted(by_gid.items()):
            contigs = sorted({g for _it, g in pairs})
            total_bp = sum(len(it[0]) for it, g in pairs
                           if not g.endswith("\x00rc"))
            # items come in fwd+rc pairs per contig; measure bp once
            # per contig using the first item seen for it
            seen, bp_of = set(), {}
            for it, g in pairs:
                if g not in seen:
                    seen.add(g)
                    bp_of[g] = len(it[0])
            total_bp = sum(bp_of.values()) or 1
            def _span_holdout(g0):
                # contiguous 10% span at a seqid-deterministic offset
                # inside the middle 80%; crc32 is stable across
                # processes (hash() is salted)
                import zlib
                L = bp_of[g0]
                span = max(int(0.10 * L), 1)
                frac = zlib.crc32((str(gid) + ":" + g0).encode()) / 2**32
                lo = int(0.1 * L)
                hi = max(int(0.9 * L) - span, lo)
                off = lo + int(frac * max(hi - lo, 0))
                off = min(max(off, 0), max(L - span, 0))
                return (off, off + span)

            if len(contigs) > 1:
                big = [c for c in contigs
                       if bp_of[c] >= 0.10 * total_bp]
                # deterministic: smallest qualifying contig, else the
                # largest contig overall
                held = (min(big, key=lambda c: bp_of[c]) if big
                        else max(contigs, key=lambda c: bp_of[c]))
                if bp_of[held] <= 0.20 * total_bp:
                    for it, g in pairs:
                        (out_val if g == held else out_tr).append(it)
                else:
                    # B19: whole-contig holdout is preferred (cleanest
                    # train/val separation) but capped at 20% of the
                    # genome's bases -- for few-large-chromosome
                    # genomes the smallest >=10% contig can be 30-50%
                    # of all training sequence, which both starves
                    # training and inflates val time. Fall back to the
                    # same contiguous-span holdout single-contig
                    # genomes use, keeping the rest of that contig in
                    # training. (20%: small enough to bound the loss,
                    # large enough that ordinary multi-chromosome
                    # genomes still get the cleaner whole-contig path.)
                    vspan = _span_holdout(held)
                    for it, g in pairs:
                        if g == held:
                            it9 = tuple(it) + (vspan,)
                            out_tr.append(it9)
                            out_val.append(it9)
                        else:
                            out_tr.append(it)
            else:
                # single contig: contiguous 10% span holdout
                vspan = _span_holdout(contigs[0])
                for it, g in pairs:
                    it9 = tuple(it) + (vspan,)
                    out_tr.append(it9)
                    out_val.append(it9)
        tr_pairs = [(it, None) for it in out_tr]
        val_pairs = [(it, None) for it in out_val]
    return ([it for it, _g in tr_pairs],
            [it for it, _g in val_pairs])


# ------------------------------------------------------------- main ----

# Genomes whose total bases exceed this are annotated in contig-group
# subprocesses (see _stage1_cache). 20 Mb per group: a 30 Mb part
# passed once then a sibling part OOM'd (rc=-9) on Kaggle, so 30 Mb
# sits right at the kill boundary; lmajor's 33 Mb whole-genome run
# also passed only marginally. ~2x headroom.
STAGE1_SPLIT_BP = 20_000_000


def _stage1_cache(fasta: Path, model, cache_dir: Path, args):
    """ContigResult dict for a fasta: cached .res.pkl else a tracks-only
    annotate run with OMNIPHYL_DUMP_RES.

    The annotate runs in a SUBPROCESS: stage-1 holds the whole genome's
    ContigResults plus multi-GB prediction batches, and Python/glibc do
    not reliably return that memory to the OS. Isolating it per genome
    keeps multi-genome runs from accumulating RSS until the OOM killer
    fires; the parent only ever touches the pickled cache.

    Returns the loaded res dict, or None if stage-1 failed (caller
    skips the genome; main() gates on how many failures to tolerate).

    Genomes over _SPLIT_BP total bases are annotated in contig-group
    subprocesses and merged: Stage-1 keeps every contig's tracks in
    RAM at once, and a ~65 Mb genome (tgondii ME49) was OOM-killed
    (rc=-9) on Kaggle while the ~33 Mb lmajor passed. Each ~30 Mb
    group's peak RSS stays below that bound."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pk = cache_dir / (fasta.stem + ".res.pkl")
    if pk.exists():
        with open(pk, "rb") as fh:
            return pickle.load(fh)
    if model is None:
        sys.exit(f"no Stage-1 cache {pk} and no --model given")

    # partition contigs into ~30 Mb groups (record_id is the first
    # header token, matching the GFF seqid either way)
    groups, cur, cur_bp = [], [], 0
    for cid, s, _cov in iter_sequences(fasta):
        if cur and cur_bp + len(s) > STAGE1_SPLIT_BP:
            groups.append(cur)
            cur, cur_bp = [], 0
        cur.append((cid, s))
        cur_bp += len(s)
    if cur:
        groups.append(cur)

    merged = {"results": [], "contig_seqs": {}, "stops": None,
              "gcode": 1}
    for gi, grp in enumerate(groups):
        if len(groups) == 1:
            fa_g, pk_g = fasta, pk
        else:
            fa_g = cache_dir / f"{fasta.stem}._p{gi}.fasta"
            pk_g = cache_dir / f"{fasta.stem}._p{gi}.res.pkl"
            if not pk_g.exists():
                with open(fa_g, "w") as out:
                    for cid, s in grp:
                        out.write(f">{cid}\n" + "\n".join(
                            s[i:i + 60]
                            for i in range(0, len(s), 60)) + "\n")
        if not pk_g.exists():
            spec = json.dumps({
                "model_path": str(model), "fasta_path": str(fa_g),
                "out_prefix": str(cache_dir / fa_g.stem),
                "window": args.window, "stride": args.stride,
                "bin_width": args.bin_width,
                "batch_size": args.stage1_batch,
                "device": args.device,
                "tracks_only": True, "verbose": False})
            print(f"{fa_g.name}: stage-1 annotate (subprocess)",
                  flush=True)
            r = subprocess.run(
                [sys.executable, "-c",
                 "import sys, json\n"
                 "from pathlib import Path\n"
                 "from omniphyl.annotate import run_annotate\n"
                 "kw = json.loads(sys.argv[1])\n"
                 "kw['out_prefix'] = Path(kw['out_prefix'])\n"
                 "run_annotate(**kw)\n",
                 spec],
                env={**os.environ, "OMNIPHYL_DUMP_RES": "1",
                     # child needs the repo's src on path; sys.path
                     # edits in this process don't propagate to
                     # subprocesses
                     "PYTHONPATH": str(ROOT / "src") + os.pathsep
                     + os.environ.get("PYTHONPATH", "")})
            if r.returncode != 0 or not pk_g.exists():
                print(f"{fa_g.name}: stage-1 FAILED "
                      f"rc={r.returncode} -- skipping this genome",
                      flush=True)
                return None
        with open(pk_g, "rb") as fh:
            part = pickle.load(fh)
        merged["results"] += part["results"]
        merged["contig_seqs"].update(part["contig_seqs"])
        if merged["stops"] is None:
            merged["stops"] = part.get("stops")
            merged["gcode"] = part.get("gcode", 1)
    if len(groups) > 1:
        with open(pk, "wb") as fh:
            pickle.dump(merged, fh)
        for gi in range(len(groups)):
            for suf in (".fasta", ".res.pkl"):
                p = cache_dir / f"{fasta.stem}._p{gi}{suf}"
                if p.exists():
                    p.unlink()
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs=2, action="append", required=True,
                    metavar=("FASTA", "GFF3"),
                    help="(genome fasta, CDS gff3) pair; repeatable")
    ap.add_argument("--val-data", nargs=2, action="append", default=[],
                    metavar=("FASTA", "GFF3"),
                    help="(genome fasta, CDS gff3) pair reserved entirely "
                         "for validation; repeatable. When given, no "
                         "--data contigs are held out unless "
                         "--val-seqids also names some")
    ap.add_argument("--val-seqids", nargs="+", default=[],
                    help="base contig seqids from --data to hold out for "
                         "validation (both strands move together); "
                         "overrides --val-frac for those contigs")
    ap.add_argument("--model", default=None,
                    help="Stage-1 ckpt to run/freeze for features")
    ap.add_argument("--res-pkl", type=Path, default=None,
                    help="cached res.pkl for the FIRST --data pair")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="Stage-1 feature cache (.res.pkl per fasta)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bundle-model", type=Path, default=None,
                    help="Stage-1 ckpt to bundle the refiner into")
    ap.add_argument("--bundle-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4,
                    help="DataLoader workers for chunk feature build")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="fraction of contigs held out (>=1 contig)")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--bin-width", type=int, default=0)
    ap.add_argument("--stage1-batch", type=int, default=256)
    ap.add_argument("--evidence-weight", type=float, default=0.25)
    ap.add_argument("--cond-mode", choices=COND_MODES, default="full",
                    help="which cond dims FiLM sees: full (21 dims), "
                         "reduced (drop GC + rank-conf/depth/OOD leak "
                         "dims), none (no contig conditioning), "
                         "regularize (full + train-time dropout/jitter)")
    # DEPRECATED no-op: CDS-stratified DistributedWeightedSampler is
    # unconditional since v3; flag retained so existing slurm
    # invocations keep parsing.
    ap.add_argument("--balance-genomes", action="store_true",
                    help="DEPRECATED no-op: CDS-stratified weighted "
                         "sampling is unconditional since v3")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"],
                    default="bf16",
                    help="mixed precision autocast dtype (fp16 also "
                         "enables GradScaler; bf16 needs no scaler)")
    ap.add_argument("--arch-config", type=Path, default=None,
                    help="locked arch JSON (e.g. docs/tol-arch-locked.json) "
                         "or a flat JSON of OmniPhylRefiner geometry "
                         "overrides (hidden, dilations, rnn_pool, "
                         "tfm_pool, tfm_layers, nhead, n_phase, chunk, "
                         "chunk_stride); a 'stage2_refiner' block is "
                         "used when present; merged over the v2 defaults. "
                         "cond_mode in the block becomes the --cond-mode "
                         "default (explicit flag still wins)")
    ap.add_argument("--v1-arch", action="store_true",
                    help="train the original v1 graph (6 blocks "
                         "d<=32, 4x BiGRU, 8192 chunks, no tfm/phase)")
    ap.add_argument("--resume", type=Path, default=None,
                    help="resume-ckpt .pt (model+opt+scaler+epoch)")
    ap.add_argument("--resume-auto", action="store_true",
                    help="resume from <out>.resume.pt if present")
    # --arch-config may carry a stage2_refiner block (locked contract) or
    # be a flat geometry override; resolve it and the cond_mode default
    # BEFORE parse_args so an explicit --cond-mode still wins.
    pre_args, _ = ap.parse_known_args()
    arch_cfg_blk = {}
    if pre_args.arch_config:
        _j = json.loads(pre_args.arch_config.read_text())
        arch_cfg_blk = _j.get("stage2_refiner", _j)
        if "cond_mode" in arch_cfg_blk:
            ap.set_defaults(cond_mode=arch_cfg_blk["cond_mode"])
    args = ap.parse_args()

    # ------------------------------------------------------------- ddp ---
    rank, world, local = 0, 1, 0
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group("nccl" if torch.cuda.is_available()
                                else "gloo")
    is_main = rank == 0

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if world > 1 and dev == "cuda":
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    else:
        device = dev
    torch.manual_seed(args.seed)
    amp_dtype = {"fp16": torch.float16,
                 "bf16": torch.bfloat16}.get(args.amp)

    # v2 geometry defaults; --v1-arch reproduces the original graph
    arch = ({"hidden": 96,
             "dilations": [1, 2, 4, 8, 16, 32],
             "rnn_pool": 4, "tfm_pool": 64, "tfm_layers": 0,
             "nhead": 4, "n_phase": 0,
             "chunk": V1_CHUNK, "chunk_stride": V1_CHUNK_STRIDE}
            if args.v1_arch else
            {"hidden": 96,
             "dilations": [1, 2, 4, 8, 16, 32, 64, 128],
             "rnn_pool": 8, "tfm_pool": 64, "tfm_layers": 2,
             "nhead": 4, "n_phase": N_PHASE,
             "chunk": CHUNK, "chunk_stride": CHUNK_STRIDE})
    if arch_cfg_blk:
        arch.update(arch_cfg_blk)
    chunk = int(arch["chunk"])
    chunk_stride = int(arch["chunk_stride"])

    # ---- items per data pair -----------------------------------------
    # Each entry: (item, group) where group is the base contig seqid --
    # a contig and its _rc partner share a group so a grouped split
    # can't leak the opposite strand across the train/val boundary.
    tr_pairs, val_pairs, failed = [], [], []

    def _load_pair(pi, fa_s, gff_s, is_val, gid=None):
        if gid is None:
            gid = pi + (1000 if is_val else 0)
        fasta, gff = Path(fa_s), Path(gff_s)
        if pi == 0 and args.res_pkl and not is_val:
            with open(args.res_pkl, "rb") as fh:
                res_pkl = pickle.load(fh)
        else:
            if args.model is None:
                sys.exit(f"{fasta}: no Stage-1 features -- pass "
                         "--model to run stage-1 or --res-pkl to load "
                         "a cache")
            cache = args.cache_dir or args.out.parent / "refiner_cache"
            res_pkl = _stage1_cache(fasta, args.model, cache, args)
            if res_pkl is None:
                return None
        gff_d = parse_training_gff(str(gff))
        gcode = res_pkl.get("gcode", 1)
        labels = {}
        for sid, d in gff_d.items():
            keep = canonical_txs(d["cds"], d["tx2gene"], d["mane"])
            rows = [(tx, rec["strand"], iv)
                    for tx, rec in d["cds"].items() if tx in keep
                    for iv in rec["ivs"]]
            labels[sid] = {"rows": rows, "rna": d["rna"]}
        items, groups = _make_items(res_pkl, labels, gcode,
                                    w_ev=args.evidence_weight,
                                    cond_mode=args.cond_mode, gid=gid)
        if is_main:
            print(f"{fasta.name}: {len(items)} contig items "
                  f"({'val' if is_val else 'train-pool'})", flush=True)
        return list(zip(items, groups))

    for pi, (fa_s, gff_s) in enumerate(args.data):
        pairs = _load_pair(pi, fa_s, gff_s, is_val=False)
        if pairs is None:
            failed.append(fa_s)
        else:
            tr_pairs += pairs
    for pi, (fa_s, gff_s) in enumerate(args.val_data):
        pairs = _load_pair(pi, fa_s, gff_s, is_val=True)
        if pairs is None:
            failed.append(fa_s)
        else:
            val_pairs += pairs
    if len(failed) > 1:
        sys.exit(f"{len(failed)} genomes failed stage-1 {failed} -- "
                 "more than 1 allowed; successful caches are on disk, "
                 "rerun to retry only the failures")
    if failed:
        print(f"WARNING: training without failed genome(s): "
              f"{[Path(f).name for f in failed]}", flush=True)
    if not tr_pairs:
        sys.exit("no labelled contigs (check seqid match fasta<->gff3)")

    # contig-group split: no chunk shares a base contig across
    # val/train, and a contig's forward+rc items always stay together
    trn_items, val_items = _split_items(
        tr_pairs, val_pairs, args.val_seqids, args.val_frac,
        args.seed)
    trn_ds = RefinerChunks(trn_items, args.evidence_weight,
                           seed=args.seed,
                           cond_aug=(args.cond_mode == "regularize"),
                           chunk=chunk, chunk_stride=chunk_stride)
    trn_kw = dict(batch_size=args.batch_size,
                  num_workers=args.num_workers,
                  pin_memory=(dev == "cuda"),
                  collate_fn=_chunk_collate)
    # B1: CDS-stratified per-genome sampling. Every genome contributes
    # equal total weight regardless of assembly size; within a genome
    # the weight splits 0.60 cds / 0.20 intron_only / 0.20 intergenic
    # (renormalized over present strata -- prokaryotes have no
    # intron_only stratum so they get 0.75/0.25). Eliminates both the
    # genome-size imbalance and the ~90% pure-intergenic waste on
    # large eukaryotes while retaining negative supervision.
    from collections import Counter
    strat_w = {"cds": 0.60, "intron_only": 0.20, "intergenic": 0.20}
    cells = Counter(zip(trn_ds.chunk_gid, trn_ds.chunk_stratum))
    genomes = sorted(set(trn_ds.chunk_gid))
    per_cell = {}
    for g in genomes:
        present = [s for s in strat_w if (g, s) in cells]
        tot = sum(strat_w[s] for s in present)
        for s in present:
            per_cell[(g, s)] = strat_w[s] / tot / cells[(g, s)]
    weights = torch.tensor(
        [per_cell[(g, s)] / len(genomes)
         for g, s in zip(trn_ds.chunk_gid, trn_ds.chunk_stratum)],
        dtype=torch.double)
    trn_sampler = DistributedWeightedSampler(
        weights, num_replicas=world, rank=rank, seed=args.seed)
    trn = DataLoader(trn_ds, sampler=trn_sampler, **trn_kw)
    val_ds = RefinerChunks(val_items, args.evidence_weight,
                           p_no_ev=0.0, seed=args.seed,
                           chunk=chunk,
                           chunk_stride=chunk_stride,
                           p_drop_s1=0.0, val_mode=True)
    # B19: shard val across ranks (each rank used to evaluate the
    # ENTIRE val set redundantly) and feed it with the same worker
    # count as training (it previously ran num_workers=0, so the
    # python-side chunk building of ~20k val chunks was fully
    # serialized inside every epoch). The strided order is
    # deterministic and epoch-invariant -- val metrics are reduced
    # across ranks below, so checkpoint selection sees exactly the
    # full val set as before.
    val_sampler = (RankShardSampler(len(val_ds), world, rank)
                   if world > 1 else None)
    val = DataLoader(val_ds,
                     batch_size=args.batch_size,
                     sampler=val_sampler,
                     num_workers=args.num_workers,
                     pin_memory=(dev == "cuda"),
                     collate_fn=_chunk_collate)
    vperm = (val_sampler.idxs if val_sampler is not None
             else list(range(len(val_ds))))
    if is_main:
        print(f"chunks: {len(trn.dataset)} train / "
              f"{len(val.dataset)} val "
              f"({len(trn_items)} / {len(val_items)} contigs) "
              f"arch={arch}", flush=True)

    refiner = OmniPhylRefiner(**{
        k: arch[k] for k in ("hidden", "dilations", "rnn_pool",
                             "tfm_pool", "tfm_layers", "nhead",
                             "n_phase", "tfm_pos_enc")
        if k in arch}).to(device)
    refiner.cond_mode = args.cond_mode
    refiner.chunk, refiner.chunk_stride = chunk, chunk_stride
    if world > 1:
        refiner = DistributedDataParallel(
            refiner, device_ids=[local] if dev == "cuda" else None)
    raw = refiner.module if world > 1 else refiner
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr,
                            weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(
        enabled=(amp_dtype == torch.float16))
    actx = (lambda: torch.autocast(
        device_type="cuda" if dev == "cuda" else "cpu",
        dtype=amp_dtype, enabled=amp_dtype is not None))

    best_f1, best_sd, start_ep = -1.0, None, 0
    resume_pt = args.out.parent / (args.out.stem + ".resume.pt")
    rp = args.resume or (resume_pt if args.resume_auto
                         and resume_pt.exists() else None)
    if rp is not None:
        ck_r = torch.load(rp, map_location="cpu", weights_only=False)
        raw.load_state_dict(ck_r["model"])
        opt.load_state_dict(ck_r["opt"])
        scaler.load_state_dict(ck_r["scaler"])
        start_ep = int(ck_r["epoch"])
        best_f1 = float(ck_r.get("best_f1", -1.0))
        best_sd = ck_r.get("best_sd")
        if is_main:
            print(f"resumed {rp} at epoch {start_ep} "
                  f"(best nucF1 {best_f1:.3f})", flush=True)

    # B7: 1-epoch linear warmup then cosine decay to ~0 over the
    # remaining epochs; step per-batch.
    steps_per_ep = max(1, len(trn))
    warmup_steps = steps_per_ep
    total_steps = steps_per_ep * max(1, args.epochs)

    def _lr_at(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    for ep in range(start_ep, args.epochs):
        if world > 1:
            trn_sampler.set_epoch(ep)
        trn_ds.set_epoch(ep)
        refiner.train()
        tot, nb = 0.0, 0
        for x, cond, y_state, y_site, y_phase, pairs, compete in trn:
            x, cond = x.to(device), cond.to(device)
            y_state, y_site = y_state.to(device), y_site.to(device)
            y_phase = y_phase.to(device)
            opt.zero_grad()
            with actx():
                sl, tl, pl = refiner(x, cond)
                loss = refiner_loss(sl, tl, pl, y_state, y_site,
                                    y_phase, pairs=pairs,
                                    compete=compete)
            scaler.scale(loss).backward()
            # B7: warmup+cosine LR + grad clipping against the rare
            # exploding batch (site losses are spiky on sparse chunks)
            lr_scale = _lr_at(ep * steps_per_ep + nb)
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_scale
            if amp_dtype == torch.float16:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
        refiner.eval()
        # B2: per-genome accumulated TP/FP/FN -> macro-averaged nucF1,
        # so a giant L. major val contig can't dominate the checkpoint
        # selection metric.
        # B19: batch bi covers this rank's shard positions
        # vperm[bi*bs, (bi+1)*bs); per-rank accumulators are merged
        # across ranks after the pass so every rank computes the same
        # selection metric bit-for-bit (gathered lists are in rank
        # order everywhere).
        vloss, pacc, cacc = [], [], []
        per_gid = defaultdict(lambda: [0, 0, 0])  # gid -> [tp, fp, fn]
        val_gids = val.dataset.chunk_gid
        bs = args.batch_size
        with torch.no_grad():
            for bi, (x, cond, y_state, y_site, y_phase, pairs, compete) \
                    in enumerate(val):
                x, cond = x.to(device), cond.to(device)
                y_state, y_site = y_state.to(device), y_site.to(device)
                y_phase = y_phase.to(device)
                with actx():
                    sl, tl, pl = refiner(x, cond)
                    vloss.append(float(refiner_loss(
                        sl, tl, pl, y_state, y_site, y_phase,
                        pairs=pairs, compete=compete)))
                    # B19: metrics stay on-device -- the vectorized
                    # forms no longer need the per-batch 17 MB
                    # float().cpu() round-trips of the loop versions
                    pacc.append(_peak_acc(tl, y_site))
                    cacc.append(_start_compete_acc(tl, compete))
                slc, ysc = sl.float().cpu(), y_state.cpu()
                for j in range(slc.shape[0]):
                    g = val_gids[vperm[bi * bs + j]]
                    tp, fp, fn = _nuc_counts(
                        slc[j:j + 1], ysc[j:j + 1])
                    acc = per_gid[g]
                    acc[0] += tp
                    acc[1] += fp
                    acc[2] += fn
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(
                gathered,
                (dict(per_gid), sum(vloss), len(vloss),
                 sum(pacc), len(pacc), sum(cacc), len(cacc)))
        else:
            gathered = [(dict(per_gid), sum(vloss), len(vloss),
                         sum(pacc), len(pacc),
                         sum(cacc), len(cacc))]
        per_gid = defaultdict(lambda: [0, 0, 0])
        vl_sum = vl_n = pk_sum = pk_n = ck_sum = ck_n = 0.0
        for gid_d, vs, vn, ps, pn, cs, cn in gathered:
            for g, c in gid_d.items():
                acc = per_gid[g]
                acc[0] += c[0]
                acc[1] += c[1]
                acc[2] += c[2]
            vl_sum += vs; vl_n += vn
            pk_sum += ps; pk_n += pn
            ck_sum += cs; ck_n += cn
        f1_per = [2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
                  for c in per_gid.values()]
        f1 = float(np.mean(f1_per)) if f1_per else 0.0
        sn = sp = 0.0  # per-genome sn/sp folded into the macro F1
        pk = pk_sum / max(pk_n, 1)
        ck_acc = ck_sum / max(ck_n, 1)
        vloss_mean = vl_sum / max(vl_n, 1)
        # B2: checkpoint selection balances structure (nucF1) with
        # exact start placement -- the prokaryotic-start failure mode
        # nucF1 alone is blind to
        sel = 0.5 * f1 + 0.5 * ck_acc
        if is_main:
            print(f"ep {ep + 1}: train {tot / max(nb, 1):.4f} "
                  f"val {vloss_mean:.4f} nucF1 {f1:.3f} "
                  f"peakAcc {pk:.3f} compAcc {ck_acc:.3f} "
                  f"sel {sel:.3f}",
                  flush=True)
        if sel > best_f1:
            best_f1, best_sd = sel, {k: v.detach().cpu().clone()
                                     for k, v in
                                     raw.state_dict().items()}
        if is_main:
            torch.save({"model": raw.state_dict(),
                        "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": ep + 1, "best_f1": best_f1,
                        "best_sd": best_sd, "arch": arch},
                       resume_pt)
        if world > 1:
            dist.barrier()
    if not is_main:
        dist.destroy_process_group()
        return
    if best_sd is not None:
        raw.load_state_dict(best_sd)
    # decoder calibration constants travel with the checkpoint (v3):
    # the decoder reads them instead of the v2-hardcoded module
    # constants, so training/decode can never drift apart again
    raw.train_site_pos_weight = SITE_POS_WEIGHT
    raw.train_state_w = [float(w) for w in STATE_W]
    save_refiner(raw, args.out,
                 extra={"nuc_f1": best_f1, "epochs": args.epochs,
                        "cond_mode": args.cond_mode,
                        "balance_genomes": args.balance_genomes,
                        "arch": arch,
                        "data": [f"{a} {b}" for a, b in args.data]})
    print(f"wrote {args.out} (val nucF1 {best_f1:.3f})")

    if args.bundle_model:
        if not args.bundle_out:
            sys.exit("--bundle-out required with --bundle-model")
        ck = torch.load(args.bundle_model, map_location="cpu",
                        weights_only=False)
        ck["refiner"] = {
            "format": "omniphyl-refiner-v2",
            "model": {k: v.detach().cpu().float()
                      for k, v in raw.state_dict().items()},
            "config": refiner_config(raw)}
        torch.save(ck, args.bundle_out)
        print(f"bundled -> {args.bundle_out}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
