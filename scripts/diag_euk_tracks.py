#!/usr/bin/env python3
"""Phase 0A: large-eukaryote track & intron-skip forensics.

Answers, per panel contig (chicken / rice / pvivax control / ...):

  1. Is Stage-1 `p_coding` signal absent or merely prior-shifted?
     -> per-base PR-AUC vs reference CDS union, threshold sweep,
        exon recall binned by exon length.
  2. Does the Refiner state head add or subtract signal?
     -> base-level sn/sp/f1 + PR-AUC of raw vs unweighted p_cds,
        FP attribution (intron / ncRNA-TE-pseudogene / low-complexity /
        clean intergenic), FN attribution by exon length and flanking
        intron length, and a zero-Stage-1 probe (input channels 5..19
        zeroed) measuring whether Stage-1 tracks help or hurt.
  3. Are site heads saturated / candidates inflated?
     -> quantiles of p_site and raw blended logits at true sites,
        active-region canonical motifs, and intergenic canonical
        motifs; candidate-to-true ratios.
  4. What did the decoder actually do at each missed true intron?
     -> structural dissection classes, raw-vs-unweighted sign flips
        of the intron score, intron-length bins.

Usage:
  python scripts/diag_euk_tracks.py --ckpt refiner.pt \
      --panel chicken,res.pkl,ref.gff[,contig] [--panel ...] \
      --out diag_euk.json [--device cpu] [--no-decode]

`--no-decode` skips the (CPU-expensive) Viterbi decode; sections that
need decoded genes (dissection classes, extra-gene FP overlap) are
then omitted but all track-level measurements still run.
"""
import argparse
import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_genes import parse_cds  # noqa: E402
from eval_refiner_panel import (_pick_contig, _nuc_exon_f1,  # noqa: E402
                                _true_introns, _gene_exons)
from omniphyl.annotate import (_gcode_stops, _scan_codon_counts,  # noqa: E402
                               infer_gcode, STARTS)
from omniphyl.encode import GCODE_STARTS  # noqa: E402
from omniphyl.refiner import (load_refiner, refiner_tracks,  # noqa: E402
                              decode_with_refiner, _unweight_state,
                              _interp_track, _coding_track,
                              ST_INT_P, ST_INT_M, ST_CDS_P, ST_CDS_M,
                              ST_DUAL, S_START_P, S_START_M,
                              S_DON_P, S_ACC_P, S_DON_M, S_ACC_M)


# ------------------------------------------------ pure helpers (testable)

def pr_curve(scores: np.ndarray, truth: np.ndarray):
    """(recall, precision) arrays sorted by descending score.

    sklearn-free: sorts once, groups tied scores so the curve is exact
    rather than interpolated. Returns arrays ending at recall=1."""
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    t_sorted = truth[order].astype(np.int64)
    # positions where score changes -> aggregate ties
    change = np.flatnonzero(np.diff(s_sorted) != 0)
    ends = np.concatenate([change, [len(s_sorted) - 1]])
    starts = np.concatenate([[0], change + 1])
    tp_cum = np.cumsum(t_sorted)
    tp = tp_cum[ends]
    fp = (ends + 1) - tp
    npos = int(truth.sum())
    if npos == 0:
        return np.array([0.0]), np.array([1.0])
    rec = tp / npos
    prec = tp / np.maximum(tp + fp, 1)
    return rec, prec


def pr_auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """Trapezoidal area under the precision-recall curve."""
    rec, prec = pr_curve(scores, truth)
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    return float(np.trapezoid(prec, rec))


def threshold_sweep(scores, truth, thresholds):
    """sn/sp/f1 at each threshold (positive = score >= t)."""
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    npos = int(truth.sum())
    out = {}
    for t in thresholds:
        pred = scores >= t
        tp = int((pred & truth).sum())
        out[str(t)] = {
            "sn": round(tp / max(npos, 1), 4),
            "sp": round(tp / max(int(pred.sum()), 1), 4),
            "f1": round(2 * tp / max(int(pred.sum()) + npos, 1), 4)}
    return out


def state_truth(rows, L):
    """Per-base boolean arrays for the four annotated state classes.

    rows: [(txid, strand, (s, e))] CDS rows on one contig. Introns are
    the gaps between consecutive exons of a transcript. CDS wins over
    intron on overlaps (another transcript's intron may span a CDS).
    """
    cds_p = np.zeros(L, dtype=bool)
    cds_m = np.zeros(L, dtype=bool)
    int_p = np.zeros(L, dtype=bool)
    int_m = np.zeros(L, dtype=bool)
    txs = {}
    for txid, strand, (s, e) in rows:
        txs.setdefault((txid, strand), []).append((s, e))
    for (_txid, strand), ex in txs.items():
        ex = sorted(ex)
        tgt_c = cds_p if strand == "+" else cds_m
        tgt_i = int_p if strand == "+" else int_m
        for s, e in ex:
            tgt_c[max(0, s):min(L, e)] = True
        for i in range(len(ex) - 1):
            d, a = ex[i][1], ex[i + 1][0]
            if a > d:
                tgt_i[max(0, d):min(L, a)] = True
    # CDS wins over intron where they overlap (alt isoforms / nested genes)
    int_p &= ~cds_p & ~cds_m
    int_m &= ~cds_p & ~cds_m
    return {"cds_p": cds_p, "cds_m": cds_m,
            "int_p": int_p, "int_m": int_m}


def kmer_entropy(seq: str, k: int = 3) -> float:
    """Normalized Shannon entropy [0,1] of the k-mer distribution."""
    if len(seq) < k:
        return 0.0
    cnt = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
    n = sum(cnt.values())
    h = -sum((c / n) * np.log2(c / n) for c in cnt.values())
    return float(h / (2 * k))  # max entropy for alphabet size 4 is 2k bits


def low_complexity_mask(seq: str, win: int = 120, k: int = 3,
                        ent_frac: float = 0.6) -> np.ndarray:
    """Per-base bool: local window k-mer entropy below ent_frac of max.

    ent_frac=0.6 catches homopolymers / dinucleotide tandems / simple
    repeats while passing typical coding sequence (~0.85-1.0).
    Vectorized: non-overlapping windows, 3-mers encoded as base-4
    digits and binned with bincount (python Counter-per-window is far
    too slow on chromosome-scale contigs). Windows containing any
    non-ACGT base are never low-complexity."""
    L = len(seq)
    out = np.zeros(L, dtype=bool)
    dig = np.full(L, -1, dtype=np.int8)
    for i, ch in enumerate("ACGT"):
        dig[np.frombuffer(seq.upper().encode("ascii"),
                          dtype=np.uint8) == ord(ch)] = i
    valid = (dig >= 0)
    v3 = valid[:-2] & valid[1:-1] & valid[2:]
    code = (dig[:-2].astype(np.int16) * 16 + dig[1:-1] * 4
            + dig[2:]).astype(np.int16)
    nkm = win - k + 1
    maxent = 2 * k
    for st in range(0, L - win + 1, win):
        seg_ok = v3[st:st + nkm]
        if seg_ok.sum() < nkm * 0.8:
            continue  # too many ambiguous bases; skip
        cnt = np.bincount(code[st:st + nkm][seg_ok], minlength=64)
        p = cnt / cnt.sum()
        h = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
        if h / maxent < ent_frac:
            out[st:st + win] = True
    return out


NONCDS_FEATURES = ("pseudogene", "transposable_element", "ncRNA",
                   "lncRNA", "miRNA", "snRNA", "snoRNA", "rRNA", "tRNA",
                   "misc_RNA", "antisense_RNA")


def parse_noncds_features(gff_path: str, contig: str) -> dict:
    """{feature_type: [(s, e)]} 0-based half-open, one contig."""
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    out = {}
    with opener(gff_path, "rt") as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            f = ln.rstrip("\n").split("\t")
            if len(f) < 5 or f[0] != contig:
                continue
            if f[2] in NONCDS_FEATURES or "pseudogene" in f[8].lower():
                key = f[2] if f[2] in NONCDS_FEATURES else "pseudogene"
                out.setdefault(key, []).append((int(f[3]) - 1, int(f[4])))
    return out


def fp_attribution(fp_mask: np.ndarray, truth: dict, feats: dict,
                   lowc: np.ndarray, dist_bp: int = 1000) -> dict:
    """Fraction of FP bases overlapping each attribution category.

    Categories are not mutually exclusive except `clean_intergenic`,
    which requires >dist_bp from any annotated CDS/intron/feature and
    not low-complexity."""
    n = int(fp_mask.sum())
    if n == 0:
        return {"n_fp": 0}
    out = {"n_fp": n}
    intr = truth["int_p"] | truth["int_m"]
    out["frac_in_intron"] = round(float((fp_mask & intr).sum()) / n, 4)
    feat_mask = np.zeros_like(fp_mask)
    for ivs in feats.values():
        for s, e in ivs:
            feat_mask[s:e] = True
    out["frac_in_noncds_feature"] = round(
        float((fp_mask & feat_mask).sum()) / n, 4)
    out["frac_low_complexity"] = round(float((fp_mask & lowc).sum()) / n, 4)
    cds_any = truth["cds_p"] | truth["cds_m"]
    near = np.zeros_like(fp_mask)
    anyfeat = cds_any | intr | feat_mask
    idx = np.flatnonzero(anyfeat)
    if len(idx):
        for x in idx:
            near[max(0, x - dist_bp):x + dist_bp + 1] = True
    clean = fp_mask & ~near & ~lowc
    out["frac_clean_intergenic"] = round(float(clean.sum()) / n, 4)
    return out


def dissect_intron(d: int, a: int, genes: list) -> str:
    """Classify what decoded genes did over true intron span [d, a).

    Priority order matters: a predicted intron sharing exactly one
    boundary is alternative splicing evidence; full CDS coverage means
    intron retention; a gene boundary pair inside the span is a split;
    no overlapping prediction at all means the host gene was missed.
    """
    span_len = max(a - d, 1)
    pred_intr = [(g, iv) for g in genes for iv in g.get("introns", [])]
    for _g, (pd, pa) in pred_intr:
        if abs(pd - d) <= 12 and abs(pa - a) > 12:
            return "alt_splice_shared_don"
        if abs(pa - a) <= 12 and abs(pd - d) > 12:
            return "alt_splice_shared_acc"
    for _g, (pd, pa) in pred_intr:
        if pd <= d and pa >= a:
            return "spanning_intron"
    ov_genes = []
    for g in genes:
        exs = _gene_exons(g)
        ov = sum(max(0, min(e, a) - max(s, d)) for s, e in exs)
        if ov > 0 or any(s < a and e > d for s, e in
                         [(g["start"], g["end"])]):
            ov_genes.append((g, ov))
    if not ov_genes:
        return "whole_gene_missed"
    cds_cov = sum(ov for _g, ov in ov_genes) / span_len
    if cds_cov >= 0.6:
        return "retained_as_cds"
    # split: no single predicted gene's full span crosses both boundaries
    crosses = any(g["start"] < d and g["end"] > a for g, _ov in ov_genes)
    if not crosses:
        return "gene_split_here"
    return "other_overlap"


def quantiles(vals, qs=(50, 90, 99)) -> dict:
    """{q50: .., q90: .., q99: ..} rounded percentiles."""
    v = np.asarray(list(vals), dtype=np.float64)
    if len(v) == 0:
        return {}
    p = np.percentile(v, qs)
    return {f"q{q}": round(float(x), 3) for q, x in zip(qs, p)}


# --------------------------------------------- per-contig measurements

def _perbase_coding(res, L):
    """Stage-1 per-base coding track exactly as the refiner sees it
    (bin-level `_coding_track` interpolated like input channel 5)."""
    trk = _coding_track(res)[:, None]
    return _interp_track(trk, 0, L, res.bin_width)[:, 0]


def _exon_rows(rows):
    """[(strand, s, e)] unique exon intervals from CDS rows."""
    return sorted({(st, s, e) for _tx, st, (s, e) in rows})


def _exon_flank_intron_len(rows):
    """{(strand, s, e): min flanking intron length (inf for terminal)}."""
    txs = {}
    for txid, strand, (s, e) in rows:
        txs.setdefault((txid, strand), []).append((s, e))
    out = {}
    for (_t, strand), ex in txs.items():
        ex = sorted(ex)
        for i, (s, e) in enumerate(ex):
            ups = s - ex[i - 1][1] if i > 0 else None
            dns = ex[i + 1][0] - e if i < len(ex) - 1 else None
            cand = [x for x in (ups, dns) if x]
            key = (strand, s, e)
            val = min(cand) if cand else 1 << 60
            out[key] = min(out.get(key, 1 << 60), val)
    return out


def _binned(items, keyfn, bins):
    """{label: [n, sum_val]} aggregation of (key, val) items into bins."""
    out = {}
    for key, val in items:
        x = keyfn(key)
        for lo, hi in bins:
            if lo <= x < (hi if hi is not None else 1 << 60):
                lab = f"{lo}_{hi if hi is not None else 'inf'}"
                n, s = out.get(lab, (0, 0.0))
                out[lab] = (n + 1, s + val)
                break
    return {k: {"n": n, "mean": round(s / max(n, 1), 4)}
            for k, (n, s) in sorted(out.items())}


def stage1_section(res, rows, L):
    """Section 1: Stage-1 p_coding PR-AUC, threshold sweep, exon recall."""
    pc = _perbase_coding(res, L)
    truth = state_truth(rows, L)
    cds_any = truth["cds_p"] | truth["cds_m"]
    thr = (0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95)
    exons = _exon_rows(rows)
    hit = pc >= 0.5
    rec_items = []
    for strand, s, e in exons:
        if e > L:
            continue
        cov = float(hit[s:e].mean()) if e > s else 0.0
        rec_items.append(((strand, s, e), cov))
    by_len = _binned(rec_items, lambda k: k[2] - k[1],
                     ((0, 60), (60, 150), (150, 400), (400, None)))
    # recall = fraction of exons with >=50% coverage, not mean coverage
    rec_len = {}
    for lab, st in by_len.items():
        sub = [v for (k, v) in rec_items
               if _len_bin(k[2] - k[1]) == lab]
        rec_len[lab] = {
            "n": st["n"],
            "mean_cov": st["mean"],
            "recall_cov50": round(float(np.mean([v >= 0.5 for v in sub]))
                                  if sub else 0.0, 4)}
    return {"pr_auc": round(pr_auc(pc, cds_any), 4),
            "coding_base_frac": round(float(cds_any.mean()), 4),
            "threshold_sweep": threshold_sweep(pc, cds_any, thr),
            "exon_recall_by_len": rec_len}


def _len_bin(x):
    for lo, hi in ((0, 60), (60, 150), (150, 400), (400, None)):
        if lo <= x < (hi if hi is not None else 1 << 60):
            return f"{lo}_{hi if hi is not None else 'inf'}"
    return "other"


def state_section(p_state, rows, L, feats, lowc):
    """Section 2 (track part): state-head decomposition + attribution."""
    truth = state_truth(rows, L)
    cds_any = truth["cds_p"] | truth["cds_m"]
    out = {}
    pcs = {}
    for tag, ps in (("raw", p_state), ("unweighted", _unweight_state(p_state))):
        p_cds = ps[:, ST_CDS_P] + ps[:, ST_CDS_M] + ps[:, ST_DUAL]
        pcs[tag] = p_cds
        pred = p_cds >= 0.5
        tp = int((pred & cds_any).sum())
        npos = int(cds_any.sum())
        out[tag] = {
            "sn": round(tp / max(npos, 1), 4),
            "sp": round(tp / max(int(pred.sum()), 1), 4),
            "f1": round(2 * tp / max(int(pred.sum()) + npos, 1), 4),
            "pr_auc": round(pr_auc(p_cds, cds_any), 4)}
    # FP / FN attribution uses the raw head (what the decoder saw pre-fix)
    fp = (pcs["raw"] >= 0.5) & ~cds_any
    out["fp_attribution"] = fp_attribution(fp, truth, feats, lowc)
    fn = (pcs["raw"] < 0.5) & cds_any
    exons = _exon_rows(rows)
    flank = _exon_flank_intron_len(rows)
    len_items, flank_items = [], []
    for strand, s, e in exons:
        if e > L or e <= s:
            continue
        miss = float(fn[s:e].mean())
        len_items.append(((strand, s, e), miss))
        flank_items.append(
            ((strand, s, e, flank.get((strand, s, e), 1 << 60)), miss))
    out["fn_mean_missed_frac_by_exon_len"] = _binned(
        len_items, lambda k: k[2] - k[1],
        ((0, 30), (30, 90), (90, 200), (200, None)))
    out["fn_mean_missed_frac_by_flank_intron"] = _binned(
        flank_items, lambda k: k[3],
        ((0, 500), (500, 5000), (5000, 20000), (20000, None)))
    return out, pcs


def site_section(seq_u, p_state, p_site, site_logits, true_introns,
                 rows, L):
    """Section 3: site-head saturation & candidate inflation (plus strand).

    Scope simplification: motif scans are plus-strand only (GT/GC/AG
    dinucleotides and ATG), pooling both strands' sites is equivalent
    in expectation and avoids reverse-complement bookkeeping; documented
    in the report as `strand_scope: plus`."""
    from omniphyl.refiner import _active_window
    truth = state_truth(rows, L)
    cds_any = truth["cds_p"] | truth["cds_m"]
    int_any = truth["int_p"] | truth["int_m"]
    feat_any = cds_any | int_any

    p_cds = p_state[:, ST_CDS_P] + p_state[:, ST_CDS_M] + p_state[:, ST_DUAL]
    p_int = np.maximum(p_state[:, ST_INT_P], p_state[:, ST_INT_M])
    act = _active_window((p_cds + p_int) >= 0.30, 64)

    # true plus-strand donors/acceptors/starts
    t_don, t_acc, t_start = [], [], []
    for plus, d, a, canon, ilen in true_introns:
        if plus and canon:
            t_don.append(d)
            t_acc.append(a - 1)
    for tx, strand, (s, e) in rows:
        if strand == "+":
            t_start.append(s)

    # canonical motif positions on plus strand (vectorized; python
    # per-base loops are far too slow on chromosome-scale contigs)
    bb = np.frombuffer(seq_u.encode("ascii"), dtype=np.uint8)
    G, T, A, C = (ord(x) for x in "GTAC")
    don_motif = np.flatnonzero(((bb[:-1] == G) & (bb[1:] == T))
                               | ((bb[:-1] == G) & (bb[1:] == C)))
    acc_motif = np.flatnonzero((bb[:-2] == A) & (bb[1:-1] == G)) + 2
    atg_motif = np.flatnonzero((bb[:-2] == A) & (bb[1:-1] == T)
                               & (bb[2:] == G))

    # far-from-feature mask built once by dilating feature *runs*:
    # per-base painting is O(annotated bases) and too slow on
    # chromosome-scale contigs, runs are O(n_transcripts).
    far = np.ones(L, dtype=bool)
    fa = feat_any.astype(np.int8)
    edges = np.diff(np.concatenate([[0], fa, [0]]))
    for st, en in zip(np.flatnonzero(edges == 1),
                      np.flatnonzero(edges == -1)):
        far[max(0, st - 1000):min(L, en + 1000)] = False

    def _intergenic(pos):
        pos = np.asarray(pos)
        if not len(pos):
            return pos
        return pos[far[pos]]

    groups = {}
    for tag, positions, ch in (
            ("don", don_motif, S_DON_P),
            ("acc", acc_motif, S_ACC_P),
            ("start", atg_motif, S_START_P)):
        positions = np.asarray(positions, dtype=int)
        act_pos = positions[act[positions]]
        ig_pos = _intergenic(positions)
        groups[tag] = {
            "p_active": quantiles(p_site[act_pos, ch]),
            "logit_active": quantiles(site_logits[act_pos, ch]),
            "p_intergenic": quantiles(p_site[ig_pos, ch]),
            "logit_intergenic": quantiles(site_logits[ig_pos, ch]),
            "n_active": int(len(act_pos)),
            "n_intergenic": int(len(ig_pos))}
    trueq = {
        "don_p": quantiles(p_site[t_don, S_DON_P] if t_don else []),
        "don_logit": quantiles(site_logits[t_don, S_DON_P] if t_don else []),
        "acc_p": quantiles(p_site[t_acc, S_ACC_P] if t_acc else []),
        "acc_logit": quantiles(site_logits[t_acc, S_ACC_P] if t_acc else []),
        "start_p": quantiles(p_site[t_start, S_START_P] if t_start else []),
        "start_logit": quantiles(
            site_logits[t_start, S_START_P] if t_start else [])}

    # candidate inflation: count GT/GC donors passing site_thr + act mask
    # (approximation of decoder candidates: peak-ratio local-max gating
    # omitted, so these are upper bounds -- noted in report)
    don_arr = np.asarray(don_motif, dtype=int)
    acc_arr = np.asarray(acc_motif, dtype=int)
    cand_d = int(((p_site[don_arr, S_DON_P] >= 0.05)
                  & act[don_arr]).sum()) if len(don_arr) else 0
    cand_a = int(((p_site[acc_arr, S_ACC_P] >= 0.05)
                  & act[acc_arr]).sum()) if len(acc_arr) else 0
    n_true_d = max(len(t_don), 1)
    n_true_a = max(len(t_acc), 1)
    return {"strand_scope": "plus",
            "true_sites": trueq,
            "motif_groups": groups,
            "cand_to_true_don": round(cand_d / n_true_d, 2),
            "cand_to_true_acc": round(cand_a / n_true_a, 2),
            "n_cand_don_upper": cand_d, "n_cand_acc_upper": cand_a,
            "n_true_don": len(t_don), "n_true_acc": len(t_acc)}


def intron_section(true_introns, genes, p_state):
    """Section 4: structural dissection + unweighting sign-flip audit."""
    pred_intr = [(d, a) for g in genes for d, a in g.get("introns", [])]
    p_unw = _unweight_state(p_state)
    classes = Counter()
    flips = {"raw_int_gt_bg": 0, "flipped_by_unweight": 0, "n": 0}
    len_bins = Counter()
    len_missed = Counter()
    for plus, d, a, canon, ilen in true_introns:
        lab = _ilen_bin(ilen)
        len_bins[lab] += 1
        matched = any(abs(d - pd) <= 12 and abs(a - pa) <= 12
                      for pd, pa in pred_intr)
        if matched:
            continue
        len_missed[lab] += 1
        classes[dissect_intron(d, a, genes)] += 1
        if canon:
            st_i = ST_INT_P if plus else ST_INT_M
            st_c = ST_CDS_P if plus else ST_CDS_M
            sl = slice(d, min(a, p_state.shape[0]))
            raw_pi = float(p_state[sl, st_i].mean())
            raw_bg = float((1.0 - p_state[sl, st_c]
                            - p_state[sl, st_i]).mean())
            unw_pi = float(p_unw[sl, st_i].mean())
            unw_bg = float((1.0 - p_unw[sl, st_c]
                            - p_unw[sl, st_i]).mean())
            flips["n"] += 1
            if raw_pi > raw_bg:
                flips["raw_int_gt_bg"] += 1
                if unw_pi < unw_bg:
                    flips["flipped_by_unweight"] += 1
    recall_by_len = {
        k: {"n": len_bins[k],
            "n_missed": len_missed.get(k, 0),
            "recall": round(1 - len_missed.get(k, 0) / len_bins[k], 4)}
        for k in sorted(len_bins)}
    return {"n_true": len(true_introns),
            "n_missed": int(sum(len_missed.values())),
            "miss_classes": dict(classes),
            "int_sc_neg_unweight": flips,
            "recall_by_intron_len": recall_by_len}


def _ilen_bin(ilen):
    for lo, hi in ((0, 200), (200, 1000), (1000, 5000), (5000, 15000),
                   (15000, 32000), (32000, None)):
        if lo <= ilen < (hi if hi is not None else 1 << 60):
            return f"{lo}_{hi if hi is not None else 'inf'}"
    return "other"


def analyze_contig(ref, seq_u, res, rows, feats, gcode, stops, starts,
                   euk, device, do_decode=True):
    """Full Phase-0A measurement battery for one contig."""
    L = len(seq_u)
    out = {}
    p_state, p_site, p_phase, logits = refiner_tracks(
        ref, seq_u, res, gcode=gcode, device=device,
        batch_size=32, return_logits=True)

    out["stage1"] = stage1_section(res, rows, L)
    lowc = low_complexity_mask(seq_u)
    st, _pcs = state_section(p_state, rows, L, feats, lowc)
    out["state"] = st

    # zero-Stage-1 probe: same model, channels 5..19 zeroed
    z_state, z_site, z_phase = refiner_tracks(
        ref, seq_u, res, gcode=gcode, device=device,
        batch_size=32, zero_s1=True)
    zst, _zpcs = state_section(z_state, rows, L, feats, lowc)
    out["zero_s1_probe"] = {
        "raw": zst["raw"],
        "delta_f1_vs_full": round(zst["raw"]["f1"] - st["raw"]["f1"], 4),
        "delta_prauc_vs_full": round(
            zst["raw"]["pr_auc"] - st["raw"]["pr_auc"], 4),
        "note": "positive delta = zeroing Stage-1 HELPS (tracks inject "
                "noise); negative = Stage-1 tracks carry real signal"}

    true_intr = _true_introns(rows, L, seq_u)
    out["sites"] = site_section(seq_u, p_state, p_site, logits,
                                true_intr, rows, L)

    if do_decode:
        genes = decode_with_refiner(
            ref, seq_u, res, stops=stops, euk=euk, gcode=gcode,
            p_state=p_state, p_site=p_site, p_phase=p_phase,
            starts=starts, device=device)
        f1 = _nuc_exon_f1(rows, genes)
        out["decode"] = {"nuc_f1": f1["nucleotide"]["f1"],
                         "exon_f1": f1["exon"]["f1"],
                         "n_genes": len(genes)}
        out["introns"] = intron_section(true_intr, genes, p_state)
        z_genes = decode_with_refiner(
            ref, seq_u, res, stops=stops, euk=euk, gcode=gcode,
            p_state=z_state, p_site=z_site, p_phase=z_phase,
            starts=starts, device=device)
        zf1 = _nuc_exon_f1(rows, z_genes)
        out["zero_s1_probe"]["decoded_nuc_f1"] = zf1["nucleotide"]["f1"]
        out["zero_s1_probe"]["decoded_exon_f1"] = zf1["exon"]["f1"]
        out["zero_s1_probe"]["delta_decoded_nucf1"] = round(
            zf1["nucleotide"]["f1"] - f1["nucleotide"]["f1"], 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]")
    ap.add_argument("--gcode", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-decode", action="store_true",
                    help="skip Viterbi decode (track-level only)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
    report = {"ckpt": args.ckpt, "panels": {}}
    for spec in args.panel:
        parts = spec.split(",")
        name, res_pkl, gff = parts[:3]
        contig = parts[3] if len(parts) > 3 else None
        print(f"\n===== {name}: loading {res_pkl}", flush=True)
        try:
            pkl = pickle.load(open(res_pkl, "rb"))
            ref_rows_all = parse_cds(gff)
            res = _pick_contig(pkl["results"], ref_rows_all, contig)
        except SystemExit as e:
            # _pick_contig sys.exits on a missing contig; record and
            # continue to the next panel rather than losing every
            # panel's measurements
            print(f"  SKIP {name}: {e}", flush=True)
            report["panels"][name] = {"error": str(e)}
            continue
        seq_u = pkl["contig_seqs"][res.contig].upper()
        L = len(seq_u)
        rows = ref_rows_all[res.contig]

        c_counts, c_total = _scan_codon_counts(seq_u, res)
        gcode = (args.gcode
                 or infer_gcode(res.taxon.names if res.taxon else {},
                                getattr(res, "replicon", None),
                                c_counts, c_total))
        stops = _gcode_stops(gcode)
        dom = (res.taxon.names.get("domain")
               if getattr(res, "taxon", None) else None)
        euk = dom == "Eukaryota"
        prok = dom in ("Bacteria", "Archaea", "Viruses")
        mt = getattr(res, "replicon", None) == "mitochondrion"
        starts = (GCODE_STARTS.get(gcode, STARTS)
                  if (prok or mt) else ("ATG",))
        feats = parse_noncds_features(gff, res.contig)

        print(f"  {res.contig} L={L:,} gcode={gcode} dom={dom} "
              f"rows={len(rows)}", flush=True)
        try:
            row = analyze_contig(ref, seq_u, res, rows, feats, gcode,
                                 stops, starts, euk, args.device,
                                 do_decode=not args.no_decode)
        except Exception as e:
            print(f"  SKIP {name}: analyze failed: {e}", flush=True)
            report["panels"][name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        row["contig"] = res.contig
        row["gcode"] = gcode
        row["domain"] = dom
        report["panels"][name] = row
        s1 = row["stage1"]
        print(f"  [S1] pr_auc={s1['pr_auc']} "
              f"f1@0.5={s1['threshold_sweep']['0.5']['f1']} "
              f"f1@0.2={s1['threshold_sweep']['0.2']['f1']}", flush=True)
        print(f"  [state] raw_f1={row['state']['raw']['f1']} "
              f"raw_prauc={row['state']['raw']['pr_auc']} "
              f"unw_f1={row['state']['unweighted']['f1']}", flush=True)
        z = row["zero_s1_probe"]
        print(f"  [zeroS1] d_f1={z['delta_f1_vs_full']} "
              f"d_prauc={z['delta_prauc_vs_full']}", flush=True)
        if "introns" in row:
            itr = row["introns"]
            print(f"  [intron] missed={itr['n_missed']}/{itr['n_true']} "
                  f"classes={itr['miss_classes']} "
                  f"flips={itr['int_sc_neg_unweight']}", flush=True)
        if args.out:
            json.dump(report, open(args.out, "w"), indent=1)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()




