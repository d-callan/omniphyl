#!/usr/bin/env python3
"""Prototype & benchmark exact site-graph Viterbi decoder on refiner tracks.

Replaces the heuristic locus/beam/mean-LL decoder with an exact O(sites)
additive log-likelihood Viterbi DP over candidate START/STOP/DON/ACC
sites using O(1) prefix sums for CDS, codon phase, and intron emissions:

  - Additive per-base log-odds (eliminates the mean(cds_ll)*log1p(len)
    downstream start-truncation bug).
  - Exact frame + split-codon stop validation across all 3 phases.
  - Exact global optimum across arbitrarily long loci and multi-exon
    genes (eliminates K=12 beam starvation and top-8 per-run pruning).
  - Strictly non-overlapping same-strand genes for eukaryotes, and
    exact short operon overlaps (<=60 bp, no double-counting) for
    prokaryotes (eliminates same-strand split_part overlap floods).

Usage:
  python scripts/bench_viterbi_decoder.py --ckpt bundled.pt \
    --panel name,res.pkl,ref.gff[,contig] [--panel ...] [--device cuda]
"""
import argparse
import bisect
import heapq
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_errors import classify_contig, summarize  # noqa: E402
from eval_genes import parse_cds  # noqa: E402
from eval_refiner_panel import _pick_contig, _nuc_exon_f1, _true_introns  # noqa: E402
from train_refiner import parse_training_gff, canonical_txs  # noqa: E402
from omniphyl.annotate import (  # noqa: E402
    STARTS, _gcode_stops, _scan_codon_counts, infer_gcode,
    _nonoverlap_select)
from omniphyl.encode import GCODE_STARTS  # noqa: E402
from omniphyl.io import revcomp  # noqa: E402
from omniphyl.refiner import (  # noqa: E402
    load_refiner, refiner_tracks, clade_max_intron,
    ST_CDS_P, ST_CDS_M, ST_INT_P, ST_INT_M, ST_DUAL,
    S_START_P, S_STOP_P, S_DON_P, S_ACC_P,
    S_START_M, S_STOP_M, S_DON_M, S_ACC_M)


def _canon_rows(gff_path: str, seqid: str):
    d = parse_training_gff(gff_path).get(seqid)
    if not d:
        return []
    keep = canonical_txs(d["cds"], d["tx2gene"], d["mane"])
    return [(tx, rec["strand"], iv)
            for tx, rec in d["cds"].items() if tx in keep
            for iv in rec["ivs"]]


def _stop_positions_by_frame(b: np.ndarray, stops) -> list[list[int]]:
    """Sorted stop-codon start indices per global reading frame 0, 1, 2."""
    L = len(b)
    is_stop = np.zeros(L, dtype=bool)
    if L >= 3:
        b0, b1, b2 = b[:-2], b[1:-1], b[2:]
        for st in stops:
            is_stop[:-2] |= ((b0 == ord(st[0]))
                             & (b1 == ord(st[1]))
                             & (b2 == ord(st[2])))
    out = []
    for f in range(3):
        out.append((np.flatnonzero(is_stop[f::3]) * 3 + f).tolist())
    return out


def _next_stop(stop_by_f: list[list[int]], c0: int, g: int) -> int:
    """First in-frame stop at index >= c0 (c0 % 3 == g), or -1."""
    arr = stop_by_f[g]
    idx = bisect.bisect_left(arr, c0)
    return arr[idx] if idx < len(arr) else -1


def viterbi_decode_strand(
        s_seq: str, strand: str, L: int,
        p_cds: np.ndarray, p_int: np.ndarray, p_other: np.ndarray,
        p_start: np.ndarray, p_stop: np.ndarray,
        p_don: np.ndarray, p_acc: np.ndarray,
        pp: np.ndarray | None,
        euk: bool, stops, starts,
        min_cds_len: int = 90, min_exon: int = 3,
        min_intron: int = 35, max_intron: int = 15000,
        site_thr: float = 0.01,
        eps_state: float = 0.01, eps_site: float = 1e-4,
        w_site: float = 5.0, w_phase: float = 1.0,
        pen_gene: float = -15.0, pen_intron: float = -3.0,
        max_prok_ov: int = 60,
        hints=()):
    """Exact additive log-likelihood Viterbi DP over candidate sites."""
    b = np.frombuffer(s_seq.encode("ascii"), dtype=np.uint8)
    stop_by_f = _stop_positions_by_frame(b, stops)

    # Additive log-likelihood ratios relative to non-gene background on this strand
    pc = np.clip(p_cds, eps_state, 1.0)
    if euk:
        pi = np.clip(p_int, eps_state, 1.0)
        pbg = np.clip(1.0 - p_cds - p_int, eps_state, 1.0)
    else:
        pi = None
        pbg = np.clip(1.0 - p_cds, eps_state, 1.0)
    ll_bg = np.log(pbg)
    ll_cds = np.log(pc) - ll_bg

    # Prefix sums for O(1) exon & intron scores
    P_cds = np.empty(L + 1, dtype=np.float64)
    P_cds[0] = 0.0
    np.cumsum(ll_cds, out=P_cds[1:])

    P_ex = []
    if pp is not None and w_phase > 0.0:
        pp3 = pp / (pp.sum(axis=1, keepdims=True) + 1e-9)
        ll_ph = np.log(np.clip(pp3, 0.01, 1.0)) - math.log(1.0 / 3.0)
        idx = np.arange(L)
        for g in range(3):
            ph_g = (idx - g) % 3
            arr = ll_cds + w_phase * ll_ph[idx, ph_g]
            ps = np.empty(L + 1, dtype=np.float64)
            ps[0] = 0.0
            np.cumsum(arr, out=ps[1:])
            P_ex.append(ps)
    else:
        P_ex = [P_cds, P_cds, P_cds]

    if euk:
        ll_int = np.log(pi) - ll_bg
        P_int = np.empty(L + 1, dtype=np.float64)
        P_int[0] = 0.0
        np.cumsum(ll_int, out=P_int[1:])
    else:
        P_int = None

    # Candidate site extraction (motif-validated)
    starts_set = set(starts)
    cand_starts = [int(i) for i in np.flatnonzero(p_start >= site_thr)
                   if i + 3 <= L and s_seq[i:i + 3] in starts_set]

    hint_set = set(hints)
    hint_d = {d for d, _ in hint_set}
    hint_a = {a for _, a in hint_set}

    if euk:
        don_raw = set(int(d) for d in np.flatnonzero(p_don >= site_thr)
                      if 3 <= d <= L - min_intron - 3) | hint_d
        cand_dons = sorted(d for d in don_raw
                           if 3 <= d <= L - min_intron - 3
                           and s_seq[d:d + 2] in ("GT", "GC", "AT"))
        don_motif = {d: s_seq[d:d + 2] for d in cand_dons}

        acc_raw = set(int(x) + 1 for x in np.flatnonzero(p_acc >= site_thr)
                      if min_intron + 2 <= x + 1 <= L - 3) | hint_a
        cand_accs = sorted(a for a in acc_raw
                           if min_intron + 2 <= a <= L - 3
                           and s_seq[a - 2:a] in ("AG", "AC"))
        acc_motif = {a: s_seq[a - 2:a] for a in cand_accs}
    else:
        cand_dons, cand_accs = [], []
        don_motif, acc_motif = {}, {}

    # Merge event stream sorted by coordinate: (pos, kind)
    # Ordering at same coordinate: ACC (0) < START (1) < DON (2)
    events = ([(a, 0) for a in cand_accs]
              + [(s, 1) for s in cand_starts]
              + [(d, 2) for d in cand_dons])
    events.sort()

    # DP tables & backpointers
    # Nodes in traceback graph:
    #   ('BG', None)
    #   ('START', pos, prev_gene_id)
    #   ('DON', pos, ph, prev_node_key)
    #   ('ACC', pos, ph, prev_node_key)
    # Finished genes stored in `genes_pool[gid] = (end, score, prev_node_key, stop_u, start_pos)`
    NEG = -1e18
    don_dp = {}   # (d, ph) -> (score, prev_key, cds_len_so_far, start_pos)
    acc_dp = {}   # (a, ph) -> (score, prev_key, cds_len_so_far, start_pos)

    # Finished gene tracking: min-heap by end coordinate for O(1) BG flush
    # and short-overlap lookup on prokaryotes
    best_bg_score = 0.0
    best_bg_gid = -1
    genes_pool = []   # gid -> (end, score, terminal_key, stop_u, start_pos)
    # best finished gene per stop coordinate u (avoids heap blowup)
    best_at_stop = {}  # u -> (score, terminal_key, start_pos)
    # min-heap of (end, u) for pending stops not yet flushed to best_bg
    stop_heap = []
    in_heap = set()
    # For prokaryotes, keep small list of recently active overlapping ends
    ov_limit = 0 if euk else max_prok_ov

    def _record_stop(u, sc, term_key, start_pos):
        prev = best_at_stop.get(u)
        if prev is None or sc > prev[0]:
            best_at_stop[u] = (sc, term_key, start_pos)
            if u not in in_heap:
                in_heap.add(u)
                heapq.heappush(stop_heap, (u + 3, u))

    def _flush_bg(pos):
        nonlocal best_bg_score, best_bg_gid
        while stop_heap and stop_heap[0][0] <= pos:
            end, u = heapq.heappop(stop_heap)
            sc, tkey, spos = best_at_stop[u]
            gid = len(genes_pool)
            genes_pool.append((end, sc, tkey, u, spos))
            if sc > best_bg_score:
                best_bg_score = sc
                best_bg_gid = gid

    log_eps_s = math.log(eps_site)
    # Pre-split donors/acceptors lists for fast bisect range queries
    n_dons = len(cand_dons)
    n_accs = len(cand_accs)

    for pos, kind in events:
        if kind == 1:  # START
            s = pos
            _flush_bg(s)
            prev_sc = best_bg_score
            prev_gid = best_bg_gid
            # Prokaryotic short operon overlap (e.g. 1-bp TAATG, 4-bp ATGA):
            # because min_cds_len (90) > max_prok_ov (60), any valid
            # overlapping upstream gene already finished its START < s.
            if ov_limit > 0 and stop_heap:
                # Inspect pending stops with s < end <= s + ov_limit
                for end_p, u_p in stop_heap:
                    if end_p <= s + ov_limit and end_p > s:
                        sc_p, tkey_p, spos_p = best_at_stop[u_p]
                        # Subtract double-counted CDS score on [s, end_p)
                        # plus a tiny per-base overlap cost
                        ov = end_p - s
                        adj = sc_p - float(P_cds[end_p] - P_cds[s]) - 0.5 * ov
                        if adj > prev_sc:
                            gid_p = len(genes_pool)
                            genes_pool.append((end_p, sc_p, tkey_p, u_p, spos_p))
                            prev_sc = adj
                            prev_gid = gid_p

            ps_val = float(p_start[s])
            s_sc = prev_sc + pen_gene + w_site * (
                math.log(ps_val) if ps_val > eps_site else log_eps_s)
            g = s % 3
            u = _next_stop(stop_by_f, s + 3, g)
            if u < 0:
                continue
            skey = ("START", s, prev_gid)
            # Single-exon gene [s, u + 3)
            elen = u + 3 - s
            if elen >= min_cds_len:
                ex_sc = float(P_ex[g][u + 3] - P_ex[g][s])
                pt_val = float(p_stop[u])
                tot = s_sc + ex_sc + w_site * (
                    math.log(pt_val) if pt_val > eps_site else log_eps_s)
                if tot > prev_sc:
                    _record_stop(u, tot, skey, s)
            # Initial exon -> DON d
            if euk and n_dons:
                d_lo = bisect.bisect_left(cand_dons, s + min_exon)
                d_hi = bisect.bisect_right(cand_dons, u + 2)
                for di in range(d_lo, d_hi):
                    d = cand_dons[di]
                    ex_sc = float(P_ex[g][d] - P_ex[g][s])
                    pd_val = float(p_don[d])
                    sc = (s_sc + ex_sc + pen_intron
                          + w_site * (math.log(pd_val) if pd_val > eps_site
                                      else log_eps_s))
                    ph_out = (d - g) % 3
                    dk = (d, ph_out)
                    cur = don_dp.get(dk)
                    if cur is None or sc > cur[0]:
                        don_dp[dk] = (sc, skey, d - s, s)

        elif kind == 2:  # DON
            d = pos
            dm = don_motif[d]
            is_u12 = (dm == "AT")
            motif_prior = 0.0 if dm == "GT" else (-0.5 if dm == "GC" else -3.0)
            a_lo = bisect.bisect_left(cand_accs, d + min_intron)
            a_hi = bisect.bisect_right(cand_accs, min(L - 3, d + max_intron))
            if a_lo >= a_hi:
                continue
            for ph in (0, 1, 2):
                entry = don_dp.get((d, ph))
                if entry is None:
                    continue
                d_sc, _prev, cds_len_so_far, spos = entry
                dkey = ("DON", d, ph, _prev)
                p_int_d = P_int[d]
                for ai in range(a_lo, a_hi):
                    a = cand_accs[ai]
                    am = acc_motif[a]
                    if is_u12 != (am == "AC"):
                        continue
                    # Split-codon stop check across splice junction
                    if ph == 1 and (s_seq[d - 1] + s_seq[a:a + 2]) in stops:
                        continue
                    if ph == 2 and (s_seq[d - 2:d] + s_seq[a]) in stops:
                        continue
                    int_sc = float(P_int[a] - p_int_d)
                    pa_val = float(p_acc[a - 1])
                    sc = (d_sc + int_sc + motif_prior
                          + w_site * (math.log(pa_val) if pa_val > eps_site
                                      else log_eps_s)
                          + (2.0 if (d, a) in hint_set else 0.0))
                    ak = (a, ph)
                    cur = acc_dp.get(ak)
                    if cur is None or sc > cur[0]:
                        acc_dp[ak] = (sc, dkey, cds_len_so_far, spos)

        else:  # ACC (kind == 0)
            a = pos
            for ph in (0, 1, 2):
                entry = acc_dp.get((a, ph))
                if entry is None:
                    continue
                a_sc, a_prev, cds_len_so_far, spos = entry
                akey = ("ACC", a, ph, a_prev)
                g = (a - ph) % 3
                c0 = a + ((3 - ph) % 3)
                u = _next_stop(stop_by_f, c0, g)
                if u < 0:
                    continue
                # Terminal exon [a, u + 3)
                tot_len = cds_len_so_far + (u + 3 - a)
                if tot_len >= min_cds_len:
                    ex_sc = float(P_ex[g][u + 3] - P_ex[g][a])
                    pt_val = float(p_stop[u])
                    tot = a_sc + ex_sc + w_site * (
                        math.log(pt_val) if pt_val > eps_site else log_eps_s)
                    _record_stop(u, tot, akey, spos)
                # Internal exon a -> DON d
                d_lo = bisect.bisect_left(cand_dons, a + min_exon)
                d_hi = bisect.bisect_right(cand_dons, u + 2)
                for di in range(d_lo, d_hi):
                    d = cand_dons[di]
                    ex_sc = float(P_ex[g][d] - P_ex[g][a])
                    pd_val = float(p_don[d])
                    sc = (a_sc + ex_sc + pen_intron
                          + w_site * (math.log(pd_val) if pd_val > eps_site
                                      else log_eps_s))
                    ph_out = (d - g) % 3
                    dk = (d, ph_out)
                    cur = don_dp.get(dk)
                    if cur is None or sc > cur[0]:
                        don_dp[dk] = (sc, akey, cds_len_so_far + (d - a), spos)

    _flush_bg(L + 1)

    # Traceback from best_bg_gid
    genes = []
    gid = best_bg_gid
    while gid >= 0:
        end, sc, tkey, u, spos = genes_pool[gid]
        ivs = []
        node = tkey
        prev_gid = -1
        while True:
            if node[0] == "START":
                a_pos, prev_gid = node[1], node[2]
                break
            elif node[0] == "ACC":
                acc_pos, _ph, dnode = node[1], node[2], node[3]
                don_pos, _dph, prev_node = dnode[1], dnode[2], dnode[3]
                ivs.append((don_pos, acc_pos))
                node = prev_node
            else:
                raise RuntimeError(f"unexpected traceback node {node[0]}")
        ivs.reverse()
        bnd = end
        # Per-gene score (relative to upstream prev_gid) & strand_share
        prev_sc = genes_pool[prev_gid][1] if prev_gid >= 0 else 0.0
        g_score = sc - prev_sc
        # Build exonic coords for strand_share
        ex_slices = []
        cur_e = a_pos
        for d, ac in ivs:
            ex_slices.append((cur_e, d))
            cur_e = ac
        ex_slices.append((cur_e, bnd))
        tot_c = sum(float(p_cds[s0:e0].sum()) for s0, e0 in ex_slices)
        tot_o = sum(float(p_other[s0:e0].sum()) for s0, e0 in ex_slices)
        share = tot_c / (tot_c + tot_o + 1e-9)
        if share >= 0.25 and g_score > 0:
            g_dict = {"strand": strand, "frame": None, "domains": [],
                      "score": g_score, "strand_share": share}
            if strand == "+":
                g_dict["start"], g_dict["end"], g_dict["introns"] = (
                    a_pos, bnd, ivs)
            else:
                g_dict["start"], g_dict["end"] = L - bnd, L - a_pos
                g_dict["introns"] = [(L - ac, L - d)
                                     for d, ac in reversed(ivs)]
            genes.append(g_dict)
        gid = prev_gid
    genes.reverse()
    return genes


def viterbi_decode(seq: str, res, p_state, p_site, p_phase,
                   stops, starts, euk: bool, **kw):
    seq_u = seq.upper()
    L = len(seq_u)
    max_intron = clade_max_intron(res) if euk else 0
    genes = []
    genes += viterbi_decode_strand(
        seq_u, "+", L,
        p_state[:, ST_CDS_P] + p_state[:, ST_DUAL],
        p_state[:, ST_INT_P], p_state[:, ST_CDS_M],
        p_site[:, S_START_P], p_site[:, S_STOP_P],
        p_site[:, S_DON_P], p_site[:, S_ACC_P],
        p_phase[:, :3] if p_phase is not None else None,
        euk=euk, stops=stops, starts=starts, max_intron=max_intron, **kw)
    genes += viterbi_decode_strand(
        revcomp(seq_u), "-", L,
        p_state[::-1, ST_CDS_M] + p_state[::-1, ST_DUAL],
        p_state[::-1, ST_INT_M], p_state[::-1, ST_CDS_P],
        p_site[::-1, S_START_M], p_site[::-1, S_STOP_M],
        p_site[::-1, S_DON_M], p_site[::-1, S_ACC_M],
        p_phase[::-1, 3:] if p_phase is not None else None,
        euk=euk, stops=stops, starts=starts, max_intron=max_intron, **kw)
    return sorted(_nonoverlap_select(genes),
                  key=lambda g: (g["start"], g["end"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--w-site", type=float, default=5.0)
    ap.add_argument("--w-phase", type=float, default=1.0)
    ap.add_argument("--pen-gene", type=float, default=-15.0)
    ap.add_argument("--pen-intron", type=float, default=-3.0)
    ap.add_argument("--site-thr", type=float, default=0.01)
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
    print(f"Viterbi params: w_site={args.w_site} w_phase={args.w_phase} "
          f"pen_gene={args.pen_gene} pen_intron={args.pen_intron} "
          f"site_thr={args.site_thr}", flush=True)
    for spec in args.panel:
        parts = spec.split(",")
        name, res_pkl, gff = parts[:3]
        contig = parts[3] if len(parts) > 3 else None
        pkl = pickle.load(open(res_pkl, "rb"))
        ref_rows_all = parse_cds(gff)
        res = _pick_contig(pkl["results"], ref_rows_all, contig)
        seq = pkl["contig_seqs"][res.contig]
        seq_u = seq.upper()
        L = len(seq_u)
        rows_all = ref_rows_all[res.contig]
        rows_canon = _canon_rows(gff, res.contig) or rows_all

        c_counts, c_total = _scan_codon_counts(seq_u, res)
        c_gcode = infer_gcode(res.taxon.names if res.taxon else {},
                              getattr(res, "replicon", None),
                              c_counts, c_total)
        c_stops = _gcode_stops(c_gcode)
        dom = (res.taxon.names.get("domain")
               if getattr(res, "taxon", None) else None)
        euk = dom == "Eukaryota"
        prok = dom in ("Bacteria", "Archaea", "Viruses")
        mt = getattr(res, "replicon", None) == "mitochondrion"
        starts = (GCODE_STARTS.get(c_gcode, STARTS)
                  if (prok or mt) else ("ATG",))

        t0 = time.time()
        p_state, p_site, p_phase = refiner_tracks(
            ref, seq_u, res, gcode=c_gcode, device=args.device, batch_size=32)
        t1 = time.time()
        genes = viterbi_decode(
            seq, res, p_state, p_site, p_phase,
            stops=c_stops, starts=starts, euk=euk,
            w_site=args.w_site, w_phase=args.w_phase,
            pen_gene=args.pen_gene, pen_intron=args.pen_intron,
            site_thr=args.site_thr)
        t2 = time.time()

        # Raw p_state nuc F1
        ref_mask = np.zeros(L, dtype=bool)
        for _tx, _st, (s, e) in rows_all:
            ref_mask[max(0, s):min(L, e)] = True
        raw_p = (p_state[:, ST_CDS_P] + p_state[:, ST_CDS_M]
                 + p_state[:, ST_DUAL]) >= 0.5
        tp = int((raw_p & ref_mask).sum())
        raw_f1 = 2 * tp / max(1, int(ref_mask.sum()) + int(raw_p.sum()))

        f1_all = _nuc_exon_f1(rows_all, genes)
        f1_can = _nuc_exon_f1(rows_canon, genes)
        pred_intr = {(g["strand"], d, a) for g in genes
                     for d, a in g.get("introns", [])}
        true_intr = _true_introns(rows_canon, L, seq_u)
        n_ti = len(true_intr)
        n_exact = sum(1 for plus, d, a, _c, _l in true_intr
                      if (("+" if plus else "-"), d, a) in pred_intr)
        s = summarize({res.contig: classify_contig(
            res.contig, {res.contig: rows_canon}, genes, seq)})

        print(f"\n=== {name} ({res.contig}, L={L:,}, euk={euk}, gc={c_gcode}) "
              f"[nn={t1-t0:.1f}s vit={t2-t1:.2f}s] ===", flush=True)
        print(f"  raw_nucF1={raw_f1:.4f} | "
              f"ALL: nucF1={f1_all['nucleotide']['f1']:.4f} "
              f"exonF1={f1_all['exon']['f1']:.4f} "
              f"(sn={f1_all['exon']['sn']:.4f} sp={f1_all['exon']['sp']:.4f}) | "
              f"CANON: nucF1={f1_can['nucleotide']['f1']:.4f} "
              f"exonF1={f1_can['exon']['f1']:.4f} "
              f"(sn={f1_can['exon']['sn']:.4f} sp={f1_can['exon']['sp']:.4f})",
              flush=True)
        if n_ti:
            print(f"  introns exact: {n_exact}/{n_ti} ({100*n_exact/n_ti:.1f}%) "
                  f"pred_introns={len(pred_intr)}", flush=True)
        print(f"  ref={s['ref_classes']}  pred={s['pred_classes']}", flush=True)


if __name__ == "__main__":
    main()
