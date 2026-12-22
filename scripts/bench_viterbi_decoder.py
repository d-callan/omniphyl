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
import pickle
import sys
import time
from collections import Counter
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
    decode_with_refiner, _viterbi_decode_strand, _unweight_state,
    _local_max_1d, _active_window,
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


def _intron_miss_summary(seq_u, p_state, p_site, true_intr, genes,
                         euk, max_intron, site_thr=0.05, peak_ratio=0.75,
                         peak_rad=4, active_thr=0.10, eps_state=0.05,
                         max_intron_cds_bp=300):
    """Classify every missed canonical intron to pinpoint remaining loss."""
    if not euk or not true_intr:
        return {}
    L = len(seq_u)
    p_state = _unweight_state(p_state)
    pred_exact = {(g["strand"], d, a) for g in genes
                  for d, a in g.get("introns", [])}
    pred_by_st = {"+": [], "-": []}
    for g in genes:
        for d, a in g.get("introns", []):
            pred_by_st[g["strand"]].append((d, a))
    info = {}
    for st in ("+", "-"):
        if st == "+":
            s_seq = seq_u
            pc = p_state[:, ST_CDS_P] + p_state[:, ST_DUAL]
            pi = p_state[:, ST_INT_P]
            pd, pa = p_site[:, S_DON_P], p_site[:, S_ACC_P]
        else:
            s_seq = revcomp(seq_u)
            pc = p_state[::-1, ST_CDS_M] + p_state[::-1, ST_DUAL]
            pi = p_state[::-1, ST_INT_M]
            pd, pa = p_site[::-1, S_DON_M], p_site[::-1, S_ACC_M]
        act = _active_window((pc + pi) >= active_thr, 64) if active_thr > 0 else np.ones(L, dtype=bool)
        dm = (pd >= site_thr) & act
        am = (pa >= site_thr) & act
        if peak_ratio > 0:
            dm &= pd >= peak_ratio * _local_max_1d(pd, peak_rad)
            am &= pa >= peak_ratio * _local_max_1d(pa, peak_rad)
        pbg = np.clip(1.0 - pc - pi, eps_state, 1.0)
        ll_int = np.log(np.clip(pi, eps_state, 1.0)) - np.log(pbg)
        P_int = np.empty(L + 1, dtype=np.float64); P_int[0] = 0.0
        np.cumsum(ll_int, out=P_int[1:])
        P_scds = np.empty(L + 1, dtype=np.int32); P_scds[0] = 0
        np.cumsum(((pc >= 0.70) & (pi < 0.20)).astype(np.int32), out=P_scds[1:])
        info[st] = (s_seq, dm, am, P_int, P_scds)

    c = Counter()
    for plus, d_g, a_g, _canon, _ilen in true_intr:
        st = "+" if plus else "-"
        if (st, d_g, a_g) in pred_exact:
            continue
        s_seq, dm, am, P_int, P_scds = info[st]
        d, a = (d_g, a_g) if plus else (L - a_g, L - d_g)
        don_ok = (3 <= d <= L - 38 and dm[d] and s_seq[d:d + 2] in ("GT", "GC", "AT"))
        acc_ok = (37 <= a <= L - 3 and am[a - 1] and s_seq[a - 2:a] in ("AG", "AC"))
        if a - d > max_intron:
            c["too_long"] += 1
        elif not don_ok or not acc_ok:
            if not don_ok and not acc_ok:
                c["both_not_cand"] += 1
            elif not don_ok:
                c["don_not_cand"] += 1
            else:
                c["acc_not_cand"] += 1
        elif max_intron_cds_bp > 0 and int(P_scds[a] - P_scds[d]) > max_intron_cds_bp:
            c["cds_break"] += 1
        elif any(abs(pd_ - d_g) <= 50 and abs(pa_ - a_g) <= 50
                 for pd_, pa_ in pred_by_st[st]):
            c["shifted_<=50bp"] += 1
        elif float(P_int[a] - P_int[d]) < 0.0:
            c["int_sc_neg"] += 1
        else:
            c["other_skipped"] += 1
    return dict(c)


def _site_peak_stats(p_site, ref_rows, L, half=6):
    by_tx = {}
    for tx, st, iv in ref_rows:
        by_tx.setdefault((tx, st), []).append(iv)
    pts = {"start": [], "stop": [], "don": [], "acc": []}
    for (_tx, st), ivs in by_tx.items():
        ivs = sorted(ivs)
        s0, e0 = ivs[0][0], ivs[-1][1]
        if e0 > L or s0 < 0:
            continue
        if st == "+":
            pts["start"].append((s0, S_START_P))
            pts["stop"].append((max(0, e0 - 3), S_STOP_P))
            for i in range(len(ivs) - 1):
                pts["don"].append((ivs[i][1], S_DON_P))
                pts["acc"].append((ivs[i + 1][0] - 1, S_ACC_P))
        else:
            pts["start"].append((e0 - 1, S_START_M))
            pts["stop"].append((min(L - 1, s0 + 2), S_STOP_M))
            for i in range(len(ivs) - 1):
                pts["don"].append((ivs[i + 1][0] - 1, S_DON_M))
                pts["acc"].append((ivs[i][1], S_ACC_M))
    out = {}
    for k, items in pts.items():
        if not items:
            continue
        ge05 = pk = 0
        vals = []
        for pos, ch in items:
            v = float(p_site[pos, ch])
            vals.append(v)
            ge05 += v >= 0.05
            lo, hi = max(0, pos - half), min(L, pos + half + 1)
            pk += (int(p_site[lo:hi, ch].argmax()) + lo == pos)
        n = len(items)
        out[k] = {
            "n": n, "p>=0.05": round(ge05 / n, 3),
            "peak_acc": round(pk / n, 3),
            "med_p": round(float(np.median(vals)), 3),
        }
    return out


def _boundary_summary(seq_u, p_site, ref_rows, genes):
    c = classify_contig("c", {"c": ref_rows}, genes, seq_u)
    ref, preds = c["ref"], c["preds"]
    counts = Counter()
    start_shifts = []
    up = model_pref = 0
    trans = Counter()
    for p in preds:
        if p["class"] != "boundary":
            continue
        t = ref[p["ref_hits"][0]]
        plus = t["strand"] == "+"
        pe, te = sorted(p["exons"]), sorted(t["exons"])
        last = len(pe) - 1
        for i, ((ps, pe_), (ts, te_)) in enumerate(zip(pe, te)):
            for end_name, d in (("lo", ps - ts), ("hi", pe_ - te_)):
                if d == 0:
                    continue
                if (i == 0 and end_name == "lo" and plus) or (
                        i == last and end_name == "hi" and not plus):
                    counts["start"] += 1
                    signed = (ps - ts) if plus else (te_ - pe_)
                    start_shifts.append(signed)
                    if signed < 0:
                        up += 1
                    if plus:
                        tc, pc = seq_u[ts:ts + 3], seq_u[ps:ps + 3]
                        pt, pp_s = float(p_site[ts, S_START_P]), float(p_site[ps, S_START_P])
                    else:
                        tc = revcomp(seq_u[te_ - 3:te_])
                        pc = revcomp(seq_u[pe_ - 3:pe_])
                        pt, pp_s = float(p_site[te_ - 1, S_START_M]), float(p_site[pe_ - 1, S_START_M])
                    trans[f"{tc}->{pc}"] += 1
                    if pt > pp_s:
                        model_pref += 1
                elif (i == last and end_name == "hi" and plus) or (
                        i == 0 and end_name == "lo" and not plus):
                    counts["stop"] += 1
                else:
                    counts["splice"] += 1
    med_abs = int(np.median(np.abs(start_shifts))) if start_shifts else 0
    return {
        "nz": dict(counts),
        "start_up": up, "start_down": len(start_shifts) - up,
        "start_med_bp": med_abs, "model_pref_true": model_pref,
        "top_codons": trans.most_common(5),
    }


SWEEP_CONFIGS = [
    ("prod_default", {}),
    # Operon-overlap constraint axis: most genuine prokaryotic overlaps
    # are 1-4 bp (ATGA/TAATG); 60 bp tolerance lets start extension into
    # the upstream operon gene chain freely (median upstream extension
    # in B. subtilis is only ~9 nt but the allowance enables it).
    ("ov15", dict(max_prok_ov=15)),
    ("ov4", dict(max_prok_ov=4)),
    # Phase-evidence axis: upstream extension into a different-frame
    # neighbor should incur a phase mismatch cost; w_phase=0.5 may be
    # too weak relative to the exon-body reward.
    ("wphase1.5", dict(w_phase=1.5)),
    ("wphase3", dict(w_phase=3.0)),
    # Start-site evidence axis.
    ("wsite20", dict(w_site=20.0)),
    # Combined priors if single axes are insufficient.
    ("ov15_wph1.5", dict(max_prok_ov=15, w_phase=1.5)),
    # Intron-economics axis (chicken/rice): flat per-intron penalty vs
    # floor on accumulated intron-span cost. Rice misses are dominated
    # by int_sc_neg (long introns unaffordable); chicken by other_skipped
    # (path competition, indirectly helped by cheaper introns too).
    ("penint15", dict(pen_intron=-15.0)),
    ("penint5", dict(pen_intron=-5.0)),
    ("cap20", dict(int_span_cap=-20.0)),
    ("cap10", dict(int_span_cap=-10.0)),
    ("pi5_cap20", dict(pen_intron=-5.0, int_span_cap=-20.0)),
    # RBS axis (prok start selection): adaptive per-contig SD weight.
    # The audit showed the signal is real (z=22.7 in bsub) but absent
    # in Mycoplasma -- adaptive scaling should protect SD-poor genomes.
    ("rbs5", dict(w_rbs=5.0)),
    ("rbs10", dict(w_rbs=10.0)),
    ("rbs20", dict(w_rbs=20.0)),
    # Universal calibration grid (plan sec 4.2.2): gene-split penalty
    # vs site weight vs correlated-base state scaling. Accept only if
    # neutral-or-better across ALL regimes.
    ("pg90", dict(pen_gene=-90.0)),
    ("pg140", dict(pen_gene=-140.0)),
    ("wsite6", dict(w_site=6.0)),
    ("wsite10", dict(w_site=10.0)),
    ("ss05", dict(state_scale=0.5)),
    ("pg90_ws10", dict(pen_gene=-90.0, w_site=10.0)),
    ("pg90_ss05", dict(pen_gene=-90.0, state_scale=0.5)),
    ("ws10_ss05", dict(w_site=10.0, state_scale=0.5)),
    ("pg90_ws10_ss05", dict(pen_gene=-90.0, w_site=10.0,
                           state_scale=0.5)),
]


def _run_decode(seq, res, p_state, p_site, p_phase, stops, starts, euk, cfg):
    if not cfg:
        return decode_with_refiner(
            None, seq, res, stops=stops, starts=starts, euk=euk,
            p_state=p_state, p_site=p_site, p_phase=p_phase)
    seq_u = seq.upper()
    L = len(seq_u)
    p_st = _unweight_state(p_state)
    max_intron = clade_max_intron(res) if euk else 0
    genes = []
    genes += _viterbi_decode_strand(
        seq_u, "+", L,
        p_st[:, ST_CDS_P] + p_st[:, ST_DUAL],
        p_st[:, ST_INT_P], p_st[:, ST_CDS_M],
        p_site[:, S_START_P], p_site[:, S_STOP_P],
        p_site[:, S_DON_P], p_site[:, S_ACC_P],
        p_phase[:, :3] if p_phase is not None else None,
        euk=euk, stops=stops, starts=starts, max_intron=max_intron, **cfg)
    genes += _viterbi_decode_strand(
        revcomp(seq_u), "-", L,
        p_st[::-1, ST_CDS_M] + p_st[::-1, ST_DUAL],
        p_st[::-1, ST_INT_M], p_st[::-1, ST_CDS_P],
        p_site[::-1, S_START_M], p_site[::-1, S_STOP_M],
        p_site[::-1, S_DON_M], p_site[::-1, S_ACC_M],
        p_phase[::-1, 3:] if p_phase is not None else None,
        euk=euk, stops=stops, starts=starts, max_intron=max_intron, **cfg)
    return sorted(_nonoverlap_select(genes),
                  key=lambda g: (g["start"], g["end"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sweep", action="store_true",
                    help="Test SWEEP_CONFIGS on each genome's cached tracks")
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
    configs = SWEEP_CONFIGS if args.sweep else [SWEEP_CONFIGS[0]]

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
        t_nn = time.time() - t0

        ref_mask = np.zeros(L, dtype=bool)
        for _tx, _st, (s, e) in rows_all:
            ref_mask[max(0, s):min(L, e)] = True
        raw_p = (p_state[:, ST_CDS_P] + p_state[:, ST_CDS_M]
                 + p_state[:, ST_DUAL]) >= 0.5
        tp = int((raw_p & ref_mask).sum())
        raw_f1 = 2 * tp / max(1, int(ref_mask.sum()) + int(raw_p.sum()))
        # Stage-1 baseline: expand the binned p_coding track to base
        # level and score against the same mask. The comparison
        # s1 -> refiner -> decoded attributes failure to base model,
        # refiner, or decoder respectively.
        Bw = res.bin_width
        s1_base = np.repeat(res.p_coding, Bw)[:L] >= 0.5
        if len(s1_base) < L:
            s1_base = np.pad(s1_base, (0, L - len(s1_base)))
        tp1 = int((s1_base & ref_mask).sum())
        s1_f1 = 2 * tp1 / max(1, int(ref_mask.sum()) + int(s1_base.sum()))
        sites = _site_peak_stats(p_site, rows_canon, L)
        true_intr = _true_introns(rows_canon, L, seq_u)
        n_ti = len(true_intr)

        max_intron = clade_max_intron(res) if euk else 0
        phy = (res.taxon.names.get("phylum") if getattr(res, "taxon", None) else None)
        print(f"\n================ {name} ({res.contig}, L={L:,}, euk={euk}, "
              f"gc={c_gcode}, phy={phy}, max_int={max_intron}) "
              f"[nn={t_nn:.1f}s] ================", flush=True)
        print(f"  CASCADE stage1_p_coding nucF1={s1_f1:.4f} -> "
              f"refiner RAW nucF1={raw_f1:.4f} | RAW sites={sites}", flush=True)

        for cname, cfg in configs:
            t1 = time.time()
            genes = _run_decode(
                seq, res, p_state, p_site, p_phase,
                stops=c_stops, starts=starts, euk=euk, cfg=cfg)
            t_vit = time.time() - t1

            f1_all = _nuc_exon_f1(rows_all, genes)
            f1_can = _nuc_exon_f1(rows_canon, genes)
            pred_intr = {(g["strand"], d, a) for g in genes
                         for d, a in g.get("introns", [])}
            n_exact = sum(1 for plus, d, a, _c, _l in true_intr
                          if (("+" if plus else "-"), d, a) in pred_intr)
            s = summarize({res.contig: classify_contig(
                res.contig, {res.contig: rows_canon}, genes, seq)})
            bdiag = _boundary_summary(seq_u, p_site, rows_canon, genes)
            imiss = _intron_miss_summary(
                seq_u, p_state, p_site, true_intr, genes, euk=euk,
                max_intron=max_intron)
            intr_str = (f" | intr={n_exact}/{n_ti} ({100*n_exact/n_ti:.1f}%, pred={len(pred_intr)})"
                        if n_ti else "")
            print(f"  [{cname} {t_vit:.2f}s] ALL: nuc={f1_all['nucleotide']['f1']:.4f} "
                  f"exon={f1_all['exon']['f1']:.4f} | "
                  f"CANON: nuc={f1_can['nucleotide']['f1']:.4f} "
                  f"exon={f1_can['exon']['f1']:.4f} "
                  f"(sn={f1_can['exon']['sn']:.4f} sp={f1_can['exon']['sp']:.4f})"
                  f"{intr_str}", flush=True)
            print(f"    pred={s['pred_classes']} | bnd={bdiag}", flush=True)
            if imiss:
                print(f"    intron_miss={imiss}", flush=True)


if __name__ == "__main__":
    main()
