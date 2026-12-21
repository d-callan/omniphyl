#!/usr/bin/env python3
"""Pinpoint where exon F1 is lost: model signal vs decoder vs multi-isoform metric.

Runs refiner_tracks ONCE per contig, then reports:
  1. Raw per-base p_state CDS F1 (pre-decoder) vs decoded nuc/exon F1
     (both all-isoform and canonical-isoform reference sets).
  2. Raw p_site exact peak accuracy (+-6 bp argmax) for start/stop/donor/acceptor.
  3. Boundary-error breakdown: start/stop/splice shift bp, upstream vs
     downstream start bias, true->pred start-codon transitions, and how
     often p_start[true] > p_start[pred] (model right, decoder wrong).
  4. split_part breakdown: same-strand overlapping preds (allowed by
     _nonoverlap_select max_overlap_frac=0.5) vs non-overlapping splits.
  5. Intron death funnel for canonical eukaryotic introns:
     matched_exact / matched_12bp / drop_1_no_locus / drop_2_no_cand
     (sub-cause) / drop_3_not_in_chains / drop_4_not_in_orfs /
     drop_5_nonoverlap.

Usage:
  python scripts/diagnose_decoder.py --ckpt bundled.pt \
    --panel name,res.pkl,ref.gff[,contig] [--panel ...] [--device cuda]
"""
import argparse
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_errors import classify_contig, summarize  # noqa: E402
from eval_genes import parse_cds, _merge, _overlap_len, _metrics  # noqa: E402
from eval_refiner_panel import _pick_contig, _nuc_exon_f1  # noqa: E402
from train_refiner import parse_training_gff, canonical_txs  # noqa: E402
from omniphyl.annotate import (  # noqa: E402
    STARTS, _gcode_stops, _scan_codon_counts, infer_gcode,
    _intron_prior, _spliced, _nonoverlap_select, _exon_bounds)
from omniphyl.encode import GCODE_STARTS  # noqa: E402
from omniphyl.io import revcomp  # noqa: E402
from omniphyl.refiner import (  # noqa: E402
    load_refiner, refiner_tracks, decode_with_refiner, clade_max_intron,
    _refiner_loci, _refiner_intron_candidates, _refiner_intron_chains,
    _refiner_orfs,
    ST_CDS_P, ST_CDS_M, ST_INT_P, ST_INT_M, ST_DUAL,
    S_START_P, S_STOP_P, S_DON_P, S_ACC_P,
    S_START_M, S_STOP_M, S_DON_M, S_ACC_M,
    DEC_RUN_PINT, DEC_RUN_RATIO, DEC_RUN_PEAK, DEC_PAIR_LL, DEC_MIN_EXON)


def _canon_rows(gff_path: str, seqid: str):
    d = parse_training_gff(gff_path).get(seqid)
    if not d:
        return []
    keep = canonical_txs(d["cds"], d["tx2gene"], d["mane"])
    return [(tx, rec["strand"], iv)
            for tx, rec in d["cds"].items() if tx in keep
            for iv in rec["ivs"]]


def _raw_state_nuc_f1(p_state, ref_rows, L):
    ref_mask = np.zeros(L, dtype=bool)
    for _tx, _st, (s, e) in ref_rows:
        ref_mask[max(0, s):min(L, e)] = True
    p_cds = p_state[:, ST_CDS_P] + p_state[:, ST_CDS_M] + p_state[:, ST_DUAL]
    pred_mask = p_cds >= 0.5
    tp = int((pred_mask & ref_mask).sum())
    return _metrics(tp, int(ref_mask.sum()), int(pred_mask.sum()))


def _site_peak_stats(p_site, ref_rows, L, half=6):
    """Exact-pos >=0.05/0.20 and +-half argmax hit rate for canonical sites."""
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
        ge05 = ge20 = pk = 0
        vals = []
        for pos, ch in items:
            v = float(p_site[pos, ch])
            vals.append(v)
            ge05 += v >= 0.05
            ge20 += v >= 0.20
            lo, hi = max(0, pos - half), min(L, pos + half + 1)
            pk += (int(p_site[lo:hi, ch].argmax()) + lo == pos)
        n = len(items)
        out[k] = {
            "n": n, "p>=0.05": round(ge05 / n, 3),
            "p>=0.20": round(ge20 / n, 3),
            "peak_acc": round(pk / n, 3),
            "med_p": round(float(np.median(vals)), 3),
        }
    return out


def _start_and_split_diag(seq_u, L, p_site, p_phase, ref_rows, genes):
    """Diagnose boundary start shifts and split_part same-strand overlaps."""
    c = classify_contig("c", {"c": ref_rows}, genes, seq_u)
    ref, preds = c["ref"], c["preds"]

    # Boundary start-shift diagnosis
    start_shifts = []
    codon_trans = Counter()
    model_preferred_true = 0
    upstream_ext = 0
    stop_nonzero = splice_nonzero = start_nonzero = 0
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
                    start_nonzero += 1
                    # signed shift in transcript coords: <0 means pred extended upstream
                    signed = (ps - ts) if plus else (te_ - pe_)
                    start_shifts.append(signed)
                    if signed < 0:
                        upstream_ext += 1
                    if plus:
                        tc = seq_u[ts:ts + 3]
                        pc = seq_u[ps:ps + 3]
                        pt = float(p_site[ts, S_START_P])
                        pp_s = float(p_site[ps, S_START_P])
                    else:
                        tc = revcomp(seq_u[te_ - 3:te_])
                        pc = revcomp(seq_u[pe_ - 3:pe_])
                        pt = float(p_site[te_ - 1, S_START_M])
                        pp_s = float(p_site[pe_ - 1, S_START_M])
                    codon_trans[f"{tc}->{pc}"] += 1
                    if pt > pp_s:
                        model_preferred_true += 1
                elif (i == last and end_name == "hi" and plus) or (
                        i == 0 and end_name == "lo" and not plus):
                    stop_nonzero += 1
                else:
                    splice_nonzero += 1

    # split_part: same-strand overlap among predicted genes
    by_st = {"+": [], "-": []}
    for i, p in enumerate(preds):
        by_st[p["strand"]].append((i, p["span"][0], p["span"][1], p))
    same_ov_idx = set()
    for st, arr in by_st.items():
        arr.sort(key=lambda x: x[1])
        for a_i in range(len(arr)):
            idx1, s1, e1, _ = arr[a_i]
            for b_i in range(a_i + 1, len(arr)):
                idx2, s2, e2, _ = arr[b_i]
                if s2 >= e1:
                    break
                same_ov_idx.add(idx1)
                same_ov_idx.add(idx2)

    n_split = sum(1 for p in preds if p["class"] == "split_part")
    split_same_ov = sum(1 for i, p in enumerate(preds)
                        if p["class"] == "split_part" and i in same_ov_idx)
    total_same_ov = len(same_ov_idx)

    # Check phase support of same-strand overlapping preds (lower-scoring partner)
    low_phase_ov = 0
    if p_phase is not None:
        for i in same_ov_idx:
            g = genes[i]
            exons = [(s, e + 1) for s, e in _exon_bounds(g)]
            if g["strand"] == "+":
                coords = np.concatenate([np.arange(s, e) for s, e in exons])
                psup = float(p_phase[coords, np.arange(len(coords)) % 3].mean())
            else:
                coords = np.concatenate(
                    [np.arange(e - 1, s - 1, -1) for s, e in reversed(exons)])
                psup = float(p_phase[coords, 3 + np.arange(len(coords)) % 3].mean())
            if psup < 0.5:
                low_phase_ov += 1

    return {
        "boundary_nonzero": {"start": start_nonzero, "stop": stop_nonzero,
                             "splice": splice_nonzero},
        "start_shift_n": len(start_shifts),
        "start_upstream_ext": upstream_ext,
        "start_model_preferred_true": model_preferred_true,
        "start_codon_trans_top6": codon_trans.most_common(6),
        "n_split_part": n_split,
        "split_part_same_strand_ov": split_same_ov,
        "all_preds_same_strand_ov": total_same_ov,
        "same_strand_ov_low_phase(<0.5)": low_phase_ov,
    }


def _decode_and_funnel(seq_u, L, p_state, p_site, p_phase, res, ref_rows,
                       stops, starts, euk):
    """Single-pass decode + canonical intron death funnel (avoids decoding twice)."""
    by_tx = {}
    for tx, st, iv in ref_rows:
        by_tx.setdefault((tx, st), []).append(iv)
    true_by_strand = {"+": set(), "-": set()}
    true_tx_chains = {"+": [], "-": []}
    for (_tx, st), ivs in by_tx.items():
        ivs = sorted(ivs)
        ch = []
        for i in range(len(ivs) - 1):
            d, a = ivs[i][1], ivs[i + 1][0]
            if 0 < d < a < L:
                iv = (d, a) if st == "+" else (L - a, L - d)
                true_by_strand[st].add(iv)
                ch.append(iv)
        if ch:
            true_tx_chains[st].append(tuple(sorted(ch)))

    max_intron = clade_max_intron(res)
    min_intron = 35
    site_thr = 0.05
    iprior = _intron_prior(res)
    mu, sigma, alpha = iprior
    funnel = Counter()
    cand_sub = Counter()
    tx_chain_stats = Counter()
    locus_sizes = []
    chain_neg_prior = 0

    all_genes = []
    strand_locus_info = {}
    strand_arrays = {}

    for strand in ("+", "-"):
        if strand == "+":
            s_seq = seq_u
            p_cds = p_state[:, ST_CDS_P] + p_state[:, ST_DUAL]
            p_int = p_state[:, ST_INT_P]
            p_other = p_state[:, ST_CDS_M]
            p_start, p_stop = p_site[:, S_START_P], p_site[:, S_STOP_P]
            p_don, p_acc = p_site[:, S_DON_P], p_site[:, S_ACC_P]
            pp = p_phase[:, :3] if p_phase is not None else None
        else:
            s_seq = revcomp(seq_u)
            p_cds = p_state[::-1, ST_CDS_M] + p_state[::-1, ST_DUAL]
            p_int = p_state[::-1, ST_INT_M]
            p_other = p_state[::-1, ST_CDS_P]
            p_start = p_site[::-1, S_START_M]
            p_stop = p_site[::-1, S_STOP_M]
            p_don = p_site[::-1, S_DON_M]
            p_acc = p_site[::-1, S_ACC_M]
            pp = p_phase[::-1, 3:] if p_phase is not None else None
        p_bg = 1.0 - p_cds
        loci = _refiner_loci(p_cds, p_int, 0.45, L, bridge=max_intron)

        locus_info = []
        for lo, hi in loci:
            cands = (_refiner_intron_candidates(
                s_seq, lo, hi, min_intron, max_intron, p_don, p_acc,
                p_int, p_cds, (), site_thr) if euk else [])
            chains = _refiner_intron_chains(
                cands, iprior, s_seq=s_seq, lo=lo, hi=hi, stops=stops)
            intron_ll = {(d, a): ll for ll, d, a in cands}
            orf_iv_all = set()
            loc_genes = {}
            for ch in chains:
                seq_s, pos = _spliced(s_seq, lo, hi, ch)
                for g in _refiner_orfs(
                        seq_s, pos, lo, hi, ch, strand, L, res, stops,
                        90, s_seq, p_cds, p_int, p_other, p_bg,
                        p_start, p_stop, [], intron_ll, starts, pp=pp):
                    if euk:
                        ivs_s = (g["introns"] if strand == "+"
                                 else [(L - a, L - d) for d, a in g["introns"]])
                        for iv in ivs_s:
                            orf_iv_all.add(iv)
                    se = g["end"] if strand == "+" else g["start"]
                    if se not in loc_genes or g["score"] > loc_genes[se]["score"]:
                        loc_genes[se] = g
            all_genes.extend(loc_genes.values())
            if euk:
                win_ivs = set()
                for g in loc_genes.values():
                    ivs_s = (g["introns"] if strand == "+"
                             else [(L - a, L - d) for d, a in g["introns"]])
                    win_ivs.update(ivs_s)
                chain_ivs = {iv for ch in chains for iv in ch}
                multi_ivs = {iv for ch in chains if len(ch) >= 2 for iv in ch}
                chain_sets = [set(ch) for ch in chains]
                locus_info.append((lo, hi, intron_ll, chain_ivs, multi_ivs,
                                   chain_sets, orf_iv_all, win_ivs))
        if euk:
            strand_locus_info[strand] = locus_info
            strand_arrays[strand] = (s_seq, p_cds, p_int, p_don, p_acc)

    seen, uniq = set(), []
    for g in sorted(all_genes, key=lambda x: -x.get("score", 0.0)):
        key = (g["start"], g["end"], g["strand"])
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    final_genes = sorted(_nonoverlap_select(uniq),
                         key=lambda g: (g["start"], g["end"]))
    if not euk:
        return final_genes, {}

    final_by_strand = {"+": set(), "-": set()}
    for g in final_genes:
        st = g["strand"]
        for d, a in g.get("introns", []):
            if st == "+":
                final_by_strand["+"].add((d, a))
            else:
                final_by_strand["-"].add((L - a, L - d))

    for strand in ("+", "-"):
        truth = true_by_strand[strand]
        if not truth:
            continue
        locus_info = strand_locus_info[strand]
        s_seq, p_cds, p_int, p_don, p_acc = strand_arrays[strand]

        # Gene-level: for multi-intron genes whose introns are ALL in intron_ll,
        # does ANY proposed chain contain the full true intron set?
        for tch in true_tx_chains[strand]:
            if len(tch) < 2:
                continue
            loc = next((x for x in locus_info
                        if x[0] <= tch[0][0] and tch[-1][1] <= x[1]), None)
            if loc is None:
                tx_chain_stats["multi_tx_not_in_1_locus"] += 1
                continue
            intron_ll, chain_sets = loc[2], loc[5]
            if not all(iv in intron_ll for iv in tch):
                tx_chain_stats["multi_tx_missing_cand"] += 1
                continue
            ts = set(tch)
            if any(ts.issubset(cs) for cs in chain_sets):
                tx_chain_stats["multi_tx_full_chain_proposed"] += 1
            else:
                tx_chain_stats["multi_tx_ALL_cands_present_BUT_no_chain"] += 1

        fset = final_by_strand[strand]
        for d, a in truth:
            if (d, a) in fset:
                funnel["matched_exact"] += 1
                continue
            if any(abs(d - fd) <= 12 and abs(a - fa) <= 12 for fd, fa in fset):
                funnel["matched_within_12bp"] += 1
                continue
            # Find covering locus
            loc = next((x for x in locus_info if x[0] <= d and a <= x[1]), None)
            if loc is None:
                # Distinguish split across 2 loci vs completely uncovered
                cov_d = any(x[0] <= d <= x[1] for x in locus_info)
                cov_a = any(x[0] <= a <= x[1] for x in locus_info)
                if cov_d and cov_a:
                    funnel["drop_1_split_across_loci"] += 1
                elif cov_d or cov_a:
                    funnel["drop_1_partial_locus"] += 1
                else:
                    funnel["drop_1_no_locus"] += 1
                continue
            lo, hi, intron_ll, chain_ivs, multi_ivs, _cs, orf_iv_all, win_ivs = loc
            if (d, a) not in intron_ll:
                funnel["drop_2_no_cand"] += 1
                ilen = a - d
                dm, am = s_seq[d:d + 2], s_seq[a - 2:a]
                if not (min_intron <= ilen <= max_intron):
                    cand_sub["bad_len"] += 1
                elif not ((dm in ("GT", "GC") and am == "AG")
                          or (dm == "AT" and am == "AC")):
                    cand_sub["non_canon_motif"] += 1
                elif p_don[d] < site_thr or p_acc[a - 1] < site_thr:
                    cand_sub["site_below_0.05_exact"] += 1
                else:
                    # Check pair ll directly
                    step_d = float(p_cds[max(lo, d - 4):d].mean()
                                   - p_int[max(lo, d - 4):d].mean()
                                   + p_int[d:min(hi, d + 4)].mean()
                                   - p_cds[d:min(hi, d + 4)].mean())
                    step_a = float(p_int[max(lo, a - 4):a].mean()
                                   - p_cds[max(lo, a - 4):a].mean()
                                   + p_cds[a:min(hi, a + 4)].mean()
                                   - p_int[a:min(hi, a + 4)].mean())
                    ll = (math.log(max(float(p_don[d]), 1e-6))
                          + math.log(max(float(p_acc[a - 1]), 1e-6))
                          + float(np.log(np.clip(p_int[d:a], 1e-6, 1)).mean())
                          - float(np.log(np.clip(p_cds[d:a], 1e-6, 1)).mean())
                          + 1.5 * (step_d + step_a)
                          + (0.3 if dm == "GT" else 0.0))
                    if ll <= DEC_PAIR_LL:
                        cand_sub["pair_ll<=DEC_PAIR_LL"] += 1
                    else:
                        # Either outside run window or pruned by top-8
                        mask = ((p_int[d:a] >= DEC_RUN_PINT)
                                & (p_int[d:a] >= DEC_RUN_RATIO * p_cds[d:a]))
                        if p_int[d:a].max() < DEC_RUN_PEAK or mask.sum() < min_intron - 20:
                            cand_sub["no_intron_run"] += 1
                        else:
                            cand_sub["run_window_or_top8_cap"] += 1
                continue
            if (d, a) not in chain_ivs:
                funnel["drop_3_not_in_chains"] += 1
                locus_sizes.append(len(intron_ll))
                if intron_ll[(d, a)] - alpha * abs((a - d) - mu) / sigma <= 0:
                    chain_neg_prior += 1
                continue
            if (d, a) not in multi_ivs and (d, a) in chain_ivs:
                funnel["drop_3b_singleton_only_not_in_beam"] += 1
                locus_sizes.append(len(intron_ll))
                if intron_ll[(d, a)] - alpha * abs((a - d) - mu) / sigma <= 0:
                    chain_neg_prior += 1
                continue
            if (d, a) not in orf_iv_all:
                funnel["drop_4a_rejected_in_orfs"] += 1
                locus_sizes.append(len(intron_ll))
                continue
            if (d, a) not in win_ivs:
                funnel["drop_4b_lost_stop_edge_arb"] += 1
                continue
            funnel["drop_5_nonoverlap_select"] += 1

    out = {"iprior": iprior, "max_intron": max_intron,
           "funnel": dict(funnel), "no_cand_sub": dict(cand_sub),
           "multi_intron_tx": dict(tx_chain_stats)}
    if locus_sizes:
        out["drop3_4_locus_ncands_med_p90"] = [
            int(np.median(locus_sizes)),
            int(np.percentile(locus_sizes, 90))]
        out["drop3_neg_after_prior"] = chain_neg_prior
    return final_genes, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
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

        import time
        t0 = time.time()
        p_state, p_site, p_phase = refiner_tracks(
            ref, seq_u, res, gcode=c_gcode, device=args.device, batch_size=32)
        t1 = time.time()
        genes, ifun = _decode_and_funnel(
            seq_u, L, p_state, p_site, p_phase, res, rows_canon,
            c_stops, starts, euk)
        t2 = time.time()

        raw_nuc = _raw_state_nuc_f1(p_state, rows_all, L)
        f1_all = _nuc_exon_f1(rows_all, genes)
        f1_can = _nuc_exon_f1(rows_canon, genes)
        sites = _site_peak_stats(p_site, rows_canon, L)
        bs = _start_and_split_diag(seq_u, L, p_site, p_phase, rows_canon, genes)

        print(f"\n================ {name} ({res.contig}, L={L:,}, euk={euk}, gc={c_gcode}) "
              f"[nn={t1-t0:.1f}s dec={t2-t1:.1f}s] ================", flush=True)
        print(f"  RAW p_state nucF1:  {raw_nuc['f1']:.4f} (sn={raw_nuc['sn']:.4f} sp={raw_nuc['sp']:.4f})", flush=True)
        print(f"  DECODED (all iso):  nucF1={f1_all['nucleotide']['f1']:.4f}  "
              f"exonF1={f1_all['exon']['f1']:.4f} (sn={f1_all['exon']['sn']:.4f} sp={f1_all['exon']['sp']:.4f})", flush=True)
        print(f"  DECODED (canon):    nucF1={f1_can['nucleotide']['f1']:.4f}  "
              f"exonF1={f1_can['exon']['f1']:.4f} (sn={f1_can['exon']['sn']:.4f} sp={f1_can['exon']['sp']:.4f})", flush=True)
        print("  RAW site heads (canon):", sites, flush=True)
        print("  START & SPLIT diag (canon):", bs, flush=True)
        if ifun:
            print("  INTRON funnel (canon):", ifun, flush=True)


if __name__ == "__main__":
    main()
