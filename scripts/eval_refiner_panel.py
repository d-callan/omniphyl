#!/usr/bin/env python3
"""Fixed-panel refiner checkpoint evaluation.

For each ``--panel name,res.pkl,ref.gff[,contig]`` entry: loads the
refiner ckpt, recomputes per-base posteriors + decodes genes fresh
(never uses cached r.genes), then reports

  intron recall   true GFF introns whose donor/acceptor are matched
                  within 12 bp by a predicted intron
  signal stats    p_int_max / run_cov / p_don / p_acceptor quantiles
                  on matched vs unmatched true introns, plus the
                  unmatched-bucket breakdown (no_state_signal /
                  no_sites / no_motif / gated_elsewhere)
  gene classes    eval_errors reference/prediction class summary

Usage:
  python scripts/eval_refiner_panel.py --ckpt refiner.pt \
      --panel pvivax,/tmp/.../pvivax.res.pkl,/tmp/.../region_ref.gff \
      --panel hb3,/tmp/eval_out/...HB3....res.pkl,/tmp/eval_refs/....gff,PfHB3_09 \
      --out panel_report.json [--device cpu]

Contig defaults to the largest annotated contig present in both the
res.pkl results and the GFF. Per-contig genetic code is resolved
(explicit --gcode > res.gcode > pkl['gcode']) and drives both the
stop set (_gcode_stops) and, on prokaryotic/mitochondrial contigs,
the start set (GCODE_STARTS) -- matching run_annotate so panel
metrics reflect production decoding.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_genes import (parse_cds, _merge, _overlap_len,  # noqa: E402
                        _metrics)
from eval_errors import classify_contig, summarize     # noqa: E402
from omniphyl.annotate import (STOPS, STARTS,           # noqa: E402
                               _gcode_stops, _scan_codon_counts,
                               infer_gcode)
from omniphyl.encode import GCODE_STARTS               # noqa: E402
from omniphyl.refiner import (load_refiner, refiner_tracks,  # noqa: E402
                              decode_with_refiner,
                              ST_INT_P, ST_INT_M, ST_CDS_P, ST_CDS_M,
                              S_DON_P, S_ACC_P, S_DON_M, S_ACC_M)


def _true_introns(rows, L, seq):
    """[(plus, donor_gap, acceptor_gap, canon, ilen)] from CDS rows."""
    txs = {}
    for txid, strand, (s, e) in rows:
        txs.setdefault((txid, strand), []).append((s, e))
    out = []
    for (_txid, strand), ex in txs.items():
        ex = sorted(ex)
        plus = strand == "+"
        for i in range(len(ex) - 1):
            d, a = ex[i][1], ex[i + 1][0]
            ilen = a - d
            if ilen < 10 or a > L:
                continue
            if plus:
                don2, acc2 = seq[d:d + 2], seq[a - 2:a]
            else:
                don2 = {"AC": "GT", "GC": "GC"}.get(seq[a - 2:a], "??")
                acc2 = {"CT": "AG"}.get(seq[d:d + 2], "??")
            out.append((plus, d, a, don2 in ("GT", "GC")
                        and acc2 == "AG", ilen))
    return out


def _intron_diag(true_introns, pred_introns, p_state, p_site):
    stats = []
    for plus, d, a, canon, ilen in true_introns:
        st_i, st_c = (ST_INT_P, ST_CDS_P) if plus else (ST_INT_M,
                                                      ST_CDS_M)
        s_d, s_a = (S_DON_P, S_ACC_P) if plus else (S_DON_M, S_ACC_M)
        pi, pc = p_state[d:a, st_i], p_state[d:a, st_c]
        don_pos, acc_pos = (d, a - 1) if plus else (a - 1, d)
        mask = (pi >= 0.15) & (pi >= 0.35 * pc)
        stats.append({
            "len": ilen, "canon": canon,
            "p_int_max": float(pi.max()),
            "run_cov": float(mask.mean()),
            "p_don": float(p_site[max(0, don_pos - 3):don_pos + 4,
                                  s_d].max()),
            "p_acc": float(p_site[max(0, acc_pos - 3):acc_pos + 4,
                                  s_a].max()),
            "matched": any(abs(d - pd) <= 12 and abs(a - pa) <= 12
                           for pd, pa in pred_introns),
        })
    q = lambda v: [round(x, 3) for x in
                   np.percentile(v, [10, 50, 90])] if v else []
    rep = {"n_true": len(stats),
           "n_matched": sum(s["matched"] for s in stats)}
    # recall binned by intron length — the ToL gate S2-B needs the
    # 5-30 kb band (v1's 8192 bp chunk structurally misses those)
    rep["by_len"] = {}
    for lo, hi in ((0, 5000), (5000, 30000), (30000, None)):
        sub = [s for s in stats
               if lo <= s["len"] < (hi if hi is not None else 1 << 60)]
        rep["by_len"][f"{lo}_{hi if hi is not None else 'inf'}"] = {
            "n": len(sub),
            "n_matched": sum(s["matched"] for s in sub),
            "recall": round(sum(s["matched"] for s in sub) / len(sub),
                            4) if sub else None}
    for label, sub in (("matched", [s for s in stats if s["matched"]]),
                       ("unmatched", [s for s in stats
                                      if not s["matched"]])):
        if sub:
            rep[label] = {k: q([s[k] for s in sub]) for k in
                          ("p_int_max", "run_cov", "p_don", "p_acc")}
            rep[label]["n"] = len(sub)
            rep[label]["canon"] = sum(s["canon"] for s in sub)
    buckets = {"no_state_signal": 0, "no_sites": 0, "no_motif": 0,
               "gated_elsewhere": 0}
    for s in stats:
        if s["matched"]:
            continue
        if s["p_int_max"] < 0.25 or s["run_cov"] < 0.5:
            buckets["no_state_signal"] += 1
        elif s["p_don"] < 0.05 or s["p_acc"] < 0.05:
            buckets["no_sites"] += 1
        elif not s["canon"]:
            buckets["no_motif"] += 1
        else:
            buckets["gated_elsewhere"] += 1
    rep["unmatched_causes"] = buckets
    return rep


def _pick_contig(res_list, ref_rows, contig=None):
    avail = [r for r in res_list if r.contig in ref_rows]
    if contig:
        r = next((r for r in res_list if r.contig == contig), None)
        if r is None:
            sys.exit(f"contig {contig} not in res.pkl")
        return r
    if not avail:
        sys.exit("no res.pkl contig is annotated in the GFF")
    return max(avail, key=lambda r: r.length)


def _gene_exons(g) -> list:
    """Pred gene dict -> [(s,e)] exon intervals (span minus introns)."""
    ivs = [(g["start"], g["end"])]
    for d, a in sorted(g.get("introns", [])):
        ivs = [(s, e) for s0, e0 in ivs
               for s, e in ((s0, min(d, e0)), (max(a, s0), e0))
               if e > s]
    return ivs


def _nuc_exon_f1(ref_rows, genes) -> dict:
    """nucleotide + exon precision/recall of decoded genes vs ref CDS."""
    ref_iv = _merge([iv for _tx, _st, iv in ref_rows])
    pred_iv = _merge([ex for g in genes for ex in _gene_exons(g)])
    hit = _overlap_len(ref_iv, pred_iv)
    ref_ex = {(_st, s, e) for _tx, _st, (s, e) in ref_rows}
    pred_ex = {(g["strand"], s, e) for g in genes
               for s, e in _gene_exons(g)}
    return {"nucleotide": _metrics(hit, sum(e - s for s, e in ref_iv),
                                   sum(e - s for s, e in pred_iv)),
            "exon": _metrics(len(ref_ex & pred_ex), len(ref_ex),
                             len(pred_ex))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True,
                    help="refiner .pt checkpoint")
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]",
                    help="repeatable panel entry")
    ap.add_argument("--gcode", type=int, default=None,
                    help="override genetic code for all panels "
                         "(default: per-contig res.gcode, else "
                         "pkl['gcode'], else 1)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
    print(f"ckpt {args.ckpt}  cond_mode="
          f"{getattr(ref, 'cond_mode', 'full')}", flush=True)
    report = {"ckpt": args.ckpt,
              "cond_mode": getattr(ref, "cond_mode", "full"),
              "panels": {}}
    for spec in args.panel:
        parts = spec.split(",")
        if len(parts) < 3:
            sys.exit(f"bad --panel {spec!r}: want name,res_pkl,gff"
                     "[,contig]")
        name, res_pkl, gff = parts[:3]
        contig = parts[3] if len(parts) > 3 else None
        pkl = pickle.load(open(res_pkl, "rb"))
        ref_rows_all = parse_cds(gff)
        res = _pick_contig(pkl["results"], ref_rows_all, contig)
        seq = pkl["contig_seqs"][res.contig]
        seq_u = seq.upper()
        L = len(seq_u)
        # re-derive the per-contig code the way run_annotate does
        # (LLR over the res' own coding/frame tracks): res.gcode in
        # older pkls may carry a misassigned code from the pre-fix
        # boundary-bin stop scan, which would silently decode under
        # the wrong stop set.
        c_counts, c_total = _scan_codon_counts(seq_u, res)
        c_gcode = (args.gcode
                   or infer_gcode(res.taxon.names if res.taxon
                                  else {},
                                  getattr(res, "replicon", None),
                                  c_counts, c_total))
        c_stops = _gcode_stops(c_gcode)
        dom = (res.taxon.names.get("domain")
               if getattr(res, "taxon", None) else None)
        euk = dom == "Eukaryota"
        prok = dom in ("Bacteria", "Archaea", "Viruses")
        mt = getattr(res, "replicon", None) == "mitochondrion"
        starts = (GCODE_STARTS.get(c_gcode, STARTS)
                  if (prok or mt) else ("ATG",))

        p_state, p_site, p_phase = refiner_tracks(ref, seq_u, res,
                                         gcode=c_gcode,
                                         device=args.device)
        genes = decode_with_refiner(ref, seq, res, stops=c_stops,
                                    euk=euk, gcode=c_gcode,
                                    p_state=p_state, p_site=p_site,
                                    p_phase=p_phase,
                                    starts=starts,
                                    device=args.device)
        pred_intr = [(d, a) for g in genes
                     for d, a in g.get("introns", [])]
        intr = _intron_diag(
            _true_introns(ref_rows_all[res.contig], L, seq_u),
            pred_intr, p_state, p_site)
        s = summarize({res.contig: classify_contig(
            res.contig, ref_rows_all, genes, seq)})
        pi = np.maximum(p_state[:, ST_INT_P], p_state[:, ST_INT_M])
        f1 = _nuc_exon_f1(ref_rows_all[res.contig], genes)
        row = {"contig": res.contig, "domain": dom, "euk": euk,
               "gcode": c_gcode,
               "n_pred": len(genes), "n_pred_introns": len(pred_intr),
               "frac_bases_p_int>0.5": round(float((pi > 0.5).mean()),
                                             4),
               "nuc_f1": f1["nucleotide"]["f1"],
               "exon_f1": f1["exon"]["f1"],
               "intron": intr,
               "ref_classes": s["ref_classes"],
               "pred_classes": s["pred_classes"]}
        report["panels"][name] = row
        match = (f"{intr['n_matched']}/{intr['n_true']} "
                 f"({100 * intr['n_matched'] / max(intr['n_true'], 1):.1f}%)")
        print(f"{name}/{res.contig}: introns {match}  "
              f"nucF1={row['nuc_f1']}  exonF1={row['exon_f1']}  "
              f"pred_introns={len(pred_intr)}  "
              f"p_int>0.5 bases={row['frac_bases_p_int>0.5']}  "
              f"ref_exact={s['ref_classes'].get('exact', 0)} "
              f"wrong={s['ref_classes'].get('wrong_struct', 0)} "
              f"miss={s['ref_classes'].get('missed', 0)}  "
              f"extra={s['pred_classes'].get('extra', 0)} "
              f"split={s['pred_classes'].get('split_part', 0)}",
              flush=True)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
