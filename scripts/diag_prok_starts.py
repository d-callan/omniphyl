#!/usr/bin/env python3
"""Diagnose prokaryotic start-codon selection in refiner decodes.

For each decoded single-exon gene overlapping exactly one reference
transcript (or exactly matching one), measure:
  1. signed start offset (pred_start - ref_start in transcription
     orientation, so negative = pred extends 5' upstream of ref)
  2. whether the pred exactly matches one ref tx it overlaps (merged-
     classification artifact: perfect operon gene overlapping a neighbor)
  3. p_start at the annotated vs chosen start codon

Usage:
  python scripts/diag_prok_starts.py res.pkl ref.gff refiner.pt \
      [--device cpu] [--contig X] [--out diag.json]
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_genes import parse_cds  # noqa: E402
from eval_errors import classify_contig  # noqa: E402
from eval_refiner_panel import _pick_contig, _gene_exons  # noqa: E402
from omniphyl.annotate import (_gcode_stops, _scan_codon_counts,  # noqa: E402
                               infer_gcode)
from omniphyl.encode import GCODE_STARTS  # noqa: E402
from omniphyl.io import revcomp  # noqa: E402
from omniphyl.refiner import (load_refiner, refiner_tracks,  # noqa: E402
                              decode_with_refiner,
                              ST_CDS_P, ST_CDS_M, ST_DUAL,
                              S_START_P, S_START_M)


def _start_of(p):
    """classify_contig pred dict -> transcription-oriented start coord.

    Pred exons are already 0-based half-open in classify output.
    """
    ex = sorted(p["exons"])
    return ex[0][0] if p["strand"] == "+" else ex[-1][1]


def _ref_start(t):
    ex = sorted(t["exons"])
    return ex[0][0] if t["strand"] == "+" else ex[-1][1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("res_pkl")
    ap.add_argument("ref_gff")
    ap.add_argument("refiner_pt")
    ap.add_argument("--contig", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = load_refiner(args.refiner_pt, device=args.device)
    pkl = pickle.load(open(args.res_pkl, "rb"))
    ref_rows_all = parse_cds(args.ref_gff)
    res = _pick_contig(pkl["results"], ref_rows_all, args.contig)
    seq = pkl["contig_seqs"][res.contig].upper()
    L = len(seq)

    c_counts, c_total = _scan_codon_counts(seq, res)
    gcode = infer_gcode(res.taxon.names if res.taxon else {},
                        getattr(res, "replicon", None), c_counts, c_total)
    stops = _gcode_stops(gcode)
    dom = res.taxon.names.get("domain") if res.taxon else None
    prok = dom in ("Bacteria", "Archaea", "Viruses")
    starts = GCODE_STARTS.get(gcode, ("ATG",)) if prok else ("ATG",)

    p_state, p_site, p_phase = refiner_tracks(ref, seq, res, gcode=gcode,
                                              device=args.device)
    genes = decode_with_refiner(ref, seq, res, stops=stops,
                                euk=(dom == "Eukaryota"), gcode=gcode,
                                p_state=p_state, p_site=p_site,
                                p_phase=p_phase, starts=starts,
                                device=args.device)
    cls = classify_contig(res.contig, ref_rows_all, genes, seq)
    preds, refd = cls["preds"], cls["ref"]

    # p_start arrays per strand, transcription-oriented lookup:
    # plus start at pos i -> p_site[i, S_START_P]; minus start (genomic
    # hi end) -> p_site[::-1, S_START_M] indexed in revcomp coords
    ps_plus = p_site[:, S_START_P]
    ps_minus = p_site[::-1, S_START_M]

    def pstart_at(pos, strand):
        """p_start signal at a transcription-oriented start position."""
        if strand == "+":
            return float(ps_plus[pos]) if 0 <= pos < L else 0.0
        rc = L - pos  # genomic hi end pos -> revcomp index of its start
        return float(ps_minus[rc]) if 0 <= rc < L else 0.0

    def codon_at(pos, strand):
        if strand == "+":
            return seq[pos:pos + 3]
        return revcomp(seq[pos - 3:pos])

    rows = []
    n_exact_in_merged = 0
    n_merged = 0
    for p in preds:
        if len(p["exons"]) != 1:
            continue
        strand = p["strand"]
        pstart = _start_of(p)
        exact_hit = None
        for tid in p["ref_hits"]:
            t = refd[tid]
            if sorted(t["exons"]) == sorted(p["exons"]):
                exact_hit = tid
        if p["class"] == "merged":
            n_merged += 1
            if exact_hit is not None:
                n_exact_in_merged += 1
                continue  # artifact, not a start-selection error
        if p["class"] not in ("merged", "boundary"):
            continue
        # choose the ref tx with maximal overlap as the intended target
        best, best_ov = None, 0
        for tid in p["ref_hits"]:
            t = refd[tid]
            ov = sum(min(pe, te) - max(ps, ts)
                     for ps, pe in p["merged"] for ts, te in t["merged"]
                     if min(pe, te) > max(ps, ts))
            if ov > best_ov:
                best, best_ov = t, ov
        if best is None:
            continue
        rstart = _ref_start(best)
        d = pstart - rstart if strand == "+" else rstart - pstart
        # negative d => pred start is 5'-upstream (longer) of ref start
        rows.append({
            "class": p["class"], "strand": strand,
            "d_start_nt": d,
            "in_frame": d % 3 == 0,
            "ref_codon": codon_at(rstart, strand),
            "pred_codon": codon_at(pstart, strand),
            "p_start_at_ref": round(pstart_at(rstart, strand), 4),
            "p_start_at_pred": round(pstart_at(pstart, strand), 4),
            "pred_span": list(p["span"]),
            "ref_span": list(best["span"]),
        })

    n = len(rows)
    print(f"single-exon start-error cases: {n}  "
          f"(merged artifact exact-in-merged: {n_exact_in_merged}/"
          f"{n_merged} merged)")
    if rows:
        ds = sorted(r["d_start_nt"] for r in rows)
        print(f"signed start offset nt: median={ds[n // 2]} "
              f"p10={ds[int(n * 0.1)]} p90={ds[int(n * 0.9)]}")
        up = sum(1 for r in rows if r["d_start_nt"] < 0)
        down = sum(1 for r in rows if r["d_start_nt"] > 0)
        print(f"direction: upstream-extended={up}  downstream-"
              f"truncated={down}  same-pos-diff-frame-exact0="
              f"{n - up - down}")
        inf = sum(1 for r in rows if r["in_frame"])
        print(f"in-frame offsets: {inf}/{n}")
        # p_start evidence comparison
        stronger_ref = sum(1 for r in rows
                           if r["p_start_at_ref"] > r["p_start_at_pred"])
        print(f"p_start stronger at annotated start than chosen: "
              f"{stronger_ref}/{n}")
        print("ref codon dist:", Counter(r["ref_codon"] for r in rows
                                         ).most_common(6))
        print("pred codon dist:", Counter(r["pred_codon"] for r in rows
                                          ).most_common(6))
        # stratify: TTG/GTG refs specifically
        alt = [r for r in rows if r["ref_codon"] in ("TTG", "GTG")]
        atg = [r for r in rows if r["ref_codon"] == "ATG"]
        for lab, sub in (("ATG-ref", atg), ("TTG/GTG-ref", alt)):
            if sub:
                sd = sorted(r["d_start_nt"] for r in sub)
                print(f"{lab}: n={len(sub)} median_d="
                      f"{sd[len(sub) // 2]} mean_p_start_ref="
                      f"{np.mean([r['p_start_at_ref'] for r in sub]):.3f}"
                      f" mean_p_start_pred="
                      f"{np.mean([r['p_start_at_pred'] for r in sub]):.3f}"
                      )
    if args.out:
        json.dump({"rows": rows,
                   "exact_in_merged": n_exact_in_merged,
                   "n_merged": n_merged},
                  open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
