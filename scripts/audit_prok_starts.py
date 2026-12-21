#!/usr/bin/env python3
"""Audit prokaryotic start-site errors: annotation noise vs learnable biology.

Four probes on same-stop ORF pairs (pred sharing exact stop with a unique
reference CDS):

  A. Shine-Dalgarno motif/spacer audit with within-genome positive/negative
     controls (exact-matched genes vs internal decoy ATGs).
  B. Independent ab initio ceiling: pyrodigal/prodigal scored against RefSeq
     with the same exon/nuc F1 metric, plus 5-way start agreement table.
  C. RefSeq GFF evidence stratification (characterized vs hypothetical,
     homology-anchored vs ab-initio-only).
  D. Track forensics: error distance vs the train_refiner _peak_loss +-6 bp
     window, competing-start rank, and p_state coding-step contrast.

Usage:
  python3 scripts/audit_prok_starts.py --ckpt refiner.pt \
      --panel "bsub,res.pkl,ref.gff.gz[,CONTIG]" [--panel ...] \
      [--device cpu] [--prodigal auto|pyrodigal|cli|off] [--out audit.json]
"""
import argparse
import gzip
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_genes import parse_cds  # noqa: E402
from eval_errors import classify_contig  # noqa: E402
from eval_refiner_panel import _pick_contig, _nuc_exon_f1  # noqa: E402
from omniphyl.annotate import (_gcode_stops, _scan_codon_counts,  # noqa: E402
                               infer_gcode)
from omniphyl.encode import GCODE_STARTS  # noqa: E402
from omniphyl.io import revcomp  # noqa: E402
from omniphyl.refiner import (load_refiner, refiner_tracks,  # noqa: E402
                              decode_with_refiner,
                              ST_CDS_P, ST_CDS_M, ST_DUAL,
                              S_START_P, S_START_M)

SD_CORE = "AGGAGG"
# contiguous sub-matches of AGGAGG counted in the RBS motif hierarchy
# (Hyatt et al. 2010); best_len is the longest of these found in window
SD_SUBS = {6: ("AGGAGG",), 5: ("AGGAG", "GGAGG"),
           4: ("GGAG", "GAGG", "AGGA")}


# ------------------------------------------------- pure helpers (testable)

def upstream_window(seq: str, start: int, strand: str,
                    lo: int = 20, hi: int = 4):
    """5'->3' upstream window covering [-lo, -hi] relative to start codon.

    start: plus -> 0-based first base of start codon; minus -> half-open hi
    end of the CDS (one past the start codon's final genomic base). Returns
    None when the window runs off the contig end.
    """
    span = lo - hi + 1
    if strand == "+":
        if start - lo < 0:
            return None
        return seq[start - lo: start - hi + 1]
    # minus: base -1 upstream is genomic `start`, -hi is start+hi-1,
    # -lo is start+lo-1; slice [start+hi-1, start+lo) len==span
    if start + lo > len(seq):
        return None
    w = seq[start + hi - 1: start + lo]
    if len(w) != span:
        return None
    return revcomp(w)


def score_sd(window: str, core: str = SD_CORE) -> dict:
    """Score a 5'->3' upstream window for SD motif presence.

    best_len: longest contiguous exact submatch of AGGAGG present.
    max_matches: best full-6mer hamming agreement with AGGAGG (0..6).
    spacer: distance from 3' end of the best full-length-or-sub match to
    the start codon (window position len(window) is +1 upstream of start;
    here window covers [-20,-4] so index j corresponds to position
    -(20 - j) when lo=20). has_canon_sd requires best_len>=4 and spacer
    in [4, 11] (Shine & Dalgarno 1974; Hyatt et al. 2010 spacing).
    """
    out = {"best_len": 0, "max_matches": 0, "spacer": None,
           "has_canon_sd": False}
    if not window:
        return out
    Lw = len(window)
    # hamming score across all 6-mers
    for i in range(0, Lw - 5):
        m = sum(1 for a, b in zip(window[i:i + 6], core) if a == b)
        out["max_matches"] = max(out["max_matches"], m)
    # longest contiguous submatch, longest length preferred
    best = None
    for ln in (6, 5, 4):
        for sub in SD_SUBS[ln]:
            pos = window.find(sub)
            if pos >= 0:
                best = (ln, pos + len(sub))  # (len, 3' end idx exclusive)
                break
        if best:
            break
    if best:
        ln, end3 = best
        out["best_len"] = ln
        # spacer: number of bases between 3' end of motif and start codon.
        # window covers positions [-lo, -hi]; index Lw-1 is position -hi.
        # bases after motif end within window plus the hi-1 bases between
        # window end and the start codon.
        after_in_window = Lw - end3
        out["spacer"] = after_in_window + 3  # hi=4 -> 3 intervening bases
        out["has_canon_sd"] = ln >= 4 and 4 <= out["spacer"] <= 11
    return out


def parse_cds_metadata(gff_path: str, seqid: str) -> dict:
    """Map single-exon ref CDS (strand, s, e) -> annotation metadata.

    evidence_tier: 'homology' if inference mentions protein similarity,
    'ab_initio' if only ab-initio prediction evidence, 'unspecified'.
    """
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    feats = defaultdict(list)
    meta = {}
    with opener(gff_path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or c[0] != seqid or c[2] != "CDS":
                continue
            s, e = int(c[3]) - 1, int(c[4])
            strand = c[6]
            a = {}
            for tok in c[8].strip().strip(";").split(";"):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    a[k.strip()] = v.strip()
            parent = (a.get("Parent") or "").split(",")[0]
            feats[parent].append((strand, s, e, c[1], a))
    for parent, rows in feats.items():
        if len(rows) != 1:
            continue  # multi-exon: not used in prok same-stop pairing
        strand, s, e, source, a = rows[0]
        gene = a.get("gene", "")
        product = a.get("product", "")
        inference = a.get("inference", "")
        low = (product + " " + inference).lower()
        hypo = (not gene) and any(
            t in low for t in ("hypothetical", "duf", "uncharacterized"))
        if not gene and not product:
            hypo = True
        inf = inference.lower()
        if any(t in inf for t in ("similar to", "swissprot", "refseq",
                                  "coordinates", "protein homology",
                                  "alignment")):
            tier = "homology"
        elif any(t in inf for t in ("ab initio", "genemark", "prodigal",
                                    "glimmer", "prediction")):
            tier = "ab_initio"
        else:
            tier = "unspecified"
        meta[(strand, s, e)] = {
            "tx_id": parent, "source": source, "gene": gene,
            "product": product, "inference": inference,
            "is_hypothetical": hypo, "evidence_tier": tier}
    return meta


def _cds_start(strand, s, e):
    return s if strand == "+" else e


def _cds_stop(strand, s, e):
    return e if strand == "+" else s


def pair_same_stop(ref_cds: list, pred_cds: list):
    """Pair single-exon ref/pred CDS sharing exact (strand, stop).

    ref_cds/pred_cds: lists of (strand, s, e) 0-based half-open.
    Returns (exact, shifted, ambiguous) where exact = list of
    (strand, s, e) shared starts, shifted = list of dicts with ref/pred
    coords and signed offset d (transcript orientation, negative = pred
    extends upstream). Stops hit by multiple refs or multiple preds are
    'ambiguous' and excluded from both lists.
    """
    by_stop_r = defaultdict(list)
    for strand, s, e in ref_cds:
        by_stop_r[(strand, _cds_stop(strand, s, e))].append((s, e))
    by_stop_p = defaultdict(list)
    for strand, s, e in pred_cds:
        by_stop_p[(strand, _cds_stop(strand, s, e))].append((s, e))
    exact, shifted, ambiguous = [], [], 0
    for key, rlist in by_stop_r.items():
        plist = by_stop_p.get(key, [])
        if len(rlist) != 1 or len(plist) != 1:
            if plist:
                ambiguous += 1
            continue
        strand, _stop = key
        rs, re_ = rlist[0]
        ps, pe = plist[0]
        rst, pst = _cds_start(strand, rs, re_), _cds_start(strand, ps, pe)
        if rst == pst:
            exact.append((strand, rs, re_))
        else:
            d = (pst - rst) if strand == "+" else (rst - pst)
            shifted.append({
                "strand": strand, "stop": key[1],
                "ref": [rs, re_], "pred": [ps, pe],
                "rstart": rst, "pstart": pst, "d": d})
    return exact, shifted, ambiguous


# ------------------------------------------------------------- probes ---

def audit_prodigal(seq: str, gcode: int, ref_cds: list, omni_cds: list,
                   mode: str = "auto"):
    """Run pyrodigal/prodigal; score vs ref; build 5-way agreement table.

    Returns None if no prodigal implementation is available.
    """
    genes = None
    impl = None
    if mode in ("auto", "pyrodigal"):
        try:
            import pyrodigal
            meta = len(seq) < 100_000
            gf = pyrodigal.GeneFinder(meta=meta, closed=False)
            if not meta:
                gf.train(seq, translation_table=gcode)
            preds = gf.find_genes(seq)

            def _strand(st):
                if st in ("+", "-"):
                    return st
                return "+" if int(st) == 1 else "-"
            genes = [(_strand(g.strand), g.begin - 1, g.end)
                     for g in preds]
            impl = "pyrodigal"
        except ImportError:
            if mode == "pyrodigal":
                return None
        except Exception as exc:  # API drift must not kill other probes
            print(f"  [B:prodigal] pyrodigal failed ({exc}); "
                  f"falling back/skipping", file=sys.stderr)
            if mode == "pyrodigal":
                return None
    if genes is None and mode in ("auto", "cli"):
        exe = shutil.which("prodigal")
        if exe:
            with tempfile.TemporaryDirectory() as td:
                fa = Path(td) / "in.fna"
                fa.write_text(">contig\n" + seq + "\n")
                gff = Path(td) / "out.gff"
                subprocess.run(
                    [exe, "-i", str(fa), "-o", str(gff), "-f", "gff",
                     "-g", str(gcode),
                     "-p", "meta" if len(seq) < 100_000 else "single"],
                    check=True, capture_output=True)
                genes = []
                for line in open(gff):
                    if line.startswith("#") or "\tCDS\t" not in line:
                        continue
                    c = line.rstrip().split("\t")
                    genes.append((c[6], int(c[3]) - 1, int(c[4])))
                impl = "cli"
    if genes is None:
        return None

    ref_rows = [("tx", st, (s, e)) for st, s, e in ref_cds]
    f1 = _nuc_exon_f1(ref_rows, [{"strand": st, "start": s, "end": e,
                                  "introns": []}
                                 for st, s, e in genes])
    # 5-way start agreement over ref CDSs whose stop is found by both
    def keyset(cds):
        return {(st, _cds_stop(st, s, e)): _cds_start(st, s, e)
                for st, s, e in cds}
    rk, pk, ok = keyset(ref_cds), keyset(genes), keyset(omni_cds)
    tab = Counter()
    examples = defaultdict(list)
    for key, rstart in rk.items():
        if key not in pk or key not in ok:
            continue
        pstart, ostart = pk[key], ok[key]
        if rstart == ostart == pstart:
            cat = "all_agree"
        elif rstart == pstart != ostart:
            cat = "omni_only_wrong"
        elif ostart == pstart != rstart:
            cat = "ref_outlier"
        elif rstart == ostart != pstart:
            cat = "prod_only_wrong"
        else:
            cat = "all_disagree"
        tab[cat] += 1
        examples[cat].append({"strand": key[0], "stop": key[1],
                              "ref_start": rstart, "omni_start": ostart,
                              "prod_start": pstart})
    return {"impl": impl, "n_genes": len(genes),
            "vs_ref": {"nuc_f1": f1["nucleotide"]["f1"],
                       "exon_f1": f1["exon"]["f1"],
                       "exon_sn": f1["exon"]["sn"],
                       "exon_sp": f1["exon"]["sp"]},
            "agreement": dict(tab),
            "examples": {k: v[:50] for k, v in examples.items()}}


def audit_track_landscape(seq, p_state, p_site, shifted, starts, stops):
    """Probe D: distance-vs-peak-window, competing-start rank, cds step."""
    L = len(seq)
    dist_hist = Counter()
    rank_rows = []
    cds_contrast = {"ref_sharper": 0, "pred_sharper": 0, "n": 0,
                    "p_start_weaker_at_ref": 0}
    for row in shifted:
        d = abs(row["d"])
        dist_hist[("<=6" if d <= 6 else "7-30" if d <= 30
                   else "31-90" if d <= 90 else ">90")] += 1
        strand = row["strand"]
        rst, pst = row["rstart"], row["pstart"]
        lo = max(0, rst - 150)
        hi = min(L, rst + 150)

        def codon_tr(x):
            """codon starting at transcript-oriented coord x (5'->3')."""
            return (seq[x:x + 3] if strand == "+"
                    else revcomp(seq[x - 3:x]))

        # ORF extent around rst: walk in-frame in both directions until an
        # in-frame stop (or scan bound). Only candidates inside the same
        # ORF genuinely compete with rst for start selection.
        def orf_bounds():
            up, dn = rst, rst
            x = rst - 3
            while x >= lo:
                if codon_tr(x) in stops:
                    break
                up = x
                x -= 3
            x = rst + 3
            while x <= hi - (0 if strand == "+" else 0):
                if codon_tr(x) in stops:
                    break
                dn = x
                x += 3
            return up, dn

        ob_lo, ob_hi = orf_bounds()

        if strand == "+":
            cand = [x for x in range(max(lo, ob_lo), min(hi - 2, ob_hi + 1))
                    if (x - rst) % 3 == 0 and len(seq[x:x + 3]) == 3
                    and seq[x:x + 3] in starts]

            def pval(x):
                return float(p_site[x, S_START_P]) if 0 <= x < L else 0.0
        else:
            cand = []
            for x in range(max(lo + 3, ob_lo), min(hi, ob_hi + 1)):
                cod = revcomp(seq[x - 3:x])
                if len(cod) == 3 and cod in starts and (x - rst) % 3 == 0:
                    cand.append(x)

            def pval(x):
                return float(p_site[x - 1, S_START_M]) if 0 < x <= L else 0.0
        if not cand:
            continue
        vals = sorted(((pval(x), x) for x in cand), reverse=True)
        rank = next((i + 1 for i, (_v, x) in enumerate(vals) if x == rst),
                    None)
        pr, pp = pval(rst), pval(pst)
        rank_rows.append({"d": row["d"], "rank_ref": rank,
                          "p_start_ref": round(pr, 4),
                          "p_start_pred": round(pp, 4),
                          "n_cand": len(cand)})

        def step_cds(x):
            ch = ST_CDS_P if strand == "+" else ST_CDS_M
            pc = p_state[:, ch] + p_state[:, ST_DUAL]
            if strand == "+":
                dn = pc[x:x + 30].mean() if x + 30 <= L else 0.0
                up = pc[max(0, x - 30):x].mean() if x > 0 else 0.0
            else:
                dn = pc[max(0, x - 30):x].mean() if x > 0 else 0.0
                up = pc[x:x + 30].mean() if x + 30 <= L else 0.0
            return float(dn - up)
        sr, sp = step_cds(rst), step_cds(pst)
        cds_contrast["n"] += 1
        if sr > sp:
            cds_contrast["ref_sharper"] += 1
        else:
            cds_contrast["pred_sharper"] += 1
        if pr < pp:
            cds_contrast["p_start_weaker_at_ref"] += 1
    return {"dist_hist": dict(dist_hist), "rank_rows": rank_rows[:200],
            "cds_contrast": cds_contrast,
            "median_rank_ref": (float(np.median(
                [r["rank_ref"] for r in rank_rows
                 if r["rank_ref"] is not None]))
                if rank_rows else None)}


def audit_sd(seq, exact, shifted, rng_seed=0):
    """Probe A: SD scores for exact controls, internal decoys, error pairs.

    Positive control = exact-matched single-exon genes; negative control =
    random in-frame start-motif positions deep inside exact CDS bodies.
    Error pairs compare ref-start vs pred-start windows paired per gene.
    """
    rng = np.random.default_rng(rng_seed)

    def sd_at(pos, strand):
        w = upstream_window(seq, pos, strand)
        return score_sd(w) if w else None

    pos_ctrl, decoys = [], []
    for strand, s, e in exact:
        pos = _cds_start(strand, s, e)
        sc = sd_at(pos, strand)
        if sc:
            pos_ctrl.append(sc)
        # decoy: scan interior of CDS for in-frame ATG/GTG/TTG (any)
        if e - s >= 180:
            for _ in range(2):
                off = int(rng.integers(60, e - s - 60))
                x = s + off if strand == "+" else e - off
                sc = sd_at(x, strand)
                if sc:
                    decoys.append(sc)
    pairs = []
    for row in shifted:
        sr = sd_at(row["rstart"], row["strand"])
        sp = sd_at(row["pstart"], row["strand"])
        if sr is None or sp is None:
            continue
        pairs.append({"d": row["d"], "strand": row["strand"],
                      "sd_ref": sr, "sd_pred": sp,
                      "delta_matches": sr["max_matches"] - sp["max_matches"],
                      "delta_canon": int(sr["has_canon_sd"])
                      - int(sp["has_canon_sd"]),
                      "key": [row["strand"], row["stop"]]})
    stats = _sd_stats(pos_ctrl, decoys, pairs)
    return {"pos_ctrl": stats["pos"], "decoys": stats["decoy"],
            "pairs": stats["pairs"], "pair_rows": pairs[:300]}


def _sd_stats(pos_ctrl, decoys, pairs):
    def agg(rows):
        if not rows:
            return {"n": 0}
        return {"n": len(rows),
                "canon_sd_frac": round(float(np.mean(
                    [r["has_canon_sd"] for r in rows])), 4),
                "mean_matches": round(float(np.mean(
                    [r["max_matches"] for r in rows])), 3)}
    out = {"pos": agg(pos_ctrl), "decoy": agg(decoys)}
    if pairs:
        dm = np.array([p["delta_matches"] for p in pairs])
        dc = np.array([p["delta_canon"] for p in pairs])
        # sign test on delta_matches (two-sided, normal approx)
        n_pos = int((dm > 0).sum())
        n_neg = int((dm < 0).sum())
        n_nz = n_pos + n_neg
        z = (n_pos - n_nz / 2) / max(1e-9, (n_nz / 4) ** 0.5) if n_nz else 0.0
        out["pairs"] = {
            "n": len(pairs),
            "mean_delta_matches": round(float(dm.mean()), 3),
            "delta_canon_dist": dict(Counter(int(x) for x in dc)),
            "sign_test": {"n_pos": n_pos, "n_neg": n_neg, "z": round(z, 2)},
        }
    else:
        out["pairs"] = {"n": 0}
    return out


def audit_provenance(shifted, exact, meta):
    """Probe C: split error rates by ref evidence tier / characterization."""
    def tier_of(strand, s, e):
        m = meta.get((strand, s, e))
        return (m["evidence_tier"], m["is_hypothetical"]) if m \
            else ("unspecified", True)
    rows = {"exact_by_tier": Counter(), "exact_total_by_tier": Counter(),
            "shifted_by_tier": Counter(), "shifted_hypo": Counter()}
    for strand, s, e in exact:
        t, h = tier_of(strand, s, e)
        rows["exact_by_tier"][t] += 1
    for row in shifted:
        strand = row["strand"]
        rs, re_ = row["ref"]
        t, h = tier_of(strand, rs, re_)
        rows["shifted_by_tier"][t] += 1
        rows["shifted_hypo"][str(h)] += 1
    return {k: dict(v) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", action="append", required=True,
                    metavar="NAME,RES_PKL,REF_GFF[,CONTIG]")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prodigal", default="auto",
                    choices=("auto", "pyrodigal", "cli", "off"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = load_refiner(args.ckpt, device=args.device)
    report = {}
    for spec in args.panel:
        parts = spec.split(",")
        name, res_pkl, gff = parts[:3]
        contig = parts[3] if len(parts) > 3 else None
        pkl = pickle.load(open(res_pkl, "rb"))
        ref_rows_all = parse_cds(gff)
        res = _pick_contig(pkl["results"], ref_rows_all, contig)
        seq = pkl["contig_seqs"][res.contig].upper()
        L = len(seq)
        rows = ref_rows_all[res.contig]

        c_counts, c_total = _scan_codon_counts(seq, res)
        gcode = infer_gcode(res.taxon.names if res.taxon else {},
                            getattr(res, "replicon", None),
                            c_counts, c_total)
        stops = _gcode_stops(gcode)
        starts = set(GCODE_STARTS.get(gcode, ("ATG",)))

        p_state, p_site, p_phase = refiner_tracks(
            ref, seq, res, gcode=gcode, device=args.device, batch_size=32)
        genes = decode_with_refiner(
            ref, seq, res, stops=stops, euk=False, gcode=gcode,
            p_state=p_state, p_site=p_site, p_phase=p_phase,
            starts=tuple(sorted(starts)), device=args.device)

        # single-exon ref/pred CDS lists (strand, s, e)
        ref_se = defaultdict(list)
        for tx, strand, (s, e) in rows:
            ref_se[tx].append((strand, s, e))
        ref_cds = [v[0] for v in ref_se.values() if len(v) == 1]
        pred_cds = []
        for g in genes:
            if not g.get("introns"):
                pred_cds.append((g["strand"], g["start"], g["end"]))

        exact, shifted, ambiguous = pair_same_stop(ref_cds, pred_cds)
        print(f"\n========= {name} ({res.contig}, L={L:,}, gc={gcode}) "
              f"=========", flush=True)
        print(f"  ref single-exon={len(ref_cds)} pred single-exon="
              f"{len(pred_cds)} | paired exact={len(exact)} shifted="
              f"{len(shifted)} ambiguous_stop={ambiguous}", flush=True)

        sd = audit_sd(seq, exact, shifted)
        print(f"  [A:SD] exact-canon={sd['pos_ctrl']} decoys={sd['decoys']}",
              flush=True)
        print(f"  [A:SD] pairs={sd['pairs']}", flush=True)

        meta = parse_cds_metadata(gff, res.contig)
        prov = audit_provenance(shifted, exact, meta)
        print(f"  [C:prov] exact_by_tier={prov['exact_by_tier']} "
              f"shifted_by_tier={prov['shifted_by_tier']} "
              f"shifted_hypo={prov['shifted_hypo']}", flush=True)

        tr = audit_track_landscape(seq, p_state, p_site, shifted,
                                   starts, stops)
        print(f"  [D:track] dist={tr['dist_hist']} "
              f"med_rank_ref={tr['median_rank_ref']} "
              f"cds={tr['cds_contrast']}", flush=True)

        prodi = None
        if args.prodigal != "off":
            prodi = audit_prodigal(seq, gcode, ref_cds, pred_cds,
                                   mode=args.prodigal)
            if prodi is None:
                print("  [B:prodigal] unavailable; skipped", flush=True)
            else:
                print(f"  [B:prodigal] impl={prodi['impl']} "
                      f"vs_ref={prodi['vs_ref']} "
                      f"agreement={prodi['agreement']}", flush=True)

        report[name] = {"contig": res.contig, "gcode": gcode,
                        "n_exact": len(exact), "n_shifted": len(shifted),
                        "ambiguous_stop": ambiguous,
                        "sd": sd, "provenance": prov,
                        "track": tr, "prodigal": prodi}

    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
