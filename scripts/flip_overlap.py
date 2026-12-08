#!/usr/bin/env python3
"""Flip-overlap analysis: which held-out genomes' M20 species consensus
changes between ablation arms, and do two KEEP arms flip the *same*
genomes (one mechanism) or different ones (stackable effects)?

Inputs are the per-fragment predictions.tsv dumps left by eval_pilot.py
in each arm's run dir. Two approximations are required and documented:

1. Held-out membership: predictions.tsv does not mark whether a frag's
   accession is held-out (eval_accs) or a train accession contributing
   val frags. Held-out genomes carry ~50-60 frags (M20/all sweeps need
   them) while train accessions contribute ~val_frac (~5%) of theirs.
   We approximate held-out as accessions with >= --min-frags rows and
   print the count distribution so the threshold can be sanity-checked.

2. M20 pooling: the true metric sums dense per-window log-probs and
   applies a flat prior; the TSV only carries per-frag top-1 + conf.
   We proxy with sum of log(top-1 conf) per species over the accession's
   first 20 rows (file order == frag_ids order == eval ingest order, so
   first-20 membership matches the real M20 exactly). Speciation into
   runner-up classes is invisible to the proxy; it is calibrated by
   comparing proxy acc against the ledger's M20 on the same arms.

Usage:
  python3 scripts/flip_overlap.py $TOL/runs/ablate_{a0,a2,a3a}
  python3 scripts/flip_overlap.py --root $SCRATCH/omniphyl-tol a0 a2 a3a
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

# id2name sentinels for the unlabeled class (all_true == 0 in eval).
UNLABELED = {"", "0", "unk", "unknown", "unlabeled", "none", "n/a"}


def load_arm(path: Path, m: int, min_frags: int):
    """Return ({acc: (sp_true, sp_pred, g_true, g_pred)}, frag_counts)."""
    tsv = path / "predictions.tsv" if path.is_dir() else path
    rows: dict[str, list[dict]] = defaultdict(list)
    with tsv.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows[r["accession"]].append(r)
    out, sizes, skipped = {}, [], 0
    for acc, rs in rows.items():
        sizes.append(len(rs))
        if len(rs) < min_frags:
            continue
        if rs[0]["species_true"].lower() in UNLABELED:
            skipped += 1
            continue
        ev: dict[str, float] = defaultdict(float)
        gev: dict[str, float] = defaultdict(float)
        for r in rs[:m]:
            ev[r["species_pred"]] += math.log(
                max(float(r["species_conf"]), 1e-9))
            gev[r["genus_pred"]] += math.log(
                max(float(r["genus_conf"]), 1e-9))
        out[acc] = (rs[0]["species_true"], max(ev, key=ev.get),
                    rs[0]["genus_true"], max(gev, key=gev.get))
    return out, sizes, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+",
                    help="run dirs (or predictions.tsv paths), first = "
                         "anchor/baseline; or with --root: arm names")
    ap.add_argument("--root", type=Path, default=None,
                    help="interpret arms as names under ROOT/runs/ablate_*")
    ap.add_argument("--m", type=int, default=20,
                    help="frags pooled per genome (default 20)")
    ap.add_argument("--min-frags", type=int, default=10,
                    help="min rows for an accession to count as held-out "
                         "(default 10)")
    ap.add_argument("--show", type=int, default=8,
                    help="example accessions listed per flip set")
    args = ap.parse_args()

    names, paths = [], []
    for a in args.arms:
        if args.root is not None:
            names.append(a.upper())
            paths.append(args.root / "runs" / f"ablate_{a.lower()}")
        else:
            names.append(Path(a).resolve().name.upper().replace("ABLATE_", ""))
            paths.append(Path(a))

    data, skipped_by = {}, {}
    for n, p in zip(names, paths):
        d, sizes, skipped = load_arm(p, args.m, args.min_frags)
        data[n], skipped_by[n] = d, skipped
        if n == names[0]:
            try:
                import numpy as _np  # histogram only; fall back if absent
                arr = _np.asarray(sizes)
                h = (f"frag rows/accession: n={len(arr)} "
                     f"median={int(_np.median(arr))} "
                     f"p10={int(_np.percentile(arr, 10))} "
                     f"<min_frags={int((arr < args.min_frags).sum())}")
            except Exception:
                ss = sorted(sizes)
                h = (f"frag rows/accession: n={len(ss)} "
                     f"median={ss[len(ss)//2]} "
                     f"<min_frags={sum(1 for s in ss if s < args.min_frags)}")
            print(f"[{n}] {h}  skipped_unlabeled={skipped}")

    common = set.intersection(*(set(d) for d in data.values()))
    print(f"\nheld-out proxy accessions: {sorted(len(d) for d in data.values())}"
          f"  common={len(common)}")

    correct = {n: {a for a, v in d.items() if v[0] == v[1] and a in common}
               for n, d in data.items()}
    gcorrect = {n: {a for a, v in d.items() if v[2] == v[3] and a in common}
                for n, d in data.items()}

    print("\nproxy acc over common accessions (compare vs ledger M20):")
    print("arm\tspecies_M20_proxy\tgenus_M20_proxy")
    for n in names:
        print(f"{n}\t{len(correct[n])/len(common):.4f}\t\t"
              f"{len(gcorrect[n])/len(common):.4f}")

    base = names[0]
    gained, lost = {}, {}
    print(f"\nflips vs {base} (species M20 proxy):")
    print("arm\tgained\tlost\tjacc(gained)\tshared_gained")
    for n in names[1:]:
        g = correct[n] - correct[base]
        l = correct[base] - correct[n]
        gained[n], lost[n] = g, l
    ref = gained[names[1]] if len(names) > 1 else set()
    for n in names[1:]:
        g, l = gained[n], lost[n]
        j = (len(g & ref) / len(g | ref)) if (g | ref) else 0.0
        print(f"{n}\t{len(g)}\t{len(l)}\t{j:.3f}\t{len(g & ref)}")
        ex = sorted(g)[:args.show]
        if ex:
            print(f"   gained e.g.: {', '.join(ex)}")
        exl = sorted(l)[:args.show]
        if exl:
            print(f"   lost e.g.:   {', '.join(exl)}")

    if len(names) > 2:
        allg = set.intersection(*(gained[n] for n in names[1:]))
        print(f"\ngenomes gained by EVERY arm vs {base}: {len(allg)}")


if __name__ == "__main__":
    main()
