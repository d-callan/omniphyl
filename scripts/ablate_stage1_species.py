#!/usr/bin/env python3
"""OFAT + LOO ablation runner for the Stage-1 species program
(docs/tol-stage1-species-plan.md).

Modes:
  submit --arms A0 A1 ...   print (or run) one sbatch call per arm on
                            slurm/vista/03b_ablate_stage1_gh.sbatch
  collect                   scan finished arm runs, emit
                            ablation_ledger.tsv + ablation_report.md

Arm definitions live in ARMS below so each ablation is a single
flag-diff against the A0 anchor (exact stage1_tol_v1 recipe). The
screening recipe itself (8 epochs, batch 1024, seed 0, -N 1 GH200)
lives in 03b_ablate_stage1_gh.sbatch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# arm -> extra train flags, OFAT vs A0 (the anchor, exact v1 recipe).
# Order matches the plan: Phase 1 optimization/geometry, Phase 2
# representation upgrades. LOO arms are generated at collect time
# from the accepted list.
ARMS: dict[str, str] = {
    "A0": "",
    # T1: linear warmup + decoupled weight decay (heads/norms wd=0)
    "A1": "--warmup-epochs 1 --decoupled-wd",
    # M1a: unit-norm cosine prototypes + tax_neck, prior tau halved
    "A2": "--cosine-head --flat-prior-tau 0.5",
    # A3a: rank-graduated loss, annotation capped at 0.20 share
    "A3a": "--rank-loss-weights",
    # A3b: exact within-genus sibling CE (runs ON TOP of A3a)
    "A3b": "--rank-loss-weights --sibling-species-head",
    # B1: paired species batches + supcon on z_tax
    "B1": "--pairs-per-species 2 --supcon-weight 0.25",
    # B2: zero-table CountSketch branch (aux=aa,sketch); jitter gate
    # handled at collect time, see eval_arms()
    "B2": "--aux aa,sketch",
    # B3a: RSCU codon-usage vector folded into the gated aa branch
    "B3a": "--codon-usage",
    # B3b: backbone width 96 -> 128, bottleneck 256 -> 512
    "B3b": "--width 128 --head-bottleneck 512",
    # U2: union of the KEEPs (A2, A3a) + B3b capacity. Multi-factor by
    # design -- a stacking check, not an OFAT arm.
    "U2": ("--cosine-head --flat-prior-tau 0.5 --rank-loss-weights "
           "--width 128 --head-bottleneck 512"),
}

# eval-only jitter/attribution arms for completed checkpoints
# (arm, eval flag overrides, outdir suffix)
EVAL_ARMS = [
    ("{arm}", "", "jit0"),
    ("{arm}", "--jitter-rate 0.01", "jit1"),
    ("{arm}", "--jitter-rate 0.02", "jit2"),
    ("{arm}", "--jitter-rate 0.04", "jit4"),
]


def arm_outdir(root: Path, arm: str) -> Path:
    return root / "runs" / f"ablate_{arm.lower()}"


def submit(arms: list[str], root: Path, dry_run: bool) -> None:
    sb = Path("slurm/vista/03b_ablate_stage1_gh.sbatch")
    for arm in arms:
        if arm not in ARMS:
            sys.exit(f"unknown arm {arm!r}; choices: {sorted(ARMS)}")
        out = arm_outdir(root, arm)
        env = dict(os.environ)
        env["OUT"] = str(out)
        env["FLAGS"] = ARMS[arm]
        cmd = ["sbatch", str(sb)]
        print(f"[{arm}] OUT={out} FLAGS={env['FLAGS']!r}")
        print("  " + " ".join(cmd))
        if not dry_run:
            subprocess.run(cmd, env=env, check=True)


def _load_result(run: Path) -> dict | None:
    p = run / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def _species_m20(res: dict) -> float | None:
    try:
        return res["genome_consensus"]["species"]["M20"]["acc"]
    except KeyError:
        return None


def collect(root: Path) -> None:
    rows = ["arm\tspecies_M1\tspecies_M20\tspecies_all\t"
            "genus_M20\tval_frag_species\tdelta_M20_vs_A0\tverdict"]
    accs: dict[str, float | None] = {}
    for arm in ARMS:
        res = _load_result(arm_outdir(root, arm))
        if res is None:
            accs[arm] = None
            rows.append(f"{arm}\t-\t-\t-\t-\t-\t-\tno results.json")
            continue
        try:
            m1 = res["genome_consensus"]["species"]["M1"]["acc"]
            m20 = res["genome_consensus"]["species"]["M20"]["acc"]
            mall = res["genome_consensus"]["species"]["all"]["acc"]
            g20 = res["genome_consensus"]["genus"]["M20"]["acc"]
            vf = res["split_metrics"]["val_frag"]["per_target"][
                "species"]["accuracy"]
        except KeyError:
            rows.append(f"{arm}\t-\t-\t-\t-\t-\t-\tincomplete results")
            continue
        accs[arm] = m20
        rows.append(f"{arm}\t{m1}\t{m20}\t{mall}\t{g20}\t{vf}\t\tpending")
    a0 = accs.get("A0")
    final = []
    for r in rows[1:]:
        parts = r.split("\t")
        if a0 is not None and parts[2] != "-":
            d = float(parts[2]) - a0
            verdict = (f"KEEP (>=+1.5pt)" if d >= 0.015
                       else f"drop (<+1.5pt)" )
            parts[6] = f"{d:+.4f}"
            parts[7] = verdict if parts[0] != "A0" else "anchor"
        final.append("\t".join(parts))
    ledger = rows[0] + "\n" + "\n".join(final) + "\n"
    (root / "ablation_ledger.tsv").write_text(ledger)
    (root / "ablation_report.md").write_text(
        "# Stage-1 species ablation ledger\n\n```\n" + ledger + "```\n")
    print(ledger)
    print(f"wrote {root/'ablation_ledger.tsv'} + ablation_report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["submit", "collect"])
    ap.add_argument("--arms", nargs="*", default=sorted(ARMS),
                    help="arms to submit (default: all)")
    ap.add_argument("--root", type=Path,
                    default=Path(os.environ.get("TOL",
                                                "/tmp/omniphyl-tol")),
                    help="$SCRATCH/omniphyl-tol-style root containing "
                         "runs/ablate_* dirs")
    ap.add_argument("--submit", action="store_true",
                    help="actually call sbatch (default: dry-run print)")
    args = ap.parse_args()
    if args.mode == "submit":
        submit(args.arms, args.root, dry_run=not args.submit)
    else:
        collect(args.root)


if __name__ == "__main__":
    main()
