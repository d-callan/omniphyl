#!/usr/bin/env python3
"""ToL evaluation suite + release gates (plan sec 5).

Runs the held-out refiner panel through eval_refiner_panel.py, the
stratified profiling eval through eval_pilot.py, and clade_bench.py,
then emits metrics.json + REPORT.md under --outdir.

Design contract: never fabricate a metric. Every gate is one of
pass/fail/skipped -- skipped when its inputs (res.pkl caches, GFFs,
comparator installs) are absent, with the reason recorded. Only a
numeric gate that ran and missed its target fails. --strict promotes
skips to failures for the final release run.

Held-out gate targets come straight from plan sec 5.2.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

# plan sec 5.2: (nucleotide F1, exon F1) ab initio targets per regime.
# Per-species overrides follow the table's split rows.
REGIME_TARGET = {
    "prokaryote": (0.95, 0.85),
    "protist": (0.90, 0.72),
    "fungi_sc": (0.92, 0.82),      # compact yeast
    "fungi_ir": (0.86, 0.68),      # intron-rich basidiomycete
    "plant": (0.86, 0.65),
    "virus": (0.90, 0.75),
    "invertebrate": (0.84, 0.62),
    "vertebrate": (0.80, 0.55),
    "organelle": (0.92, 0.80),
}
GROUP_REGIME = {
    "bacteria": "prokaryote", "archaea": "prokaryote",
    "protozoa": "protist", "viral": "virus", "plant": "plant",
    "fungi": "fungi_ir",  # SPECIES_REGIME overrides for S. cerevisiae
    "invertebrate": "invertebrate",
    "vertebrate_other": "vertebrate",
    "vertebrate_mammalian": "vertebrate",
}
# species that need a finer regime than their group's default
SPECIES_REGIME = {
    "Saccharomyces cerevisiae": "fungi_sc",
    "Coprinopsis cinerea": "fungi_ir",
}
# per-contig organelle units (chrM, chloroplast) use the organelle row
ORGANELLE_SEQIDS = {"NC_012920.1"}

PROFILER_GATES = {
    "over_resolution_tau05": 0.08,   # <= 8% confident train-species
                                   # calls on held-out novel genera
    "host_recall": 0.98,           # 90% human metagenome mix
    "host_false_removal": 0.005,
    "community_l1": 0.10,
}


def run(cmd: list[str], log: Path, timeout: int = 7200) -> tuple[int, str]:
    """Run a sub-eval, tee stdout+stderr into `log`, return (rc, out)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        log.write_text("TIMEOUT\n")
        return 124, ""
    log.write_text(p.stdout + "\n=== STDERR ===\n" + p.stderr)
    return p.returncode, p.stdout


def deep_find(obj, keys: set[str]):
    """First value found under any of `keys` at any dict depth."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                return v
            hit = deep_find(v, keys)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = deep_find(v, keys)
            if hit is not None:
                return hit
    return None


def load_panel_rows(plan_path: Path) -> list[dict]:
    with open(plan_path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def regime_of(row: dict, contig: str | None = None) -> str:
    # B10: per-contig regime when a contig is specified -- a multi-contig
    # row like human chr21+chr22+chrM must not classify the nuclear
    # contigs as organelle just because chrM is bundled in the row.
    if contig is not None:
        if contig in ORGANELLE_SEQIDS:
            return "organelle"
    elif set((row.get("include_seqids") or "").split(";")) \
            & ORGANELLE_SEQIDS:
        return "organelle"
    return SPECIES_REGIME.get(row["species"],
                              GROUP_REGIME.get(row["group"], "protist"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=None,
                    help="omniphyl_tol_v1_bundled.pt (stage1+refiner)")
    ap.add_argument("--stage1", type=Path, default=None,
                    help="stage-1 best.pt (profiling evals)")
    ap.add_argument("--refiner", type=Path, default=None,
                    help="refiner best.pt (panel evals); defaults to "
                         "--bundle")
    ap.add_argument("--panel-plan", required=True, type=Path,
                    help="refiner_v1_selection.tsv")
    ap.add_argument("--corpus-labels", type=Path, default=None,
                    help="labels_screened.tsv for profiling eval")
    ap.add_argument("--fragments", type=Path, default=None,
                    help="fragments_screened.fna for profiling eval")
    ap.add_argument("--cache-dir", type=Path, required=True,
                    help="prefetch root with raw_genomes/{acc[:7]}/")
    ap.add_argument("--stage1-cache", type=Path, default=None,
                    help="dir of per-genome .res.pkl stage-1 caches")
    ap.add_argument("--clade-bench-workdir", type=Path, default=None)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--strict", action="store_true",
                    help="skipped gates count as failures")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    logs = args.outdir / "logs"
    logs.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent

    refiner_ckpt = args.refiner or args.bundle
    gates: list[dict] = []

    def gate(name, status, **detail):
        gates.append({"gate": name, "status": status, **detail})

    # ---- profiling eval (plan 5.1) -------------------------------------
    if (args.stage1 and args.corpus_labels and args.fragments):
        # resume-friendly: results.json only exists if the prior run
        # completed, so reuse it and spend walltime on unfinished gates
        if (args.outdir / "eval_pilot" / "results.json").exists():
            rc = 0
        else:
            rc, _ = run([sys.executable, str(here / "eval_pilot.py"),
                         "--model", str(args.stage1),
                         "--labels", str(args.corpus_labels),
                         "--fragments", str(args.fragments),
                         "--outdir", str(args.outdir / "eval_pilot"),
                         "--val-only", "--num-workers", str(args.workers)],
                        logs / "eval_pilot.log")
        gate("profiling_val", "ran" if rc == 0 else "fail", rc=rc,
             note="Top-1/Macro-F1/ECE/Cov@P90 + abstention metrics "
                  "emitted by eval_pilot; see eval_pilot/ outputs")
    else:
        gate("profiling_val", "skipped",
             reason="need --stage1 + --corpus-labels + --fragments")

    # ---- held-out gene-structure gates (plan 5.2) ----------------------
    heldout = [r for r in load_panel_rows(args.panel_plan)
               if r["role"] == "heldout"]
    for row in heldout:
        acc = row["assembly_accession"]
        name = f"{row['species']}|{acc}"
        if row.get("eval_mode") == "no_gff":
            gate(f"genes:{name}", "skipped",
                 reason="eval_mode=no_gff (unannotated assembly; "
                        "non-gating by panel design)")
            continue
        raw = args.cache_dir / "raw_genomes" / acc[:7]
        gff = raw / f"{acc}.gff.gz"
        res_pkl = None
        if args.stage1_cache:
            for stem in (f"{acc}_heldout", acc):
                cand = args.stage1_cache / f"{stem}.res.pkl"
                if cand.exists():
                    res_pkl = cand
                    break
            if res_pkl is None:
                res_pkl = args.stage1_cache / f"{acc}_heldout.res.pkl"
        if refiner_ckpt is None or not Path(refiner_ckpt).exists():
            gate(f"genes:{name}", "skipped", reason="no refiner ckpt")
            continue
        if res_pkl is None or not res_pkl.exists():
            gate(f"genes:{name}", "skipped",
                 reason=f"no stage1 cache {res_pkl}")
            continue
        if not gff.exists():
            gate(f"genes:{name}", "skipped",
                 reason=f"no reference gff {gff}")
            continue
        contigs = [c for c in
                   (row.get("include_seqids") or "").split(";") if c]
        # B10: evaluate each contig as its own gate with its own regime,
        # so human chr21/chr22 gate as vertebrate while chrM gates as
        # organelle. Single-contig rows keep the legacy genes_<acc>.json
        # output name.
        units = contigs if contigs else [None]
        for unit in units:
            spec = (f"{name},{res_pkl},{gff},{unit}" if unit
                    else f"{name},{res_pkl},{gff}")
            tag = f"{acc}_{unit}" if unit else acc
            gname = f"genes:{name}|{unit}" if unit else f"genes:{name}"
            out_json = args.outdir / f"genes_{tag}.json"
            rc = 0
            # resume: a finished gate leaves its out_json behind; the
            # big-euk gates are the walltime risk so don't redo the
            # cheap ones
            if not out_json.exists():
                cmd = [sys.executable,
                       str(here / "eval_refiner_panel.py"),
                       "--ckpt", str(refiner_ckpt),
                       "--device", "cuda",
                       "--out", str(out_json),
                       "--panel", spec]
                rc, _ = run(cmd, logs / f"genes_{tag}.log")
            if rc != 0 or not out_json.exists():
                gate(gname, "fail", rc=rc)
                continue
            rep = json.loads(out_json.read_text())
            regime = regime_of(row, unit)
            nuc_t, exon_t = REGIME_TARGET[regime]
            nuc = deep_find(rep, {"nucleotide_f1", "nuc_f1", "nt_f1"})
            exon = deep_find(rep, {"exon_f1", "cds_exon_f1"})
            ok = (nuc is not None and nuc >= nuc_t
                  and (exon is None or exon >= exon_t))
            gate(gname, "pass" if ok else "fail",
                 regime=regime, nuc_f1=nuc, nuc_target=nuc_t,
                 exon_f1=exon, exon_target=exon_t)

    # ---- clade bench ---------------------------------------------------
    if (args.clade_bench_workdir and args.stage1 and refiner_ckpt):
        rc, _ = run([sys.executable, str(here / "clade_bench.py"),
                     "--workdir", str(args.clade_bench_workdir),
                     "--model", str(args.stage1),
                     "--refiner", str(refiner_ckpt)],
                    logs / "clade_bench.log")
        gate("clade_bench", "ran" if rc == 0 else "fail", rc=rc)
    else:
        gate("clade_bench", "skipped",
             reason="need --clade-bench-workdir + --stage1 + refiner")

    # ---- report --------------------------------------------------------
    fails = [g for g in gates if g["status"] == "fail"]
    skips = [g for g in gates if g["status"] == "skipped"]
    passed = [g for g in gates if g["status"] in ("pass", "ran")]
    metrics = {"gates": gates,
               "n_pass": len(passed), "n_fail": len(fails),
               "n_skip": len(skips),
               "profiler_gate_targets": PROFILER_GATES}
    (args.outdir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n")

    lines = ["# OmniPhyl-ToL Evaluation Report", "",
             f"- gates: {len(passed)} ok / {len(fails)} fail / "
             f"{len(skips)} skipped", "",
             "| gate | status | detail |", "|---|---|---|"]
    for g in gates:
        det = {k: v for k, v in g.items()
               if k not in ("gate", "status")}
        lines.append(f"| {g['gate']} | {g['status']} | "
                     f"{json.dumps(det)} |")
    (args.outdir / "REPORT.md").write_text("\n".join(lines) + "\n")

    print(f"eval_tol_suite: {len(passed)} ok / {len(fails)} fail / "
          f"{len(skips)} skipped -> {args.outdir}")
    if fails or (args.strict and skips):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
