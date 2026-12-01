#!/usr/bin/env python3
"""Stage-1 .res.pkl cache generation for the refiner panel (plan 4.5
step 3A).

Reads refiner_v1_selection.tsv, writes per-genome filtered FASTAs
(include_seqids/exclude_seqids honored; capped at max_bp in header
order), then runs tracks-only omniphyl.annotate.run_annotate in a
subprocess per genome emitting {out}/{acc}.res.pkl -- the exact
layout train_refiner.py --cache-dir / eval_refiner_panel.py consume
(fasta.stem = accession so res.pkl keys line up).

Resumable: existing res.pkl files are skipped. The subprocess
isolation mirrors train_refiner._stage1_cache -- stage-1 holds
whole-genome tracks + multi-GB prediction batches that glibc won't
return, so per-genome processes bound RSS growth.
"""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omniphyl.io import iter_sequences  # noqa: E402


def load_panel(plan: Path) -> list[dict]:
    with open(plan, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_filtered_fasta(row: dict, raw_fna: Path, out_fa: Path,
                         max_bp: int) -> tuple[int, int]:
    """Write the seqid-filtered, bp-capped FASTA for one panel row.

    include_seqids (when set) is a whitelist; exclude_seqids is always
    dropped. Returns (n_contigs_kept, bp_kept).
    """
    include = {s for s in (row.get("include_seqids") or "").split(";")
               if s}
    exclude = {s for s in (row.get("exclude_seqids") or "").split(";")
               if s}
    n_kept = bp_kept = 0
    with open(out_fa, "w") as out:
        for cid, seq, _hdr in iter_sequences(raw_fna):
            if cid in exclude or (include and cid not in include):
                continue
            if max_bp and bp_kept + len(seq) > max_bp:
                continue
            out.write(f">{cid}\n")
            for i in range(0, len(seq), 60):
                out.write(seq[i:i + 60] + "\n")
            n_kept += 1
            bp_kept += len(seq)
    return n_kept, bp_kept


def annotate_one(fasta: Path, out_prefix: Path, args) -> int:
    """tracks-only stage-1 subprocess (train_refiner._stage1_cache
    contract): OMNIPHYL_DUMP_RES=1 writes {out_prefix}.res.pkl."""
    spec = json.dumps({
        "model_path": str(args.ckpt), "fasta_path": str(fasta),
        "out_prefix": str(out_prefix),
        "window": args.window, "stride": args.stride,
        "bin_width": args.bin_width, "batch_size": args.batch_size,
        "device": args.device,
        "tracks_only": True, "verbose": False})
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys, json\n"
         "from pathlib import Path\n"
         "from omniphyl.annotate import run_annotate\n"
         "kw = json.loads(sys.argv[1])\n"
         "kw['out_prefix'] = Path(kw['out_prefix'])\n"
         "run_annotate(**kw)\n",
         spec],
        env={**os.environ, "OMNIPHYL_DUMP_RES": "1",
             "PYTHONPATH": str(ROOT / "src") + os.pathsep
             + os.environ.get("PYTHONPATH", "")})
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, type=Path,
                    help="refiner_v1_selection.tsv")
    ap.add_argument("--shard", required=True,
                    help="i/N -- cache every Nth plan row (0-based)")
    ap.add_argument("--ckpt", required=True, type=Path,
                    help="stage-1 model .pt")
    ap.add_argument("--offline-cache", required=True, type=Path,
                    help="prefetch root holding raw_genomes/{acc[:7]}/")
    ap.add_argument("--out", required=True, type=Path,
                    help="res.pkl output dir (train_refiner --cache-dir)")
    ap.add_argument("--fasta-dir", type=Path, default=None,
                    help="filtered fasta dir (default: <out>/../fasta)")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--bin-width", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    si, sn = (int(x) for x in args.shard.split("/", 1))
    assert 0 <= si < sn, args.shard
    rows = [r for i, r in enumerate(load_panel(args.plan))
            if i % sn == si]
    fasta_dir = args.fasta_dir or args.out.parent / "fasta"
    args.out.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)

    n_fail = 0
    for row in rows:
        acc = row["assembly_accession"]
        # an accession may appear as BOTH a train row (exclude_seqids)
        # and a heldout row (include_seqids) -- e.g. GRCh38 anchors
        # Stage-1/Refiner training while chr21/chr22/chrM are eval.
        # Heldout rows get a distinct stem so the two filtered views
        # never clobber each other's fasta/res.pkl.
        stem = acc if row["role"] == "train" else f"{acc}_heldout"
        pk = args.out / f"{stem}.res.pkl"
        if pk.exists():
            print(f"{stem}: cached", flush=True)
            continue
        raw = (args.offline_cache / "raw_genomes" / acc[:7]
               / f"{acc}.fna.gz")
        if not raw.exists():
            print(f"{acc}: MISSING prefetch {raw}", file=sys.stderr)
            n_fail += 1
            continue
        fa = fasta_dir / f"{stem}.fna"
        try:
            max_bp = int(row.get("max_bp") or 0)
            n, bp = write_filtered_fasta(row, raw, fa, max_bp)
        except Exception as e:
            print(f"{acc}: fasta filter failed: {e}", file=sys.stderr)
            n_fail += 1
            continue
        print(f"{stem}: {n} contigs / {bp} bp; stage-1 tracks...",
              flush=True)
        rc = annotate_one(fa, args.out / stem, args)
        if rc != 0 or not pk.exists():
            print(f"{stem}: stage-1 FAILED rc={rc}", file=sys.stderr)
            n_fail += 1
        else:
            print(f"{stem}: -> {pk}", flush=True)
    print(f"cache_stage1_panel: shard {si}/{sn}, "
          f"{len(rows) - n_fail}/{len(rows)} cached")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
