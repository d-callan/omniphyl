#!/bin/bash
#SBATCH -J tol_decoder_sweep
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 8:00:00
#SBATCH -o decoder_sweep.%j.out
# 08_decoder_sweep.sbatch -- universal Viterbi calibration sweep
# (tol-v3-improvement-plan.md sec 4.2.2) on the full canary panel:
# chicken, rice, pvivax, yeast, bsub, myco, mjan, t7, vacc.
#
# Runs scripts/bench_viterbi_decoder.py --sweep, which reuses cached
# refiner tracks per genome and tests every SWEEP_CONFIGS axis
# (pen_gene / w_site / state_scale grid + intron-economics and RBS
# axes). Accept a config only if neutral-or-better across ALL regimes.
#
# USAGE (on a Vista login node):
#
#   1. cd $WORK/omniphyl && git pull
#   2. sbatch -A $TACC_PROJECT slurm/vista/08_decoder_sweep.sbatch
#
#   Optional overrides:
#     SWEEP=0 sbatch ...           # baseline config only (fast smoke)
#     CKPT=$ART/omniphyl_tol_v3_bundled.pt sbatch ...   # sweep v3 ckpt
#
# Outputs: $ART/decoder_sweep/sweep_<tag>.log (+ .out). Copy back with:
#   scp vista:/work/10409/dcallan/vista/omniphyl-tol/artifacts/decoder_sweep/*.log .
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
CKPT=${CKPT:-$ART/omniphyl_tol_v2_bundled.pt}
CACHE=${CACHE:-$TOL/refiner_v2/stage1_cache}
GFFROOT=${GFFROOT:-$TOL/cache/raw_genomes}
LEDGER=${LEDGER:-$ART/refiner_v1_selection.tsv}
SWEEP=${SWEEP:-1}
TAG=${TAG:-$(basename "$CKPT" .pt)}
OUT=$ART/decoder_sweep
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

cd "$OMNIPHYL"
mkdir -p "$OUT"

# Resolve accessions for the canary panel from the selection ledger —
# same resolution logic as 06_phase0_diag.sbatch.
mapfile -t SPECS < <("$PY" - "$LEDGER" "$CACHE" <<'PYEOF'
import sys
from pathlib import Path

ledger, cache = Path(sys.argv[1]), Path(sys.argv[2])
# species substring -> (panel key, contig or "")
WANT = [
    ("Gallus gallus", "chicken", ""),
    ("Oryza sativa", "rice", ""),
    ("Plasmodium vivax", "pvivax", ""),
    ("Saccharomyces cerevisiae", "yeast", ""),
    ("Bacillus subtilis", "bsub", ""),
    ("Mycoplasma pneumoniae", "myco", ""),
    ("Methanocaldococcus jannaschii", "mjan", ""),
    ("Escherichia phage T7", "t7", ""),
    ("Vaccinia virus", "vacc", ""),
]
import csv
rows = []
if ledger.exists():
    with open(ledger, newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")
                if r.get("species")]

def acc_for(sub):
    for r in rows:
        if sub in r["species"] and r.get("role") == "heldout":
            return r["assembly_accession"]
    for r in rows:
        if sub in r["species"]:
            return r["assembly_accession"]
    return None

def paths(acc):
    for stem in (f"{acc}_heldout", acc):
        p = cache / f"{stem}.res.pkl"
        if p.exists():
            return p
    return cache / f"{acc}_heldout.res.pkl"

for sub, key, contig in WANT:
    acc = acc_for(sub)
    if acc is None:
        print(f"MISSING {key} {sub}", file=sys.stderr)
        continue
    print(f"{key}\t{acc}\t{paths(acc)}\t{contig}")
PYEOF
)

panels=()
for line in "${SPECS[@]}"; do
  IFS=$'\t' read -r key acc res contig <<<"$line"
  gff="$GFFROOT/${acc:0:7}/$acc.gff.gz"
  if [[ ! -f $res ]]; then
    echo "WARN: no res.pkl for $key ($res); skipped" >&2; continue
  fi
  if [[ ! -f $gff ]]; then
    echo "WARN: no gff for $key ($gff); skipped" >&2; continue
  fi
  spec="$key,$res,$gff"
  [[ -n $contig ]] && spec="$spec,$contig"
  panels+=("$spec")
done

if ((${#panels[@]} == 0)); then
  echo "ERROR: no canary panels resolved; check cache/ledger" >&2
  exit 1
fi

echo "== decoder sweep inputs (ckpt=$CKPT) =="
printf '  %s\n' "${panels[@]}"

args=()
for p in "${panels[@]}"; do args+=(--panel "$p"); done

sw=()
if [[ $SWEEP == 1 ]]; then sw=(--sweep); fi

"$PY" scripts/bench_viterbi_decoder.py \
  --ckpt "$CKPT" --device cuda \
  "${args[@]}" "${sw[@]}" \
  2>&1 | tee "$OUT/sweep_$TAG.log"

echo "sweep -> $OUT/sweep_$TAG.log"
echo "accept a config only if neutral-or-better across ALL regimes (plan sec 4.2.2)"
