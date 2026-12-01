#!/bin/bash
#SBATCH -J tol_eval_release
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 02:00:00
#SBATCH -o eval_release.%j.out
# 05_eval_release.sbatch -- full ToL eval suite + release gate
# (plan sec 5): metrics.json + REPORT.md under
# $WORK/omniphyl-tol/artifacts/eval_report/.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

cd "$OMNIPHYL"
mkdir -p "$ART/eval_report"

"$PY" scripts/eval_tol_suite.py \
  --stage1 "$ART/stage1_tol_v1/best.pt" \
  --refiner "$ART/omniphyl_tol_v1_bundled.pt" \
  --panel-plan "$ART/refiner_v1_selection.tsv" \
  --corpus-labels "$TOL/corpus_v1/screened/labels_screened.tsv" \
  --fragments "$TOL/corpus_v1/screened/fragments_screened.fna" \
  --cache-dir "$TOL/cache" \
  --stage1-cache "$TOL/refiner_v1/stage1_cache" \
  --outdir "$ART/eval_report" \
  --workers 16

echo "eval report -> $ART/eval_report/{metrics.json,REPORT.md}"
