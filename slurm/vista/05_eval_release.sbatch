#!/bin/bash
#SBATCH -J tol_eval_release
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 12:00:00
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
# BUNDLE selects the checkpoint under evaluation (v2 default keeps
# the historical invocation working); EVAL_TAG namespaces the output
# dir so parallel v2/v3 gate runs never clobber each other.
# v3 gate run:  BUNDLE=$ART/omniphyl_tol_v3_bundled.pt EVAL_TAG=v4 \
#               sbatch slurm/vista/05_eval_release.sbatch
BUNDLE=${BUNDLE:-$ART/omniphyl_tol_v2_bundled.pt}
EVAL_TAG=${EVAL_TAG:-v3_vit}

cd "$OMNIPHYL"
mkdir -p "$ART/eval_report_$EVAL_TAG"

"$PY" scripts/eval_tol_suite.py \
  --stage1 "$TOL/runs/stage1_tol_v2/best.pt" \
  --refiner "$BUNDLE" \
  --panel-plan "$ART/refiner_v1_selection.tsv" \
  --corpus-labels "$TOL/corpus_v1/screened/labels_screened.tsv" \
  --fragments "$TOL/corpus_v1/screened/fragments_screened.fna" \
  --cache-dir "$TOL/cache" \
  --stage1-cache "$TOL/refiner_v2/stage1_cache" \
  --outdir "$ART/eval_report_$EVAL_TAG" \
  --workers 16

echo "eval report -> $ART/eval_report_$EVAL_TAG/{metrics.json,REPORT.md}"
