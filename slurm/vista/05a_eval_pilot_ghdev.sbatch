#!/bin/bash
#SBATCH -J tol_eval_pilot
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 00:45:00
#SBATCH -o eval_pilot.%j.out
# 05a_eval_pilot_ghdev.sbatch -- quick Stage-1 val eval on the current
# best.pt: genome_consensus (M=1/5/20/all pooled species acc), val
# strata buckets, calibration. The honest "is this better than v4"
# check while stage-1 training is still in flight.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
RUN=${RUN:-$TOL/runs/stage1_tol_v1}
# Point CKPT at a frozen copy (e.g. best_ep8.pt) when training is
# concurrently resumed -- best.pt can be replaced mid-eval otherwise.
CKPT=${CKPT:-$RUN/best.pt}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

cd "$OMNIPHYL"
OUT=${OUT:-$ART/eval_pilot_stage1}
mkdir -p "$OUT"

"$PY" scripts/eval_pilot.py \
  --model "$CKPT" \
  --labels "$TOL/corpus_v1/screened/labels_screened.tsv" \
  --fragments "$TOL/corpus_v1/screened/fragments_screened.fna" \
  --outdir "$OUT" \
  --val-only \
  --num-workers 8 \
  --batch-size 512 \
  ${FLAGS:-}

echo "eval -> $OUT/results.json"
