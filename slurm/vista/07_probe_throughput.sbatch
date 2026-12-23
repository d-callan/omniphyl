#!/bin/bash
#SBATCH -J tol_ref_probe
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 00:20:00
#SBATCH -o ref_probe.%j.out
# 07_probe_throughput.sbatch -- post-B19 GPU throughput probe
# (tol-v3-architecture-and-throughput-review.md, step 3): v2 h96 /
# mid h128 / v3 h192 at batch sizes 16 and 32 on one GH GPU.
#
# USAGE (Vista login node):
#   cd $WORK/omniphyl && git pull
#   sbatch -A $TACC_PROJECT slurm/vista/07_probe_throughput.sbatch
#
# Runtime ~10 min. The .out log carries one line per config plus a
# final PROBE_JSON record; copy it back or paste it into the review
# doc for the screen decision.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

export OMP_NUM_THREADS=8

"$PY" "$OMNIPHYL/scripts/probe_refiner_throughput.py" \
  --steps 40 --warmup 8 --chunk 32768 --batch-sizes 16 32
echo "probe done"
