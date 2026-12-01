#!/bin/bash
#SBATCH -J tol_ddp_smoke
#SBATCH -p gh-dev
#SBATCH -N 2 -n 2
#SBATCH -t 00:15:00
#SBATCH -o ddp_smoke.%j.out
# 03a_smoke_ddp_ghdev.sbatch -- 5-min 2-node DDP sanity on gh-dev
# before the 30-epoch gh run (plan sec 4.4 note). Verifies PMI rank
# propagation, NCCL over the gh fabric, and per-GPU throughput with a
# tiny epoch budget on the real packed corpus.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500
export OMP_NUM_THREADS=4

ibrun -np "$SLURM_NNODES" bash -c '
  NODE_RANK=${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-$SLURM_PROCID}}
  '"$PY"' -m torch.distributed.run --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=1 --node_rank="$NODE_RANK" \
    --master_addr='"$MASTER_ADDR"' --master_port='"$MASTER_PORT"' \
    '"$OMNIPHYL"'/scripts/train_omniphyl.py \
      --packed "'"$TOL"'/corpus_v1/corpus.packed" \
      --arch-config '"$OMNIPHYL"'/docs/tol-arch-locked.json \
      --out "'"$TOL"'/runs/ddp_smoke" \
      --epochs 1 --batch-size 1024 --amp bf16 --num-workers 8 \
      --group-sample-temp 0.7'
echo "smoke done: check logs for all-rank init + steps/s"
