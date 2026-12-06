#!/bin/bash
#SBATCH -J tol_ablate
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 8:00:00
#SBATCH --requeue
#SBATCH -o ablate_%j.out
# 03b_ablate_stage1_gh.sbatch -- single-node (1 x GH200) Stage-1
# screening recipe for OFAT/LOO ablation arms (tol-stage1-species-plan
# sec 2.2): full corpus_v1, 8 epochs, seed 0, batch 1024, same arch
# config + optimizer as 03_train_stage1_gh minus the 4-node warmup.
# One arm per submission; flags injected via FLAGS env var.
#
#   OUT=$SCRATCH/omniphyl-tol/runs/ablate_a0 FLAGS="" \
#     sbatch slurm/vista/03b_ablate_stage1_gh.sbatch
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
OUT=${OUT:-$TOL/runs/ablate_a0}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=${MASTER_PORT:-29500}
export OMP_NUM_THREADS=4

# screening recipe: 8 epochs on the full corpus at -N 1 (batch 1024)
# keeps every arm directly comparable; FLAGS carries the arm deltas.
ibrun -np "$SLURM_NNODES" bash -c '
  NODE_RANK=${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-$SLURM_PROCID}}
  '"$PY"' -m torch.distributed.run --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=1 --node_rank="$NODE_RANK" \
    --master_addr='"$MASTER_ADDR"' --master_port='"$MASTER_PORT"' \
    '"$OMNIPHYL"'/scripts/train_omniphyl.py \
      --packed "'"$TOL"'/corpus_v1/corpus.packed" \
      --arch-config '"$OMNIPHYL"'/docs/tol-arch-locked.json \
      --out "'"$OUT"'" \
      --epochs 8 --batch-size 1024 --lr 6e-4 --wd 1e-2 \
      --group-sample-temp 0.7 --seed 0 \
      --amp bf16 --num-workers 16 \
      --resume-auto '"${FLAGS:-}"

mkdir -p "$ART/ablations"
cp "$OUT"/{best.pt,last.pt,vocab.json} \
   "$ART/ablations/$(basename "$OUT")/" 2>/dev/null || true
cp "$OUT"/*.json "$ART/ablations/$(basename "$OUT")/" 2>/dev/null || true
echo "ablate arm done -> $ART/ablations/$(basename "$OUT")"
