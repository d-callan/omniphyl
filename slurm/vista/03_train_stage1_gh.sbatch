#!/bin/bash
#SBATCH -J tol_stage1_train
#SBATCH -p gh
#SBATCH -N 4 -n 4
#SBATCH -t 16:00:00
#SBATCH --requeue
#SBATCH -o stage1_train.%j.out
# 03_train_stage1_gh.sbatch -- distributed Stage-1 OmniPhyl-ToL
# training on 4 x GH200 (plan sec 4.4): ~8.4M windows, 30 epochs,
# ~4.5-6.5 min/epoch -> ~22 SUs expected. Run 03a smoke first.
# v2 run: docs/tol-arch-v2.json (U2 union = cosine-head + tau 0.5 +
# rank-loss-weights + width 128 + head_bottleneck 512; ablation
# ledger +1.96pt species_M20 over A0). Resume-safe via --resume-auto:
# v1 died to host-RSS OOM after ep8 at --num-workers 16; gc.freeze()
# fix is in but unvalidated at scale -- if it recurs, drop to 8 first.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
OUT=${OUT:-$TOL/runs/stage1_tol_v2}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500
export OMP_NUM_THREADS=4

# global_batch = 1024 x 4 = 4096; lr scaled sqrt-wise from 3e-4 @256
# (2-epoch linear warmup + cosine decay live in train_omniphyl).
ibrun -np "$SLURM_NNODES" bash -c '
  NODE_RANK=${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-$SLURM_PROCID}}
  '"$PY"' -m torch.distributed.run --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=1 --node_rank="$NODE_RANK" \
    --master_addr='"$MASTER_ADDR"' --master_port='"$MASTER_PORT"' \
    '"$OMNIPHYL"'/scripts/train_omniphyl.py \
      --packed "'"$TOL"'/corpus_v1/corpus.packed" \
      --arch-config '"$OMNIPHYL"'/docs/tol-arch-v2.json \
      --out "'"$OUT"'" \
      --epochs 30 --batch-size 1024 --lr 6e-4 --wd 1e-2 \
      --group-sample-temp 0.7 \
      --amp bf16 --num-workers 16 \
      --resume-auto'

# archive immediately: best/last + vocab + curves to $WORK
mkdir -p "$ART/$(basename "$OUT")"
cp "$OUT"/{best.pt,last.pt,vocab.json} \
   "$ART/$(basename "$OUT")/" 2>/dev/null || true
cp "$OUT"/*.json "$ART/$(basename "$OUT")/" 2>/dev/null || true
echo "stage1 done -> $ART/$(basename "$OUT")"
