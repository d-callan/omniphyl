#!/bin/bash
#SBATCH -J tol_refiner_train
#SBATCH -p gh
#SBATCH -N 2 -n 2
#SBATCH -t 12:00:00
#SBATCH -o refiner_train.%j.out
# 04_train_refiner_gh.sbatch -- Stage-1 .res.pkl cache + Refiner v2
# DDP + unified bundle (plan sec 4.5): 72-genome panel split across
# 2 GH200s, then 2-node refiner training, then the hardware-portable
# omniphyl_tol_v1_bundled.pt export.
set -euo pipefail

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3
S1CKPT="$ART/stage1_tol_v1/best.pt"
PANEL_PLAN="$ART/refiner_v1_selection.tsv"
CACHE_DIR="$TOL/refiner_v1/stage1_cache"

cd "$OMNIPHYL"
mkdir -p "$CACHE_DIR"

# 3A. Stage-1 .res.pkl caches for all panel genomes (offline: reads
#     prefetched raw_genomes; ~10k windows/s/H200 -> ~15 min total).
srun --ntasks-per-node=1 bash -c '
  r=$SLURM_PROCID
  '"$PY"' '"$OMNIPHYL"'/scripts/cache_stage1_panel.py \
    --plan '"$PANEL_PLAN"' --shard "$r"/'"$SLURM_NNODES"' \
    --ckpt '"$S1CKPT"' --offline-cache '"$TOL"'/cache \
    --out '"$CACHE_DIR"'
' || echo "WARN: cache_stage1_panel.py not yet implemented (TODO)"

# 3B. Refiner v2 DDP: --balance-genomes, chr-level val inside train
#     taxa only (--val-seqids); the 16 external eval units stay
#     untouched until 05.
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29501
export OMP_NUM_THREADS=4
ibrun -np "$SLURM_NNODES" bash -c '
  NODE_RANK=${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-$SLURM_PROCID}}
  '"$PY"' -m torch.distributed.run --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=1 --node_rank="$NODE_RANK" \
    --master_addr='"$MASTER_ADDR"' --master_port='"$MASTER_PORT"' \
    '"$OMNIPHYL"'/scripts/train_refiner.py \
      --arch-config '"$OMNIPHYL"'/docs/tol-arch-locked.json \
      --data "'"$CACHE_DIR"'" \
      --balance-genomes --amp bf16 \
      --epochs 25 --batch-size 16 \
      --out "'"$TOL"'/runs/refiner_tol_v1" \
      --resume-auto'

# 3C. Bundle: unwrap DDP, strip _orig_mod. keys, CPU fp32, primitive
#     metadata; stage1 + refiner checkpoints in one portable file.
"$PY" "$OMNIPHYL/scripts/bundle_tol_ckpt.py" \
  --stage1 "$S1CKPT" \
  --refiner "$TOL/runs/refiner_tol_v1/best.pt" \
  --out "$ART/omniphyl_tol_v1_bundled.pt" \
  || echo "WARN: bundle_tol_ckpt.py not yet implemented (TODO)"
cp "$TOL/runs/refiner_tol_v1"/{best.pt,last.pt} "$ART/" 2>/dev/null || true
echo "refiner done -> $ART"
