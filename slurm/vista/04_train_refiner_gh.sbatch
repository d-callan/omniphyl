#!/bin/bash
#SBATCH -J tol_refiner_train
#SBATCH -p gh
#SBATCH -N 2 -n 2
#SBATCH -t 12:00:00
#SBATCH -o refiner_train.%j.out
# 04_train_refiner_gh.sbatch -- Stage-1 .res.pkl cache + Refiner v3
# (v3: stage1_tol_v2 ckpt reused for features, refiner_v3 cache/out,
# tol-arch-v3.json -- hidden 192, 9 dilations, 4-layer tfm + pos enc,
# unified loss: binary sites, exact pairs, competing starts).
# DDP + unified bundle: panel genomes split across 2 GH200s, then
# 2-node refiner training, then the hardware-portable
# omniphyl_tol_v3_bundled.pt export. v2 paths are never overwritten;
# the stage-1 res.pkl cache is shared with v2 (same frozen ckpt).
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3
S1CKPT=${S1CKPT:-$TOL/runs/stage1_tol_v2/best.pt}
# EPOCHS / BATCH_SIZE / REFINER_OUT are overrideable so a gh-dev smoke
# can reuse this script: EPOCHS=1 BATCH_SIZE=32 \
#   REFINER_OUT=$TOL/runs/refiner_smoke.pt sbatch -p gh-dev -t 01:30:00 ...
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-16}
REFINER_OUT=${REFINER_OUT:-$TOL/runs/refiner_tol_v3.pt}
PANEL_PLAN="$ART/refiner_v1_selection.tsv"
# res.pkl files are keyed by accession only -- a stage1-versioned
# dir prevents silently reusing v1 posteriors. v3 reuses the v2 cache:
# the stage-1 feature extractor is the same frozen ckpt.
CACHE_DIR="$TOL/refiner_v2/stage1_cache"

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
'

# 3B. Refiner v2 DDP: --balance-genomes, chr-level val inside train
#     taxa only (--val-seqids); the 16 external eval units stay
#     untouched until 05.
#
# train_refiner --data takes repeatable (FASTA, GFF3) pairs -- one per
# role=train panel row. FASTAs are the seqid-filtered {acc}.fna files
# written by step 3A (heldout seqids excluded), GFFs are the
# prefetched raw_genomes references. --cache-dir reuses the step-3A
# res.pkl files; --model lets a cache miss self-heal.
FASTA_DIR=$CACHE_DIR/../fasta
DATA_ARGS=()
while IFS=$'\t' read -r acc role _rest; do
  [[ $role == train ]] || continue
  fa="$FASTA_DIR/$acc.fna"
  gff="$TOL/cache/raw_genomes/${acc:0:7}/$acc.gff.gz"
  if [[ -f $fa && -f $gff ]]; then
    DATA_ARGS+=(--data "$fa" "$gff")
  else
    echo "WARN: $acc missing fa=$fa or gff=$gff" >&2
  fi
done < <(tail -n +2 "$PANEL_PLAN")
echo "refiner --data pairs: $((${#DATA_ARGS[@]} / 3))"
(( ${#DATA_ARGS[@]} >= 3 )) || { echo "FATAL: no train pairs"; exit 1; }

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29501
export OMP_NUM_THREADS=4
ibrun -np "$SLURM_NNODES" bash -c '
  NODE_RANK=${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-$SLURM_PROCID}}
  '"$PY"' -m torch.distributed.run --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=1 --node_rank="$NODE_RANK" \
    --master_addr='"$MASTER_ADDR"' --master_port='"$MASTER_PORT"' \
    '"$OMNIPHYL"'/scripts/train_refiner.py \
      --arch-config '"$OMNIPHYL"'/docs/tol-arch-v3.json \
      --model '"$S1CKPT"' --cache-dir '"$CACHE_DIR"' \
      '"${DATA_ARGS[*]}"' \
      --balance-genomes --amp bf16 \
      --epochs '"$EPOCHS"' --batch-size '"$BATCH_SIZE"' \
      --out "'"$REFINER_OUT"'" \
      --resume-auto'

# 3C. Bundle: unwrap DDP, strip _orig_mod. keys, CPU fp32, primitive
#     metadata; stage1 + refiner checkpoints in one portable file.
#     (train_refiner --out is a FILE path -- the best-epoch ckpt.)
if [[ $EPOCHS -ge 30 ]]; then
  "$PY" "$OMNIPHYL/scripts/bundle_tol_ckpt.py" \
    --stage1 "$S1CKPT" \
    --refiner "$REFINER_OUT" \
    --out "$ART/omniphyl_tol_v3_bundled.pt" \
    --metadata-json "$ART/omniphyl_tol_v3_bundled.metadata.json"
  cp "$REFINER_OUT" "$ART/refiner_tol_v3.pt" 2>/dev/null || true
else
  echo "smoke run (EPOCHS=$EPOCHS < 30): skipping bundle export"
fi
echo "refiner done -> $ART"
