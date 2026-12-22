#!/bin/bash
# submit_pipeline.sh -- submit the full ToL Vista pipeline with
# afterok dependencies (plan sec 6, step 3).
#
#   bash slurm/vista/submit_pipeline.sh
#
# Requires $TACC_PROJECT (or TACC_ALLOCATION) to be set; each job is
# stamped with -A. STAGES env lets you resume mid-chain:
#   STAGES="03 04" bash slurm/vista/submit_pipeline.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACCT=${TACC_PROJECT:-${TACC_ALLOCATION:-}}
if [[ -z $ACCT ]]; then
  echo "FATAL: set TACC_PROJECT to your Vista allocation" >&2
  exit 1
fi
command -v qlimits >/dev/null && qlimits -A "$ACCT" || true

# NOTE: 06 (Phase 0 forensics) is independent of the training chain;
# run it standalone: sbatch -A $TACC_PROJECT slurm/vista/06_phase0_diag.sbatch
STAGES=${STAGES:-"00 01 02 03a 03 04 05"}

submit_wrap() {  # submit_wrap <name> <partition> <time> <dep> <script>
  local name=$1 part=$2 time=$3 dep=$4 script=$5
  local depflag=()
  [[ -n $dep ]] && depflag=(--dependency="afterok:$dep")
  sbatch -J "$name" -p "$part" -N 1 -n 1 -t "$time" -A "$ACCT" \
    "${depflag[@]}" --wrap "bash $script" | awk '{print $NF}'
}

submit_sbatch() {  # submit_sbatch <dep> <file>
  local dep=$1 file=$2
  local depflag=()
  [[ -n $dep ]] && depflag=(--dependency="afterok:$dep")
  sbatch -A "$ACCT" "${depflag[@]}" "$file" | awk '{print $NF}'
}

prev=""
for stage in $STAGES; do
  case $stage in
    00)  prev=$(submit_wrap tol_setup gg 00:30:00 "$prev" \
                "$HERE/00_setup_env.sh");;
    01)  prev=$(submit_wrap tol_prefetch gg 24:00:00 "$prev" \
                "$HERE/01_prefetch_corpus.sh");;
    02)  prev=$(submit_sbatch "$prev" "$HERE/02_build_corpus_gg.sbatch");;
    03a) prev=$(submit_sbatch "$prev" "$HERE/03a_smoke_ddp_ghdev.sbatch");;
    03)  prev=$(submit_sbatch "$prev" "$HERE/03_train_stage1_gh.sbatch");;
    04)  prev=$(submit_sbatch "$prev" "$HERE/04_train_refiner_gh.sbatch");;
    05)  prev=$(submit_sbatch "$prev" "$HERE/05_eval_release.sbatch");;
    06)  prev=$(submit_sbatch "$prev" "$HERE/06_phase0_diag.sbatch");;
    *)   echo "unknown stage '$stage'" >&2; exit 1;;
  esac
  echo "stage $stage -> job $prev"
done
