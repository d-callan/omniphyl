#!/bin/bash
# 00_setup_env.sh -- ToL env bootstrap on TACC Vista (plan sec 4.1).
# Submit via: sbatch -p gg -N 1 -n 1 -t 00:30:00 -A $TACC_PROJECT \
#             --wrap "bash slurm/vista/00_setup_env.sh"
# or via submit_pipeline.sh (reads this file). NEVER on login node.
set -euo pipefail

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}

module load gcc cuda python3
[[ $(uname -m) == aarch64 ]] || { echo "FATAL: not aarch64"; exit 1; }
python3 - <<'EOF'
import sys
assert sys.version_info >= (3, 11), sys.version
EOF

python3 -m venv "$ENV" 2>/dev/null || true
source "$ENV/bin/activate"
pip install -U pip
# GH200 = sm_90 Hopper on ARM64: use the cu124 aarch64 wheel index if the
# module torch isn't sm_90-capable (verified below, not assumed).
pip install numpy pyhmmer
pip install torch --index-url https://download.pytorch.org/whl/cu124 || \
  echo "WARN: torch cu124 wheel failed; relying on system module torch"
pip install -e "$OMNIPHYL"

mkdir -p "$TOL/cache" "$TOL/corpus_v1" "$TOL/refiner_v1/stage1_cache" \
         "$TOL/runs" "$ART"

# smoke checks (fail the job, not the pipeline 4 stages later)
python3 - <<'EOF'
import pyhmmer, numpy
print("pyhmmer", pyhmmer.__version__, "numpy", numpy.__version__)
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        assert torch.cuda.get_device_capability()[0] >= 9, \
            torch.cuda.get_device_capability()
except ImportError:
    print("torch not installed in venv -- will use module torch")
EOF
echo "env ready: $ENV ; dirs under $TOL ; artifacts $ART"
