#!/bin/bash
#SBATCH -J tol_phase0_diag
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 4:00:00
#SBATCH -o phase0_diag.%j.out
# 06_phase0_diag.sbatch -- Phase 0 pre-retrain forensics
# (tol-v3-improvement-plan.md sec 3):
#
#   0A: scripts/diag_euk_tracks.py on chicken, rice, pvivax, agambiae,
#       hsapiens NC_000022.11  ->  $ART/phase0/diag_euk_tracks.json
#   0B: scripts/audit_prok_starts.py --score-margins on bsub, myco,
#       mjan, t7                 ->  $ART/phase0/audit_prok_margins.json
#
# USAGE (on a Vista login node):
#
#   1. Sync the repo so scripts/diag_euk_tracks.py and the
#      --score-margins probe in scripts/audit_prok_starts.py are present:
#        cd $WORK/omniphyl && git pull      # or: git fetch && git reset --hard origin/<branch>
#
#   2. Submit (allocation required):
#        sbatch -A $TACC_PROJECT slurm/vista/06_phase0_diag.sbatch
#
#   3. Inputs are auto-resolved from the existing v2 artifacts:
#      - bundled ckpt   $WORK/omniphyl-tol/artifacts/omniphyl_tol_v2_bundled.pt
#      - res.pkl caches $SCRATCH/omniphyl-tol/refiner_v2/stage1_cache/<acc>[_heldout].res.pkl
#      - reference GFFs $SCRATCH/omniphyl-tol/cache/raw_genomes/<acc7>/<acc>.gff.gz
#      - accessions     $WORK/omniphyl-tol/artifacts/refiner_v1_selection.tsv
#      Override with env vars CKPT / CACHE / GFFROOT / LEDGER / ART.
#
#   4. Expected walltime ~30-60 min on one GH node (dominated by chicken/
#      rice track inference + decode). Outputs land in $ART/phase0/:
#      diag_euk_tracks.json, audit_prok_margins.json, plus the .out log.
#      Copy back with e.g.:
#        scp vista:$WORK/omniphyl-tol/artifacts/phase0/*.json .
#
#   5. Interpret per the decision matrix in
#      docs/tol-v3-improvement-plan.md sec 3.3.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
CKPT=${CKPT:-$ART/omniphyl_tol_v2_bundled.pt}
CACHE=${CACHE:-$TOL/refiner_v2/stage1_cache}
GFFROOT=${GFFROOT:-$TOL/cache/raw_genomes}
LEDGER=${LEDGER:-$ART/refiner_v1_selection.tsv}
OUT=$ART/phase0
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3

cd "$OMNIPHYL"
mkdir -p "$OUT"

# Resolve accessions for the Phase 0 species from the selection ledger.
# Falls back to scanning the cache dir when a species row is missing.
mapfile -t SPECS < <("$PY" - "$LEDGER" "$CACHE" <<'PYEOF'
import sys
from pathlib import Path

ledger, cache = Path(sys.argv[1]), Path(sys.argv[2])
# species substring -> (panel key, contig or "")
WANT = [
    ("Gallus gallus", "chicken", ""),
    ("Oryza sativa", "rice", ""),
    ("Plasmodium vivax", "pvivax", ""),
    ("Anopheles gambiae", "agambiae", ""),
    ("Homo sapiens", "hsapiens", "NC_000022.11"),
    ("Bacillus subtilis", "bsub", ""),
    ("Mycoplasma pneumoniae", "myco", ""),
    ("Methanocaldococcus jannaschii", "mjan", ""),
    ("Escherichia phage T7", "t7", ""),
]
import csv
rows = []
if ledger.exists():
    with open(ledger, newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")
                if r.get("species")]

def acc_for(sub):
    for r in rows:
        if sub in r["species"] and r.get("role") == "heldout":
            return r["assembly_accession"]
    for r in rows:  # train row better than nothing (hsapiens)
        if sub in r["species"]:
            return r["assembly_accession"]
    return None

def paths(acc):
    for stem in (f"{acc}_heldout", acc):
        p = cache / f"{stem}.res.pkl"
        if p.exists():
            gff = cache.parent / "cache"  # unused; real gff below
            return p
    return cache / f"{acc}_heldout.res.pkl"

for sub, key, contig in WANT:
    acc = acc_for(sub)
    if acc is None:
        print(f"MISSING {key} {sub}", file=sys.stderr)
        continue
    print(f"{key}\t{acc}\t{paths(acc)}\t{contig}")
PYEOF
)

euk_panels=()
prok_panels=()
for line in "${SPECS[@]}"; do
  IFS=$'\t' read -r key acc res contig <<<"$line"
  gff="$GFFROOT/${acc:0:7}/$acc.gff.gz"
  if [[ ! -f $res ]]; then
    echo "WARN: no res.pkl for $key ($res); skipped" >&2; continue
  fi
  if [[ ! -f $gff ]]; then
    echo "WARN: no gff for $key ($gff); skipped" >&2; continue
  fi
  spec="$key,$res,$gff"
  [[ -n $contig ]] && spec="$spec,$contig"
  case $key in
    chicken|rice|pvivax|agambiae|hsapiens) euk_panels+=("$spec");;
    *) prok_panels+=("$spec");;
  esac
done

echo "== phase0 inputs =="
printf '  euk:  %s\n' "${euk_panels[@]:-none}"
printf '  prok: %s\n' "${prok_panels[@]:-none}"

# ---------------- 0A: eukaryotic track & intron forensics -------------
if ((${#euk_panels[@]})); then
  args=()
  for p in "${euk_panels[@]}"; do args+=(--panel "$p"); done
  "$PY" scripts/diag_euk_tracks.py \
    --ckpt "$CKPT" --device cuda \
    "${args[@]}" \
    --out "$OUT/diag_euk_tracks.json" \
    2>&1 | tee "$OUT/diag_euk_tracks.log"
fi

# ---------------- 0B: prokaryotic start score margins -----------------
if ((${#prok_panels[@]})); then
  args=()
  for p in "${prok_panels[@]}"; do args+=(--panel "$p"); done
  "$PY" scripts/audit_prok_starts.py \
    --ckpt "$CKPT" --device cuda --score-margins \
    "${args[@]}" \
    --out "$OUT/audit_prok_margins.json" \
    2>&1 | tee "$OUT/audit_prok_margins.log"
fi

echo "phase0 -> $OUT/{diag_euk_tracks,audit_prok_margins}.json"
echo "next: interpret per docs/tol-v3-improvement-plan.md sec 3.3 decision matrix"
