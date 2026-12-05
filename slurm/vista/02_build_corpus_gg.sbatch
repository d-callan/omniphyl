#!/bin/bash
#SBATCH -J tol_corpus_build
#SBATCH -p gg
#SBATCH -N 3 -n 24
#SBATCH -t 06:00:00
#SBATCH -o corpus_build.%j.out
# 02_build_corpus_gg.sbatch -- ToL corpus slice/Pfam/screen/pack on
# 3 Grace-Grace nodes = 432 ARM64 cores (plan sec 4.3). Fully offline:
# every file resolves from $TOL/cache/raw_genomes prefetched in 01.
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
PY="$ENV/bin/python"; [[ -x $PY ]] || PY=python3
N_SHARDS=${N_SHARDS:-24}

cd "$OMNIPHYL"
mkdir -p "$TOL/corpus_v1/shards"
export PY TOL ART OMNIPHYL N_SHARDS

# 1. Sharded slicing + per-shard Pfam annotation: 8 tasks/node x
#    --workers 18 = 144 threads on 144 Grace cores per node.
srun --ntasks-per-node=8 bash -c '
  # task t covers shards t, t+NTASKS, ...: correct at any -N/-n, so a
  # resubmit can drop to --nodes=1 and the guards still all get checked
  # (each task then just runs its shard share sequentially).
  for i in $(seq $SLURM_PROCID $SLURM_NTASKS $((N_SHARDS - 1))); do
    # resume guard: manifest.json is the LAST write of this task
    # (fragments.fna and labels.tsv land before Pfam; labels.tsv is
    # then rewritten with domain_ids) -- a shard killed mid-Pfam still
    # has fragments.fna, so guarding on it would wrongly skip it.
    [[ -s $TOL/corpus_v1/shards/shard_$i/manifest.json ]] && continue
    $PY $OMNIPHYL/scripts/fetch_refseq_corpus.py \
      --from-plan $ART/tol_v1_selection.tsv --shard $i/$N_SHARDS \
      --offline-cache $TOL/cache \
      --tol-profile $OMNIPHYL/configs/tol_v1_corpus.json \
      --exclude-accessions $ART/benchmark_exclusion_accessions.txt \
      --outdir $TOL/corpus_v1/shards/shard_$i \
      --workers 18 --pfam-hmms \
      --pfam-hmm-path $TOL/cache/Pfam-A.hmm
  done
'

# 2. Deterministic shard merge (shard index order = plan order).
#    resume guard: skip the ~30 GB cat if a previous attempt merged.
cd "$TOL/corpus_v1"
if [[ ! -s fragments.fna || ! -s labels.tsv ]]; then
  cat $(for i in $(seq 0 $((N_SHARDS - 1))); do
       echo shards/shard_$i/fragments.fna; done) > fragments.fna
  head -1 shards/shard_0/labels.tsv > labels.tsv
  for i in $(seq 0 $((N_SHARDS - 1))); do
    tail -n +2 shards/shard_$i/labels.tsv; done >> labels.tsv
fi

# 3. Clade-aware contaminant screen (UniVec + phiX174 + GRCh38 for
#    non-chordate rows; screen_manifest.json records every rejection).
#    References were prefetched in 01 -- _fetch() skips existing files,
#    so seeding _screen_cache keeps this step fully offline.
mkdir -p screened/_screen_cache
ln -sf "$TOL/cache/screen/phiX174_genomic.fna.gz" \
       screened/_screen_cache/phiX174_genomic.fna.gz
ln -sf "$TOL/cache/screen/UniVec_Core.fna" \
       screened/_screen_cache/UniVec_Core.fna
if [[ ! -s screened/screen_manifest.json ]]; then
  $PY "$OMNIPHYL/scripts/screen_contaminants.py" \
    --fragments fragments.fna --labels labels.tsv \
    --outdir screened \
    --workers "${SCREEN_WORKERS:-96}" \
    --human-fasta "$TOL/cache/raw_genomes/GCF_000/GCF_000001405.40.fna.gz"
fi

# 4. HARD QC GATE: any broken invariant exits nonzero and the
#    afterok chain dies before a single GPU second is spent.
$PY "$OMNIPHYL/scripts/audit_corpus.py" \
  --labels screened/labels_screened.tsv \
  --plan "$ART/tol_v1_selection.tsv" \
  --exclude-accessions "$ART/benchmark_exclusion_accessions.txt" \
  --report "$ART/corpus_qc_report.json"

# 5. Pack to the mmap binary store (~9 GB) + archive artifacts.
#    resume guard: meta.json is the packer's last write.
if [[ ! -f "$TOL/corpus_v1/corpus.packed/meta.json" ]]; then
  $PY "$OMNIPHYL/scripts/pack_corpus.py" \
    --fragments screened/fragments_screened.fna \
    --labels screened/labels_screened.tsv \
    --out "$TOL/corpus_v1/corpus.packed"
fi
cp screened/screen_manifest.json manifest.json "$ART/" 2>/dev/null || true
echo "corpus_v1 packed -> $TOL/corpus_v1/corpus.packed"
echo "corpus_v1 packed -> $TOL/corpus_v1/corpus.packed"
