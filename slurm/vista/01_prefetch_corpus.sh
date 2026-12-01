#!/bin/bash
# 01_prefetch_corpus.sh -- ToL Stage-1 selection + network prefetch
# (plan sec 4.2). NCBI/EBI throttle >8-12 concurrent streams per IP, so
# downloads run bounded (--dl-workers $DLW) on a single node; slicing is
# deferred to 02 which runs 100% offline on gg compute nodes.
#
# Submit: sbatch -p gg -N 1 -n 1 -t 24:00:00 -A $TACC_PROJECT \
#          --wrap "bash slurm/vista/01_prefetch_corpus.sh"
set -euo pipefail
module load gcc cuda python3

OMNIPHYL=${OMNIPHYL:-$WORK/omniphyl}
ENV=${ENV:-$WORK/envs/omniphyl-arm64}
TOL=${TOL:-$SCRATCH/omniphyl-tol}
ART=${ART:-$WORK/omniphyl-tol/artifacts}
PY="$ENV/bin/python"
[[ -x $PY ]] || PY=python3
# Download concurrency; NCBI 503s under sustained >8-12 streams/IP.
# Lower at resubmit if the prefetch fail count climbs (DLW=6 sbatch ...).
DLW=${DLW:-10}

cd "$OMNIPHYL"

# 1. Deterministic selection: frozen ledger + refiner panel plan.
# Guarded by output existence so a re-run after a late failure
# (e.g. refiner UNRESOLVED exit-1 under set -e, or prefetch crash)
# resumes instead of redoing selection incl. ~40k network GFF probes.
if [[ ! -s "$ART/tol_v1_selection.tsv" ]]; then
  $PY scripts/fetch_refseq_corpus.py \
    --tol-profile configs/tol_v1_corpus.json \
    --exclude-accessions configs/benchmark_exclusion_accessions.txt \
    --select-only --out-plan "$ART/tol_v1_selection.tsv" \
    --outdir "$TOL/corpus_v1" --cache-dir "$TOL/cache"
fi

if [[ ! -s "$ART/refiner_v1_selection.tsv" ]]; then
  $PY scripts/fetch_refiner_panel.py \
    --panel configs/refiner_tol_panel.json \
    --out-plan "$ART/refiner_v1_selection.tsv" \
    --cache-dir "$TOL/cache" \
    --emit-exclusions "$ART/refiner_heldout_exclusions.txt"
fi

# 2. Prefetch all selected .fna.gz/.gff.gz (plus panel) into the
#    prefix-sharded raw_genomes layout; resumable via .part skip.
$PY scripts/fetch_refseq_corpus.py \
  --from-plan "$ART/tol_v1_selection.tsv" \
  --prefetch --dl-workers $DLW \
  --offline-cache "$TOL/cache" \
  --outdir "$TOL/corpus_v1" --require-gff

# heldout panel prefetch -- the plan was already emitted above; its
# ftp_path column feeds the same raw_genomes prefetch.
$PY scripts/fetch_refseq_corpus.py \
  --from-plan "$ART/refiner_v1_selection.tsv" \
  --prefetch --dl-workers $DLW \
  --offline-cache "$TOL/cache" \
  --outdir "$TOL/refiner_v1" --require-gff

# 3. Contaminant-screen references (screen_contaminants fetches these
#    on first use; 02's gg nodes have no network). GRCh38 needs no
#    separate fetch: GCF_000001405.40 is already a panel accession
#    under raw_genomes.
mkdir -p "$TOL/cache/screen"
[[ -s "$TOL/cache/screen/phiX174_genomic.fna.gz" ]] || \
curl -fsSL --retry 5 --retry-delay 10 \
  "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/819/615/GCF_000819615.1_ViralProj14015/GCF_000819615.1_ViralProj14015_genomic.fna.gz" \
  -o "$TOL/cache/screen/phiX174_genomic.fna.gz"
[[ -s "$TOL/cache/screen/UniVec_Core.fna" ]] || \
curl -fsSL --retry 5 --retry-delay 10 \
  "https://ftp.ncbi.nlm.nih.gov/pub/UniVec/UniVec_Core" \
  -o "$TOL/cache/screen/UniVec_Core.fna"

# 4. Pfam-A HMM library, decompressed: 02's offline shards read it via
#    --pfam-hmm-path (explicit path skips both the download attempt and
#    the post-scan cleanup unlink in annotate_fragments_pfam).
HMM="$TOL/cache/Pfam-A.hmm"
if [[ ! -s $HMM ]]; then
  curl -fsSL --retry 5 --retry-delay 10 \
    https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz \
    -o "$TOL/cache/Pfam-A.hmm.gz"
  zcat "$TOL/cache/Pfam-A.hmm.gz" > "$HMM.part"
  mv "$HMM.part" "$HMM"
  rm "$TOL/cache/Pfam-A.hmm.gz"
fi

echo "prefetch complete -> $TOL/cache/raw_genomes ; plans in $ART"
