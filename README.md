# OmniPhyl

Twin-model genomic machine-learning stack built on FCGR positional
channels — a tree-of-life gene annotator, reference-free taxonomic
profiler, and curated-panel pathogen screener:

- **Stage 1 — base model.** One shared encoder, multi-task heads:
  taxonomy classification per 500 bp window (whole-tree, calibrated
  per-rank confidence + OOD probabilities) and structural tracks
  (coding, boundary, frame, domain) binned to contig resolution.
  Current checkpoints train on ~21k genomes across bacteria, archaea,
  fungi, protists, and viruses; a full tree-of-life expansion —
  metazoans, plants, organelles, and lab-inaccessible diversity via
  MAGs/SAGs — is planned as a dedicated TACC training run
  (`docs/tol-corpus-vista-plan.md`).
- **Stage 2 — neural refiner.** Per-base decoder conditioned on the
  Stage-1 track stack *and* the genome's taxonomy call, so structure
  decoding is clade-aware (a *Plasmodium* genome and an *E. coli*
  genome decode differently). Trained on a 13-genome tree-of-life
  panel — bacteria through vertebrates, plus organelles and
  alternate genetic codes — up from the original 8-genome microbial
  set (`scripts/build_refiner_panel.py`); the TACC run targets a
  ~60-genome refiner corpus.

## What it's for

`omniphyl annotate` does two jobs in a single pass over the genome:
structural annotation (the GFF3) and contaminant screening
(per-contig calls that disagree with the consensus). No separate
tools, no index builds, no reference panels.

- **Annotate a new genome and know what it is.** `omniphyl annotate`
  emits a GFF3 plus a report with a pooled taxonomy call: deepest
  confident rank, per-rank path confidence, and OOD probability —
  the model says not just *what* it thinks the genome is but *how
  sure* it is at each rank, and flags sequences that fall outside
  its training distribution (e.g., a *P. vivax*-like signal on a
  *P. falciparum* run resolves confidently to the right genus and
  goes OOD below it, instead of forcing a wrong species call).
- **Screen contamination with a confidence, not a hunch.** Per-contig
  taxonomy calls are reconciled against the pooled genome call —
  contigs that disagree flag chimeric/contaminant sequence, reported
  as `n_chimeric_contigs` + per-contig calls in `contig_summary.tsv`.

`omniphyl profile` lets you profile anything with no reference db. It
classifies against the whole NCBI tree directly — contigs or raw reads.
No index build, no curated panel; same model works across clades. This
is the substrate we expect community-level applications (below) to be
built on.

`omniphyl screen` runs pathogen & biosecurity screening: the same
unit inference and forward pass as `profile`, but scored against a
curated pathogen panel rather than producing a MAP abundance
estimate — see [Pathogen screening](#pathogen-screening).

## Inference quickstart

```bash
# gene annotation (base + refiner)
omniphyl annotate --model w64_e15_best.pt --refiner refiner.pt \
    --fasta genome.fa --out pred/genome
# -> pred/genome.{gff3,report.json,report.md,contig_summary.tsv,
#    coding|boundary|frame.bedGraph,coding_regions.bed}

# taxonomy profile of contigs or reads
omniphyl profile --model w64_e15_best.pt reads_R1.fastq \
    --reads2 reads_R2.fastq --out prof/sample

# pathogen & biosecurity screening (contigs or reads)
omniphyl screen --model w64_e15_best.pt reads_R1.fastq \
    --reads2 reads_R2.fastq --out screen/sample \
    --host-filter GRCh38.fa
# -> screen/sample.{hits.tsv,indicators.tsv,evidence.tsv,
#    evidence.fasta,evidence.pep.fasta,report.json,report.md}
```

`run_annotate()` / `run_profile()` in `src/omniphyl/` expose the same
pipeline programmatically. A `res.pkl` Stage-1 cache can be dumped
(`OMNIPHYL_DUMP_RES=1`) to re-decode later without re-running the model.

## Pathogen screening

`omniphyl screen` answers "does this sample contain evidence of a
human/agricultural pathogen, which one(s), and how confident is the
model?" It reuses `profile`'s unit construction (contigs, k-mer
read clusters, pre-contig unitigs) and Stage-1 inference, then scores
each unit against a curated panel — not a relative-abundance estimate.

- **Panel.** `src/omniphyl/data/pathogen_panel.tsv` — 1,714 provenance-
  tracked entries built from the BRC Analytics organism catalog plus
  WHO/CDC/WOAH-sourced overrides (`scripts/build_pathogen_panel.py`,
  `scripts/curated_panel_overrides.tsv`; checksums + tier counts in
  `pathogen_panel.meta.json`). Presets: `priority` (BRC-priority
  pathogens only), `human`, `surveillance` (default; + ag/aquaculture
  and opportunist/commensal), `brc-all`. `--panel custom.tsv` and
  `--targets 'Vibrio cholerae,Filoviridae'` extend it ad hoc.
- **Prior-balanced scoring.** Defaults to `flat_prior_tau = 0.0`
  (likelihood ratios across known classes instead of the training
  prior, which would suppress rare taxa with a single RefSeq
  assembly). A confident call to a *non-panel* sibling species blocks
  rollup to a watched pathogen clade; near-tied congeneric pathogen
  pairs report as `GENUS_COMPLEX` rather than a forced split call.
- **Out-of-vocab sensitivity.** Divergent/out-of-vocabulary relatives
  of watched clades (a Filoviridae absent from the species head) are
  surfaced as `NOVEL_LINEAGE` alerts — confident genus/family call +
  elevated species OOD — instead of being buried as unclassified rows.
- **Hit grading.** `CONFIRMED` requires multiple independent units /
  enough supporting bp (a conserved 16S pileup counts as one unit);
  trace signals below that stay `PUTATIVE`. Low-complexity units are
  filtered by k-mer entropy + repeat fraction; host reads are dropped
  by `--host-filter` k-mer containment before scoring.
- **Outputs.** `.hits.tsv` (graded detections), `.indicators.tsv`
  (opportunist/commensal presence unless `--include-opportunists`),
  `.evidence.tsv` + `.evidence.fasta` + `.evidence.pep.fasta`
  (supporting units and their translated proteins), `.report.json` /
  `.report.md`.

**Validation status:** the pipeline, panel curation, and scoring rules
are covered by the unit/integration test suite
(`tests/test_screen.py`); detection sensitivity on real metagenomic
or clinical samples has not yet been benchmarked — treat hit calls as
confidence-ranked screening evidence, not validated diagnostics.

## Training

- `scripts/fetch_refseq_corpus.py` — downloads RefSeq genomes, slices
  fragments, emits `fragments.fna` + `labels.tsv` with composition
  fractions, boundary metadata, and `label_source` provenance
  (`refseq_gff` / `veupathdb`).
- `scripts/train_omniphyl.py` — trains the Stage-1 shared encoder.
- `scripts/train_refiner.py` — trains the Stage-2 refiner from cached
  Stage-1 tracks + reference GFFs (`--data fasta gff` per genome;
  per-genome Stage-1 runs as an isolated subprocess and caches to
  `refiner_cache/` so retries skip finished genomes).
- `scripts/eval_pilot.py`, `scripts/eval_genes.py` — taxonomy and
  gene-structure metrics.
- `remote/run_pilot.sh`, `kaggle/` — end-to-end runners on free
  remote hardware.

## Future directions

Inference modes and applications on the same twin-model stack — see
`docs/use-cases.md` for the full catalog and feasibility notes. The
first group is planned engineering on proven machinery; the second is
applications we are actively exploring but have not yet benchmarked.

- **Functional annotation.** The domain head already reports
  top-domain counts in the report; the next step is per-gene
  functional calls (Pfam domain assignments, COG-category labels)
  written onto the GFF — annotate's structural output is the
  scaffold these attach to.
- **Contig binning.** Cluster the shared-latent embeddings into
  metagenome bins (k-mer composition is the classic binning signal).
- **Mobile-element typing.** A prophage/plasmid/chromosomal head —
  doubles as a taxonomy-quality fix so prophage contigs stop
  inheriting carrier taxonomy.
- **Strain / sub-species typing.** Below-species calls for lineage
  tracking (FCGR precedent is strong on viral clades; cultivar-level
  is the hard regime).

### Exploratory: metagenomics and surveillance

These are the application regimes we think the stack is likely suited
for next, but they are untested — treat as directions, not claims.

- **Community profiling.** `profile` already classifies contigs and
  raw reads without a reference index; extending it from single
  genomes to mixed-community samples (shotgun metagenomes) would
  aggregate pooled per-window calls into a composition estimate.
  Clade coverage is broad by design; abundance estimation and
  composition accuracy are unvalidated.
- **Environmental surveillance.** Pathogen detection in low-complexity
  environmental samples — e.g., flagging a pathogen present at low
  abundance in wastewater, the regime that today typically requires
  targeted amplicon sequencing. The calibrated per-rank confidence
  plus OOD machinery is the right shape for rare-signal detection
  (say *what* is present and *how sure* at each rank, rather than
  forcing a call), but sensitivity at low abundance has not been
  measured.

## Docs

- `docs/omniphyl-design.md` — architecture, PFCGR channels, heads.
- `docs/neural-refiner-plan.md` — Stage-2 refiner design.
- `docs/annotation-cascade.md` — fuzzy candidacy -> exact calls.
- `docs/screen-plan.md` — pathogen screening design + panel provenance.
- `docs/use-cases.md` — downstream applications catalog.
- `docs/remote-runs.md` — Kaggle/Colab/laptop runs.

Dependencies: Python >= 3.10, PyTorch, NumPy. Data fetch uses stdlib
`urllib` only (NCBI datasets API + UCSC GenArk).
