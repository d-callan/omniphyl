# TACC Production-Run Readiness Audit (2026-11-30)

**Verdict: NOT READY.** `docs/tol-corpus-vista-plan.md` (Plan 2) is a
complete spec — corpus table, Vista rules, SU budget (~35 SUs), eval
gates — but almost none of its *new corpus-construction work* is
implemented. Training-side infra is largely in place.

Audit method: grep inventory of `scripts/`, `src/`, `tests/` against
every "Required upgrades (new work)" item and §6 checklist entry in the
plan. Nothing below is claimed working without a named implementation.

---

## 1. What IS ready (training side)

- **DDP + resume:** `train_omniphyl.py` has torchrun/SLURM env detection,
  `DistributedDataParallel`, `--resume`, `--resume-auto`,
  `--arch-config`, AMP. Multi-node launch is a SLURM-side concern only.
- **`--arch-config` contract:** both trainers accept a locked JSON whose
  `stage1`/`stage2_refiner` blocks become defaults (Plan 1 deliverable).
- **Packed mmap store:** `scripts/pack_corpus.py` + `corpus.packed/`
  zero-copy loading; parity covered by `tests/test_tol_arch.py::
  test_packed_parity`.
- **Split hygiene (partial):** `build_split` already draws
  `val_within_species` (multi-assembly species) and `val_novel_species`
  (single-assembly species) under *separate* quotas — the §2.5 starvation
  bug is fixed. Contiguous `--frag-val` spans and the
  `rank_unresolved -> val-only` / `genbank -> train-only` forced sets
  exist.
- **Refiner:** `train_refiner.py` has `--balance-genomes` (equal
  gradient steps per genome — exactly what the 60-genome panel needs so
  30 Mb vertebrate slices don't drown a 16 kb mitochondrion).
- **Fetch foundation:** `fetch_refseq_corpus.py` already has `--gtdb` +
  `attach_gtdb_lineage` (GTDB bucketing for selection), `--include-mags`
  + `_excl_ok` (GenBank MAG/SAG/`uncultured` rows allowed while hard
  exclusions stay blocked for RefSeq), `label_source` provenance
  (ncbi/veupathdb/genbank tiers), VEuPathDB fetching, and
  `select_assemblies(exclude_accs=)` (only fed by `--base-corpus`).

## 2. What is MISSING (blocks the TACC run)

### 2.0 Plan-1 gate artifact absent
- **`docs/tol-arch-locked.json` does not exist.** The plan's hard
  entry gate (§1.1) fails immediately. `tol_arch_bench.py` references
  the contract; the file itself was never written. Must be produced
  (schema `omniphyl-tol-arch-v1`, `stage1` + `stage2_refiner` blocks)
  before any SLURM script can read real hyperparameters.

### 2.1 Corpus selection (`fetch_refseq_corpus.py` upgrades — all absent)
Grep-verified zero hits for every flag below:

- **`--tol-profile configs/tol_v1_corpus.json`** — the declarative
  9-group + organelle spec (per-group rank rule, `nt_budget`, stratum
  mode). `configs/` directory does not even exist.
- **`--select-only` / `--from-plan` / `--shard i/N` / `--offline-cache`
  / `--dl-workers`** — the prefetch→slice split the plan's `01`/`02`
  jobs depend on (writes the frozen Selection Ledger with URLs/ETag,
  then slices shards offline).
- **`--drop-unresolved` (species pass)** — species-unresolved
  assemblies (`uncultured …`, `… sp.`) currently consume species slots;
  §2.2.1 requires skipping them on pass 1 so the genus floor owns them.
- **`--exclude-accessions <file>`** — `select_assemblies` supports the
  set internally but no CLI flag feeds it; needed for the benchmark
  exclusion list (§2.5 item 4).
- **GTDB CheckM QC gate** — `_excl_ok` passes GenBank chimeras because
  `excluded_from_refseq` is absent there; must load
  `bac120`/`ar53` metadata and require completeness ≥ 80,
  contamination ≤ 10 for MAG/SAG picks.
- **NCBI-primary label normalization + `tax_source` + `gtdb_*`
  provenance columns** — today `tax = _gtdb_lin or tax_map` silently
  forks the phylum vocab (`Proteobacteria` vs `Pseudomonadota`) per
  accession. Plan requires NCBI rankedlineage as the primary
  convention, GTDB only as rank-fill + verbatim provenance columns.
- **Uncultured-placeholder masking** — `uncultured bacterium` etc. are
  shared labels across thousands of unrelated MAGs; must mask to `-1`
  so the species head never learns a fake class.
- **GTDB-only phylum floor** — `1/family` gap-fill misses GTDB-only
  phyla (CPR/Patescibacteria, DPANN/Asgard).
- **ICTV VMR fallback for viral ranks** — GTDB covers only
  bacteria/archaea; viruses with unresolvable `species_taxid` and no
  ICTV rank must be dropped (all-`-1` windows are dead weight).
- **Eukaryotic SAG gap-fill tier** (`1/family`, ~100 assemblies cap,
  `require_gff=False` taxonomy-only path).

### 2.2 Slicing — the user's vertebrate-coding failure lives here
- **`slice_euk_stratified` does not exist.** `slice_assembly` still
  samples uniform-random windows, so a 3.1 Gb mammal with ~1.5% CDS
  yields ~98.5% intergenic/intronic windows — this is precisely why
  earlier models learned "vertebrate assemblies have no coding
  regions." Required: 4 explicit strata (35% CDS-interior / 25%
  boundary / 20% intron+ncRNA / 20% intergenic+repeat), `sample_stratum`
  column in `labels.tsv` for importance-weighted eval, and the TE-ORF
  `coding_frac = NA` masking rule.
- **Organelle floor missing** — `round(acc_budget * len(chrM)/3.1e9)
  = 1.2 bp` → zero mitochondrial windows on every large euk. Needs a
  dedicated non-nuclear budget outside the length-proportional pool.
- **Viral small-genome dedup cap missing** — `effective_budget =
  min(acc_budget, 2*total_len)` for genomes < 25 kb so a 3.5 kb RNA
  virus isn't sampled 7× redundantly.

### 2.3 Sampler + split residual
- **`--group-sample-temp` absent** — no weighted sampler exists in
  `train_omniphyl.py` at all. Species×2 depth puts ~63% of windows in
  bacteria+fungi+viral; without `p_g ∝ N_g^0.7` the shared trunk and
  `struct_head` get almost no euk/archaeal gradient share. This is the
  user's "sample genomes proportionally" request — implement at the
  *group* level on top of the per-assembly `nt_budget` table (per-
  assembly budgets already equalize within group; the temp handles
  between-group).
- **`build_split` GenBank-holdout fix** — `gb_genera` still excludes a
  genus from holdout if ANY accession is GenBank. Plan wants mixed
  genera allowed: drop the GenBank accessions from train, evaluate on
  their RefSeq accessions.
- **Human chr21/chr22 seqid exclusion** — not implemented anywhere;
  needed because human is a training anchor AND refiner eval units.

### 2.4 Refiner corpus
- **`scripts/fetch_refiner_panel.py` + `configs/refiner_tol_panel.json`
  absent** — the 64-train / 16-held-out pinned-accession panel is the
  single most valuable deliverable. The ablation verdict (intron-regime
  corpus diversity ≈ 80% of the pvivax story) directly justifies it.
- **Panel refinement vs the ablation finding — DECIDED (2026-11-30):**
  pfal train-side / pvivax held-out relied on one apicomplexan intron
  regime, and pfal is intermediate-density while pvivax is intron-dense.
  Plan §3.2 now stratifies protists by intron regime, not just
  taxonomy — the same trap exists in any phylum spanning sparse→dense.
  Regime audit per clade:
  - Apicomplexa: 6 taxa spanning the spectrum — pfal 3D7 +
    *P. knowlesi* (Plasmodium), *T. gondii* + *Neospora caninum*
    (intron-rich coccidia), *Theileria parva* (piroplasm), *C. parvum*
    (reduced spliceosome, ~2-5% intron genes — Crypto does NOT follow
    Plasmodium rules).
  - Kinetoplastida: clade-uniform weird regime (polycistronic +
    trans-spliced, ~zero cis-introns) — *L. major* + *T. cruzi* suffice;
    *T. brucei* held out.
  - Amoebozoa: *E. histolytica* (intron-poor) alone would repeat the
    trap vs held-out moderate-intron *Dictyostelium* — added
    *Acanthamoeba castellanii* as the same-regime neighbor.
  - Parabasalia was absent entirely — added *Trichomonas vaginalis*
    (pathogen, peculiar spliceosome).
  - Fungi already spans the spectrum (dense *C. neoformans* →
    near-zero *Encephalitozoon*); unchanged.
  Protist stratum 10→14, panel 60→64 train genomes;
  *Phaeodactylum* dropped (stramenopile signal retained via
  *Phytophthora*).
- **Real evidence tracks** (LexicMap RNA-seq on 10–15 train eukaryotes)
  are specced but unwired.

### 2.5 Orchestration + eval
- **`slurm/vista/` absent** — no env bootstrap, prefetch, gg corpus
  build, gh-dev DDP smoke, gh train, or eval scripts. All Vista rules
  (no `--mem`, no env vars in `-o`/`-e`, no `--export`, `gg` for CPU
  work at 0.33 SU/hr vs `gh` at 1.0) are documented in plan §1.2 and
  ready to encode.
- **`scripts/audit_corpus.py` absent** — the hard QC gate (excluded
  accessions absent, 9 groups ≥ 90% of targets, zero placeholder
  labels, euk coding share 30–55%, domain vocab ≥ `domain_head_k`)
  that fails `02` before GPU spend.
- **`scripts/eval_tol_suite.py` absent** — §5 gates (per-group
  Top-1/ECE/Cov@P90, importance-weighted shotgun metrics, OOD
  over-resolution ≤ 0.08, host-filter recall ≥ 0.98, 16 held-out eval
  units vs GFF3, Prodigal/Helixer/Kraken2 baselines).

## 3. Requirement → spec mapping (user asks vs plan)

| User requirement | Where it lives | Status |
|---|---|---|
| Fix "vertebrates have no coding regions" | §2.3 `slice_euk_stratified` | missing |
| Base samples genomes proportionally | per-assembly `nt_budget` table (§2.2) + `--group-sample-temp 0.7` | nt_budget specced, sampler missing |
| RefSeq where possible → GenBank fill | `seq_source` tiers + `covered` deficit top-up | implemented |
| GTDB / uncultured gap-fill incl. MAG/SAG | `--gtdb`, `--include-mags` + §2.2.2 upgrades | foundation yes, QC/normalization/floors missing |
| Species-level, multiple reps | `species × 2` + genus floor (§2.2.1) | two-pass mechanism exists; `--drop-unresolved` missing |
| Refiner diverse clades, pfal≠pvivax lesson | §3.2 72-genome panel (+ recommended second Plasmodium) | missing |

## 4. Gap-closure work order (all local, zero TACC SUs)

Plan §1.1 forbids TACC spend until `tol-arch-locked.json` exists, so
everything below is Kaggle/local work:

1. **Write `docs/tol-arch-locked.json`** from the frozen values in
   `tol_arch_bench.py`; extend `tests/test_tol_arch.py` with a schema
   check.
2. **`fetch_refseq_corpus.py` selection upgrades** — `--tol-profile`,
   `--drop-unresolved`, `--exclude-accessions`, GTDB CheckM gate,
   NCBI-primary + `gtdb_*` provenance labels, placeholder masking,
   GTDB-phylum floor, ICTV fallback, SAG tier. Largest single chunk;
   testable offline on cached assembly summaries.
3. **Slicing upgrades** — `slice_euk_stratified` + `sample_stratum`,
   organelle floor, viral dedup cap. Parity-test against uniform
   slicing on small fixtures.
4. **`configs/` trio** — `tol_v1_corpus.json`,
   `refiner_tol_panel.json`, `benchmark_exclusion_accessions.txt`
   (seeded from `clade_bench.py` + the 16 eval units + chr21/22).
5. **`fetch_refiner_panel.py`** — pinned-accession (FASTA, GFF3)
   fetcher with release pinning.
6. **`train_omniphyl.py` `--group-sample-temp`** + `build_split`
   GenBank-mixed-holdout fix + chr21/22 seqid mask.
7. **`audit_corpus.py`** — cheap; it's the 02-job gate.
8. **`slurm/vista/` suite** — pure scripting against plan §4 rules.
9. **`eval_tol_suite.py`** — last; composes existing eval scripts.

Then the TACC sequence is exactly plan §6: `00 → 01 → 02 (audit gate)
→ 03a smoke → 03 → 04 → 05`, ~35 SUs.
