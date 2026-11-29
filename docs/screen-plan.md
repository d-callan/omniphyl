# OmniPhyl — Pathogen & Biosecurity Screening (`omniphyl screen`) Implementation Plan

**Status:** Ready for autonomous agent execution
**Target repository:** `/home/danielle/Documents/veg/omniphyl`
**Companion data workspace (panel build time only):** `/home/danielle/Documents/brc-analytics/brc-analytics`

*Self-contained engineering specification for refactoring shared metagenomic unit-inference primitives out of `src/omniphyl/profile.py`, building a provenance-tracked BRC/WHO/CDC/WOAH pathogen & surveillance panel (`src/omniphyl/data/pathogen_panel.tsv`), and implementing `omniphyl screen` (`src/omniphyl/screen.py` + CLI + test suite). Written so an agent with zero prior conversation context can implement, verify, and ship the complete feature without breaking any existing `annotate`, `profile`, training, or ToL workflows.*

---

## 0. Context, Environment & Non-Breakage Invariants

### 0.1 Problem Statement: Why `screen` Is Distinct from `profile`
`omniphyl profile` (`src/omniphyl/profile.py`) and `omniphyl screen` share the **same Stage-1 forward pass, read-clustering/unitig builder, and tree-reconciled posterior geometry**, but solve opposite statistical inference problems:

1. **Prior weighting (`flat_prior_tau`):** `profile` defaults to the checkpoint's training prior (`MAP` relative abundance), which penalizes rare taxa with 1 RefSeq assembly relative to heavily sequenced taxa. `screen` defaults to **`flat_prior_tau = 0.0`** (prior-balanced likelihood ratios across known classes, while `OmniPhylPredictor.predict_sequences` keeps `p_ood` anchored at `train_flat_tau`; see `src/omniphyl/model.py:731-735, 816-832`).
2. **Sibling & near-neighbor specificity:** In environmental/wastewater shotgun reads, soil *Bacillus cereus* or marine *Vibrio natriegens* can throw 1–2 conserved windows onto *Bacillus anthracis* or *Vibrio cholerae* under hard `argmax`. Conversely, two near-identical pathogenic species (*Brucella abortus* vs. *B. melitensis*, >99% ANI; *Leishmania donovani* vs. *L. infantum*) split species posterior ~50/50 so neither clears a single-species confidence gate. `screen` explicitly computes **top-competitor log-odds margins** and **congeneric pathogen-complex rollups**.
3. **Emerging / out-of-vocab pathogen sensitivity (`NOVEL_LINEAGE`):** A divergent *Filoviridae* or *Orthohantavirus* (or a panel species absent from a checkpoint's `species` vocabulary) resolves confidently to `genus` or `family` (`path_conf >= 0.75`) with elevated `p_ood["species"]`. `profile` buries these as `unclassified_<clade>` rows at `0.0004%` abundance; `screen` surfaces them as `NOVEL_LINEAGE` alerts.
4. **Locus multiplicity vs. PCR/rRNA pileups:** Four reads piled onto one conserved 16S/rRNA locus share nearly all their canonical k-mers, whereas four reads sampled from four unlinked coding genes share none. `screen` therefore grades hits (`CONFIRMED` vs. `PUTATIVE`) by **distinct k-mer breadth** (`distinct_bp` — the union of k-mers across supporting units) and **`n_loci`** — the count of units each contributing >= 100 unseen k-mers — plus low-complexity filtering, **not raw unit count**, so pileup depth and cluster granularity cannot manufacture independent evidence. Functional translation/domain extraction still runs **only on hit-supporting units** (<1% of a metagenome).

### 0.2 Repository, Conda Environment & Dependency Rules
- **Repository root:** `/home/danielle/Documents/veg/omniphyl`
- **Conda environment:** Discover via `conda info --envs` (typically `omniphyl`; activate via `source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate omniphyl` before running `pytest` or build scripts).
- **Zero new runtime dependencies:** Runtime code under `src/omniphyl/` may use **only** Python `>=3.10` stdlib (`argparse`, `collections`, `csv`, `dataclasses`, `gzip`, `hashlib`, `heapq`, `importlib.resources`, `json`, `math`, `pathlib`, `re`, `sys`, `time`), `numpy`, and `torch`. Do **not** add `pandas`, `scipy`, `pyyaml`, `biopython`, or network calls at inference time.
- **Core coding conventions (strict):**
  - Avoid sprawling taxon-specific `if/else` trees in Python; express panel curation and overrides as declarative TSV rows joined by general logic.
  - Zero code duplication between `profile.py` and `screen.py`: extract shared unit construction, chunked inference, and per-unit functional summarization once.
  - Document every non-obvious biological threshold inline (citing empirical sequence properties).
  - Record full data provenance (source paths/URLs, SHA256 checksums, transformation counts) alongside the generated panel.
- **Regression gate:** All existing test suites must stay 100% green:
  - `python3 -m pytest tests/test_smoke.py`
  - `python3 -m pytest tests/test_inference.py`
  - `python3 -m pytest tests/test_tol_arch.py`

---

## 1. File Map & Package Data Changes

```text
/home/danielle/Documents/veg/omniphyl/
├── pyproject.toml                           # MODIFY: include package-data for omniphyl/data/*.{tsv,json}
├── scripts/
│   ├── curated_panel_overrides.tsv          # NEW: declarative curation rules (exclusions, tier tags, non-BRC additions)
│   └── build_pathogen_panel.py              # NEW: reproducible panel generator from BRC Analytics + overrides
├── src/
│   └── omniphyl/
│       ├── __init__.py                      # KEEP compatible; optionally expose screen alongside encode, model
│       ├── data/
│       │   ├── pathogen_panel.tsv           # NEW (generated & committed): canonical bundled surveillance panel
│       │   └── pathogen_panel.meta.json     # NEW (generated & committed): provenance manifest + SHA256s + tier counts
│       ├── profile.py                       # MODIFY: extract shared build_units / iter_unit_inferences / summarize_unit_function
│       ├── screen.py                        # NEW: panel loader/compiler, unit scorer, sample aggregator, report writers
│       └── cli.py                           # MODIFY: register `omniphyl screen` subcommand + shared clustering/host args
└── tests/
    └── test_screen.py                       # NEW: comprehensive unit + end-to-end tests for panel, refactor parity, & screen
```

### 1.1 `pyproject.toml` Update
Update `/home/danielle/Documents/veg/omniphyl/pyproject.toml` so wheel and non-editable installs bundle `src/omniphyl/data/`:

```toml
[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
omniphyl = ["data/*.tsv", "data/*.json"]
```

---

## 2. Phase 1 — Shared Unit-Inference Refactoring (`src/omniphyl/profile.py`)

### 2.1 Existing Bottleneck to Fix During Extraction
In `src/omniphyl/profile.py:521-606`, `run_profile` currently:
1. Uses a fixed `POOL_CHUNK = 20000` windows per `predict_sequences` call. At Tree-of-Life scale (`C_species ~ 100,000`), `[20000, 100001]` `float32` `logp` allocates `8.0 GB` per chunk.
2. Stores `u["acc"]["logp"][t]` on **every unit simultaneously** until all chunks complete (`profile.py:557-600`), which on `150,000` read clusters $\times 100,000$ species allocates `~60 GB` RAM before line `606` even begins.

By refactoring lines `413–642` into streaming unit primitives, **both** `profile` and `screen` gain bounded `<1.5 GB` transient memory at 100k-species scale while remaining **bit-identical** to current `profile` outputs.

### 2.2 Exact Dataclasses & Helper Signatures to Add to `src/omniphyl/profile.py`

```python
@dataclass
class UnitBuildStats:
    """Bookkeeping from input sequence loading, host filtering, and clustering."""
    mode: str                    # resolved mode: "contig" | "precontig" | "raw"
    n_raw_records: int           # input contigs or reads/pairs before host masking
    raw_bp: int                  # total bases before host masking
    n_host_dropped: int          # contigs or reads dropped by host k-mer containment
    host_dropped_bp: int         # bases dropped by host k-mer containment
    n_units: int                 # emitted units (contigs, pre-contig clusters, or raw reads)
    n_windows: int               # total model windows across all units
    retained_reads: int          # sum(len(u["members"]) for u in units)
    retained_bp: int             # sum(u["bp"] for u in units)


@dataclass
class UnitInference:
    """Pooled Stage-1 predictions for a single completed unit."""
    unit_id: str
    members: list[str]
    seqs: list[str]                        # assembled unitigs / packed frags / contig seq
    n_windows: int
    bp: int
    cov: float
    pooled_logp: dict[str, np.ndarray]     # rank -> float32 [1, C_r], log-softmaxed over cols 1.., col 0 = -1e9
    p_ood: dict[str, float]                # rank -> mean window p_ood in [0, 1]
    coding_prob: float                     # mean window coding_frac in [0, 1]
    active_frame_mean: np.ndarray | None   # float32 [8] mean frame posterior or None
    domains_mean: np.ndarray | None        # float32 [K] mean domain sigmoid or None
```

Implement four public functions in `src/omniphyl/profile.py` (keep all existing exports `cluster_reads`, `_canon_kmers`, `_kmer_ids`, `_kmer_base_entropy`, `_host_masked`, `translate_frame`, `pack_fragments`, `KMER_MIN_ENTROPY`, `MIN_FREQ_CAP`, `run_profile` intact at their exact names because `tests/test_inference.py` and `tests/test_tol_arch.py` import them directly):

1. **`resolve_input_mode(inputs, mode: str = "auto") -> str`**
   - Exact logic of `profile.py:414-423`: if `mode != "auto"`, return `mode`. Otherwise inspect up to 200 records from `iter_sequences(Path(str(inputs[0])))`; if any `len(s) < 800`, return `"precontig"`, else `"contig"`.

2. **`build_units(inputs, mode: str = "auto", reads2=None, window: int = 500, stride: int = 250, cluster_k: int = 21, cluster_min_shared: int = 2, cluster_max_kmer_freq: float = 0.10, cluster_max_reads: int = 64, min_overlap: int = 30, pack_below: int = 300, pool_reads: bool = False, host_filter=None, host_min_contain: float = 0.5, extra_mask_kmers: set[int] | None = None, verbose: bool = True) -> tuple[list[dict], UnitBuildStats]`**
   - Resolves `mode = resolve_input_mode(inputs, mode)`.
   - Builds union mask `mask_km: set[int] | None` from `_host_sketch(host_filter)` (if `host_filter` is not `None`; note `host_filter` may be a single `Path`/`str` or an iterable of `Path`s) unioned with `extra_mask_kmers` if provided.
   - Tracks `n_raw_records`, `raw_bp`, `n_host_dropped`, and `host_dropped_bp` before/after `_host_masked(...)`.
   - Builds `units: list[dict]` identically to `profile.py:435-508`.
   - Returns `(units, stats)`.

3. **`iter_unit_inferences(pred: OmniPhylPredictor, units: list[dict], batch_size: int = 256, pool_chunk: int = 0, verbose: bool = True, progress_label: str = "profile") -> Iterator[UnitInference]`**
   - Dynamic chunk sizing when `pool_chunk <= 0`:
     ```python
     max_c = max((len(pred.vocab.get(t, {})) + 1 for t in pred.cls_targets), default=1)
     # Bound transient [pool_chunk, max_c] float32 logp below ~1.0 GB across v6 and ToL checkpoints
     pool_chunk = min(20000, max(512, int(2.5e8 // max_c)))
     ```
   - Slices `units` sequentially into `(u, off, take)` tuples up to `pool_chunk` windows per `_pool_chunk(slices)` call, identically to `profile.py:523-600`.
   - **Immediate accumulator eviction:** Maintain `emit_idx = 0`. Immediately after each `_pool_chunk(slices)` finishes:
     - Advance over any zero-window units (`if not units[emit_idx]["windows"]: emit_idx += 1; continue`).
     - While `emit_idx < len(units)` and `units[emit_idx].get("acc", {}).get("n", 0) >= len(units[emit_idx]["windows"])`:
       - Pop `a = units[emit_idx].pop("acc")` so per-unit `[C_species]` vectors are freed immediately.
       - Compute `nn = max(a["n"], 1)` and renormalize `pooled[t]` over cols `1..` (exact math of `profile.py:615-621`: set `v[0] = -1e9`, subtract `m + log(sum(exp(v - m)))`, reshape `(1, -1)`).
       - Yield `UnitInference(...)` and increment `emit_idx += 1`.

4. **`summarize_unit_function(ui: UnitInference, pred: OmniPhylPredictor, domain_threshold: float = 0.5, id2dom: dict[int, str] | None = None) -> dict`**
   - Exact logic of `profile.py:626-642` (pass pre-inverted `id2dom = {i: d for d, i in pred.domain_vocab.items()}` so it isn't rebuilt per unit!):
     - Returns `{"coding_status": status, "frame": frame_lbl, "domains": doms_list, "pep": pep}`.

5. **Rewrite `run_profile` on top of `build_units` + `iter_unit_inferences` + `summarize_unit_function`:**
   - Zero change to `run_profile`'s signature, return dict keys, or any output file format (`.precontigs.tsv`, `.precontigs.fasta`, `.precontigs.pep.fasta`, `.taxonomic_profile.tsv`, `.functional_profile.tsv`, `.reads.tsv`, `.summary.json`).

---

## 3. Phase 2 — Provenance-Tracked Pathogen Panel (`scripts/build_pathogen_panel.py` & `src/omniphyl/data/pathogen_panel.tsv`)

### 3.1 Input Data Sources & Exact Quirks Verified in BRC Analytics
When building `src/omniphyl/data/pathogen_panel.tsv`, `scripts/build_pathogen_panel.py` consumes three inputs:

1. **BRC Analytics Organisms Catalog** (`--brc-organisms`, default `/home/danielle/Documents/brc-analytics/brc-analytics/catalog/output/organisms.json`, fallback URL `https://brc-analytics.org/api/organisms.json`):
   - JSON array of `1,974` species records. Relevant fields per record:
     - `ncbiTaxonomyId`: string integer (e.g. `"1773"`).
     - `priority`: `null` or `"CRITICAL" | "HIGH" | "MODERATE_HIGH" | "MODERATE"` (234 species across 24 NIAID priority clades).
     - `priorityPathogenName`: `null` or human-readable outbreak clade name (e.g. `"SARS-CoV-2"`, `"Tuberculosis"`, `"Candidozyma (Candida) auris"`).
     - `taxonomicGroup`: list of strings (e.g. `["Bacteria"]`, `["Viruses"]`, `["Vertebrata"]`, `["Arthropoda"]`, or `[]` on 30 protist/chytrid/cnidarian taxa).
     - `taxonomicLevel{Domain,Kingdom,Phylum,Class,Order,Family,Genus,Species}`: strings.
   - **CRITICAL SCHEMA QUIRKS TO NORMALIZE IN `build_pathogen_panel.py`:**
     - Missing taxonomic ranks in `organisms.json` are serialized as the **4-character string `"None"`** (not JSON `null`!). Normalize `val if val not in (None, "", "None") else ""` on every rank.
     - All `457` viral species in `organisms.json` have `taxonomicLevelDomain == "None"` (because NCBI places viruses under `taxonomicLevelRealm`, e.g. `"Riboviria"`). In OmniPhyl checkpoints (`scripts/fetch_refseq_corpus.py:959-970`), all viral lineages normalize `domain = "Viruses"`. Therefore, whenever `"Viruses" in taxonomicGroup` or `taxonomicLevelRealm not in (None, "", "None")`, set `domain = "Viruses"`.

2. **BRC Outbreak Clade Mapping** (`--brc-outbreaks-tsv`, default `/home/danielle/Documents/brc-analytics/brc-analytics/catalog/build/intermediate/outbreak-taxonomy-mapping.tsv`, and `--brc-outbreaks-json`, default `/home/danielle/Documents/brc-analytics/brc-analytics/catalog/output/outbreaks.json`):
   - Provides **clade-level** priority targets (`order`: `Mucorales`; `genus`: `Aspergillus`; `family`: `Filoviridae`, `Flaviviridae`, `Paramyxoviridae`, `Togaviridae`, `Arenaviridae`, `Picornaviridae`, `Hantaviridae`, `Nairoviridae`, `Peribunyaviridae`, `Phenuiviridae`).
   - Including these 12 supraspecific rows directly in `pathogen_panel.tsv` at their true rank (`order`/`genus`/`family`) ensures that any novel/unindexed virus in e.g. `Filoviridae` or `Hantaviridae` is directly evaluated as a `priority` clade target even when `species` is OOD.

3. **Declarative Curation & Public-Health Supplement Table** (`scripts/curated_panel_overrides.tsv`):
   - Why this file is essential: BRC `organisms.json` aggregates VEuPathDB, FungiDB, HostDB, VectorBase, WormBase ParaSite, and bacterial/viral assemblies, so it includes vertebrate reference hosts (`Mus`, `Rattus`, `Bos`, `Gallus`, `Canis`, `Macaca`), model/edible/wood-decay organisms (`Drosophila`, `Saccharomyces cerevisiae`, `Caenorhabditis`, `Neurospora`, `Schizosaccharomyces`, `Pleurotus`, `Lentinus`, `Trametes`, `Dictyostelium`, `Schmidtea`), lactic-acid food bacteria (`Leuconostoc`, `Pediococcus`, `Lactococcus`, `Lacticaseibacillus`), and ubiquitous gut/virome commensals (`Escherichia coli`, `Methanobrevibacter`, `Anelloviridae`). Conversely, a few high-priority WHO/CDC/select-agent/waterborne species may be absent if they lacked a qualifying GenArk assembly at BRC build time.
   - Rather than encoding brittle `if/elif` chains in Python, store all curation rules in `scripts/curated_panel_overrides.tsv` with columns:
     `rule_type	match_rank	match_name	taxid	tier	host_group	brc_priority	display_name	lineage_override	source_tag	rationale`
   - `rule_type` values:
     - `exclude`: drops matching BRC rows (matched from most-specific `species` up to `class`/`taxonomicGroup`). Record every excluded count by `rationale` in `pathogen_panel.meta.json`.
       - Must cover:
         1. Vertebrate hosts (`Vertebrata`: `Macaca`, `Mus`, `Rattus`, `Cavia`, `Myotis`, `Gallus`, `Canis`, `Bos`).
         2. Model, free-living, saprotrophic/edible mushroom, and non-pathogenic organisms (`Drosophila`, `Liposcelis`, `Loensia`, `Mesopsocus`, `Caenorhabditis`, `Pristionchus`, `Parapristionchus`, `Mesorhabditis`, `Oscheius`, `Panagrellus`, `Panagrolaimus`, `Acrobeloides`, `Allodiplogaster`, `Diploscapter`, `Plectus`, `Rhabditophanes`, `Auanema`, `Koerneria`, `Epsilonema`, `Halicephalobus`, `Steinernema`, `Heterorhabditis`, `Schmidtea`, `Macrostomum`, `Dictyostelium`, `Mastigamoeba`, `Monocercomonoides`, `Bodo`, `Gregarina`, `Porospora`, `Vitrella`, `Chromera`, `Amoebophrya`, `Saccharomyces`, `Schizosaccharomyces`, `Kluyveromyces`, `Hanseniaspora`, `Saccharomycodes`, `Debaryomyces`, `Pichia`, `Yarrowia`, `Wickerhamiella`, `Petasospora`, `Blastobotrys`, `Dujonia`, `Neurospora`, `Podospora`, `Sordaria`, `Pyronema`, `Xylaria`, `Cenococcum`, `Arthrobotrys`, `Trichoderma`, `Penicilliopsis`, `Coprinopsis`, `Phanerochaete`, `Phanerodontia`, `Phlebia`, `Phlebiopsis`, `Pleurotus`, `Lentinus`, `Grifola`, `Laetiporus`, `Sparassis`, `Trametes`, `Trametopsis`, `Pilatotrama`, `Ganoderma`, `Polyporus`, `Fomes`, `Fomitopsis`, `Rhodofomes`, `Irpex`, `Bjerkandera`, `Daedaleopsis`, `Dichomitus`, `Fibroporia`, `Flavodon`, `Gelatoporia`, `Grammothele`, `Hermanssonia`, `Ischnoderma`, `Lignosus`, `Meripilus`, `Obba`, `Panus`, `Porogramme`, `Rhodonia`, `Rickenella`, `Schizophyllum`, `Somion`, `Steccherinum`, `Taiwanofungus`, `Tremella`, `Wolfiporia`, `Antrodiella`, `Cryptoporus`, `Cubamyces`, `Kwoniella`, `Cystofilobasidium`, `Filobasidium`, `Kalmanozyma`, `Moesziomyces`, `Pseudozyma`, `Phycomyces`, `Neocallimastix`, `Caecomyces`, `Piromyces`, `Allomyces`, `Gonapodya`, `Spizellomyces`, `Chytriomyces`, `Blyttiomyces`, `Entophlyctis`, `Geranomyces`, `Powellomyces`, `Rhizophlyctis`, `Cladochytrium`, `Nowakowskiella`, `Phlyctochytrium`, `Physocladia`, `Gaertneriomyces`, `Globomyces`, `Borealophlyctis`, `Caulochytrium`, `Clydaea`, `Dinochytrium`, `Irineochytrium`, `Kappamyces`, `Lobulomyces`, `Quaeritorhiza`, `Rhizoclosmatium`, `Thoreauomyces`, `Lacticaseibacillus`, `Lactococcus`, `Leuconostoc`, `Pediococcus`, `Tetragenococcus`, `Weissella`, `Cupriavidus`, `Paramesorhizobium`, `Geobacillus`, `Brevibacillus`, `Paenibacillus`).
     - `reclassify`: overrides `(tier, host_group, brc_priority, display_name, source_tag)` for matching BRC clades/species (most-specific rank wins: `species` > `genus` > `family` > `order` > `phylum`):
       - **`priority` promotions** (WHO BPPL 2024 / Select Agents / CDC Category A&B / EPA waterborne high-consequence): *Bacillus anthracis*, *Yersinia pestis*, *Francisella tularensis*, *Burkholderia mallei*, *Burkholderia pseudomallei*, *Brucella* (genus), *Coxiella burnetii*, *Rickettsia prowazekii*, *Vibrio cholerae*, *Salmonella enterica*, *Shigella* (genus), *Clostridium botulinum*, *Corynebacterium diphtheriae*, *Neisseria meningitidis*, *Neisseria gonorrhoeae*, *Acinetobacter baumannii*, *Pseudomonas aeruginosa*, *Legionella pneumophila*, *Chlamydia*, *Variola virus* / *Orthopoxvirus*, *Lyssavirus rabies*, *Cryptosporidium hominis*, *Entamoeba histolytica*, *Giardia intestinalis*, *Toxoplasma gondii*.
       - **`opportunist_commensal` demotions** (ubiquitous human gut/skin/oral flora and benign virome fecal markers — routed to `<out>.indicators.tsv` by default so wastewater/environmental screens don't cry wolf on normal human shedding): *Escherichia coli*, *Klebsiella*, *Enterobacter*, *Citrobacter*, *Proteus*, *Morganella*, *Providencia*, *Serratia*, *Enterococcus*, *Bacteroides*, *Fusobacterium*, *Cutibacterium*, *Staphylococcus*, *Finegoldia*, *Gemella*, *Granulicatella*, *Abiotrophia*, *Actinomyces*, *Capnocytophaga*, *Eikenella*, *Moraxella*, *Gardnerella*, *Candida albicans*, *Candida dubliniensis*, *Candida tropicalis*, *Nakaseomyces*, *Clavispora*, *Meyerozyma*, *Diutina*, *Lodderomyces*, *Malassezia*, *Trichophyton*, *Microsporum*, *Epidermophyton*, *Nannizzia*, *Methanobrevibacter*, `Anelloviridae` (*Alphatorquevirus*, *Betatorquevirus*, *Gammatorquevirus* — benign human virome fecal indicators), `Papillomaviridae`, `Polyomaviridae`.
       - **`ag_aquaculture` classifications** (plant, forestry, pollinator, amphibian, aquaculture, and non-zoonotic livestock pathogens): plant-pathogenic fungi (*Fusarium*, *Puccinia*, *Melampsora*, *Ustilago*, *Sporisorium*, *Mycosarcoma*, *Anthracocystis*, *Farysia*, *Tranzscheliella*, *Uromyces*, *Austropuccinia*, *Hemileia*, *Phakopsora*, *Cronartium*, *Endocronartium*, *Armillaria*, *Zymoseptoria*, *Pyricularia*, *Magnaporthiopsis*, *Gaeumannomyces*, *Colletotrichum*, *Botrytis*, *Sclerotinia*, *Verticillium*, *Alternaria*, *Venturia*, *Ophiostoma*, *Harringtonia*, *Cryphonectria*, *Claviceps*, *Epichloe*, *Blumeria*, *Erysiphe*, *Podosphaera*, *Golovinomyces*, *Oidium*, *Phyllactinia*, *Pleochaeta*, *Parastagonospora*, *Plenodomus*, *Pseudocercospora*, *Macrophomina*, *Monilinia*, *Taphrina*, *Synchytrium*, *Plasmodiophora*, *Polymyxa*), entomopathogenic/bat fungi (*Beauveria*, *Metarhizium*, *Cordyceps*, *Ophiocordyceps*, *Ascosphaera*, *Pseudogymnoascus*), plant/aquatic oomycetes (*Phytophthora*, *Pythium*, *Globisporangium*, *Phytopythium*, *Peronospora*, *Hyaloperonospora*, *Bremia*, *Saprolegnia*, *Aphanomyces*), plant-parasitic nematodes (*Meloidogyne*, *Globodera*, *Heterodera*, *Ditylenchus*, *Bursaphelenchus*, *Aphelenchoides*), amphibian chytrids (*Batrachochytrium*), marine/aquaculture parasites (*Perkinsus*, *Kudoa*, *Gyrodactylus*, *Protopolystoma*, *Ichthyophonus*, *Paramoeba*, *Spraguea*, *Nucleospora*, *Enterospora*, *Ecytonucleospora*, *Hepatospora*, *Astathelohania*, *Pseudoloma*, *Photobacterium*), pollinator/invertebrate microsporidia (*Nosema*, *Vairimorpha*, *Nematocida*, *Ordospora*, *Pancytospora*, *Hamiltosporidium*, *Dictyocoela*, *Edhazardia*, *Vavraia*, *Tubulinosema*, *Antonospora*, *Cucumispora*, *Mitosporidium*, *Enteropsectra*, *Amphiamblys*, *Leptomonas*, *Crithidia*, *Blastocrithidia*, *Blechomonas*, *Angomonas*, *Paratrypanosoma*, *Endotrypanum*, *Porcisia*), veterinary-only protozoa/viruses (*Eimeria*, *Theileria*, *Histomonas*, *Tritrichomonas*, `Asfarviridae`, `Circoviridae`, `Oomyviridae`, *Ralstonia*).
       - **`vector` classifications:** Any remaining `Arthropoda` row (*Anopheles*, *Aedes*, *Culex*, *Ixodes*, *Dermacentor*, *Rhipicephalus*, *Amblyomma*, *Hyalomma*, *Glossina*, *Phlebotomus*, *Lutzomyia*, *Triatoma*, *Rhodnius*, *Panstrongylus*, *Pediculus*, *Xenopsylla*, *Ctenocephalides*, *Culicoides*, *Sarcoptes*, *Cochliomyia*, etc.).
     - `add`: inserts authoritative surveillance targets if absent from `organisms.json` (each row carries full 7-rank NCBI lineage in `lineage_override` as `domain;phylum;class;order;family;genus;species` so zero network access is needed at build time):
       - Ensure presence of key WHO/CDC/EPA waterborne & biosecurity taxa if not already in `organisms.json` (e.g. *Variola virus*, *Burkholderia mallei*, *Vibrio parahaemolyticus*, *Vibrio vulnificus*, *Cryptosporidium hominis*, *Norovirus* [genus], *Enterovirus* [genus], *Mastadenovirus* [genus], *Rotavirus* [genus], *Pepper mild mottle virus* [`opportunist_commensal` wastewater fecal-load control], *Carjivirus communis* / crAssphage [`opportunist_commensal` wastewater fecal-load control]).

### 3.2 Canonical Schema of `src/omniphyl/data/pathogen_panel.tsv`
Tab-separated UTF-8 file with deterministic row sort `(tier_order, rank_order, name)`:

| Column | Type | Description |
|---|---|---|
| `taxid` | `str` | NCBI Taxonomy ID (`"1392"`, `"11266"`, etc.) |
| `rank` | `str` | Target evaluation rank in `RANKS`: `"order" \| "family" \| "genus" \| "species"` |
| `name` | `str` | Exact NCBI scientific name at `rank` (matches `ckpt["vocab"][rank]`) |
| `display_name` | `str` | Common/clinical surveillance label (e.g. `"SARS-CoV-2"`, `"Mpox"`) or `name` |
| `tier` | `str` | One of `"priority"`, `"strict_pathogen"`, `"ag_aquaculture"`, `"opportunist_commensal"`, `"vector"` |
| `host_group` | `str` | One of `"human"`, `"zoonotic"`, `"vertebrate"`, `"plant"`, `"aquatic"`, `"invertebrate"`, `"vector"` |
| `brc_priority` | `str` | `"CRITICAL" \| "HIGH" \| "MODERATE_HIGH" \| "MODERATE" \| ""` |
| `domain` | `str` | `"Bacteria" \| "Archaea" \| "Eukaryota" \| "Viruses"` |
| `phylum` | `str` | NCBI phylum or `""` |
| `class` | `str` | NCBI class or `""` |
| `order` | `str` | NCBI order or `""` |
| `family` | `str` | NCBI family or `""` |
| `genus` | `str` | NCBI genus or `""` |
| `species` | `str` | NCBI species (when `rank == "species"`) or `""` |
| `sources` | `str` | Comma-joined provenance tags (`brc_outbreak`, `brc_catalog`, `who_2024`, `cdc_epa`, `woah_ag`) |

Alongside `pathogen_panel.tsv`, `build_pathogen_panel.py` writes `src/omniphyl/data/pathogen_panel.meta.json` containing:
- `schema_version`: `"1.0"`
- `sources`: input paths, SHA256 hashes, record counts
- `tier_counts`: row counts per `tier` and per `(tier, rank)`
- `excluded_summary`: counts per exclusion rationale

---

## 4. Phase 3 — Statistical Detection & Aggregation Engine (`src/omniphyl/screen.py`)

### 4.1 Panel Loading, Presets & Checkpoint Vocabulary Compilation

```python
TIERS = ("priority", "strict_pathogen", "ag_aquaculture",
         "opportunist_commensal", "vector")

PANEL_PRESETS: dict[str, set[str]] = {
    "priority": {"priority"},
    "human": {"priority", "strict_pathogen", "opportunist_commensal"},
    "surveillance": {"priority", "strict_pathogen", "ag_aquaculture",
                     "opportunist_commensal"},
    "brc-all": set(TIERS),
}
```

1. **Loading (`load_panel_entries(panel: str = "surveillance", extra_targets: list[str] | None = None, vocab: dict | None = None) -> list[PanelEntry]`):**
   - If `panel in PANEL_PRESETS`: read bundled `omniphyl/data/pathogen_panel.tsv` via `importlib.resources.files("omniphyl").joinpath("data/pathogen_panel.tsv")` (falling back to `Path(__file__).resolve().parent / "data" / "pathogen_panel.tsv"`), filter rows to `row.tier in PANEL_PRESETS[panel]` (and for `"human"`, filter `row.host_group in {"human", "zoonotic"}`).
   - Else treat `panel` as a filesystem TSV path (`Path(panel)`). Support both the full 15-column schema and minimal custom TSVs having at least a `name` column (auto-resolving `rank` and ancestor names from `vocab`/`chains` when omitted).
   - For each item in `extra_targets` (`--targets "Vibrio cholerae,Filoviridae"`): look up by `name`, `display_name`, or `taxid` in the bundled panel first; if not in the bundled panel, match directly against `vocab` from deepest rank (`species`) to shallowest (`domain`) and add as `tier="priority"`, `sources="cli_target"`.

2. **Vocabulary Compilation (`compile_panel(entries: list[PanelEntry], pred: OmniPhylPredictor) -> CompiledPanel`):**
   Remember `OmniPhylPredictor`'s indexing invariant (`src/omniphyl/model.py:765-770`): `pred.vocab[r]` maps `taxon_name -> 0-based index`, whereas model logits / `pooled_logp[r]` / `chains[r]` use **1-based shifted class IDs** (`cid = pred.vocab[r][name] + 1`, with `0` = `<unknown>` mask).
   - **Exact in-vocab targets (`exact_targets`):** Every `entry` whose `(entry.rank in pred.vocab)` and `(entry.name in pred.vocab[entry.rank])` gets `cid = pred.vocab[entry.rank][entry.name] + 1` and `match_status = "exact"`.
   - **Watched supraspecific clades (`watched_clades` at `genus` and `family`):**
     - Built from:
       1. Explicit supraspecific `PanelEntry` rows (`rank in {"genus", "family", "order"}` that are in-vocab).
       2. In-vocab `genus` (or `family` if `genus` is empty/OOV) ancestors of **all** non-`opportunist_commensal`, non-`vector` pathogen entries (both in-vocab species and out-of-vocab `"clade_fallback"` species!).
     - For each `WatchedClade(rank=r_c, cid=cid_c)` (e.g. `genus = "Brucella"`, `genus = "Bacillus"`, `family = "Filoviridae"`), precompute from `pred.chains["species"]` (when `"species" in pred.cls_targets` and `pred.chains is not None`):
       - `all_child_species_cids`: `np.ndarray` of all shifted species IDs $s \ge 1$ in `pred.vocab["species"]` whose ancestor at `r_c` equals `cid_c`.
       - `panel_child_species_cids`: subset of `all_child_species_cids` that are themselves active pathogen targets (`tier not in {"opportunist_commensal", "vector"}`).
   - **Coverage Accounting (`panel_coverage` dict):**
     - Every input `PanelEntry` is classified as `"exact"`, `"clade_fallback"` (target `rank` OOV, but its `genus` or `family` is in `watched_clades`), or `"uncovered"` (neither target nor `genus`/`family` exists in `pred.vocab`).
     - Written to `report.json["panel_coverage"]` and `report.md` so users can immediately see exact denominator coverage against the loaded checkpoint.

### 4.2 Low-Complexity & Composition Artifact Gate
AT-rich tandem repeats, poly-A/G tails, and simple microsatellites in uncleaned shotgun reads are the primary source of false *Plasmodium*, *Cryptosporidium*, and viral hits. Reuse `dna_stats_encode` from `src/omniphyl/encode.py:458-539` with **zero new encoding code**:

```python
# Empirical calibration (500 bp windows, src/omniphyl/encode.py:dna_stats_encode):
#   Balanced 50%-GC coding/genomic DNA: shannon_k3 ~ 0.90-0.96, homo_frac < 0.03
#   True 82%-AT Plasmodium coding DNA:  shannon_k3 ~ 0.72-0.82, tandem2/3 < 0.05
#   (AT)n / (AAT)n microsatellites & poly-A/T tails: shannon_k3 < 0.35,
#     homo_frac >= 0.15 or tandem2/tandem3 >= 0.25.
MIN_UNIT_K3_ENTROPY = 0.50
MAX_UNIT_REPEAT_FRAC = 0.30
```

Define `unit_complexity_ok(seqs: list[str], min_k3_entropy: float = MIN_UNIT_K3_ENTROPY, max_repeat_frac: float = MAX_UNIT_REPEAT_FRAC) -> tuple[bool, float]`:
- Evaluate `st = dna_stats_encode(longest_seq)` on `longest_seq = max(seqs, key=len)`.
- `k3_ent = float(st[1])`, `rep_frac = float(max(st[4], st[5], st[6]))` (`max(homo_frac, tandem2, tandem3)`).
- Return `(k3_ent >= min_k3_entropy and rep_frac <= max_repeat_frac, k3_ent)`.
- Low-complexity units are counted (`n_low_complexity_units` in `report.json`) and **never** allowed to seed or support a pathogen hit.

### 4.3 Per-Unit Evidence Scoring (Vectorized Batches, Unified Rules)
Collect completed `UnitInference` items in mini-batches (e.g. per chunk of up to `1,024` units) so PyTorch `path_scores` runs as a fast matrix operation rather than `1` row at a time:

For a batch of $B$ complexity-passing units with stacked `lp[t]: Tensor[B, C_t]` (`pooled_logp` at `flat_prior_tau`,default `0.0`):
1. **Path-consistent log-score & ancestor floor at every rank $t \in \text{pred.cls\_targets}$:**
   - If `pred.chains is not None`:
     `s[t] = path_scores(lp, pred.chains[t], pred.cls_targets)` (`[B, C_t]`), with `s[t][:, 0] = -1e9`.
     Notice this gives the path confidence `exp(s[t][b, cid])` for **every** class `cid`, not only `argmax`!
   - If `pred.chains is None` (tree-less toy checkpoint): `s[t] = lp[t]`.
2. **Top-competitor log-odds margin at rank $t$:**
   - Let `top2_vals, top2_ids = lp[t][:, 1:].topk(k=min(2, C_t - 1), dim=1)` (1-based shifted IDs = `top2_ids + 1`).
   - For any candidate class `cid` at rank $t$ on unit $b$:
     - If `cid == top1_id[b]`: competitor log-prob is `top2_vals[b, 1]` (or `0.0` margin -> `+inf` if `C_t == 2`, i.e. single known class in vocab).
     - Else: competitor log-prob is `top1_val[b] = top2_vals[b, 0]`, so `margin = lp[t][b, cid] - top1_val[b] <= 0`.
     - Thus **one single formula** $\Delta_{\text{top}}(b, t, \text{cid}) = \text{lp}[t][b, \text{cid}] - \max_{c' \ge 1, c' \neq \text{cid}} \text{lp}[t][b, c']$ simultaneously enforces:
       - $T$ must be the top class when $\tau_{\text{margin}} > 0$,
       - $T$ must beat every benign same-genus sibling (*B. cereus* vs. *B. anthracis*) by at least $\tau_{\text{margin}}$ nats, AND
       - $T$ must beat every cross-genus competitor by at least $\tau_{\text{margin}}$ nats, with zero special-case branching for monotypic genera!
3. **Weakest resolved ancestor probability `min_anc(b, t, cid)`:**
   - Computed from `pred.chains[t][cid]` identically to `OmniPhylPredictor.reconcile_logp` (`src/omniphyl/model.py:955-964`: minimum `exp(lp[r_j][b, anc_id])` over all shallower ranks $j < \text{ri}$ with `anc_id > 0`; `1.0` when `pred.chains is None` or `ri == 0`).

4. **Unit Assignment Rule (Three Clean Outcomes per Unit $b$, Evaluated Deepest-First):**
   Default per-unit gates (documented & CLI-tunable):
   - `unit_conf_tau: float = 0.65` (path confidence $\exp(s[t][b, \text{cid}]) \ge 0.65$; stricter than `profile`'s `0.50` to suppress weak background reads)
   - `anc_tau: float = 0.25` (weakest ancestor marginal $\ge 0.25$)
   - `margin_tau: float = 0.50` (log-odds margin $\ge 0.50$ nats $\approx 1.65\times$ posterior odds over runner-up)
   - `novel_conf_tau: float = 0.75` (clade path confidence at `genus`/`family` for `NOVEL_LINEAGE`)
   - `ood_tau: float = 0.35` (`p_ood["species"] >= 0.35` indicating divergent/unindexed species beneath a confident clade)

   For each unit $b$:
   - **Rule A — Direct Target Match (`DIRECT`):**
     Check compiled `exact_targets` (deepest rank first: `species` $\to$ `genus` $\to$ `family` $\to$ `order`) where `cid == top1_id[t][b]`. If `path_conf >= unit_conf_tau`, `min_anc >= anc_tau`, and `margin >= margin_tau`:
     assign unit $b$ as `DIRECT` evidence to that `PanelEntry` (stopping at the deepest matching rank so a species hit on *Ebolavirus* does not double-fire a redundant row on `Filoviridae`, while recording clade rollups cleanly).
   - **Rule B — Congeneric Pathogen Complex (`GENUS_COMPLEX`):**
     If Rule A did not fire at `species` (e.g. *Brucella abortus* and *Brucella melitensis* split species probability `0.48` / `0.47`, so species `margin = 0.02 < 0.50`), check `watched_clades` at `genus`:
     If `genus` clears `path_conf >= unit_conf_tau`, `min_anc >= anc_tau`, and `margin_genus >= margin_tau`, **AND** `"species" in lp` with `len(wc.panel_child_species_cids) >= 1`:
     compute `panel_sp_mass = exp(lp["species"][b, wc.panel_child_species_cids]).sum()` and `benign_sp_mass = exp(lp["species"][b, non_panel_child_cids]).sum()`.
     - If `panel_sp_mass >= unit_conf_tau` and `panel_sp_mass / max(panel_sp_mass + benign_sp_mass, 1e-9) >= 0.80` and `p_ood["species"] < ood_tau`:
       assign unit $b$ as `GENUS_COMPLEX` evidence on that `WatchedClade` (recording the top-2 tied panel species names, e.g. `"Brucella abortus/Brucella melitensis"`).
     - *Why this works:* When soil *Bacillus cereus* (non-panel) is in the sample, `benign_sp_mass` dominates (`panel_sp_mass` is low), so Rule B **rejects** it (zero false positive). When *Brucella* reads split across two pathogenic *Brucella* species, `panel_sp_mass` is `~0.95`, so Rule B **rescues** the detection cleanly at `genus`!
   - **Rule C — Divergent / Out-of-Vocab Relative (`NOVEL_LINEAGE`):**
     If neither Rule A nor Rule B fired, check `watched_clades` (`genus` first, then `family`):
     If the clade clears `path_conf >= novel_conf_tau`, `min_anc >= anc_tau`, and `margin_clade >= margin_tau`, **AND** either:
     1. `p_ood.get("species", 0.0) >= ood_tau` (confident pathogen genus/family, high species-level OOD), **OR**
     2. `len(wc.all_child_species_cids) == 0` (the checkpoint has no species trained under this genus/family, or `"species"` head is absent):
     assign unit $b$ as `NOVEL_LINEAGE` evidence on that `WatchedClade`.

### 4.4 Sample-Level Aggregation & Alert Grading (`CONFIRMED` / `PUTATIVE` / `NOVEL_LINEAGE` / `GENUS_COMPLEX`)
Aggregate supporting units per detected target / watched clade:
- `n_units`: number of distinct supporting units (clustered or not — reported for transparency only; **never** used as an evidence count on its own).
- `n_loci`: greedy count of supporting units each contributing >= `LOCUS_MIN_NEW_BP` (100) previously-unseen canonical k-mers — the actual independent-locus estimate; pileup-derived duplicates and split-cluster fragments add ~0 and cannot inflate it.
- `n_reads`: total member reads across supporting units (`""` in `contig` mode).
- `supporting_bp`: sum of `u.bp` across supporting units (redundant member bp).
- `distinct_bp`: union of canonical k-mers across all supporting unit seqs + 20 — genuinely distinct sequence observed, immune to pileup depth.
- `seq_abundance`: fraction of retained non-host reads (`precontig`/`raw`) or cov-weighted bases (`contig`), matching `profile.py:664-669`.
- `coding_unit_frac`: fraction of supporting units with `coding_prob >= CODING_HI` (`0.5`).
- `mean_conf`, `max_conf`: mean and max `path_conf` across supporting units.
- `median_margin`: median top-competitor log-odds margin (nats) across supporting units.
- `mean_p_ood_species`: mean `p_ood["species"]` across supporting units (`0.0` if checkpoint lacks `"species"`).
- `top_domains`: up to 5 most frequent Pfam/InterPro IDs across supporting units (extracted via `summarize_unit_function` **only** on supporting units!).

**Sample-Level Status Thresholds (CLI-configurable, documented defaults):**
- Default multi-locus confirmation floor:
  - In `precontig` / `raw` mode: `min_confirm_units: int = 3` (applied to `n_loci`, not `n_units`) **and** `distinct_bp >= min_confirm_bp: int = 450` — requires at least 3 k-mer-disjoint loci of genuinely new sequence (rules out a single conserved rRNA/housekeeping hit or single index-hopped read pair!). `distinct_bp >= min_confirm_contig_bp` alone also confirms (the single-broad-unit case).
  - In `contig` mode (assembled contigs, where an entire viral genome or bacterial plasmid may be **1 single long contig**!): a single long contig with `supporting_bp >= 1500` (`min_confirm_contig_bp: int = 1500`, i.e. $\ge 3$ non-overlapping 500 bp windows) **or** `n_units >= min_confirm_units` qualifies for confirmation.
- Single-unit trace floor (`PUTATIVE`):
  - If `1 <= n_units < min_confirm_units` (and in `contig` mode `supporting_bp < min_confirm_contig_bp`):
    require stricter per-unit specificity **`max_conf >= putative_conf_tau` (`0.80`) AND `median_margin >= putative_margin_tau` (`1.0` nat $\approx 2.7\times$ odds)** to emit as `PUTATIVE`; otherwise drop as sub-threshold noise!
  - *Why:* Allows `omniphyl screen` to detect a genuine 1–2 read trace of *Ebolavirus* or *Variola* when the k-mer/AA signature is unmistakable (`conf >= 0.80`, `margin >= 1.0`), while suppressing marginal 1-read `conf = 0.66` boundary noise across 1,000+ panel species (multiple-testing protection).
- For `GENUS_COMPLEX` and `NOVEL_LINEAGE` clade hits: apply the same locus floor (contig `supporting_bp >= min_confirm_contig_bp`, else require `max_conf >= 0.85` and `n_loci >= 2` so a single noisy read never triggers a "novel pathogen" alarm).

### 4.5 Separation of Pathogen Alerts vs. Background/Commensal Indicators
- Targets with `tier in {"priority", "strict_pathogen", "ag_aquaculture", "vector"}` (plus `opportunist_commensal` **only** when `--include-opportunists` is passed, e.g. for sterile CSF/blood clinical metagenomes) are emitted to **`<out>.hits.tsv`** (and determine `alert_level` in `report.json`).
- When `--include-opportunists` is **not** set (the default for wastewater, air, soil, and mucosal metagenomes), `opportunist_commensal` detections (*E. coli*, *Enterococcus*, *Bacteroides*, *Anelloviridae*, *PMMoV*, *crAssphage*, etc.) are written to **`<out>.indicators.tsv`**. In wastewater surveillance, seeing fecal indicators in `indicators.tsv` serves as a built-in **positive sample-extraction / fecal-load QC control** without polluting pathogen alerts!

---

## 5. Exact CLI & Output File Contracts

### 5.1 CLI Subcommand (`src/omniphyl/cli.py`)
Factor the shared clustering & host-filtering flags in `src/omniphyl/cli.py:122-147` into a helper `_common_unit_args(ap)` called by **both** `_profile_parser(sub)` and `_screen_parser(sub)` (zero duplicate `add_argument` blocks). Note on `--flat-prior-tau`: keep `default=None` in `_common_model_args(ap)`, and inside `run_screen` resolve `flat_prior_tau = 0.0 if flat_prior_tau is None else flat_prior_tau` (update `--flat-prior-tau` help text to state: `profile` defaults to checkpoint training tau; `screen` defaults to `0.0` prior-balanced likelihood).

Register `omniphyl screen`:
```text
omniphyl screen --model <ckpt.pt> [options] <inputs...> --out <prefix>

Panel & target selection:
  --panel STR                 Preset {priority,surveillance,human,brc-all} or path to custom TSV
                              (default: surveillance)
  --targets STR               Comma-separated extra taxon names or NCBI taxids to watch as priority
                              targets (e.g. "Vibrio cholerae,Filoviridae")
  --include-opportunists      Promote opportunist_commensal hits (E. coli, Candida albicans, etc.)
                              into hits.tsv instead of indicators.tsv (use for sterile clinical sites)

Detection & specificity thresholds:
  --unit-conf-tau FLOAT       Min path confidence for a unit to support a target (default: 0.65)
  --margin-tau FLOAT          Min log-odds margin (nats) over runner-up class at target rank (default: 0.50)
  --novel-conf-tau FLOAT      Min genus/family path confidence for NOVEL_LINEAGE alerts (default: 0.75)
  --ood-tau FLOAT             Min species p_ood for NOVEL_LINEAGE alerts (default: 0.35)
  --min-confirm-units INT     Min independent units for CONFIRMED status (default: 3)
  --min-confirm-bp INT        Min supporting bp across units for CONFIRMED status in read modes (default: 450)
  --min-confirm-contig-bp INT Min bp on a single assembled contig for CONFIRMED status (default: 1500)
  --putative-conf-tau FLOAT   Min max-unit path confidence to retain a <min-confirm-units trace hit
                              as PUTATIVE (default: 0.80)
  --putative-margin-tau FLOAT Min median log-odds margin (nats) for PUTATIVE trace hits (default: 1.00)
  --min-k3-entropy FLOAT      Min normalized 3-mer Shannon entropy [0,1] for complexity gate (default: 0.50)
  --max-repeat-frac FLOAT     Max homopolymer/tandem-repeat fraction [0,1] for complexity gate (default: 0.30)
  --max-evidence-seqs INT     Cap on sequences written per hit to .evidence.fasta (0 = unlimited, default: 200)

Shared input / unit / model flags (via _common_model_args + _common_unit_args):
  inputs                      One or more FASTA/FASTQ(.gz) files
  --reads2 PATH               Mate-2 FASTQ(.gz) for paired-end reads
  --out PATH                  Required output prefix
  --mode {auto,contig,precontig,raw}
  --window INT (500), --stride INT (250), --domain-threshold FLOAT (0.5)
  --cluster-k INT (21), --cluster-min-shared INT (2), --cluster-max-kmer-freq FLOAT (0.10),
  --cluster-max-reads INT (64), --min-overlap INT (30), --pack-below INT (300), --pool-reads
  --host-filter PATH, --host-min-contain FLOAT (0.5)
  --device {auto,cpu,cuda}, --batch-size INT (256), --flat-prior-tau FLOAT,
  --conf-tau FLOAT (0.5), --anc-tau FLOAT (0.25 for screen / 0.2 for profile), --quiet
```

*(Device note: if `OmniPhylPredictor` supports `"mps"` in `model.py` or `"auto"`, keep `choices` compatible with existing `cli.py` tests.)*

### 5.2 Output Files Written by `run_screen(..., out_prefix)`

1. **`<out>.hits.tsv`** — Detected pathogen/surveillance targets, sorted by `(status_rank, tier_rank, -n_units, -mean_conf)` where `status_rank` orders `CONFIRMED` $\to$ `GENUS_COMPLEX` $\to$ `NOVEL_LINEAGE` $\to$ `PUTATIVE`, and `tier_rank` orders `priority` $\to$ `strict_pathogen` $\to$ `ag_aquaculture` $\to$ `opportunist_commensal` $\to$ `vector`. Always written with header even when 0 hits are found:
   ```text
   status	tier	brc_priority	host_group	rank	name	display_name	taxid	n_units	n_loci	n_reads	supporting_bp	distinct_bp	seq_abundance	mean_conf	max_conf	median_margin	mean_p_ood_species	coding_unit_frac	top_domains	lineage	notes
   ```
   - `notes`: `""` on `CONFIRMED`/`PUTATIVE`, `"complex:Brucella abortus,Brucella melitensis"` on `GENUS_COMPLEX`, or `"novel_or_oov_under:Filoviridae (watched: Orthoebolavirus zairense, ...)"` on `NOVEL_LINEAGE`.

2. **`<out>.indicators.tsv`** — Identical 20-column schema for `opportunist_commensal` background/fecal-load indicators when `--include-opportunists` is `False`.

3. **`<out>.evidence.tsv`** — Per-unit supporting evidence table for every unit contributing to `<out>.hits.tsv` (enables immediate downstream verification via BLAST / LexicMap / `hgPhyloPlace`):
   ```text
   hit_name	hit_status	hit_tier	unit	mode	n_members	n_windows	length	member_bp	evidence_type	eval_rank	path_conf	min_anc_prob	margin_nats	p_ood_species	k3_entropy	coding_prob	coding_status	frame	domains
   ```

4. **`<out>.evidence.fasta`** & **`<out>.evidence.pep.fasta`** — Nucleotide sequences (and in-frame translated peptides for coding units) of the hit-supporting units (up to `max_evidence_seqs` highest-confidence units per hit when `max_evidence_seqs > 0`), with structured FASTA headers:
   ```text
   ><unit_id> target="<name>" status=<status> tier=<tier> conf=<path_conf> margin=<margin_nats> reads=<n_members> frame=<frame> domains=<domains>
   ```

5. **`<out>.report.json`** & **`<out>.report.md`** — Machine-readable dict (also returned by `run_screen()`) and concise Markdown surveillance report:
   - `report.json` top-level keys:
     - `"alert_level"`: `"CRITICAL"` (any `CONFIRMED` or `GENUS_COMPLEX` or `NOVEL_LINEAGE` hit in `priority` tier), `"ELEVATED"` (any `CONFIRMED`/`GENUS_COMPLEX`/`NOVEL_LINEAGE` in `strict_pathogen`/`ag_aquaculture` or `PUTATIVE` in `priority`), `"TRACE"` (only `PUTATIVE` hits in non-priority tiers), or `"CLEAR"` (0 hits in `hits.tsv`).
     - `"sample"`: `mode`, `n_raw_records`, `raw_bp`, `host_filtered_records`, `host_fraction_records`, `n_units`, `n_windows`, `retained_reads`, `retained_bp`, `n_low_complexity_units`.
     - `"panel_coverage"`: `panel`, `total_entries`, `exact_in_vocab`, `clade_fallback_watched`, `uncovered`, `watched_clades_count`, `flat_prior_tau`.
     - `"counts"`: `n_hits_total`, `by_status` (`CONFIRMED`, `GENUS_COMPLEX`, `NOVEL_LINEAGE`, `PUTATIVE`), `by_tier`, `n_indicators`.
     - `"hits"`: list of row dicts matching `<out>.hits.tsv`.
     - `"indicators"`: list of row dicts matching `<out>.indicators.tsv`.

---

## 6. Step-by-Step Implementation Order & Verification Suite (`tests/test_screen.py`)

### Execution Sequence
1. **Step 1 — Update `pyproject.toml`** to add `[tool.setuptools.package-data]` for `omniphyl = ["data/*.tsv", "data/*.json"]`.
2. **Step 2 — Refactor `src/omniphyl/profile.py`** (`UnitBuildStats`, `UnitInference`, `resolve_input_mode`, `build_units`, `iter_unit_inferences`, `summarize_unit_function`, and `run_profile` rewired onto them). Immediately run `pytest tests/test_inference.py tests/test_tol_arch.py` to confirm zero regressions.
3. **Step 3 — Create `scripts/curated_panel_overrides.tsv` and `scripts/build_pathogen_panel.py`**, then run `python3 scripts/build_pathogen_panel.py` to generate and inspect `src/omniphyl/data/pathogen_panel.tsv` and `src/omniphyl/data/pathogen_panel.meta.json`.
   - Sanity assertions inside `build_pathogen_panel.py --verify`:
     - Zero `Vertebrata` hosts (`Mus musculus`, `Bos taurus`, `Rattus norvegicus`, `Gallus gallus`, `Canis lupus`, `Macaca mulatta`) in `pathogen_panel.tsv`.
     - Zero excluded model/food organisms (`Saccharomyces cerevisiae`, `Drosophila melanogaster`, `Caenorhabditis elegans` / `C. briggsae`, `Pleurotus`, `Leuconostoc`) in `pathogen_panel.tsv`.
     - Zero literal `"None"` strings in any column, and every viral row has `domain == "Viruses"`.
     - `Mycobacterium tuberculosis`, `Betacoronavirus pandemicum`, `Filoviridae`, `Bacillus anthracis`, `Yersinia pestis`, `Vibrio cholerae`, `Candidozyma auris`, `Plasmodium falciparum`, `Cryptosporidium parvum` have `tier == "priority"`.
     - `Escherichia coli`, `Klebsiella pneumoniae`, `Staphylococcus aureus`, `Candida albicans`, `Methanobrevibacter smithii` have `tier == "opportunist_commensal"`.
     - `Fusarium` spp., `Puccinia graminis`, `Phytophthora infestans`, `Saprolegnia parasitica` have `tier == "ag_aquaculture"`.
     - `Anopheles gambiae`, `Aedes aegypti`, `Ixodes scapularis` have `tier == "vector"`.
4. **Step 4 — Implement `src/omniphyl/screen.py` and wire `omniphyl screen` in `src/omniphyl/cli.py`.**
5. **Step 5 — Implement `tests/test_screen.py`** (CPU-only, zero network, synthetic checkpoints & deterministic logits/weights so every statistical branch is deterministically tested) covering all 8 invariants below:
   1. **Panel integrity & presets:** Bundled `pathogen_panel.tsv` + `.meta.json` load cleanly; presets `priority < human < surveillance < brc-all` obey expected subset relationships; custom TSV + `--targets` resolution work; `"None"` strings absent.
   2. **`profile.py` refactor parity:** Running `run_profile` on synthetic paired reads (`precontig`), single reads (`raw`), and contigs (`contig`) produces valid schemas, streaming `acc` eviction leaves zero leftover `"acc"` dicts on `units`, and dynamic `pool_chunk` scales down when `max_c > 50_000`.
   3. **Rare spike-in detection (`CONFIRMED` vs `PUTATIVE`):** Build a synthetic checkpoint where known sequence motifs Deterministically activate class weights (by setting final linear head rows directly onto known FCGR/hash signatures, no stochastic training needed):
      - `4` pathogen reads spiked into `200` background commensal reads $\to$ `CONFIRMED` hit (`n_loci >= 3` + `distinct_bp >= 450`, `alert_level == "CRITICAL"`); a deep identical-read pileup on **one** locus $\to$ `PUTATIVE` at best (`n_loci == 1`), however it is split into units.
      - `1` high-confidence, high-margin pathogen read in `200` background reads $\to$ `PUTATIVE` hit; `1` weak-margin read (`margin < putative_margin_tau`) $\to$ suppressed (`CLEAR`).
   4. **Benign sibling decoy rejection (False-Positive Control):** Checkpoint has `genus = Bacillus` with two species: `Bacillus anthracis` (panel `priority`) and `Bacillus cereus` (non-panel benign sibling). Feed units where `B. cereus` beats `B. anthracis` (`margin < 0`) OR `B. anthracis` barely leads `B. cereus` (`margin = 0.15 < margin_tau = 0.50`) $\to$ **zero pathogen hits** (`alert_level == "CLEAR"`).
   5. **Congeneric pathogen complex rescue (`GENUS_COMPLEX`):** Checkpoint has `genus = Brucella` with two panel `priority` species (`Brucella abortus`, `Brucella melitensis`) given identical logit rows so every unit splits species probability 50/50 (`margin = 0.0` at `species`, `conf = 0.98` at `genus = Brucella`) $\to$ rescued as **`GENUS_COMPLEX`** at `genus = Brucella` rather than lost!
   6. **Emerging / OOV relative detection (`NOVEL_LINEAGE`):**
      - Subcase 6a: Checkpoint has `Filoviridae` in `vocab["family"]` and `Orthoebolavirus zairense` in `vocab["species"]`, but input units produce high `Filoviridae` score (`path_conf >= 0.85`) and high `p_ood["species"] >= 0.60` $\to$ emitted as **`NOVEL_LINEAGE`** on `Filoviridae`.
      - Subcase 6b: Panel species is absent from `vocab["species"]`, its genus/family is in `vocab` (`clade_fallback`), and units strongly match that genus/family $\to$ `panel_coverage["clade_fallback_watched"] >= 1` and **`NOVEL_LINEAGE`** fires.
   7. **Low-complexity AT-repeat artifact rejection:** Pure `(AT)_n` / `(AAT)_n` microsatellite reads that would artificially excite an AT-rich class weight are blocked by `unit_complexity_ok` (`n_low_complexity_units >= 1`, 0 hits).
   8. **Opportunist routing & CLI end-to-end:** Units matching `Escherichia coli` land in `<out>.indicators.tsv` (`alert_level == "CLEAR"`) by default, and move to `<out>.hits.tsv` when `--include-opportunists` is passed via `omniphyl.cli.main(["screen", ...])`.
6. **Step 6 — Run full test suite & editable install check:**
   ```bash
   python3 -m pip install -e . --no-build-isolation --no-deps
   python3 -m pytest tests/test_smoke.py tests/test_inference.py tests/test_tol_arch.py tests/test_screen.py
   omniphyl screen --help
   ```
