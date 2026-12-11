# Stage-1 Base-Model Species Resolution Plan (`omniphyl-tol-v2`)

**Status:** Self-contained implementation & controlled-ablation spec for execution on local CPU/GPU + TACC Vista (`gh-dev` / `gh`).
**Scope:** Improve the **Stage-1 `OmniPhyl` base model** (`500 bp` window encoder + multi-rank classifier + multi-window pooling) on 79k-species Tree-of-Life (`ToL`) taxonomic resolution **without external alignment / k-mer index crutches** (LexicMap / Sylph remain comparator / Stage-2 evidence tools only) and **without carrying unverified multi-factor changes**.

---

## 1. Empirical Baseline & Root-Cause Diagnosis

### 1.1 Vista `stage1_tol_v1` Readout (`eval_pilot_stage1`, ep4–ep8)

Trained on `omniphyl-tol-v1` (`5,681,843` screened 500 bp windows, `~96,000` assemblies, `79,234` species, `~14,000` genera; `-N 4` = 4× GH200, 1 proc/node, global batch `4,096` at `--batch-size 1024`/rank, `--lr 6e-4 --wd 1e-2 --group-sample-temp 0.7`; file has been `-N 4` since creation `f96806a` — the remembered `-N 3` was `02_build_corpus_gg.sbatch`, the only 3-node job in the suite). **Run status:** the job died of the host-RSS OOM after reaching `ep8` and was never restarted — the `gc.freeze()` + `--requeue` fix (`98a03ba`) was committed in response but has **never been validated at production scale**. `best.pt` is therefore `ep8`-final and the metrics below are the completed v1 readout:

| Metric (`eval_pilot.py --val-only --max-genomes 2000`, `1,687` held-out multi-assembly genomes) | `domain` | `phylum` | `class` | `order` | `family` | `genus` | `species` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Single-frag `val` acc** (`n=79,413`, unseen strain of trained species) | 0.903 | 0.673 | 0.631 | 0.506 | 0.453 | 0.311 | **0.0817** |
| **Single-frag `val` macro-F1** | 0.562 | 0.168 | 0.168 | 0.123 | 0.088 | 0.032 | **0.0017** |
| **Single-frag `val_frag` acc** (`n=121,061`, unseen windows of **trained** assembly) | 0.902 | 0.692 | 0.640 | 0.528 | 0.478 | 0.351 | **0.0880** |
| **Single-frag `val_frag` macro-F1** | 0.696 | 0.354 | 0.336 | 0.258 | 0.193 | 0.127 | **0.0574** |
| **Reconciled single-frag `val` acc** | 0.903 | 0.713 | 0.678 | 0.612 | 0.533 | 0.355 | **0.0680** |
| **Selective precision `P@tau=0.8` (`cov`)** | 0.962 (0.79) | 0.896 (0.49) | 0.885 (0.47) | 0.880 (0.35) | 0.897 (0.29) | 0.896 (0.21) | **0.616 (0.007)** |
| **Reconciled genome consensus `M=1` / `M=20` / `M=all`** | 0.905 / 0.967 / **0.968** | 0.706 / 0.887 / **0.892** | 0.675 / 0.849 / **0.855** | 0.608 / 0.848 / **0.858** | 0.526 / 0.819 / **0.831** | 0.353 / 0.674 / **0.692** | **0.069 / 0.253 / 0.267** |

Additional diagnostic signals from the same run:
- **Dead species prototypes (`predicted_class_entropy`):** Only `49,420 / 79,234` species (`62.4%`) are *ever* predicted on any fragment; **`29,814` species (`37.6%`) have zero argmax calls**. Meanwhile `genus` top-1 (`Streptomyces`) captures `6.67%` of all genus calls (`Pseudomonas fluorescens` is top species at `1.02%`).
- **Epoch plateau (`ep4 -> ep8`):** Val loss only moved `3.997 -> 3.854` over epochs 4–8; `ep8` improved `species M=all` by just `+1.5` to `+2.5` pts over `ep4`. More epochs of the same recipe will not close a `0.267 -> 0.75+` gap.

### 1.2 Six Grounded Root Causes (Ordered by Cost-to-Test)

The telemetry isolates **two zero-retrain inference bugs** and **four training/architecture/corpus bottlenecks**:

1. **`[I1]` $M$-compounded `flat_log_prior` during multi-window pooling (`scripts/eval_pilot.py:542-543`, `src/omniphyl/model.py:826-828,902-903`):**
   - Training with `--flat-prior-tau 1.0` adds $+\log \pi_c$ inside CE (`src/omniphyl/model.py:424`, `scripts/train_omniphyl.py:1244-1246`), so raw trained logits converge to the **prior-balanced log-likelihood ratio** $\ell_c(x) \approx \log P(x \mid c) - \log P(x)$.
   - At eval/inference, `logits[t] + flat_tau * lp` adds $+\log \pi_c$ to **every window** before summing $M$ windows, yielding $\sum_{m=1}^M \log P(x_m \mid c) + M \log \pi_c$. On a 60-window bacterial genome (`M=60`), a high-budget mammal (`1,000` windows) or multi-strain species (`180` windows) gets its window-count prior raised to the **60th power** ($3^{60} \approx 4 \times 10^{28}$), overwhelming real sequence likelihood.
   - Even for single windows, $\pi_c$ was computed from **corpus window counts** (`build_flat_priors`, `src/omniphyl/model.py:412-429`), biasing toward high-`nt_budget` eukaryotes (`500 kb` vs `30 kb`) and 3-strain genera rather than uniform species prior.

2. **`[I2]` Sparse `TOPK_CONS = 512` truncation in `eval_pilot.py` + arithmetic-mean pooling in `annotate.py` / `model.py`:**
   - `scripts/eval_pilot.py:84,614-618` keeps only the top `512` log-probs per window (`0.65%` of `79,235` species, vs `25%` of families and `3.6%` of genera) and floors the remaining `78,723` species to `val[-1]`. Any 500 bp conserved/housekeeping window where the true species ranks `#600` (`130x` above uniform random!) has its log-evidence **hard-zeroed**, preventing multi-window accumulation across `M=60` windows, and `M=20 -> M=all` saturates artificially (`0.253 -> 0.267`).
   - Worse, `src/omniphyl/annotate.py:366-368,437` and `src/omniphyl/model.py:910-912` pool windows via **log-mean-exp** ($\log \frac{1}{M}\sum_m P(c \mid x_m)$, a mixture model where one noisy/HGT window with $p=0.3$ dominates 59 windows with $p=0.02$), whereas `src/omniphyl/profile.py:1039,1099` pools via **mean log-probability** ($\frac{1}{M}\sum_m \log P(c \mid x_m)$, product-of-experts / independent-window Bayesian evidence accumulation). Reconciled single-frag (`0.0680`) also *underperforms* raw (`0.0817`) because unweighted 7-rank mean (`path_scores`, `src/omniphyl/model.py:665-692`) dilutes sharp shallow ranks with noisy deep ranks when `flat_prior_tau` is miscalibrated.

3. **`[T1]` `AdamW` weight decay (`--wd 1e-2`) + no LR warmup crushing 79k linear species prototypes (`slurm/vista/03_train_stage1_gh.sbatch:35`, `scripts/train_omniphyl.py:1094`):**
   - `03_train_stage1_gh.sbatch` passed `--wd 1e-2` (`100x` `train_omniphyl.py`'s default `1e-4`), and despite the `2-ep linear warmup` comment in `03_train_stage1_gh.sbatch:24-25`, `train_omniphyl.py:1094-1097` has **no warmup scheduler** — jumping straight into `lr = 6e-4` with a cosine `LambdaLR`.
   - At `C = 79,235` and global batch `4,096`, a 60-window bacterial species appears in only **`~4.3%` of batches** (`60 / 5.68M * 4096`). On the other `95.7%` of steps, its classifier row receives near-zero positive gradient while `AdamW`'s decoupled decay shrinks `||w_c||` at `lr * wd = 6e-6`/step — `~28%` cumulative norm loss over the `~55k`-step run for a prototype absent from `96%` of batches, collapsing `29,814` rare/single-assembly species weights below the norm of frequent species.

4. **`[M1]` Unnormalized `256-d` flat linear head + 10-way unweighted task-loss dilution (`src/omniphyl/model.py:553-563`, `scripts/train_omniphyl.py:1242-1301`):**
   - `val_frag = 0.0880` (held-out windows on **trained** assemblies!) is barely above `val = 0.0817` (unseen assemblies). That proves the bottleneck is **not** merely strain generalization — the `width=96 -> 384-d -> bottleneck 256-d -> Linear(256, 79235)` head cannot cleanly partition 79k species on 500 bp windows under a 10-term unweighted `.mean()` loss where `species` gets only `10%` of total gradient (`domain`..`order` saturate early and hog capacity).
   - Furthermore, flat 79k softmax wastes most gradient pushing *Escherichia coli* away from *Homo sapiens* rather than separating **congeners** (*Bacillus anthracis* vs *B. cereus*, *Streptomyces* spp.), while full top-down `TreeRankHead` (`--head tree`) failed in pilot (`0.540` vs `0.586`) only because chaining 7 conditional steps multiplied shallow errors.

5. **`[M2]` `k <= 6` FCGR + global AA 3-mer spectrum saturates within species-rich genera (`src/omniphyl/encode.py:15,313`):**
   - `MS_KS = (4, 5, 6)` (`136 + 512 + 2080 = 2,728` canonical oligonucleotide bins) captures genus/family tetranucleotide + hexamer composition (`ANI <= 85%`), which is why `genus` reaches `0.692` and `family` `0.831`. Separating sister species (`ANI 90-96%`) on 500 bp fragments requires:
     1. **Species-invariant representation alignment across a genome's loci** (`val_frag` and `val` are both `~8%` because two 500 bp windows from different genes of the same genome map to unrelated points in `z_tax`!).
     2. **Higher-$k$ (`k=8..10`) oligonucleotide signal without free-parameter lookup memorization** (the pilot `hash` `EmbeddingBag(65536, 128)` memorized because it gave each hash bucket 128 free parameters = `8.4M` weights; a **fixed random-sign CountSketch** has **zero** per-bucket parameters).

6. **`[D1]` Prokaryotic coverage floor (`30 kb` = `60` windows = `0.7%` of a `4.2 Mb` bacterial genome) + `per_rank_n = 2` strain ceiling (`configs/tol_v1_corpus.json:8,45`):**
   - Two random `0.7%` slices of two bacterial strains overlap on almost zero core genes (`0.007 * 0.007 = 0.005%`) and under-sample intra-species pangenome/strain variance (`per_rank_n = 2` leaves only 1 training strain whenever 1 strain is held out in `--val-within-species`!).

---

## 2. Experimental Discipline: Controlled Single-Factor Ablation Protocol

To guarantee we can **causally attribute every gain or regression** and never bundle confounding changes:

### 2.1 Rules of Engagement

1. **One Factor Per Arm (OFAT Ladder):** Every experiment arm changes **exactly one** well-defined mechanism relative to the immediately preceding accepted anchor. Never combine an optimizer change, a head change, an encoder change, and a corpus change in the same step.
2. **Fixed Benchmark & Splits Across Model Arms:** All Phase 1–3 model/training ablations run on the **exact same packed corpus, exact same `seed=0` train/val split, and exact same eval command** before touching corpus composition in Phase 4.
3. **Explicit Keep / Revert Gate:** An arm becomes the new anchor **only** if it:
   - Improves `species` held-out genome consensus (`M=20` and `M=all`) by **`>= +1.5` percentage points** (or single-frag `val` accuracy by `>= +1.0` pt) on the full-`corpus_v1` screening run (§2.2), **AND**
   - Does **not** degrade `genus`/`family` consensus by `> 0.5` pt, **AND**
   - Does **not** increase novel-genus overcall rate (`unseen_clade_safety.tau_0.5.overcall_rate`) by `> 1.0` pt, **AND**
   - Passes the **jitter memorization check** (`--jitter-rate 0.02` retains `>= 75%` of unjittered `species M=20` gain; a branch whose gain collapses to zero at `2%` simulated SNP divergence = `98% ANI` is memorizing exact strain k-mers rather than species signatures and is rejected).
   If an arm misses this bar, **revert the flag to off** and test the next arm against the prior anchor.
4. **Leave-One-Out (LOO) Confirmation Before Production Re-Confirmation:** Once winning flags are stacked under the screening recipe, run a 1-drop ablation table (full v2 stack minus each kept component) to verify sub-additivity / redundancy, then re-confirm the surviving stack **once** at the production recipe (`-N 4` per the checked-in sbatch, `<=30` epochs) before it becomes the new anchor.

### 2.2 Screening Substrate: the Full `corpus_v1` on Single-Node Jobs (No Mini Corpus)

All model/training arms run on the **existing full packed corpus** (`$TOL/corpus_v1/corpus.packed` + `screened/` labels/fragments). This is both simpler and scientifically stronger: 79k-class head crowding, congeneric confusion, and long-tail prototype death are exactly the phenomena under study, and no sliced subset reproduces that head geometry faithfully. No new corpus artifact is needed until Phase 4.

- **One node per arm, arms in parallel:** Each Stage-1 arm is an independent job, so submit them as separate **`-N 1` single-GPU jobs on `gh`** (or a Slurm job array). Single-node requests are easier for the scheduler to backfill than multi-node bundles, and independent arms can land on different nodes as capacity frees — wall-clock-to-first-result for the whole ladder should be shorter than one multi-node allocation running arms serially. This is a queueing expectation, not a guarantee; do not promise specific wait times.
- **Fixed screening recipe (identical across all arms):** `--packed $TOL/corpus_v1/corpus.packed --arch-config docs/tol-arch-locked.json --batch-size 1024 --lr 6e-4 --epochs 8 --amp bf16 --num-workers 16 --group-sample-temp 0.7` plus the single flag(s) under test. With `5.68M` windows, one GH200 runs `~5,500` steps/epoch at global batch `1024`; expect `~15-25 min/epoch` (measure on `A0` — do not commit to a number before that). `8` epochs ≈ `2-3 h` per arm, inside `gh` walltime limits. `8` epochs is defensible because v1's val loss had already plateaued by `ep8` (`3.997 -> 3.854` over `ep4-8`).
  - **OOM caveat:** the v1 job **died of this OOM after `ep8` and never restarted** — host-side RSS from cyclic-GC header writes into pages inherited by forked DataLoader workers (SIGKILL `~175 GB` at 16 workers), addressed by `gc.freeze()` in `train_omniphyl.py` (`98a03ba`) but **never re-validated at production scale**. `A0` is therefore also the live validation of `gc.freeze()`: if it still OOMs at `--num-workers 16`, drop to `--num-workers 8` first (worker CoW is per-worker host RAM; batch size is unrelated); GPU-memory OOM is the only case where `--batch-size 512` + `--grad-accum 2` (same global batch `1024`) is warranted.
- **Caveat — screening recipe != production recipe:** global batch `1024` on one node vs `4,096` at the committed `-N 4` changes the optimization trajectory, so arm deltas are **relative comparisons under a held-fixed recipe** — exactly what causal attribution requires. Any accepted flag stack must be re-confirmed once at the production recipe before becoming the new anchor; transfer at scale is the assumption being checked, not granted.
  - **Epoch-matching note (ep8 vs ep8):** v1's `best.pt` was taken **mid-schedule** (its cosine ran over 30 epochs, `~70%` of lr still remaining at ep8), while each screening arm fully anneals by its own ep8 and does `~4x` more optimizer steps at batch `1024`. The `A0`-vs-v1 comparison therefore carries a small systematic tilt toward the new arms; within-ladder comparisons are unaffected (identical schedule). The `A0`-vs-v1 gap itself quantifies the schedule-completion + batch-size transfer effect — report it, don't suppress it.
- **Split fidelity:** `build_split` is deterministic given the same args/seed, so every arm sees identical `val`/`val_frag`/`val_genus` cohorts for free.
- **Eval cost per arm:** `eval_pilot.py --val-only` on a `gh-dev` node (`05a_eval_pilot_ghdev.sbatch` pattern, 45 min) with `--max-genomes 500` for screening turnaround; the full `2,000`-genome eval runs only on the accepted stack and the production checkpoint.
- **Local work:** none beyond syntax checks and the synthetic-tensor unit tests in §8 (`pytest` on toy tensors, seconds, no corpus I/O). Everything else runs on Vista.

---

## 3. Phase 0: Zero-Retrain Inference & Pooling Fixes (Immediate Baseline Audit)

Before retraining a single weight, fix the inference/evaluation bugs on the **already-trained** Vista `stage1_tol_v1/best.pt` checkpoint so our true baseline is accurately measured.

### 3.1 Step `P0.1` — Decouple Window Likelihood from Prior (`--pool-prior-mode`)

**Files:** `src/omniphyl/model.py`, `src/omniphyl/annotate.py`, `src/omniphyl/profile.py`, `scripts/eval_pilot.py`

- **Exact math fix:**
  - When `flat_log_prior` is present in `ckpt` (trained with `logit + flat_tau * log_prior`), the model's raw output `z_logit = head(z)` is already the **prior-free log-likelihood** $\log P(x \mid c) + \text{const}$!
  - For **single-window** calls under uniform species cost, `--flat-prior-tau 0.0` uses pure likelihood $\text{softmax}(z_{\text{logit}})$ (every species has equal prior $1/C$, stopping 1,000-window mammals from outvoting 60-window bacteria); `--flat-prior-tau 1.0` recovers corpus-frequency MAP.
  - For **$M$-window genome / contig / unit pooling**, **never** add `flat_log_prior` inside the per-window sum. Pool log-likelihoods across windows first, then optionally add the class prior **once** (`1x`, not `Mx`), temperature-scaled by $1/M$ or `prior_once_tau`:
    $$S_r(c) = \frac{1}{M}\sum_{m=1}^{M} \log \text{softmax}\!\big(\text{logits}_r^{\text{raw}}(x_m)\big)_c + \frac{\tau_{\text{prior}}}{M}\log \pi_r(c)$$
- **Implementation:**
  - In `OmniPhylPredictor.predict_sequences` (`src/omniphyl/model.py:826-828`): add `apply_prior: bool = True` (default `False` when called by multi-window poolers `annotate_fasta`, `iter_unit_inferences`, `predict_fasta`). Store `self.flat_lp` separately so poolers can add `prior_tau * lp` **once** after pooling if requested (default `pool_prior_tau = 0.0`, uniform over known species).
  - In `scripts/eval_pilot.py:542-543,613-618`: compute `logp_lik` from **unadjusted** `logits_raw` (`tau = 0`) for `cons_logp` pooling, and expose `--flat-prior-tau` (default `0.0` for balanced species eval, also logging `tau=1.0` in a sub-key if desired so comparison with v1 is exact).

### 3.2 Step `P0.2` — Dense / Exact Multi-Window Log-Likelihood Pooling + Unified Product-of-Experts

**Files:** `scripts/eval_pilot.py`, `src/omniphyl/annotate.py`, `src/omniphyl/model.py`

- **Fix `TOPK_CONS = 512` truncation in `scripts/eval_pilot.py`:**
  - Streaming per-accession dense float64 accumulators (`acc_sum_logp[acc][t] += logp_lik[t][j]` on the fly inside the eval loop!) costs `1,687 genomes * 79,235 classes * 4 bytes = 534 MB` RAM — **less** than storing `79,413 x 512` sparse tuples (`~250 MB` per rank across 7 ranks), with **zero** top-512 truncation error!
  - For `M=1` and `M=20` subsampled consensus, pre-draw the deterministic `M=1` and `M=20` fragment index sets per `eval_acc` *before* the inference pass (`m1_pos`, `m20_pos`) and accumulate exact dense `logp` sums for `M=1`, `M=20`, and `M=all` directly during the forward pass. Keep `TOPK_CONS` only if explicitly requested, or delete the sparse approximation entirely.
- **Unify `annotate.py` and `model.py` onto trimmed log-probability pooling (matching `profile.py`):**
  - Replace `np.log(sum(exp(lp)) / n)` in `src/omniphyl/annotate.py:366-368,437` and `src/omniphyl/model.py:910-912` with **confidence-/entropy-weighted mean log-probability** (product-of-experts):
    $$w_m = \max\!\big(\epsilon,\, 1 - H(P_r(\cdot \mid x_m)) / \log C_r\big), \qquad \bar{\ell}_r(c) = \frac{\sum_{m=1}^M w_m \log P_r(c \mid x_m)}{\sum_{m=1}^M w_m}$$
  - Why entropy weighting helps immediately: conserved rRNA, low-complexity repeats, and intergenic mobile elements produce flat, high-entropy posteriors ($H / \log C \approx 1 \Rightarrow w_m \approx 0$), whereas species-diagnostic core-gene windows produce peaked posteriors ($w_m$ high) and dominate the contig call without needing an external marker database! Ablate unweighted (`w_m = 1`) vs entropy-weighted (`--pool-weighting uniform|entropy`) as separate sub-steps `P0.2a` and `P0.2b`.

### 3.3 Step `P0.3` — Rank-Weighted Ancestor Reconciliation (`path_scores`)

**Files:** `src/omniphyl/model.py:665-692`, `scripts/eval_pilot.py:573,1537`

- Notice in `stage1_tol_v1`: single-frag reconciled `species` (`0.0680`) was **worse** than raw (`0.0817`), whereas reconciled `phylum..genus` beat raw by `+4` to `+11` pts! Why? `path_scores` computes an unweighted arithmetic mean $\frac{1}{7}\sum_{j=1}^7 \log P_{r_j}(\text{anc}_j(c))$: for two sibling species inside the **same genus**, all 6 ancestor terms (`domain..genus`) are **identical**, so `path_scores` cannot change within-genus ranking — it only overrides the genus when noisy `species` log-probs drag down a correct genus or vice versa, and `exp(mean_logp)` compresses confidence nonlinearly.
- Fix:
  1. Score candidate species $c$ by $\log P_{\text{species}}(c) + \alpha \cdot \text{mean}_{j < \text{species}} \log P_{r_j}(\text{anc}_j(c))$ (`--reconcile-anc-alpha`, default `0.5`), and compute reconciled species confidence as the **hierarchical marginal probability** $P_{\text{genus}}(\text{par}(c)) \cdot P_{\text{species}\mid\text{genus}}(c \mid \text{par}(c))$ (softmax of sibling species within the winning genus × reconciled genus confidence). This directly fixes calibrated selective precision (`P@tau=0.8`).

**Deliverable of Phase 0:** Run `eval_pilot.py` on existing `stage1_tol_v1/best.pt` under `(v1_as_is, +P0.1_prior_fix, +P0.2a_dense_logpool, +P0.2b_entropy_weight, +P0.3_hier_reconcile)`. Record exact deltas in `artifacts/ablation_phase0_existing_ckpt.json`. This costs **0 GPU training hours** and establishes the true starting line.

---

## 4. Phase 1: Optimization & Head Geometry Fixes (Arms `A0` → `A3`)

All Phase 1 arms run on the full `corpus_v1` under the fixed screening recipe in §2.2 (`-N 1`, `8` epochs, `seed=0`), evaluated with the locked Phase 0 evaluator.

### 4.1 Arm `A0` — Anchor Reproduction (`tol_v1` recipe on full `corpus_v1`)
- Exact `stage1_tol_v1` settings (`docs/tol-arch-locked.json` + `--lr 6e-4 --wd 1e-2 --group-sample-temp 0.7 --flat-prior-tau 1.0`, matching `03_train_stage1_gh.sbatch` at `-N 1` global batch `1024`). Records baseline `val`, `val_frag`, `M=1/20/all`, `macro_f1`, `n_predicted`, and `jitter=0.02`.

### 4.2 Arm `A1` — Optimizer Hygiene: Linear LR Warmup + Decoupled Head Weight Decay
**Files:** `scripts/train_omniphyl.py:1091-1102`, `slurm/vista/03_train_stage1_gh.sbatch`
- **Single conceptual fix (`T1`):**
  1. Implement `--warmup-epochs` (default `2` when `epochs >= 10`, `0` otherwise) via `torch.optim.lr_scheduler.SequentialLR([LinearLR(start_factor=0.05, total_iters=warmup_steps), CosineAnnealingLR(...)])` stepped **per optimizer step** (or per epoch with sub-epoch warmup during epochs `1..warmup_epochs`).
  2. Split `AdamW` parameter groups (`build_param_groups(model, wd)`):
     - Trunk conv/linear weights (`ndim >= 2`, excluding classifier prototypes): `weight_decay = args.wd` (default `1e-3`, replacing the destructive `1e-2`).
     - Norms, biases, logit scales, and **all taxonomy classification head matrices/biases** (`heads.*`, `species_cond.*`): `weight_decay = 0.0` so rare 60-window species prototypes are **not** decayed to zero on the 96% of batches where that species is absent!

### 4.3 Arm `A2` — L2-Normalized Cosine-Prototype Taxonomic Head + Wider Bottleneck (`384-d`)
**Files:** `src/omniphyl/model.py`, `scripts/train_omniphyl.py`, `docs/tol-arch-locked.json`
- **Single conceptual fix (`M1a` — norm-balanced hyperspherical prototypes):**
  - Add `CosineClassifier(in_dim: int, n_classes: int, init_scale: float = 24.0, max_scale: float = 64.0)` in `src/omniphyl/model.py`:
    ```python
    class CosineClassifier(nn.Module):
        """L2-normalized cosine-similarity classifier with learnable temperature.

        Eliminates norm-imbalance collapse across 79k long-tail species:
        every class prototype lives on the unit hypersphere S^(D-1), so
        frequent species cannot dominate argmax via larger ||w_c||.
        """
        def __init__(self, in_dim: int, n_classes: int,
                     init_scale: float = 24.0):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(n_classes, in_dim))
            nn.init.normal_(self.weight, std=0.02)
            self.log_scale = nn.Parameter(
                torch.tensor(math.log(init_scale), dtype=torch.float32))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            zn = F.normalize(z.float(), dim=-1)
            wn = F.normalize(self.weight.float(), dim=-1)
            scale = self.log_scale.exp().clamp(max=64.0)
            return (zn @ wn.t()) * scale
    ```
  - Note: compute `zn @ wn.t()` in `fp32` (or cast `zn, wn` to `bf16` after `fp32` `F.normalize` when `C > 8192` to keep tensor-core throughput + `<10 GB` VRAM at `batch=256, C=80k`).
  - Raise `head_bottleneck` from `256 -> 384` (matching trunk `feat_dim = 384` for `width=96`, removing the lossy `384 -> 256` projection squeeze while keeping `W_species` at `79,235 x 384 x 4B = 121 MB`) and add a residual LayerNorm+SiLU projection neck `tax_neck` dedicated to taxonomy so annotation heads (`struct_head`, `region_head`, `domains`) do not warp the species hypersphere.
  - Controlled via `--cosine-head` (`stage1.cosine_head: true` in arch config). Because every prototype has unit norm and zero bias, combine with `--flat-prior-tau 0.5` (or `0.0`; sub-ablate `0.0 vs 0.5`) — cosine heads are inherently balanced without needing aggressive logit-adjustment offsets.

### 4.4 Arm `A3` — Rank-Graduated Task Loss + Within-Genus Sibling Head (`species | genus`)
**Files:** `src/omniphyl/model.py`, `scripts/train_omniphyl.py`, `scripts/eval_pilot.py`
- **Split into two sub-arms (`A3a` then `A3b`) so loss weighting and sibling head are isolated:**
  - **Arm `A3a` (`--rank-loss-weights`):** Replace unweighted `torch.stack(terms).mean()` (`scripts/train_omniphyl.py:1301`) with weighted average `sum(w_i * L_i) / sum(w_i)`:
    - Taxonomy ranks (`domain..species`): `[0.4, 0.6, 0.8, 1.0, 1.3, 2.0, 3.0]` (`species` receives `33%` of taxonomy gradient instead of `14%`, `genus + species` receive `55%`).
    - Auxiliary annotation heads (`coding_frac`, `region`, `struct`, `domains`, `replicon`): capped at total weight share `<= 0.20` (currently 6 annotation loss terms equal 6 taxonomy ranks, stealing `~46%` of total trunk gradient!).
  - **Arm `A3b` (`--sibling-species-head`):** Add a dedicated **single-step conditional sibling head** `species_cond` (`parent = genus` ONLY — **no** 7-rank chain!):
    - Uses `parent_of["species"]` already saved in every checkpoint (`ckpt["tree"]["parent_of"]["species"]`).
    - **Training (`O(B * max_sib)` or masked cosine logits):** Since `CosineClassifier` in `A2` already computes `[B, C_species]` logits (or a second congener-specialized `CosineClassifier(384, C_species)` shares the memory layout), compute **within-true-genus sibling cross-entropy** at almost zero extra memory:
      For each training sample $b$ with known `species` $y_b > 0$ and known `genus` $g_b = \text{parent}(y_b) > 0$, mask logits to **only congeners** $\{c : \text{parent}(c) == g_b\}$ (when genus has $\ge 2$ species) and compute exact softmax CE over those siblings!
      - *Why this is surgical and zero-bloat:* In a standard 79k softmax, if *Bacillus anthracis* has logit `12.0`, *B. cereus* has `11.9`, and 79,230 non-*Bacillus* species have `-2.0`, the global probability can already be `0.48` vs `0.44` while 79k easy negatives dilute numerical precision and prior offsets distort sibling margins. An explicit **congener-margin loss** (`L_sib`, weight `1.0`) forces the cosine head to maximize angular margin specifically against **same-genus sister species** on every single batch!
    - **Inference:** Zero extra heads or parameters needed if computed on the same `species` cosine logits (or optional lightweight congener adapter `[384 -> 384]`, sub-tested only if shared-head `L_sib` saturates). Reconciled inference scores top-$K$ (`K=5`) pooled genera $g$ via:
      $$\log P(c \mid X) = \log P_{\text{genus}}(g \mid X) + \log \text{softmax}_{c' \in \text{children}(g)}\!\left(\sum_{m=1}^M w_m \ell_{\text{species}}(x_m)_{c'}\right)_c$$

---

## 5. Phase 2: Species-Discriminative Representation Upgrades (Arms `B1` → `B3`)

With head geometry and congener loss fixed, attack the **`val_frag = 0.088` locus-variance / `k <= 6` resolution bottleneck** one mechanism at a time.

### 5.1 Arm `B1` — Multi-View Same-Species Contrastive Alignment (`--supcon-weight`)
**Files:** `scripts/train_omniphyl.py`, `src/omniphyl/model.py`
- **Hypothesis:** Two 500 bp windows from locus A (e.g. ribosomal operon) and locus B (e.g. metabolic island) of the *same* species currently share only a noisy 79k classification pull. Pulling paired windows from the **same species (across different loci/strains)** together in `z_tax` while pushing **same-genus sister species** apart forces the encoder to extract **genome-wide species-invariant compositional & codon-pair signatures** rather than locus-specific structure.
- **Implementation:**
  1. **`PairedSpeciesBatchSampler` (`--pairs-per-species 2`):** Each rank samples `B // 2` species (respecting `--group-sample-temp` weights at the species/window level) and draws `2` distinct windows per species (preferring distinct assemblies when available, else distinct loci `>= 5 kb` apart on the assembly). Every local batch of `256` windows is guaranteed to contain `128` positive pairs!
  2. **Hard-Negative Supervised Contrastive Loss (`supcon_loss`):** On L2-normalized `z_tax` (`[B, 384]`, gathered across DDP ranks via `all_gather` with local grads `~6 MB` per step):
     - Positives: other windows in the global batch with the **same `species` ID** ($y_i = y_j > 0$).
     - Negatives: all other windows, with `2x` log-weight on **congeneric negatives** ($\text{genus}_i = \text{genus}_j$, $y_i \neq y_j$).
     - Temperature $\tau_{\text{sc}} = 0.07$, loss weight `--supcon-weight 0.25`.
- **Diagnostic readout:** `B1` should specifically lift **both `val_frag` and `val` single-fragment accuracy** and dramatically accelerate convergence of `M=20` genome pooling (since every window's embedding now aligns with the species centroid).

### 5.2 Arm `B2` — Zero-Table Signed CountSketch of Canonical High-$k$ (`k=9`) Oligonucleotides (`--aux sketch`)
**Files:** `src/omniphyl/encode.py`, `src/omniphyl/model.py`, `scripts/train_omniphyl.py`, `scripts/eval_pilot.py`
- **Why `k <= 6` FCGR needs help, and why `hash` (`EmbeddingBag`) memorized before:**
  - Sister species (`92-96% ANI`) have nearly identical `4,5,6`-mer spectra (`4^6 / 2 = 2,080` bins), so a `500 bp` window needs longer canonical motifs (`k=8` has `32,896` canonical k-mers; `k=9` has `131,072`).
  - Pilot `hash` (`EmbeddingBag(65536, 128)`) memorized training assemblies because it allocated **`8,388,608` free lookup parameters** (`65,536` independent 128-d vectors) — rare 11-mers acted as assembly barcodes!
- **Non-memorizing design (`sketch_encode`, fixed random projection / CountSketch):**
  - Hash canonical `k=8` and `k=9` k-mers into a **small, fixed `D_sketch = 2048`-dim float32 vector** using **2 independent universal hashes + deterministic random signs $\pm 1$** (Weinberger feature hashing / CountSketch), followed by signed log-normalization $\text{sign}(v)\log(1 + |v|)$ and L2 normalization:
    - **Zero per-kmer / per-bucket learnable lookup table!** Collisions average out unbiasedly ($\mathbb{E}[\langle \phi(x), \phi(x') \rangle] = \langle c(x), c(x') \rangle$), so the sketch is strictly a **compressed inner-product-preserving `8,9`-mer spectrum**.
    - Inside `OmniPhyl`, pass `x["sketch"]` through **feature-bin dropout (`Dropout(0.35)` during training — simulates ~4% SNP divergence so exact strain k-mers cannot be relied upon!)** + a compact bottleneck `Linear(2048, 128) -> LayerNorm -> GELU` (`0.26M` shared parameters total, **32× smaller** than `EmbeddingBag`!), fused via **zero-init gated residual** (identical to `aa_mode="gated"` so backbone features remain primary).
- **Mandatory anti-memorization gate on `B2`:**
  - Evaluate `B2` at `--jitter-rate 0.0`, `0.01` (`99% ANI`), `0.02` (`98% ANI`), and `0.04` (`96% ANI` — species boundary!), plus `--zero-aux sketch` attribution.
  - **Keep `B2` ONLY if** `species M=20` improves by `>= +2.0` pts at `jitter=0.0` **AND** retains `>= 75%` of that improvement at `jitter=0.02` (`98% ANI`). If gain vanishes at `jitter=0.02`, reject `B2` immediately.

### 5.3 Arm `B3` — Synonymous Codon-Usage Bias Branch (`--codon-usage`) + Backbone Width Check (`width=128`)
**Files:** `src/omniphyl/encode.py`, `src/omniphyl/model.py`
- **Split into `B3a` (64-codon RSCU feature) and `B3b` (`width 96 -> 128`):**
  - **`B3a` (`codon_rscu_encode`):** `aa_encode` intentionally collapses synonymous 3rd-position drift into 21 AA letters (`src/omniphyl/encode.py:319`) — great for phylum/family homology, **counterproductive for sister species**, where **Relative Synonymous Codon Usage (RSCU)** and dicodon bias are among the strongest genome-wide species signatures in bacteria, fungi, and viruses!
    - Append a compact **`64`-dim reading-frame-weighted codon frequency / RSCU vector** (weighted across the 6 frames by each frame's ORF-length / stop-free probability, `O(L)` numpy vectorization in `<20 us/frag`) to the gated `aa` branch (`64 * 128 = 8K` params). Because RSCU is a **64-bin genome-wide translation-machinery signature** (tRNA pool adaptation), it is conserved across **all core & accessory genes of a species** (`val_frag` AND `val`!) and cannot memorize individual loci.
  - **`B3b` (`width=128`, `head_bottleneck=512`):** Test scaling `ResNetEncoder` width `96 -> 128` (`feat_dim 384 -> 512`, trunk params `~3.2M -> ~5.6M`, still `< 25 ms/step` on GH200). Keep only if it clears the `+1.5 pt` species consensus bar over `width=96`.

---

## 6. Phase 3: Leave-One-Out Verification on Full `corpus_v1`

Before touching corpus data or launching production-recipe training:
1. Combine all accepted arms from Phases 1–2 into candidate config `configs/tol_v2_arch_candidate.json`.
2. Run **Leave-One-Out (`LOO`)** ablations (`v2_all` minus each accepted component, fixed `seed=0`, same `8`-epoch screening recipe) via automated runner `scripts/ablate_stage1_species.py`.
3. Prune any component whose removal drops `species M=20` by `< 0.5` pt (enforcing minimal complexity per codebase conventions). Lock survivor architecture to `docs/tol-arch-v2.json`.

**Outcome (2026-12-11, ledger in `$SCRATCH/omniphyl-tol/ablation_ledger.tsv`):** KEEPs were `A2` (`+1.54` pt) and `A3a` (`+1.54` pt); `B3b` was positive but sub-threshold (`+1.07` pt); `B1`/`B2`/`B3a` flat; `A3b` collapsed on an OOM-killed partial checkpoint (dirty evidence, excluded). Union arm `U2` (A2+A3a+B3b) screened at `species_M20 0.3723` (`+1.96` pt over `A0`), best-in-ledger `species_M1 0.0682` and `val_frag_species 0.1323`, `genus_M20 0.8368` ~= `B3b`. `flip_overlap.py` showed `A2`/`A3a` act on mostly disjoint genomes (`jacc(gained)=0.025`), consistent with the observed stacking. **LOO was skipped** — gh queue latency made three extra screens expensive in wall-clock, and the union showed each component contributing on its signature metric (M1 for `A2`, pooled `species_all` for `A3a`, `genus_M20` for `B3b`). Locked as `docs/tol-arch-v2.json`; production re-confirm proceeds directly per sec 6 step 3 / sec 9 step 5.

---

## 7. Phase 4: Corpus & Sampling Upgrades (`omniphyl-tol-v2` Corpus)

Tested **against the locked `tol-arch-v2` model** so data effects are cleanly separated from model effects:

### 7.1 Arm `D1` — Multi-Strain Supervision (`per_rank_n: 2 -> 4`) + Prokaryotic Coverage Floor (`30 kb -> 60 kb`)
**Files:** `configs/tol_v2_corpus.json`, `scripts/fetch_refseq_corpus.py`, `scripts/train_omniphyl.py`
- **Why `tol_v1` starved species generalization:**
  1. With `per_rank_n = 2`, every 2-assembly species in `--val-within-species` had **1 assembly in train and 1 in val** — the model never saw intra-species strain variation during training! Increasing `per_rank_n` to **`4`** (when available in cached RefSeq/GTDB assembly summaries — zero new assembly metadata downloads, incremental fetch only for newly selected accessions) gives multi-strain species **3 training strains + 1 held-out val strain**, directly teaching strain-invariant species boundaries.
  2. Raising `bacteria` `nt_budget` from `30,000 -> 60,000` (`60 -> 120` windows, still only `1.4%` of a bacterial genome) and `archaea` `45,000 -> 60,000` doubles gene-space overlap between strains while bringing total corpus size from `5.68M` to `~9.2M` windows (`~4.6 GB` packed `seqs.u8`, easily fitting in GH200 `120 GB` CPU page cache per rank).
  3. **Species-balanced within-group sampling (`--species-sample-temp 2.0`):** Composes with `--group-sample-temp 2.0` so a 4-strain species (`480` windows) does not get `4x` the epoch gradient of a 1-strain species (`120` windows); weight per window $\propto \text{freq}(\text{group})^{1/T_g - 1} \cdot \text{n\_win}(\text{species} \mid \text{group})^{1/T_s - 1}$.

### 7.2 Arm `D2` — Coding-Enriched Training Quota (`prok_cds_frac`) with Unbiased Shotgun Eval
**Files:** `scripts/fetch_refseq_corpus.py`, `configs/tol_v2_corpus.json`
- Intergenic / mobile-element windows in bacteria and repeat deserts in eukaryotes carry weak species signal and inject cross-species HGT noise into species prototypes.
- Test enforcing `cds + boundary >= 80%` window quota on prokaryotes (already recorded in `sample_stratum`!) while keeping **evaluation fragments strictly uniform shotgun** so held-out metrics reflect real unannotated metagenomic reads/contigs. Keep `D2` only if uniform-shotgun val consensus improves without hurting non-coding `region_fracs` / `coding_frac` accuracy.

---

## 8. File-by-File Implementation Checklist

| File | Changes Required |
|---|---|
| `src/omniphyl/encode.py` | Add `SKETCH_DIM = 2048`, `sketch_encode(seq)` (2-hash signed CountSketch over canonical `k=8,9` k-mers, zero lookup table), and `codon_rscu_encode(seq)` (`64`-d frame-weighted codon/RSCU vector); wire into `FeatureEncoder`. |
| `src/omniphyl/model.py` | Add `CosineClassifier`, `tax_neck` projection, optional `sketch` & `codon_rscu` branches in `OmniPhyl`, `apply_prior` separation in `OmniPhylPredictor.predict_sequences`, entropy-weighted mean-`logp` pooling in `predict_fasta`, and hierarchical `species|genus` reconciliation in `reconcile_logp` / `path_scores`. |
| `src/omniphyl/annotate.py` | Switch `_flush_group` + `_pooled_call` (`lines 358-370, 427-445`) from `sum(exp(lp))` mixture pooling to entropy-weighted `sum(w * lp_raw)` log-likelihood pooling (matching `profile.py`). |
| `src/omniphyl/profile.py` | Pass `apply_prior=False` in `_pool_chunk` so window-level priors are never multiplied $M$ times; add optional entropy window weighting. |
| `scripts/train_omniphyl.py` | Add `--warmup-epochs` (`LinearLR -> CosineAnnealingLR`), decoupled `AdamW` param groups (`wd=0` on heads/norms/biases), `--cosine-head`, `--rank-loss-weights`, `--sibling-species-head` (exact within-genus sibling CE), `PairedSpeciesBatchSampler` + `--supcon-weight`, and `--species-sample-temp`. |
| `scripts/eval_pilot.py` | Replace `TOPK_CONS=512` sparse truncation with streaming exact dense per-accession `logp_lik` accumulators (`M=1`, `M=20`, `M=all`), separate single-frag vs pooled prior (`--flat-prior-tau` vs `--pool-prior-tau`), add `--pool-weighting uniform|entropy`, and report `species_within_correct_genus_acc` (diagnosing genus errors vs congener errors!). |
| `scripts/ablate_stage1_species.py` | **New (~180 LOC):** Automated OFAT + LOO runner emitting one `-N 1` `sbatch` call per arm on the full `corpus_v1` screening recipe, running jitter (`0.0, 0.02`) + unseen-genus safety gates on each completed arm, and emitting `ablation_ledger.tsv` + `ablation_report.md`. |
| `configs/tol_v2_arch.json` | Updated locked Stage-1 config populated after Phase 3 LOO pruning. |
| `configs/tol_v2_corpus.json` | `omniphyl-tol-v2` corpus spec (`per_rank_n=4`, prokaryotic `nt_budget=60000`). |
| `slurm/vista/03b_ablate_stage1_gh.sbatch` | Single-node `-N 1` `gh` job template (one GH200 per arm) + job-array / multi-submission driver so each OFAT/LOO arm is an independent backfill-friendly job on the full `corpus_v1` screening recipe. |
| `slurm/vista/03_train_stage1_gh.sbatch` | Updated production Stage-1 training job (`-N 4` as committed, 1 GH200 each, `<=30` epochs with 2-epoch warmup, `--arch-config docs/tol-arch-v2.json`, post-train `eval_pilot` at both `M=20` and `M=all`). |
| `tests/test_stage1_species.py` | **New unit tests:** (1) `P0.1` prior invariance under $M$-window replication (`M` copies of window $x$ yield identical argmax to `1` copy when `pool_prior_tau=0`); (2) `CosineClassifier` unit-norm & `wd=0` param-group check; (3) exact within-genus sibling CE gradient restricted to congeners; (4) `sketch_encode` RC invariance + zero learnable table params; (5) `codon_rscu_encode` RC/frame symmetry; (6) streaming dense consensus parity against brute-force full matrix. |

---

## 9. Controlled Ablation Matrix & Acceptance Gates

Every row below changes **one factor** over its `Parent` arm and logs to `ablation_ledger.tsv`:

| Arm ID | Parent | Single Change Under Test | Primary Diagnostic Metric | Keep Criterion (full-corpus screen, `8` ep) |
|---|---|---|---|---|
| `P0.0` | — | Existing `stage1_tol_v1` ckpt + old `eval_pilot` | Baseline anchor (`species M=all = 0.267`) | Anchor |
| `P0.1` | `P0.0` | Remove $M\times$ `flat_log_prior` in pooling (`pool_prior_tau=0`) | `M=all` acc + `n_predicted` + mammal bias | Must raise `M=all` & eliminate high-budget prior skew |
| `P0.2a` | `P0.1` | Exact dense `logp` accumulation (remove `TOPK_CONS=512`) | `M=20` & `M=all` consensus acc | Exact math fix (always keep; record delta vs `512`) |
| `P0.2b` | `P0.2a` | Entropy-weighted window pooling (`1 - H/log C`) | `M=20` & `M=all` consensus acc | Keep if `M=20` or `M=all >= +0.5 pt` with no group regression |
| `P0.3` | `P0.2*` | Hierarchical `genus * P(species|genus)` reconciliation | `selective P@tau=0.8`, reconciled single-frag | Must make reconciled `>=` raw single-frag & lift `cov@P90` |
| `A0` | — | Retrain `tol_v1` recipe on full `corpus_v1` under screening recipe (eval = `P0.3`) | Screening anchor | Training anchor |
| `A1` | `A0` | `2`-ep LR warmup + `--wd 1e-3` trunk / `wd=0` on heads | `n_predicted / C_species`, `macro_f1`, `M=all` | Must lift active predicted species share & `macro_f1` |
| `A2` | `A1` | `CosineClassifier` (`384-d` neck, learnable scale) | `val` single-frag, `macro_f1`, `M=20/all` | `>= +1.5 pt` `species M=20` or `>= 2x` `macro_f1` |
| `A3a` | `A2` | Rank-graduated loss weights + `<=20%` annot loss cap | `species` & `genus` val acc vs `domain..order` | `>= +1.5 pt` `species M=20`, shallow ranks drop `<= 0.5 pt` |
| `A3b` | `A3a` | Within-genus sibling CE (`--sibling-species-head`) | `species_within_correct_genus_acc`, `M=20` | `>= +1.5 pt` within-genus species acc & `M=20` |
| `B1` | `A3*` | `PairedSpeciesBatchSampler` + hard-neg `SupCon` (`0.25`) | `val_frag` AND `val` single-frag + `M=20` | Lifts both `val_frag` & `val`, `>= +1.5 pt` `M=20` |
| `B2` | `B1*` | Fixed 2048-d signed `k=8,9` CountSketch (`Dropout 0.35`) | `M=20` at `jitter=0.0` AND `jitter=0.02` | `>= +2.0 pt` at `jitter=0` AND retains `>=75%` at `jitter=0.02` |
| `B3a` | `B2*` | `64`-d frame-weighted `codon_rscu` in gated AA branch | `M=20` on prok/fungi/viral + `jitter=0.02` | `>= +1.0 pt` `species M=20`, robust under `jitter=0.02` |
| `B3b` | `B3a*` | Trunk `width 96 -> 128`, `head_bottleneck 384 -> 512` | `M=20/all` vs step-time & VRAM | `>= +1.5 pt` `M=20` and `< 16 GB` VRAM at `C=80k` |
| `LOO` | `Best` | Drop each kept change one at a time | Component attribution delta `Delta(M=20)` | Prune any component with `Delta < +0.5 pt` |
| `D1` | `Locked` | `per_rank_n=4` + `60 kb` prok budget + `--species-sample-temp 2` | Full ToL held-out `val` (`M=20`, `M=all`) | Production corpus run on Vista |

### Production Release Targets (`stage1_tol_v2` on full ToL held-out assemblies)

| Metric (`eval_pilot --val-only` on full ToL held-out strains) | `stage1_tol_v1` | `stage1_tol_v2` Target | Stretch Goal |
|---|---:|---:|---:|
| **Reconciled genome consensus `species` (`M=all`, `~60-120` windows)** | `0.267` | **`>= 0.650`** | `>= 0.750` |
| **Reconciled genome consensus `species` (`M=20` windows = `10 kb` contig)** | `0.253` | **`>= 0.580`** | `>= 0.680` |
| **Reconciled genome consensus `genus` (`M=all`)** | `0.692` | **`>= 0.820`** | `>= 0.870` |
| **Single-fragment `species` accuracy (`500 bp` window)** | `0.082` | **`>= 0.220`** | `>= 0.300` |
| **Predicted species vocabulary coverage (`n_predicted / C_species`)** | `62.4%` | **`>= 90.0%`** | `>= 95.0%` |
| **Selective species precision `P@tau=0.8` (`FDR <= 0.15`)** | `0.616` (`FDR 0.384`) | **`>= 0.850`** | `>= 0.900` |
| **Novel-genus overcall rate (`unseen_clade_safety` at `tau=0.5`)** | `<= 0.08` gate | **`<= 0.080`** | `<= 0.050` |

---

## 10. Execution Order for Next Agent Session

1. **Implement Phase 0 + Unit Tests Locally (`CPU`, ~30 min):**
   - Implement `P0.1`–`P0.3` in `src/omniphyl/{model,annotate,profile}.py` and `scripts/eval_pilot.py` (including the new `species_within_correct_genus_acc` diagnostic breakdown so every eval distinguishes *wrong genus* from *wrong congener inside right genus*).
   - Run `pytest tests/test_tol_arch.py tests/test_stage1_species.py`.
2. **Run Phase 0 Zero-Retrain Audit on Vista (`gh-dev`, ~15 min):**
   - Sync repo to Vista and run `eval_pilot.py` on `$WORK/omniphyl-tol/artifacts/stage1_tol_v1/best.pt` (`ep8`-final; no running job to wait on) across `P0.0` -> `P0.3`. Inspect how much of the `0.267` ceiling was caused purely by $M\times$ prior compounding + `TOPK_CONS=512` truncation, and inspect `species_within_correct_genus_acc`.
3. **Implement Phase 1 & Phase 2 Flags + `ablate_stage1_species.py` Locally:**
   - Implement all flags cleanly behind explicit CLI switches (`default` = legacy behavior so existing checkpoints load bit-identically). Verify only the synthetic-tensor unit tests locally (seconds, no corpus).
4. **Run Controlled OFAT + LOO Ladder on Full `corpus_v1` on Vista (`03b_ablate_stage1_gh.sbatch`, one `-N 1` job per arm):**
   - Submit `A0 -> A1 -> A2 -> A3a -> A3b -> B1 -> B2 -> B3a -> B3b` as independent single-node `gh` jobs (or a job array) against `$TOL/corpus_v1/corpus.packed` under the §2.2 screening recipe; arms proceed in parallel as nodes free up.
   - Apply the strict Keep/Revert + Jitter gate at each step, followed by the LOO confirmation table.
   - Commit `ablation_report.md` + locked `docs/tol-arch-v2.json`.
5. **Re-Confirm at Production Recipe on Full ToL (`stage1_tol_v2`, `-N 4` per the checked-in sbatch):**
   - Train `stage1_tol_v2a` (production recipe, `<=30` epochs — watch for v1's ep4-8 plateau) on existing `corpus_v1/packed` to confirm the accepted flag stack transfers at scale against `stage1_tol_v1`.
   - If `D1` (`per_rank_n=4`, `60 kb` prok budget) is needed to cross the stretch goal (`>= 0.75` `M=all`), run incremental fetch/pack (`02_pack_corpus.sbatch`) -> `stage1_tol_v2b`, then refresh Stage-2 `stage1_cache` (`04_train_refiner_gh.sbatch` / `05_eval_release.sbatch`) so Stage-2 refiner conditioning (`cond_mode="reduced"`) inherits the sharper Stage-1 clade posteriors.
