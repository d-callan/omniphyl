# OmniPhyl-ToL v3 Improvement Plan: Code Audit, Diagnostics, Decoder Calibration, and Retraining

**Status:** Revised 2026-12-21 after full codebase audit, grounded in commit `9861bf8` (`main`).  
**Audience:** Independent engineer/agent with no prior conversation context. Every file path, line number, bug, and benchmark figure below is verified against the repository and Vista runs.  
**Design principles:** Fix real bugs before adding features; prefer simple, universal mechanisms that work across all kingdoms over organism-specific heuristics; measure unknowns cheaply (Phase 0) before committing GPU hours to retraining.

---

## 1. Empirical Baseline & What Is Already Known

OmniPhyl-ToL v2 consists of two neural models plus a deterministic Viterbi decoder:

| Component | Artifact on Vista | Parameters | Role |
|---|---|---|---|
| **Stage-1** (`OmniPhyl`, `src/omniphyl/model.py`) | `$SCRATCH/omniphyl-tol/runs/stage1_tol_v2/best.pt` | **106.50M** (fp32) | 500 bp sliding-window (stride 100, bin 50 bp) taxonomy + `p_coding`, `p_frame`, `b_tracks`, `p_boundary` |
| **Stage-2** (`OmniPhylRefiner`, `src/omniphyl/refiner.py`) | `$WORK/omniphyl-tol/artifacts/refiner_tol_v2.pt` (also bundled in `omniphyl_tol_v2_bundled.pt`) | **1.00M** (fp32) | Per-base 32,768 bp chunked dilated-CNN + BiGRU + 2-layer Transformer; outputs `p_state` [7], `p_site` [8], `p_phase` [6] |
| **Decoder** (`_viterbi_decode_strand`, `src/omniphyl/refiner.py`) | Production default since `db5c229` | 0 | Exact Bayes-unweighted semi-Markov Viterbi DP per strand |

### Held-Out Benchmark vs Release Targets (`scripts/eval_tol_suite.py:25-35`)

Measured with `scripts/bench_viterbi_decoder.py` (`prod_default`, Vista runs `bench_int` + `bench_rbs`, commit `6879b48`):

| Panel | Contig (L) | Target (Nuc / Exon) | Stage-1 `p_coding` Nuc F1 | Refiner RAW Nuc F1 | Decoded Nuc F1 | Decoded Exon F1 (ALL / CANON) | Intron Recall (Exact) | Start `model_pref_true` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **chicken** (`GCF_016699485.2`) | `NC_052540.1` (23.7 Mb) | 0.80 / 0.55 | **0.1937** | **0.7302** | **0.7940** | **0.5549** / 0.5682 | 2407/4498 (53.5%) | 9/30 (30%) | FAIL (nuc −0.006) |
| **rice** (`GCF_034140825.1`) | `NC_089044.1` (23.9 Mb) | 0.86 / 0.65 | **0.3223** | **0.7101** | **0.7292** | **0.5550** / 0.5625 | 3464/6029 (57.5%) | 40/112 (36%) | FAIL (nuc −0.13, exon −0.10) |
| **pvivax** (`GCA_900093555.2`) | `LT635623.1` (3.2 Mb) | 0.90 / 0.72 | 0.6862 | 0.9842 | 0.9904 | 0.8106 | 1038/1244 (83.4%) | 22/64 (34%) | PASS |
| **yeast** (`GCF_000146045.2`) | `NC_001136.10` (1.5 Mb) | 0.92 / 0.82 | 0.8943 | 0.9845 | 0.9903 | 0.8097 | 13/33 (39.4%) | 12/45 (27%) | FAIL (exon −0.01) |
| **bsub** (`GCF_000009045.1`) | `NC_000964.3` (4.2 Mb) | 0.95 / 0.85 | 0.9442 | 0.9831 | 0.9877 | **0.7385** | — | 200/716 (28%) | FAIL (exon −0.11) |
| **myco** (`GCF_000027345.1`, gc=4) | `NC_000912.1` (0.8 Mb) | 0.95 / 0.85 | 0.9513 | 0.9681 | 0.9764 | **0.7385** | — | 18/63 (29%) | FAIL (exon −0.11) |
| **mjan** (`GCF_000091665.1`) | `NC_000909.1` (1.7 Mb) | 0.95 / 0.85 | 0.9493 | 0.9868 | 0.9920 | **0.8057** | — | 71/210 (34%) | FAIL (exon −0.04) |
| **t7** (`GCF_000844825.1`) | `NC_001604.1` (40 kb) | 0.90 / 0.75 | 0.9732 | 0.9837 | 0.9818 | **0.6847** | — | 2/2 (100%) | FAIL (exon −0.07) |
| **vacc** (`GCF_000860085.1`) | `NC_006998.1` (195 kb) | 0.90 / 0.75 | 0.9327 | 0.9803 | 0.9869 | 0.8692 | — | 3/9 (33%) | PASS |

### Proved Findings (Do Not Re-Litigate)

1. **Prokaryotic start errors are learnable model/training errors, not annotation noise** (`scripts/audit_prok_starts.py`, Vista job `1256255`):
   - *B. subtilis*: exact-match genes carry canonical Shine-Dalgarno (SD) in 69.4% vs 7.0% for internal decoys; on 938 same-stop start errors, RefSeq annotated starts beat OmniPhyl's chosen starts by `+1.357` SD matches (sign-test **z = 22.74**, 530 vs 46 canonical SD); 936/938 errors are characterized genes.
   - Independent `pyrodigal` scores **0.8851 exon F1** on *B. subtilis* (`omni_only_wrong = 694` vs `ref_outlier = 157`), **0.8444** on *M. jannaschii*, **0.9259** on T7, and **0.7836** on SD-poor *M. pneumoniae* (11.2% canonical SD even in exact genes).
   - 85.5% (*B. subtilis*) to 92.9% (*M. pneumoniae*) of start errors lie **>6 bp** from the true start — outside `train_refiner.py:_peak_loss(half=6)`. `p_start` is weaker at the ref start in 679/938 cases, and `p_state` coding contrast is sharper at the *wrong* start in 707/938 cases.
2. **Start-selection failure is cross-kingdom, not prokaryote-only:** Notice the `Start model_pref_true` column above — across *every* organism (chicken 30%, rice 36%, pvivax 34%, yeast 27%, bsub 28%, myco 29%, mjan 34%, vacc 33%), roughly **one-third** of start boundary errors occur even when `p_start` *prefers* the true start, because accumulated per-base `ll_cds` over a 30–100 bp extension outweighs the clipped site logit.
3. **Ad-hoc decoder patches (`int_span_cap`, `pen_intron`, `w_rbs`, `max_prok_ov`, `w_phase`) failed or barely moved the needle** (`bench_int`, `bench_rbs`):
   - Capping negative intron span (`cap20`/`cap10`) dropped exon F1 everywhere (chicken `0.555 -> 0.523`, rice `0.555 -> 0.502` with `merged 10 -> 184`, pvivax `0.811 -> 0.789`, yeast `0.810 -> 0.777`), because capping made pure intergenic gaps (`p_int ≈ 0.01`, raw score `−30,000`) cost the same `−20` as genuine uncertain introns (`p_int ≈ 0.35`).
   - `w_rbs=20` moved *B. subtilis* exon F1 only `+0.005` (`0.7385 -> 0.7437`) and had zero effect on T7/*M. jannaschii*.
   - **Verified clean:** Minus-strand phase (`train_refiner.py:216` vs `refiner.py:555,726`) and minus-strand site coordinates (`train_refiner.py:226-230` vs `refiner.py:768-791`) were audited by hand and are exact.

---

## 2. Complete Inventory of Code-Verified Bugs & Structural Flaws

Every item below was verified directly in the codebase and must be fixed cleanly rather than papered over:

| # | Location | Bug / Structural Flaw | Impact |
|---|---|---|---|
| **B1** | `scripts/train_refiner.py:888-906` | **`--balance-genomes` is dead code under DDP:** `if world > 1: DistributedSampler(...) elif args.balance_genomes: WeightedRandomSampler(...)`. `04_train_refiner_gh.sbatch` ran `-N 2 -n 2` (`world=2`). | ToL v2 refiner ran completely unbalanced (~600× more chunks from 30 Mb euks than 40 kb phages, starving prokaryotes/viruses while 90% of euk chunks were pure intergenic). |
| **B2** | `scripts/train_refiner.py:539-550, 878-880, 984-996` | **Broken val split & checkpoint selection:** No `--val-seqids` in `04_train_refiner_gh.sbatch`, so random 15% contig holdout removes entire single-contig bacteria/archaea/viruses from training; `best_f1` averages per-batch `_nuc_f1` (returns `0.0` on pure-intergenic batches, omits `ST_DUAL`). | Single-contig taxa dropped from training; best checkpoint selected on noisy intergenic-biased batch averages. |
| **B3** | `scripts/train_refiner.py:364` | **Tail zero-padding labelled `ST_INTERGENIC` (0) instead of `-100` (`ignore_index`).** | Every short contig (`< 32 kb`, e.g. phages/organelles) and tail chunk trains the state head that zero-input padding is intergenic DNA. |
| **B4** | `scripts/train_refiner.py:435, 464-493, 966` | **`_phase_loss` hardcodes `max_intron=5000` and maximizes over *any* acceptor in the window.** | Introns >5 kb inside 32 kb chunks get zero donor–acceptor co-firing supervision; shorter introns can satisfy the loss by firing a decoy acceptor. |
| **B5** | `scripts/train_refiner.py:77, 232, 440-453, 496-519` | **Site-loss tug-of-war + saturation + ±6 bp blind spot + unsupervised intergenic space:** (a) `SITE_SIGMA=0.75` + `pos_weight=12` pulls ±1 bp shoulders to optimal `p* = 0.89` (fighting `_peak_loss`), saturates true sites at `p = 1.000`, and invalidates exact binary Bayes unweighting; (b) `_peak_loss(half=6)` ignores competing starts/sites >6 bp away; (c) hard `0` mask beyond ±500 bp leaves 95% of large-euk intergenic/TE DNA unsupervised. | Saturated `don`/`acc` (`med_p = 1.0`), poor start ranking at 7–150 bp across all kingdoms, and intergenic false-positive sites (rice `extra = 513`). |
| **B6** | `scripts/train_refiner.py:838` | **Per-contig `gcode` ignored:** passes genome-level `res_pkl.get("gcode", 1)` instead of per-contig `res.gcode` to `build_contig_cond`. | Mitochondria inside eukaryotic assemblies get `cond[9]=0` instead of `1`. |
| **B7** | `scripts/train_refiner.py:330, 930, 968` | **Constant LR, no gradient clipping, static dropout seed:** constant `lr=3e-4` for 25 epochs, no `clip_grad_norm_`, and `default_rng(self.seed + i)` drops the exact same 25% of chunks every epoch. | Suboptimal convergence and instability if refiner capacity is scaled up. |
| **B8** | `src/omniphyl/annotate.py:358, 644`, `src/omniphyl/cli.py:95` | **Production CLI overrides `clade_max_intron` with `max_intron=5000`:** `decode_with_refiner` only resolves `clade_max_intron` when `max_intron is None`. | `omniphyl annotate` truncates every vertebrate/plant intron >5 kb in production (silent prod/eval divergence). |
| **B9** | `src/omniphyl/refiner.py:83-90, 480-496, 573-577, 657-662, 845` | **Decoder calibration & scale distortion:** (a) `refiner_tracks` applies `sigmoid` before overlap blending and `_site_ll` clips at `eps_site=1e-3`, collapsing every confident site (`logit > 6.9`) to `+66.3` (`+132.6` per site pair, overwhelming `pen_gene = -45` and rewarding spurious gene splits/extras); (b) `_unweight_state` divides `p_int` by `2.5` vs `p_bg` by `1.0`, turning raw `p_int ∈ [0.50, 0.71]` negative across multi-kb introns; (c) `STATE_W` and `SITE_POS_WEIGHT` are hardcoded instead of saved in checkpoint config; (d) experimental `w_rbs` diluted `fg` across all `p_start >= 0.05` peaks. | Amplifies `int_sc_neg` (rice `1,188`), rewards gene splitting (`split_part`) and spurious extras (`rice 513`), and clips site ranking across all organisms. |
| **B10** | `scripts/eval_tol_suite.py:95-100, 193-214`, `configs/refiner_tol_panel.json:63-65` | **Eval suite infra bugs:** `Homo sapiens` bundles `NC_000021.9;NC_000022.11;NC_012920.1` into one gate that `regime_of` grades as `"organelle"` (`0.92/0.80`) while `deep_find` reads only contig 1; `crAssphage` (`GCA_016918315.1`) has no GFF at NCBI. | Human nuclear/mito gates misgraded; crAssphage permanently broken. |
| **B11** | `src/omniphyl/model.py:783-789`, `src/omniphyl/annotate.py:613` | **`OmniPhylPredictor` cannot load bundled checkpoints (`omniphyl_tol_v2_bundled.pt`):** `bundle_tol_ckpt.py:75-82` nests Stage-1 under `"stage1"` and Refiner under `"refiner"`; `load_refiner` unwraps `"refiner"`, but `OmniPhylPredictor.__init__` accesses top-level `ckpt["vocab"]` directly. | Any `omniphyl annotate/profile/screen --model omniphyl_tol_v2_bundled.pt` call crashes immediately with `KeyError: 'vocab'`. |
| **B12** | `src/omniphyl/encode.py:285, 288` | **Spurious prokaryotic start codons in `GCODE_STARTS[11]` and `[4]`:** includes `CTG/ATT/ATC/ATA` (code 11) and `TTA` (code 4) on equal footing with `ATG/GTG/TTG` (~7–8/64 = 11–12.5% of all codons!). Directly visible in `bench_rbs` (`mjan` `ATG->ATA`, `myco` `TTG->ATT`). | Floods prokaryotic `cand_starts` with ~2.5× false start codons (`ATG/GTG/TTG` account for >99.5% of bacterial/archaeal starts; `ATA/ATT/ATC` are only major starts in mito codes 2/5). |
| **B13** | `src/omniphyl/annotate.py:1077-1103` | **`_nonoverlap_select` measures overlap on genomic span `[start, end]` including introns, not CDS exons.** | In eukaryotes, deletes every real opposite-strand gene nested inside a multi-kb intron (`ov = 100%` of the nested gene's span even with zero CDS-base overlap); on prokaryotes, drops short (~90 bp) operon genes whose valid ≤60 bp overlap exceeds 50% of span. |
| **B14** | `src/omniphyl/encode.py:621-622` | **`dna_stats_encode` `tandem2`/`tandem3` bug:** `match = (pat == pat[0][None, :]).all(1)` compares every 2/3-mer in the 500 bp window against the *first* k-mer at position 0 instead of adjacent k-mers (`pat[1:] == pat[:-1]`). | Tandem microsatellite repeats anywhere after base 0 score near zero (fix ONLY for Stage-1 v3, versioned so v2 checkpoints remain feature-compatible). |
| **B15** | `src/omniphyl/refiner.py:380-389, 478` | **Short / non-divisible contig pooling truncation in `OmniPhylRefiner.forward`:** `F.avg_pool1d(h, 64, 64)` drops the last `L % 64` bases on any contig `< chunk` (e.g. human chrM `16,569 bp` drops 57 bp), then `F.interpolate(..., size=L)` stretches the shortened tokens back to `L`, misaligning Transformer features across the contig; crashes outright if `L < 64`. | Silent feature misalignment on all contigs `< 32 kb` (mitochondria, plastids, short viral/metagenomic contigs) and crash on `< 64 bp`. |
| **B16** | `scripts/train_refiner.py:198-203`, `src/omniphyl/refiner.py:709, 735` | **Intronic ncRNAs overwrite `ST_INT` labels & opposite-strand genes split host introns:** (a) `train_refiner.py:201-203` overwrites `ST_INT_P/M` with `ST_RNA` for every intronic snoRNA/miRNA/lncRNA; (b) `_viterbi_decode_strand` computes `pbg = 1 - p_cds - p_int` (lumping `ST_CDS_M + ST_INT_M + ST_RNA` into background), giving `-6.9/bp` (`-10,000` over a 1.5 kb nested gene!) inside any intron containing an opposite-strand gene or ncRNA. | Forces Viterbi to split vertebrate/plant genes whenever an intron harbors an opposite-strand gene, overlapping opposite-strand intron, or intronic ncRNA. |
| **B17** | `src/omniphyl/annotate.py:575` | **`--genetic-code 1` is silently ignored:** `if genetic_code not in ("auto", "1"):` routes an explicit `--genetic-code 1` straight into `auto` LLR inference. | Users cannot force standard genetic code 1 to override a mis-inferred non-standard code. |
| **B18** | `src/omniphyl/annotate.py:625-651`, `scripts/eval_refiner_panel.py:222-226` | **Organelle decode mismatch:** animal mitochondria (`replicon=="mitochondrion"`, `gcode in (2, 5)`) decode with `euk=True` (`ov_limit=0`), making it impossible to call overlapping same-strand mito genes (e.g. human chrM `ATP8/ATP6` 46 bp overlap, `ND4L/ND4` 7 bp overlap — 2 of 13 genes!); plastids (`replicon=="plastid"`, `gcode=11`) get `starts=("ATG",)` instead of `GCODE_STARTS[11]`. | Structurally caps human `NC_012920.1` recall (cannot pass `0.80` organelle exon gate if both pairs drop) and misses non-ATG plastid starts. |

---

## 3. Phase 0: Cheap Pre-Retrain Forensics (Mandatory Gate, ~30 min GPU)

Retraining is expensive (~8–16 SUs for Refiner v3; ~22–30 SUs for Stage-1 v3). Before spending GPU hours, run two cheap diagnostics on existing v2 artifacts to answer the three remaining unknowns.

### 3.1 Diagnostic 0A: Large-Eukaryote Track & Intron-Skip Forensics

Create `scripts/diag_euk_tracks.py` + unit tests `tests/test_diag_euk_tracks.py`. Run on Vista with `omniphyl_tol_v2_bundled.pt` against: `chicken`, `rice`, `pvivax` (healthy control), `agambiae`, and `hsapiens` (`NC_000022.11`).

Measure per contig:
1. **Stage-1 `p_coding` PR-AUC & threshold sweep (`t ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95}`):**
   - Separates **prior shift** (from `euk_stratified` 35/25/20/20 = 60% coding-containing training prior vs 2–5% true genome fraction) from **genuine signal absence**.
   - Also report exon recall binned by exon length (`<60`, `60–150`, `150–400`, `>400` bp) to test 500 bp window dilution on ~120 bp vertebrate/plant exons.
2. **Refiner `p_state` precision/recall decomposition & Stage-1 ablation probe:**
   - Base-level `sn`, `sp`, `f1`, and PR-AUC of raw `p_state` (before and after `_unweight_state`).
   - **FP attribution** (for raw FP CDS bases and decoded `extra` genes): fraction overlapping (a) annotated introns (same/opposite strand), (b) non-canonical isoforms / `pseudogene` / `transposable_element` / `ncRNA` GFF features, (c) low-complexity / repeat / soft-masked sequence (Shannon 3-mer entropy / tandem dinucleotide fraction), (d) clean intergenic DNA (`>1 kb` from any feature).
   - **FN attribution:** missed true CDS bases binned by exon length (`<30`, `30–90`, `90–200`, `>200` bp) and flanking intron length (`<500`, `500–5k`, `5k–20k`, `>20k` bp).
   - **Zero-Stage-1 inference probe:** re-run `refiner_tracks` with Stage-1 channels `x[5:20] = 0` to check whether Stage-1 tracks currently help or inject false positives on chicken/rice.
3. **Site-head saturation & candidate inflation:**
   - Quantiles `[50, 90, 99]` of `p_site` and raw **logits** `tl` on (a) true sites, (b) active-region canonical motifs (`GT`/`AG`/`ATG`), (c) intergenic canonical motifs.
   - Candidate-to-true ratio `len(cand_dons) / n_true_dons`, `len(cand_accs) / n_true_accs`.
4. **Structural dissection of `other_skipped` (chicken: 1,151) and `int_sc_neg` (rice: 1,188):**
   - Classify each missed canonical intron `(st, d, a)` by what the decoded genes actually did over `[d, a]`:
     `alt_splice_shared_don`, `alt_splice_shared_acc`, `retained_as_cds`, `gene_split_here`, `whole_gene_missed`, `spanning_intron`, `other_overlap`.
   - For `int_sc_neg`, report raw vs `_unweight_state` mean `(p_int, p_cds, p_bg)` inside the intron, and the fraction of `int_sc_neg` introns whose **raw** `p_int` was actually `> p_bg` before `STATE_W=2.5` unweighting flipped their sign!
   - Bin all intron misses by intron length (`<200`, `200–1k`, `1k–5k`, `5k–15k`, `15k–32k`, `>32k`) to check whether chunk boundary truncation at 32,768 bp is a material failure mode.

### 3.2 Diagnostic 0B: Universal Start Score-Margin Breakdown

Add a small score-margin check (`--score-margins` in `scripts/audit_prok_starts.py`, or shared helper) measuring, on shifted same-stop start pairs, the exact Viterbi score difference `delta_ex`, `delta_site`, `delta_prev` between reference and predicted start — confirming how much of `model_pref_true ≈ 30%` comes from site-logit clipping at `eps_site=1e-3` vs `ll_cds` scale.

### 3.3 Go/No-Go Decision Matrix (Post-Phase 0)

| Phase 0 Measurement | Conclusion | Action |
|---|---|---|
| Stage-1 PR-AUC on chicken/rice **≥ 0.70** (low F1@0.5 is prior shift) | Stage-1 signal exists; Refiner is the bottleneck | **Skip Phase 3 (Stage-1 retrain)**; run Phase 1 + Phase 2 (Refiner v3) only |
| Stage-1 PR-AUC on chicken/rice **< 0.55** | Stage-1 is genuinely weak on large-euk exons | Still run Phase 2 first (with Stage-1 dropout + bigger refiner); trigger **Phase 3** only if Refiner v3 still misses chicken/rice gates |
| Majority of rice `int_sc_neg` had raw `p_int > p_bg` flipped by `STATE_W=2.5` | Unweighting distortion | Phase 1: test `p_int` unweighting/temperature; Phase 2: train with balanced `STATE_W = 1.0` |
| `other_skipped` dominated by `gene_split_here` / saturated `logit > 6.9` | Site-pair `+132.6` beats `pen_gene = -45` & clips ranking | Phase 1: unclamped logit blending + `pen_gene`/`w_site` calibration sweep |
| `intron_miss` spikes sharply for introns **>15–32 kb** | 32 kb chunk context ceiling | Phase 2: test `chunk = 65536` |
| Rice `extra = 513` are **>60% repeats/TEs** in intergenic space | Unsupervised intergenic `L_site` | Phase 2: soft intergenic negative mask (`0.15`) + repeat-rich sampling |

---

## 4. Phase 1: Simple, Universal Decoder & Eval Fixes (Zero Retraining)

Keep the decoder **simple and kingdom-agnostic**. Do **not** build a complex Prodigal-clone RBS motif table in the decoder — Refiner v3 trained with `_orf_start_loss` (§5.2) solves RBS, Kozak, non-ATG starts, and operon boundaries end-to-end across all kingdoms in one mechanism.

### 4.1 Fix Production, Packaging & Eval Infrastructure Bugs (B8, B10–B13, B15–B18)

1. **`src/omniphyl/model.py:783-789` & `src/omniphyl/annotate.py:613` (Bug B11):**
   - In `OmniPhylPredictor.__init__`, if `"stage1" in ckpt`: store `self.refiner_ckpt = ckpt.get("refiner")` and unwrap `ckpt = ckpt["stage1"]` (keep `self.refiner_ckpt = ckpt.get("refiner")` for flat legacy bundles too). Update `annotate.py:613` to read `pred.refiner_ckpt`. Add a bundle save/load round-trip test in `tests/test_inference.py`.
2. **`src/omniphyl/refiner.py:380-389` (Bug B15):**
   - In `OmniPhylRefiner.forward`, right-pad `h` (`mode="replicate"`) to `L_pad = math.ceil(L / pool) * pool` before each `avg_pool1d` (`rnn_pool`, `tfm_pool`), interpolate back to `L_pad`, and slice `[:, :, :L]`. Zero effect when `L % 64 == 0` (exact bit-compatible for v2 on full 32 kb chunks), eliminates misalignment on short contigs (`chrM`, plasmids, phages) and crashes on `L < 64`.
3. **`src/omniphyl/annotate.py:358, 575, 625-651, 1077-1103` & `src/omniphyl/cli.py:95` & `scripts/eval_refiner_panel.py:222-226` (Bugs B8, B13, B17, B18):**
   - **B8:** Change `max_intron` default from `5000` to `None` (`--max-intron`, `type=int, default=None`). Pass `max_intron` through to `decode_with_refiner` (resolves `clade_max_intron`), and `max_intron or 5000` to legacy `_decode_genes`.
   - **B13:** Compute overlap in `_nonoverlap_select` over **CDS exon intervals** (`_exon_bounds(g)`), not whole-gene genomic spans `[start, end]` including introns, so nested opposite-strand intronic genes in eukaryotes are preserved.
   - **B17:** Change `if genetic_code not in ("auto", "1"):` to `if str(genetic_code) != "auto":` so explicit `--genetic-code 1` is honored.
   - **B18:** Set `euk = False` for intronless animal mitochondria (`replicon == "mitochondrion" and res.gcode in (2, 5)`) so same-strand overlapping mito genes (`ATP8/ATP6`, `ND4L/ND4`) decode with `ov_limit = max_prok_ov`; include `replicon == "plastid"` alongside `prok or mt` for `GCODE_STARTS`.
4. **`src/omniphyl/encode.py:285, 288` (Bug B12):**
   - Restrict bacterial/archaeal `GCODE_STARTS[11]` and `GCODE_STARTS[4]` to canonical prokaryotic starts `{"ATG", "GTG", "TTG"}` (matching Prodigal/GeneMarkS-2; retain `ATA/ATT/ATC` on mitochondrial codes `2` and `5`). Re-verify on `bsub`, `myco`, `mjan`, `t7` and update any tests asserting old `GCODE_STARTS[11]` membership.
5. **`src/omniphyl/refiner.py:534-556, 709, 735` (Bug B16, decoder half):**
   - In `_viterbi_decode_strand`, compute intron background `pbg_int = np.clip(p_intergenic + p_rna + p_cds, eps_state, 1.0)` (excluding opposite-strand `ST_CDS_other` and `ST_INT_other`) for `ll_int = np.log(pi) - np.log(pbg_int)` so opposite-strand nested genes or overlapping opposite-strand introns score ~`0.0` (neutral) instead of `-6.9/bp`, preventing false host-gene splits. (Training half: in `train_refiner.py:203`, write `ST_RNA` only where `state == ST_INTERGENIC`, never overwriting `ST_INT_P/M`.)
6. **`scripts/eval_tol_suite.py:95-100, 193-214` & `configs/refiner_tol_panel.json:63-65` (Bug B10):**
   - Loop per `(row, contig)` when `include_seqids` has multiple contigs; write `genes_{acc}_{contig}.json` and evaluate `regime_of(row, contig)` per contig so `NC_000021.9`/`NC_000022.11` use `"vertebrate"` (`0.80/0.55`) and `NC_012920.1` uses `"organelle"` (`0.92/0.80`).
   - Verify `GCF_000001405.40_heldout.res.pkl` contains all 3 human contigs; regenerate only that stem if any is missing.
   - Replace unannotated crAssphage `GCA_016918315.1` with annotated RefSeq crAssphage prototype (`GCF_000922395.1` / `NC_024711.1`) if available on NCBI RefSeq FTP, else mark `"eval_mode": "no_gff"` so `eval_tol_suite.py` reports it cleanly as non-gating.
7. **Clean up rejected decoder crutches (`src/omniphyl/refiner.py`):**
   - Keep `decode_with_refiner` defaults clean (remove or deprecate unused `int_span_cap` and diluted `w_rbs` after Phase 0B confirms `w_rbs` isn't needed as a permanent production hack — avoiding dead conditional branches in `_viterbi_decode_strand`).

### 4.2 Universal Viterbi Calibration Fixes (Guided by Phase 0)

Test on the full canary panel (`chicken`, `rice`, `pvivax`, `yeast`, `bsub`, `myco`, `mjan`, `t7`, `vacc`) — accept a change **only if it improves or holds neutral across ALL regimes**:

1. **Eliminate site-logit saturation (`src/omniphyl/refiner.py:480-496, 657-662`):**
   - Blend raw site **logits** (or accumulate with `eps_site = 1e-5` in float64 without premature sigmoid clipping) across overlapping chunks in `refiner_tracks` (backward-compatible option or direct logit-space average converted once at the end / passed to DP). This restores ranking between true sites (`logit ≈ 12`) and decoys (`logit ≈ 7`) across every organism.
2. **Re-balance `pen_gene`, `w_site`, and state-vs-site temperature (`state_scale`):**
   - Currently a single saturated site pair yields `+132.6` points vs `pen_gene = -45` (net `+87.6` reward for splitting a gene or hallucinating an intergenic gene), while 60 bp of smeared `ll_cds` yields `+132` points (overpowering `p_start` on ~30% of start errors across all kingdoms!).
   - Sweep one universal `(pen_gene, w_site, state_scale)` grid (plus `p_int` unweighting check if Phase 0A flags `STATE_W=2.5`): e.g. `pen_gene ∈ {-45, -90, -140}`, `w_site ∈ {6, 10, 15}`, `state_scale ∈ {0.5, 1.0}` (scaling per-base `ll_cds`/`ll_int` down accounts for correlated adjacent bases in a Markov parse, universally reducing length-bias on starts and long-intron penalty simultaneously!).
   - **Self-contained checkpoint calibration:** Read `state_w` and `site_pos_weight` from the loaded checkpoint's `config` dict (falling back to v2 constants `(1.0, 1.5, 2.5, 1.5, 2.5, 1.0, 2.0)` and `12.0` for older checkpoints), so decoder Bayes calibration never drifts from training loss.

---

## 5. Phase 2: Stage-2 Refiner v3 Retrain (Primary High-ROI Retrain)

Refiner v2 is only **1.00M parameters** (`3.9 MB`), trained in ~5 hours on 2×GH200, and was hobbled by Bugs B1–B7. Fixing those bugs + unifying the loss + modestly scaling capacity is ~4× cheaper than retraining Stage-1, does not risk Stage-1's validated taxonomy profiling gates, and targets **both** prokaryotic starts and eukaryotic coding/intron accuracy simultaneously.

### 5.1 Training Pipeline Fixes (`scripts/train_refiner.py`)

1. **Fix DDP `--balance-genomes` + add CDS-stratified chunk sampling (Fixes B1):**
   - Implement `DistributedWeightedSampler` (same deterministic `torch.Generator(seed + ep)` global draw + `[rank::world]` stride used in `train_omniphyl.py:GroupTempSampler`), active for both `world == 1` and `world > 1`.
   - Tag every chunk in `RefinerChunks.__init__` into one of 3 strata: `cds` (≥1 CDS base), `intron_only` (no CDS, ≥1 intron base), `intergenic` (rest).
   - Give every genome equal total weight, split across its present strata as `0.60 / 0.20 / 0.20` (renormalized when a genome has no `intron_only` stratum, e.g., prokaryotes get `0.75 / 0.25`). Eliminates both the 600× genome-size imbalance and the 90% pure-intergenic waste on large eukaryotes while retaining 20% pure-intergenic negative supervision.
2. **Fix validation split & checkpoint selection (Fixes B2):**
   - Never hold out a genome's *only* contig from training. Replace naive random contig holdout with a per-genome deterministic holdout: for multi-contig genomes hold out 1 contig (≥10% of bp); for single-contig genomes hold out one contiguous 10% span (masked out of training chunks with a 1-chunk buffer so train/val never overlap). Keep `--val-data` / `--val-seqids` override support.
   - Compute validation `nucF1` from accumulated TP/FP/FN per genome (including `ST_DUAL`), then macro-average across genomes — plus log `start_compete_acc` and `peakAcc`. Select `best_sd` by `0.5 * macro_nucF1 + 0.5 * start_compete_acc` (or macro `nucF1` once `start_compete_acc` stabilizes).
3. **Fix tail/short-contig padding mask & intronic ncRNA overwrite (Fixes B3, B16):**
   - Pad `ys` with `-100` (`ignore_index=-100` in `F.cross_entropy`), keep a boolean `valid` mask `[B, L]` zeroing padded bases in `L_site` / `L_pair` / `L_peak` / `L_compete`, and pad `yph` with `-100`.
   - In `build_refiner_labels` (`train_refiner.py:201-203`), write `ST_RNA` only where `state == ST_INTERGENIC` so intronic snoRNAs/miRNAs/lncRNAs never overwrite `ST_INT_P/M` and punch holes inside protein-coding introns.
4. **Fix per-contig `gcode`, LR schedule, grad clipping, and epoch-seeded dropout (Fixes B6, B7):**
   - Inside `_make_items`, read `gcode = getattr(res, "gcode", None) or res_pkl.get("gcode", 1)`.
   - Add 1-epoch linear warmup + cosine decay LR schedule + `torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)`.
   - Seed per-chunk stochastic augmentations with `(seed, epoch, chunk_idx)` via `trn_ds.set_epoch(ep)`.

### 5.2 Unified Loss & Supervision Upgrades (`scripts/train_refiner.py`)

Every loss term below is **universal across all domains of life** — no organism-specific branches:

1. **Clean binary site targets + calibrated `pos_weight` + soft intergenic negatives (Fixes B5):**
   - Replace `SITE_SIGMA = 0.75` Gaussian targets with **exact 1-bp binary impulses** (`y_site ∈ {0, 1}`), eliminating the ±1 bp shoulder tug-of-war with `_peak_loss` and making Bayes unweighting `logit(p) - log(pos_weight)` mathematically exact.
   - Set `site_pos_weight = 4.0` (down from `12.0`) and `STATE_W = [1.0] * 7` (since balanced CDS-stratified sampling already fixes class imbalance without distorting `p_int` by 2.5×!). Store both `site_pos_weight` and `state_w` in `refiner_config()`.
   - Replace the hard `0.0` site mask outside `±500 bp` around genes with soft negative weight `m = torch.where(near_gene, 1.0, 0.15) * valid_mask`, giving intergenic TEs/decoys explicit negative site supervision without letting rare unannotated genes dominate gradients.
2. **Unified competing-start loss (`_orf_start_loss`) (Fixes B5 across ALL kingdoms):**
   - Precompute sparse competing-start lists once in `_make_items` (zero string decoding in the training loop, exact on `+` and `-` strands and `_rc_rows`, respects each contig's `gcode` start/stop sets):
     - For every canonical transcript's annotated start `s0`: walk in-frame up to `±150 bp` in both directions, stopping upstream at the first in-frame stop codon and downstream at the first in-frame stop codon **or** the first exon's splice donor.
     - Collect all valid start-codon positions `C` in that interval (always including `s0`).
   - In `refiner_loss`: for every start `(s0, C)` fully inside `[lo, hi)` with `len(C) >= 2`, compute `F.cross_entropy(tl[b, ch, C - lo][None], idx_of_s0)`. Weight `0.5 * L_orf_start`.
   - **Why one term solves everything:** Forces the refiner's convolutional/transformer stack to read Shine-Dalgarno RBS (bacteria/archaea/phages), Kozak context (eukaryotes), non-ATG starts (`GTG`/`TTG`/`ATT`/`ATA`), and upstream operon boundaries — all via the exact same cross-entropy objective!
3. **Exact true-pair donor–acceptor co-firing loss (Fixes B4):**
   - Precompute sparse true `(donor_pos, acceptor_pos, strand)` intron pairs in `_make_items` alongside sites.
   - In `refiner_loss`, for every annotated intron `(d, a)` fully inside the chunk `[lo, hi)`, compute `1 - sigmoid(tl[don, d]) * sigmoid(tl[acc, a])` (or BCE on the pair). Removes the hardcoded `max_intron=5000` cap, never rewards decoy acceptors, and runs faster than scanning `pa[lo_w:hi_w].max()`.
4. **Stage-1 track dropout augmentation (`p_drop_s1 = 0.30`):**
   - On 30% of training chunks, zero Stage-1 channels `x[5:20]` (and zero Stage-1 summary dims `cond[4:8]` on that chunk) so the refiner learns strong standalone DNA coding/splice/repeat discrimination and is never misled when Stage-1 `p_coding` is weak or prior-shifted (chicken/rice). Keep `cond_mode = "reduced"` (or `"regularize"`).

### 5.3 Architecture Scaling (`docs/tol-arch-v3.json`)

Pick **one** clean, well-proportioned architecture (still tiny at ~5.5M params — fits effortlessly on 96 GB H200s and keeps CPU inference fast):

| Parameter | v2 (`tol-arch-v2.json`) | v3 (`tol-arch-v3.json`) | Note |
|---|---:|---:|---|
| `hidden` | 96 | **192** | ~5.5M total params (vs 1.0M v2; still 20× smaller than Stage-1) |
| `dilations` | `[1..128]` (8 blk) | `[1,2,4,8,16,32,64,128,256]` (9 blk) | ~3 kb conv receptive field before pooling |
| `rnn_pool` / `tfm_pool` | 8 / 64 | 8 / 64 | Unchanged |
| `tfm_layers` / `nhead` | 2 / 4 | **4 / 6** | Deeper long-range exon–intron coupling |
| `tfm_pos_enc` | `false` (absent) | **`true`** | Sinusoidal PE before Transformer (gated by config key so v1/v2 ckpts stay 100% compatible) |
| `chunk` / `chunk_stride` | 32,768 / 24,576 | **32,768 / 24,576** *(65,536 only if Phase 0A shows >15–32 kb cliff)* | Avoid unnecessary memory/latency cost unless Phase 0A justifies 64 kb |
| `site_pos_weight` | 12.0 (hardcoded) | **4.0** (in ckpt config) | Exact binary calibration |
| `state_w` | `[1,1.5,2.5,1.5,2.5,1,2]` | **`[1,1,1,1,1,1,1]`** (in ckpt config) | Sampling balances classes; zero unweighting distortion |

### 5.4 Experimental Discipline on Training Data

1. **First run (`refiner_v3a`, 8-epoch screen then 30-epoch full train):** Train on the **exact existing 64-genome panel** (`refiner_v1_selection.tsv`) so gains from bugfixes + unified loss + capacity are cleanly isolated from data changes — zero new Stage-1 caching required!
2. **Optional second run (`refiner_v3b`, only if `v3a` still falls short on plants/vertebrates):** Fill genuine Tree-of-Life coverage gaps (not organism-specific overfitting):
   - Add Aves (entire vertebrate class currently missing from training; e.g. Passeriformes *Taeniopygia guttata*, different order from heldout Galliformes *Gallus gallus*), 2–3 additional monocot/eudicot plants (excluding *Oryza*), and improve `cache_stage1_panel.py` bulk contig selection so large chromosomes don't waste their 25 Mb budget on pericentromeric N/repeat blocks.

---

## 6. Phase 3: Conditional Stage-1 v3 Retrain

**Strict trigger:** Run Phase 3 **only if** (a) Phase 0A proves Stage-1 `p_coding` PR-AUC on chicken/rice is genuinely poor (`< 0.55`, not merely prior-shifted) **AND** (b) Phase 2 (`refiner_v3`, trained with Stage-1 dropout + 5.5M capacity) still misses the chicken (`0.80/0.55`) or rice (`0.86/0.65`) gates.

**Root cause in `src/omniphyl/model.py:446-448, 563-564`:**
- Under `aa_mode="gated"`, `coding_head_dna = nn.Linear(self.encoder.latent, 1)` reads **only** `z_dna` (a 4/5/6-mer FCGR bag-of-k-mers histogram with zero reading-frame, ORF, or repeat-complexity awareness), even though `x["dna_stats"]` (8-d repeat/CpG complexity) and `x["aa_extra"]` (30-d 6-frame ORF lengths & stop densities) are already computed for every window and do **not** depend on the gated AA 3-mer spectrum.

**Minimal, clean Stage-1 v3 change (zero taxonomy risk):**
1. Fix Bug **B14** (`src/omniphyl/encode.py:622`: adjacent tandem-repeat matching `pat[1:] == pat[:-1]`, gated by a `dna_stats_v2` flag in checkpoint `train_args` so v2 checkpoints replay bit-compatibly).
2. Feed `cat([z_dna, dna_stats, aa_extra])` into a small 2-layer MLP (`-> 128 -> GELU -> 1`) for `coding_frac` (and `boundary`/`offset`), keeping `z_tax` and `tax_neck` completely isolated so taxonomy profiling cannot regress.
3. Validate first on an **8-epoch 1-node ablation** (`slurm/vista/03b_ablate_stage1_gh.sbatch`) checking BOTH `eval_pilot` profiling gates (`species_M20`, `over_resolution_tau05 <= 0.08`, `host_recall >= 0.98`, `host_false_removal <= 0.005`, `community_l1 <= 0.10`) AND chicken/rice Stage-1 `p_coding` PR-AUC before launching a 30-epoch 4-node run (`~22 SUs`).

---

## 7. Implementation Checklist & Execution Sequence

| Step | Files | Local Test | Vista Check & Gate |
|---|---|---|---|
| **0A** | Create `scripts/diag_euk_tracks.py` + `tests/test_diag_euk_tracks.py` | `pytest tests/test_diag_euk_tracks.py` | Run on `chicken`, `rice`, `pvivax`, `agambiae`, `hsapiens` (`gh-dev`, ~15 min); apply §3.3 decision matrix |
| **0B** | Add `--score-margins` to `scripts/audit_prok_starts.py` + update `tests/test_audit_prok_starts.py` | `pytest tests/test_audit_prok_starts.py` | Run on `bsub`, `myco`, `mjan`, `t7` (~3 min) |
| **1A** | Fix B8, B10–B13, B15–B18 (`src/omniphyl/{model,annotate,cli,encode,refiner}.py`, `scripts/{eval_tol_suite,eval_refiner_panel}.py`, `configs/refiner_tol_panel.json`) | `pytest tests/` | Bundled ckpt loads end-to-end; short-contig pad exact; human 3-contig per-contig gating + chrM overlap; CDS-exon non-overlap; neutral nested-intron `ll_int`; canonical prok starts |
| **1B** | Fix B9 in `src/omniphyl/refiner.py` (unclamped site-logit blending, ckpt-driven `state_w`/`site_pos_weight`, clean up `int_span_cap`/`w_rbs` dead code) + universal `(pen_gene, w_site, state_scale)` sweep in `scripts/bench_viterbi_decoder.py` | `pytest tests/test_inference.py` | Sweep across all 9 panels; promote only if every canary holds or improves |
| **2A** | Fix B1–B7, B16 (`DistributedWeightedSampler`, CDS-stratified chunks, pad `-100`, `ST_RNA` only on intergenic, binary `y_site`, `pos_weight=4`, `STATE_W=1`, soft intergenic negatives, `_orf_start_loss`, exact-pair `_phase_loss`, `p_drop_s1=0.3`, warmup+cosine+clip, per-contig `gcode`) in `scripts/train_refiner.py` + `tests/test_refiner_train.py` | `pytest tests/test_refiner_train.py tests/test_inference.py` (CPU smoke + DDP sampler + v2/v3 ckpt round-trip) | — |
| **2B** | Add optional `tfm_pos_enc` in `src/omniphyl/refiner.py`; create `docs/tol-arch-v3.json`; update `slurm/vista/04_train_refiner_gh.sbatch` for `v3` | `pytest tests/` | Run 8-ep screen (`gh-dev`/short `gh`) on existing 64-genome panel; if strong, run 30-ep full train -> `omniphyl_tol_v3_bundled.pt` |
| **2C** | Run `05_eval_release.sbatch` -> `eval_report_v4/` | — | Check all held-out gates; decide whether optional `v3b` panel expansion or Phase 3 (Stage-1) is warranted |
| **3** | *(Conditional on §3.3 + 2C)* Edit `src/omniphyl/model.py` + `scripts/train_omniphyl.py` | `pytest tests/` | 8-ep `-N 1` ablation (`03b_ablate_stage1_gh.sbatch`), then 30-ep `-N 4` only if ablation wins on both coding PR-AUC and profiling gates |

---

## 8. Vista Reference (For Independent Agent)

- **Repo:** `$WORK/omniphyl` (local `/home/danielle/Documents/veg/omniphyl`, GitHub `d-callan/omniphyl`, `main`).
- **Python env:** `$WORK/envs/omniphyl-arm64/bin/python` — **always `module load gcc cuda python3` first** (`python3` symlinks to `/opt/apps/gcc14/cuda12/python3/3.11.8/bin/python3`; `pyrodigal` is installed).
- **Artifacts:** Stage-1 v2 `$SCRATCH/omniphyl-tol/runs/stage1_tol_v2/best.pt`; bundled v2 `$WORK/omniphyl-tol/artifacts/omniphyl_tol_v2_bundled.pt`; Stage-1 cache `$SCRATCH/omniphyl-tol/refiner_v2/stage1_cache/`; raw genomes `$SCRATCH/omniphyl-tol/cache/raw_genomes/{acc:0:7}/`; panel plan `$WORK/omniphyl-tol/artifacts/refiner_v1_selection.tsv`.
- **Partitions:** `gh-dev` (1 H200, ≤2h, 1 concurrent job/user), `gh` (multi-node H200), `gg` (whole-node Grace CPU, never pass `--mem`).
- **Safety:** Never overwrite `v2` checkpoints or `refiner_v2/` caches; keep v1/v2 checkpoint loading backward-compatible in `load_refiner`; keep all `pytest tests/` fast and CPU-only.
