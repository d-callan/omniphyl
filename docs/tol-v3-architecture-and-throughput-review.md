# Critical Review: Refiner v3 Architecture, Training Throughput, Inference Cost & Root-Cause Scope

**Date:** 2026-12-23  
**Status:** Draft for review and iteration (no cluster jobs or architecture locks implied)  
**Companion doc:** `docs/tol-v3-improvement-plan.md` (committed `9827d66`, 2026-12-21)

---

## Executive Summary

1. **Why the v3 screen took ~12 h for 1 epoch (and why it is mostly fixable software overhead, not just model size):**  
   Direct local profiling of `scripts/train_refiner.py` uncovered a severe performance bug (**B19**): `_peak_loss`, `_pair_loss_exact`, and `_orf_start_loss` loop in Python over every site/intron/gene in the batch, slicing `tl` (`[16, 8, 32768]`, 16.8 MB fp32) one boundary at a time. In PyTorch autograd, each slice spawns a separate backward node that allocates and accumulates a full 16.8 MB gradient buffer — **3.23 seconds/batch in `loss.backward()` alone on CPU** (and worse on GPU due to thousands of CUDA–CPU syncs). Vectorizing these three functions into batched index/gather ops cuts their combined backward time from **`3,229 ms` to `7.05 ms` (458× faster)** with mathematically identical gradients. A secondary bug runs validation over **20,096 chunks (30.3% of the dataset)** with `num_workers=0`, redundantly on every DDP rank.
2. **Model size is not a distribution problem, but compute/CPU latency is real:**  
   `v3` (`hidden=192, 9 dilations, 4 tfm layers`) is **5.07M params (20.3 MB fp32 / 10.1 MB fp16)** vs `v2`'s **1.00M params (4.0 MB fp32)**. Because Stage-1 v2 (`106.5M` params, ~426 MB fp32) is >95% of the bundled checkpoint, disk size barely changes (+16 MB fp32). However, `v3` requires **4.43× more MACs per chunk** (95% in the full-resolution dilated Conv1d blocks, *not* the Transformer), which makes **CPU refiner inference 2.4× slower** (`38.3 s/Mb` vs `16.0 s/Mb` on 14 threads).
3. **Downstream end-to-end runtime is dominated by Stage-1, not the Refiner:**  
   On CPU, Stage-1 (`msfcgr` width=128 at stride 100 = 10,000 windows/Mb) takes **~485 s/Mb** (`~11 s` encoding + `~474 s` forward) — **>90% of total wall-time** regardless of refiner size. On GPU (H200), Stage-1 neural forward drops to ~1 s/Mb, leaving CPU `FeatureEncoder` (`~11 s/Mb`) as the bottleneck while even `v3` refiner stays `<1 s/Mb`.
4. **Critical verdict on `hidden 96 → 192` + `tfm 2 → 4`:**  
   **Unproven.** `v2` (1.0M params) was crippled by confirmed training/loss bugs (**B1–B7**: 600× genome imbalance under DDP, broken val split, Gaussian site-target saturation, ±6 bp peak blind spot, no competing-start loss, no positional encoding) — yet *still* hit 0.980–0.987 raw nucF1 on *P. vivax*, yeast, *M. jannaschii*, T7, and Vaccinia. There is **zero empirical evidence** that 1.0M params is capacity-limited once B1–B7 are fixed, and **Phase 0A (`diag_euk_tracks.py`) has not even run yet** to separate Stage-1 vs refiner vs corpus bottlenecks on chicken and rice.
5. **Recommended path:** Keep things as simple as possible:
   - Fix **B19** (vectorized loss + sharded multi-worker val) first.
   - Run **Phase 0** (`06_phase0_diag.sbatch`, ~15–20 min) to get actual chicken/rice/prokaryote diagnostics.
   - Run a **10-min `gh-dev` throughput probe** to measure real H200 sec/epoch across `h=96`, `h=128`, `h=192`.
   - Screen **minimal `v2+fixes+PE` (`h=96`, 1.0–1.08M params)** *before* (or head-to-head against) any width/depth increase — only pay for more parameters if an apples-to-apples screen proves `h=96` hits a capacity ceiling.

---

## 1. Training Throughput: Why Epoch 1 Took ~12 h and Whether We Can Fix It

### 1.1 Measured Root Cause: Unvectorized Python-Looped Loss Functions (New Bug **B19**)

Earlier we attributed the 12-hour epoch timeout on job `1258842` primarily to `v3`'s 4.4× compute scaling and possible cache-step overlap. Direct benchmarking of `scripts/train_refiner.py` shows a far larger software bottleneck inside `refiner_loss` itself.

Three loss functions iterate in pure Python over every annotated boundary/intron/start in the batch and slice `tl` (`[B=16, 8, 32768]`, 16.8 MB fp32) one element at a time:
- `_peak_loss` (`scripts/train_refiner.py:782-803`): loops over `(y_site[b, ch] > 0.5).nonzero()` → calls `int()`, allocates `torch.tensor([tgt], device=tl.device)`, runs `F.cross_entropy(tl[b, ch, lo:hi][None], ...)` per site.
- `_pair_loss_exact` (`scripts/train_refiner.py:694-715`): loops over every intron `(d, a, plus)` → checks `valid[b, d] == 0 or valid[b, a] == 0` (2 CUDA–CPU syncs per intron) and appends scalar ops on `tl[b, don_ch, d]` and `tl[b, acc_ch, a]`.
- `_orf_start_loss` (`scripts/train_refiner.py:718-739`): loops over every competing-start gene → allocates `idx` and `tgt` tensors on device and calls `F.cross_entropy` per gene.

**Why this exploded in v3 compared to v2:**
- In **v2** (with **B1** broken), DDP ignored `--balance-genomes`, so ~90% of training chunks were pure-intergenic vertebrate/plant chunks containing **zero sites** (the loops barely executed), and `_orf_start_loss` did not exist.
- Fixing **B1** (CDS-stratified genome-balanced sampling) made 60–75% of every batch gene-dense CDS chunks (~50–150 sites/chunk → ~800–2,400 sites per batch of 16).
- In PyTorch autograd, each Python-looped slice on `tl` creates an independent `SelectBackward`/`SliceBackward` node whose backward allocates and zeros a **full `[16, 8, 32768]` (16.8 MB) gradient tensor** and accumulates into `tl.grad` serially (~1,900 × 16.8 MB ≈ **32 GB of gradient buffer traffic per batch** on top of thousands of CUDA–CPU synchronizations).

**Local benchmark (CPU, `B=16, L=32768`, 80 sites/chunk = 1,280 sites + 320 intron pairs + 320 competing starts — realistic mixed-kingdom CDS batch):**

| Loss Component | Current (Python loops) fwd / bwd | Vectorized (batched gather/index) fwd / bwd | Speedup (bwd) |
|---|---:|---:|---:|
| `L_state + L_site + L_phase` (already vectorized) | `17.8 ms` / `12.1 ms` | `17.8 ms` / `12.1 ms` | — |
| `_pair_loss_exact` (320 pairs) | `28.8 ms` / **`1,170.2 ms`** | `0.59 ms` / **`4.54 ms`** | **258×** |
| `_orf_start_loss` (320 genes) | `7.4 ms` / **`425.0 ms`** | `6.60 ms` / **`1.68 ms`** | **253×** |
| `_peak_loss` (1,280 sites) | `33.1 ms` / **`1,634.3 ms`** | `3.38 ms` / **`0.83 ms`** | **1,969×** |
| **Total of the 3 site losses** | `69.3 ms` / **`3,229.5 ms`** | `10.57 ms` / **`7.05 ms`** | **458×** |

On an H200 GPU, the relative gap is even larger because the unvectorized version forces ~3,000–5,000 CUDA–CPU synchronizations per batch while the GPU sits idle waiting on Python.

### 1.2 Secondary Throughput Bugs in `scripts/train_refiner.py`

1. **Validation DataLoader (`line 1280`):**
   - Uses `num_workers=0` (single-threaded CPU `build_refiner_inputs` for all **20,096 val chunks** = 1,256 batches).
   - Not sharded across DDP ranks: both nodes evaluate all 20,096 chunks redundantly every epoch.
   - Calls unvectorized `refiner_loss` + Python-looped `_peak_acc` (`22.3 ms/batch` on CPU) + `_start_compete_acc` (`6.7 ms/batch`) on every val batch.
2. **Oversized validation split (`20,096 / 66,230 = 30.3%` of all chunks):**
   - `_split_items` (`line 917-925`) holds out one whole contig `>= 10%` of genome bp per multi-contig genome. For genomes with 2–4 chromosomes in the 25 Mb slice, holding out one chromosome moves **30–50%** of that genome's bp out of training and into validation, both wasting training data and inflating per-epoch val time.
3. **DataLoader & GPU feeding:**
   - `pin_memory=True` and `persistent_workers=True` are not set; `num_workers=4` on a 72-core Grace node leaves I/O headroom on the table (`num_workers=8` is safe and cheap).
   - `batch_size=16` on a 96 GB H200 uses only a small fraction of VRAM; `batch_size=32` (or `torch.compile`) can be tested once B19 is fixed.

### 1.3 Expected Training Time on 2× GH200 *After* Fixing B19

All MAC counts below are exact analytical counts per 32,768-bp chunk (`1 GMAC = 2 GFLOPs`). Forward+backward is ~3× forward FLOPs. One epoch of 46,134 train chunks across 2× GH200 = **23,067 chunks/GPU**.

| Candidate Arch | MACs / 32 kb chunk | Rel. to v2 | Where MACs live (Conv / BiGRU / Tfm) | Pure GPU Compute / ep (2× H200 @ conservative 15% MFU ≈ 150 TFLOP/s bf16) | Est. Wall / ep (incl. val + DataLoader) | Est. 8-ep Screen / 30-ep Full (2× GH200) |
|---|---:|---:|---|---:|---:|---:|
| **v2** (`h=96, 8d [1..128], 2t`) | `20.67 GMAC` | `1.00×` | 93.5% / 2.6% / 1.0% | ~19 s | **~1–2 min** | ~10–15 min / ~0.5–1.0 h (~2 SUs) |
| **v2+d256+PE** (`h=96, 9d [1..256], 2t, PE`) | `23.09 GMAC` | `1.12×` | 94.2% / 2.3% / 0.9% | ~21 s | **~1–2.5 min** | ~10–20 min / ~0.6–1.2 h (~2.5 SUs) |
| **mid-2t** (`h=128, 9d, 2t, PE`) | `40.73 GMAC` | `1.97×` | 94.9% / 2.3% / 0.8% | ~38 s | **~2–4 min** | ~15–30 min / ~1–2 h (~3–4 SUs) |
| **mid-3t** (`h=128, 9d, 3t, PE`) | `40.90 GMAC` | `1.98×` | 94.5% / 2.3% / 1.2% | ~38 s | **~2–4 min** | ~15–30 min / ~1–2 h (~3–4 SUs) |
| **v3** (`h=192, 9d, 4t, PE`) | `91.60 GMAC` | `4.43×` | 95.0% / 2.3% / 1.4% | ~85 s | **~4–8 min** | ~35–60 min / ~2–4 h (~5–8 SUs) |

**Key structural observation:** **93.5–95.0% of refiner compute is in the full-resolution (`L=32,768`) dilated Conv1d residual blocks (`O(L · hidden²)`).** The Transformer (`L/64 = 512` tokens) is only **1.0–1.4%** of total FLOPs, and the BiGRU (`L/8 = 4,096` steps) is only **2.3–2.6%** (though BiGRU is sequential so it has higher latency-per-FLOP on GPU than Conv1d).

*~~Verification required~~* **VERIFIED 2026-12-23** — post-B19 probe `scripts/probe_refiner_throughput.py` on GH200 (job `1263933`, gh-dev). Full training step (fwd + vectorized `refiner_loss` + bwd + clip + AdamW, bf16) on synthetic CDS-dense batches at production geometry, per-step mean over 40 timed steps:

| Config | bs 16 ms/step (chunks/s, VRAM) | bs 32 ms/step (chunks/s, VRAM) | Pure-compute epoch, bs 32, 2× GH200 | 30-epoch full run, GPU compute only |
|---|---:|---:|---:|---:|
| **v2** (`h=96`, 1.0M params) | 110 ms (145 c/s, 8.6 GB) | 168 ms (191 c/s, 17.0 GB) | **~4 min** | ~2 h |
| **mid-2t** (`h=128`, 1.89M) | 137 ms (117 c/s, 12.4 GB) | 217 ms (147 c/s, 24.7 GB) | **~5 min** | ~2.5 h |
| **v3** (`h=192`, 5.07M) | 236 ms (68 c/s, 18.7 GB) | 363 ms (88 c/s, 37.2 GB) | **~9 min** | ~4.4 h |

**Measured takeaways:**
1. **Compute is no longer the bottleneck for any candidate.** Even v3 at bs 32 needs only ~9 min/epoch of GPU compute on 2 nodes — the analytical 15%-MFU estimates (~85 s/epoch pure compute) were too optimistic about MFU but the conclusion is unchanged: at these speeds the architecture screen is cheap and even v3's 30-epoch full run is a few hours, not days.
2. **bs 32 beats bs 16 everywhere** (chunks/s +32%, +26%, +30% for v2/mid/v3) and v3/bs32 uses only 37 GB of 120 GB — there is headroom for bs 48–64 if wanted, though larger batches change optimization dynamics and are not needed for throughput reasons.
3. **The 12-h/epoch timeout on job `1258842` was therefore ~98% software overhead, not v3 compute.** B19's Python-loop losses (autograd-node blowup + CUDA syncs) plus the unsharded `num_workers=0` validation pass are consistent with that gap; the real-data 1-epoch smoke (next step) will confirm how much remains in the data pipeline.
4. **Caveat:** the probe uses synthetic inputs with fixed CDS-dense annotation density and measures no DataLoader/DDP/cache-IO cost. Real epoch wall time = compute (measured here) + pipeline overhead (unmeasured) — the gh-dev 1-epoch smoke quantifies the overhead before the screen decision.

**Real-data smoke VALIDATION 2026-12-23** (job `1264204`, gh-dev, v3/bs32, `EPOCHS=1`):
- **Total job wall 9:48** including cache-skip, data pipeline build, full epoch 1 training AND the sharded validation pass — matching the probe's ~9 min/epoch pure-compute prediction. **Pipeline overhead is effectively nil post-B19**; the 12-h timeout is fully explained by the fixed software bugs.
- **Holdout cap validated in production: 59,986 train / 6,162 val chunks** (previously 46,134 / 20,096) — the 20%-bp whole-contig cap recovered ~13.9k train chunks and shrank the redundant val pass 3.3×.
- **Epoch-1 val metrics: nucF1 0.752, peakAcc 0.970, compAcc 0.830** (sel 0.791) — already strong after one epoch; DDP-sharded validation with unequal rank shards completed without hangs, and cross-rank metric aggregation produced identical selection metrics on both ranks.

---

## 2. Anticipated Refiner Model Size & Checkpoint Footprint

Exact parameter counts measured directly from `OmniPhylRefiner` (`src/omniphyl/refiner.py`):

| Candidate Arch | Total Params | Breakdown (Stem / Conv Blks / BiGRU / Tfm / Heads) | Refiner Ckpt (fp32 / fp16) | Bundled w/ Stage-1 v2 (106.5M, inference-exported via `export_inference_ckpt.py`) fp32 / fp16 |
|---|---:|---|---:|---:|
| **v1** (`h=96, 6d, 0t`) | `0.62M` | 15k / 0.47M / 0.13M / 0 / 3k | 2.5 MB / 1.2 MB | ~429 MB / ~214 MB |
| **v2** (`h=96, 8d, 2t`) | **`1.00M`** | 15k / 0.63M / 0.13M / 0.22M / 3.6k | **4.0 MB / 2.0 MB** | ~430 MB / ~215 MB |
| **v2+d256+PE** (`h=96, 9d, 2t, PE`) | **`1.08M`** | 15k / 0.71M / 0.13M / 0.22M / 3.6k | **4.3 MB / 2.2 MB** | ~430 MB / ~215 MB |
| **mid-2t** (`h=128, 9d, 2t, PE`) | **`1.89M`** | 20k / 1.23M / 0.23M / 0.40M / 4.8k | **7.5 MB / 3.8 MB** | ~434 MB / ~217 MB |
| **mid-3t** (`h=128, 9d, 3t, PE`) | **`2.09M`** | 20k / 1.23M / 0.23M / 0.59M / 4.8k | **8.3 MB / 4.2 MB** | ~434 MB / ~217 MB |
| **v3** (`h=192, 9d, 4t, PE`) | **`5.07M`** | 30k / 2.74M / 0.52M / 1.78M / 7.1k | **20.3 MB / 10.1 MB** | ~446 MB / ~223 MB |

*(Note: `docs/tol-v3-improvement-plan.md` estimated ~5.5M; actual exact count is **5.07M**. The 81.4 MB size observed on `refiner_tol_v3screen.resume.pt` is `model (20 MB) + AdamW 2 moments (40 MB) + best_sd (20 MB)`.)*

**Takeaway on size:** Checkpoint/download size is **not** a constraint on refiner scaling. Stage-1 v2 (`106.5M` params ≈ 426 MB fp32 / 213 MB fp16 after stripping optimizer state) accounts for **95–99%** of the release artifact. Even `v3` adds only +16 MB fp32 (+8 MB fp16).

---

## 3. Downstream Inference Runtime Estimates (End-to-End Pipeline)

All CPU measurements below were timed directly on this local Linux workstation (14 PyTorch CPU threads, fp32, PyTorch 2.14) using the production inference functions (`FeatureEncoder.encode_batch`, `OmniPhyl`, `build_refiner_inputs`, `OmniPhylRefiner`, `decode_with_refiner`):
- Stage-1 defaults: `window=500, stride=100` → **10,000 windows/Mb**.
- Refiner defaults: `chunk=32,768, stride=24,576` → **40.69 chunks/Mb**, `batch_size=8`.

### 3.1 Per-Stage Speed Breakdown (`seconds per Mb`)

| Pipeline Stage | CPU (measured, 14 threads, fp32) | H200 GPU (extrapolated*) | T4 / L4 Mid-Range GPU (extrapolated*) |
|---|---:|---:|---:|
| **Stage-1 `FeatureEncoder`** (CPU Python/NumPy) | `11.0 s/Mb` | `~11.0 s/Mb` *(CPU-bound unless multiproc)* | `~11.0 s/Mb` |
| **Stage-1 `OmniPhyl` forward** (`msfcgr`, `width=128`, 10k win/Mb) | **`~474 s/Mb`** *(7.9 min/Mb!)* | `~1.0 s/Mb` *(~10k win/s)* | `~5–10 s/Mb` |
| **Refiner `build_refiner_inputs`** (CPU) | `0.25 s/Mb` | `0.25 s/Mb` | `0.25 s/Mb` |
| **Refiner forward — `v2` (`h=96, 8d, 2t`)** | `16.0 s/Mb` (`392 ms/chunk`) | `~0.1–0.3 s/Mb` | `~0.2–0.5 s/Mb` |
| **Refiner forward — `v2+d256+PE` (`h=96, 9d, 2t`)** | `~14–18 s/Mb` | `~0.1–0.3 s/Mb` | `~0.2–0.6 s/Mb` |
| **Refiner forward — `mid` (`h=128, 9d, 2–3t`)** | `20.8 s/Mb` (`511 ms/chunk`) | `~0.2–0.5 s/Mb` | `~0.4–1.0 s/Mb` |
| **Refiner forward — `v3` (`h=192, 9d, 4t`)** | **`38.3 s/Mb`** (`941 ms/chunk`) | `~0.3–1.0 s/Mb` | `~0.8–2.0 s/Mb` |
| **Viterbi decoder** (`decode_with_refiner`, CPU) | `~0.4–2.0 s/Mb` *(sparse→dense)* | `~0.4–2.0 s/Mb` | `~0.4–2.0 s/Mb` |

*\*GPU numbers extrapolate Stage-1 from Vista's observed ~10k win/s H200 rate (`docs/tol-corpus-vista-plan.md:199`) and Refiner from exact GMACs at conservative 15% MFU + host/Python overhead. Note also that Vista cache jobs took ~10–15 min for 28 Mb Anopheles (~20–30 s/Mb including taxonomy pooling & disk I/O), confirming Stage-1 CPU encoding + sub-batching dominates GPU runs.*

### 3.2 Extrapolated End-to-End Wall Time for Representative Workloads

| Workload | Size | CPU End-to-End (`v2` → `v3` refiner) | CPU Refiner-Only (`v2` / `mid` / `v3`) | H200 GPU End-to-End (`v2` → `v3` refiner) |
|---|---:|---:|---:|---:|
| **Bacterial genome** (*B. subtilis*) | `4.2 Mb` | `35.1 min` → `36.7 min` (**+4.5%**) | `1.1 min` / `1.5 min` / `2.7 min` | `~55 s` → `~58 s` |
| **Protozoan / fungal genome** (*P. falciparum*) | `23 Mb` | `3.2 h` → `3.35 h` (**+4.5%**) | `6.1 min` / `8.0 min` / `14.7 min` | `~5.0 min` → `~5.3 min` |
| **Vertebrate / plant chromosome** (chicken/rice) | `24 Mb` | `3.35 h` → `3.50 h` (**+4.5%**) | `6.4 min` / `8.3 min` / `15.3 min` | `~5.2 min` → `~5.5 min` |
| **Metagenome assembly** (medium) | `100 Mb` | `14.0 h` → `14.6 h` (**+4.5%**) | `26.7 min` / `34.7 min` / `63.8 min` | `~22 min` → `~23 min` |
| **Whole mammalian genome** (GRCh38) | `3.1 Gb` | ~18 days (not CPU-viable) | `13.8 h` / `17.9 h` / `33.0 h` | `~11–12 h` (1 GPU; ~1.5 h on 8 GPUs) |

**Two important conclusions from Table 3.2:**
1. **End-to-end, `v3` refiner adds <5% wall-time** on both CPU and GPU *today*, because Stage-1 is the elephant in the room (`~485 s/Mb` on CPU; `~11+ s/Mb` CPU-encoding on GPU).
2. **However, refiner CPU cost matters in two real scenarios:** (a) rapid cached-track decoder/eval iteration on CPU (`15.3 min` vs `6.4 min` per 24 Mb chr), and (b) if we later speed up Stage-1 inference (e.g., larger stride `200–250` or faster encoder), where a 2.4× heavier refiner would become visible. That argues for **not** paying `h=192` unless it earns its keep in accuracy.

---

## 4. Critical Assessment: Do These Changes Solve Real Systematic Errors?

Below is a blunt audit of every proposed change against the actual observed held-out failures (`docs/tol-v3-improvement-plan.md` §1):

- **Failure Group 1 — Prokaryotic & viral exact starts** (`bsub` exonF1 `0.739` vs `0.85` target; `myco` `0.739` vs `0.85`; `mjan` `0.806` vs `0.85`; `t7` `0.685` vs `0.75`). Raw nucF1 is **already 0.968–0.987**!
- **Failure Group 2 — Large-eukaryote coding, introns & intergenic FPs** (`chicken` nuc `0.794` / exon `0.555` vs `0.80/0.55`; `rice` nuc `0.729` / exon `0.555` vs `0.86/0.65`, 513 extra genes, 1,188 `int_sc_neg` missed introns). Stage-1 raw `p_coding` nucF1 is only **`0.194` (chicken)** and **`0.322` (rice)**, while Refiner v2 raw nucF1 is `0.730` and `0.710`.
- **Failure Group 3 — Yeast exonF1** (`0.810` vs `0.82` target, -0.01 short; intron recall `13/33`, raw nucF1 already `0.985`).

### 4.1 Component-by-Component Verdict

| Change | Solves a Proven Systematic Error? | Complexity / Risk | Verdict |
|---|---|---|---|
| **Phase 1 infra/decoder fixes (B8–B13, B15–B18)** (bundled ckpt load, `clade_max_intron`, canonical prok starts `ATG/GTG/TTG`, exon-level nonoverlap, raw site-logit blending, organelle decode, human 3-contig eval) | **YES — directly proven.** E.g., B12 removes ~2.5× spurious prok start codons (`ATA/ATT/CTG`); B8 stops truncating >5 kb introns in prod; B9 eliminates `eps_site=1e-3` saturation collapse. | Low (already implemented, pure bugfixes) | **KEEP** |
| **B1–B7, B16 training pipeline fixes** (DDP genome-balanced CDS-stratified sampling, valid-span holdout, pad `-100`, `ST_RNA` non-overwrite, per-contig `gcode`, LR schedule + grad clip + epoch RNG) | **YES — directly proven.** v2 refiner ran ~600× imbalanced under DDP (starving prokaryotes/viruses while 90% of chunks were intergenic euk DNA) and dropped single-contig species from training. | Low (pure bugfixes, simpler & cleaner than v2) | **KEEP** |
| **B4 exact intron-pair loss + B5 binary site targets (`pos_weight=4`, `STATE_W=1`, soft intergenic `0.15`) + `_orf_start_loss`** | **YES — directly mechanistic & universal.** Directly targets (a) >5 kb intron supervision, (b) site saturation & `STATE_W=2.5` intron distortion, (c) intergenic TE false positives (rice `extra=513`), and (d) the 85–93% of prok start errors >6 bp from true start (`audit_prok_starts.py`, `z=22.74` for SD). | Low–Medium (**must fix B19 vectorization!**) | **KEEP (after B19 fix)** |
| **Stage-1 dropout (`p_drop_s1 = 0.30`)** | **Plausible, low-cost hedge.** Prevents refiner from trusting prior-shifted/noisy Stage-1 `p_coding` on large eukaryotes. | Very low (4 lines, train-only) | **KEEP** |
| **`tfm_pos_enc = True`** (sinusoidal PE before Transformer) | **YES — architectural bugfix.** Without PE, Transformer self-attention is permutation-invariant and cannot tell 5'→3' exon order across a 32 kb chunk. | **Zero** params, ~0% compute | **KEEP** |
| **9th dilation block `d=256`** (`[1..256]` vs `[1..128]`) | **Plausible, modest gain.** Extends pre-pooling conv RF from ~1.5 kb to ~3.0 kb. | Very low (+80k params, +12% MACs) | **OPTIONAL / LOW-RISK** |
| **`hidden 96 → 192`, `tfm_layers 2 → 4`, `nhead 4 → 6`** (5.1× params, 4.4× MACs) | **UNPROVEN.** Zero evidence that `h=96` (1.0M) is capacity-limited once B1–B7 are fixed. Confounds bugfix gains with 4.4× compute scaling. | **High** (2.4× slower CPU refiner, 4.4× training FLOPs, harder to iterate) | **DEFER — TEST `h=96` FIRST (or A/B screen)** |

### 4.2 Simplification Check: Are Any New Training Pieces Over-Complicated?

Worth scrutinizing two items in `scripts/train_refiner.py` to keep the codebase as simple as possible:
1. **`_peak_loss` vs `_orf_start_loss`:** `_peak_loss(half=6)` sharpens *all 8* site channels (starts, stops, donors, acceptors) to exact 1-bp precision; `_orf_start_loss` specifically ranks in-frame competing start codons up to `±150 bp` (stopping at in-frame stops / splice donors). They are complementary, both universal across all domains, and once vectorized each is ~12 lines of code. Keeping both is justified.
2. **Validation split (`_split_items`):** Currently produces 20,096 val chunks (30.3% of dataset!) because multi-contig genomes hold out an entire contig `>= 10%` bp. Using the **same contiguous 10% span holdout (with 1-chunk buffer)** for large-contig genomes where the smallest `>=10%` contig exceeds 20% of the genome's bp keeps val at a clean ~10% (~6,500 chunks) and returns ~13,500 chunks to training!

### 4.3 Phase 0 Measured Results (v2 artifacts, `docs/phase0/`, job 1263931)

Both diagnostics ran against the existing v2 bundle. Raw JSONs: `docs/phase0/diag_euk_tracks.json`, `docs/phase0/audit_prok_margins.json`.

**0A — Eukaryotic track forensics** (`diag_euk_tracks.py`):

| Panel | Stage-1 `p_coding` PR-AUC | coding bp frac | decoded nucF1 | decoded exonF1 | zero-S1 decoded nucF1 | Δ nucF1 |
|---|---:|---:|---:|---:|---:|---:|
| chicken | 0.214 | 3.6% | 0.794 | 0.55 | 0.488 | **−0.306** |
| rice | 0.266 | 9.3% | 0.730 | 0.55 | 0.605 | −0.125 |
| pvivax (control) | 0.906 | 50.6% | 0.990 | 0.78 | 0.979 | −0.010 |
| agambiae | 0.432 | 7.9% | 0.869 | 0.64 | 0.853 | −0.016 |
| hsapiens chr22 | 0.141 | 1.5% | 0.740 | 0.45 | 0.236 | **−0.504** |

Applying the §3.3 decision matrix:

- **Stage-1 PR-AUC on chicken/rice is < 0.55 (0.21 / 0.27)** — and it is *not* prior shift: PR-AUC is threshold-independent. Human chr22 (0.14) is worst. **Stage-1 is genuinely weak on large-euk exons** — consistent with 50 bp bin dilution of ~120 bp exons (§5.1).
- **The zero-S1 probe makes this load-bearing:** on human/chicken the refiner leans heavily on Stage-1 tracks (removing them collapses human decoded nucF1 0.740 → 0.236). On compact genomes (pvivax, agambiae) the refiner mostly ignores them. So weak Stage-1 signal is the *ceiling* on large euks — and the `p_drop_s1` training hedge is validated as correct.
- **Decision per matrix:** still run Phase 2 (refiner v3) first; trigger Stage-1 work **only if v3 still misses chicken/rice gates**. When triggered, prefer the cheap **frozen-backbone coding-head recalibration (~1–2 SUs)** before any full Stage-1 retrain (~22 SUs).
- **Intron "misses" are substantially an evaluation artifact:** the dominant intron-miss classes are `alt_splice_shared_donor`/`alt_splice_shared_acceptor` — the model fires the canonical junction correctly but is penalized for not firing alternative-isoform junctions it was never trained on (`canonical_isoform_only=True`). `whole_gene_missed` introns (human ~4.7k, chicken ~2.7k) are the real failure signal. Eval reporting should separate alt-splice junctions from canonical ones before drawing conclusions from intron-recall numbers.

**0B — Prokaryotic start-margin audit** (`audit_prok_starts.py --score-margins`):

| Genome | shifted-start genes | SD sign-test z | pos-control canon-SD frac | decoy canon-SD frac |
|---|---:|---:|---:|---:|
| bsub | 924 | **+22.8** | 0.693 | 0.068 |
| myco | 117 | −0.83 (ns) | 0.110 | 0.034 |
| mjan | 263 | **+7.3** | 0.245 | 0.110 |
| t7 | 6 | +2.24 (small n) | 1.000 | 0.111 |

- **15–18% of predicted starts are shifted** from reference; where SD motifs matter (bsub, mjan), reference starts carry far stronger canonical SD motifs than the model's shifted picks — the shifts are genuine model errors, not annotation noise. myco shows no signal either way (mycoplasma barely uses canonical SD: 11% even in positive control), so its start errors need a different explanation.
- When the model disagrees with reference, its own margins overwhelmingly prefer its (wrong) shifted choice — confident-but-wrong, consistent with **B12** (`ATA/ATT/ATC/CTG` flooding the candidate set with ~2.5× spurious starts) corrupting start competition. B12 is a zero-retrain decoder fix.
- Prodigal cross-check: omni-only-wrong and prodigal-only-wrong counts are similar magnitude, and `ref_outlier` cases (both disagree with ref) confirm reference starts aren't gold either — but the SD sign test shows the *direction* of omni's errors is real.

**Net Phase 0 verdict:** prokaryotic start errors → fix in decoder/training (B12, `_orf_start_loss`); large-euk gaps → Stage-1 signal is genuinely weak, refiner v3 first, frozen-head recalibration as the cheap fallback. No Phase 0 result contradicts the Phase 1 + Phase 2 plan; all gates point to proceeding.

---

## 5. Should We Change Stage-1 Architecture or Training Corpora Instead (or Also)?

Fixing the refiner is only the right lever if the error actually lives in the refiner. Here is an honest look at **Stage-1** and **both training corpora**:

### 5.1 Stage-1 Base Architecture (`src/omniphyl/model.py`, `encode.py`)

There are **two real, verified flaws** in Stage-1 v2's coding track — plus one inherent resolution limit:
1. **Blind `coding_head_dna` (`src/omniphyl/model.py:447, 564`):** Under `aa_mode="gated"`, `coding_head_dna = nn.Linear(encoder.latent, 1)` predicts `p_coding` from **`z_dna` alone** (4/5/6-mer FCGR bag-of-k-mers — zero ORF, reading-frame, stop-density, or repeat-complexity awareness), even though `aa_extra` (30-d 6-frame ORF lengths & stop densities) and `dna_stats` (8-d complexity) are *already computed* on every window and do not depend on the gated AA 3-mer spectrum.
2. **Broken `dna_stats_encode` tandem-repeat features (B14, `src/omniphyl/encode.py:622`):** `pat == pat[0][None, :]` compares every 2/3-mer to position 0 instead of adjacent k-mers (`pat[1:] == pat[:-1]`), blinding Stage-1 to microsatellite repeats anywhere after base 0.
3. **Inherent 500 bp window dilution:** Median vertebrate/plant internal exon length is ~120–150 bp (<30% of a 500 bp window). Stage-1 can *never* localize splice boundaries or 120 bp exons cleanly at 50 bp bins — base-resolution refinement is architecturally necessary regardless of Stage-1 quality.

**How to decide whether Stage-1 needs work (don't guess — measure with Phase 0A!):**
- Run `06_phase0_diag.sbatch` (`scripts/diag_euk_tracks.py`, ~15 min on `gh-dev`). It measures Stage-1 `p_coding` **PR-AUC** (threshold-independent!) and runs a **zero-Stage-1 refiner probe** (`zero_s1=True`).
- **If Stage-1 PR-AUC on chicken/rice ≥ 0.70:** Stage-1 *already has the signal*; its awful `0.19`/`0.32` F1@0.5 is purely the **60%-coding training prior vs 2%-coding genome prior** (`configs/tol_v1_corpus.json`: `euk_stratified` 35/25/20/20). **Do NOT retrain Stage-1** — Refiner v3 (with `p_drop_s1` and calibrated loss) handles a monotonic prior shift trivially.
- **If Stage-1 PR-AUC on chicken/rice < 0.55–0.60** *and* Refiner v3 (even with `p_drop_s1=0.30`) still misses chicken/rice gates:
  - **Simplest Stage-1 fix (worth considering *before* a 22-SU full retrain!):** **Frozen-backbone coding-head recalibration.** Keep the Stage-1 encoder + all taxonomy heads 100% frozen (zero risk to validated taxonomy profiling gates!), and train *only* a tiny 2-layer MLP `cat([z_dna, dna_stats, aa_extra]) -> 128 -> coding_frac / boundary` on `corpus_v1` (or an adjusted euk prior). That takes ~1–2 SUs instead of ~22 SUs and guarantees bit-identical taxonomy profiling.
  - Only do a full Stage-1 v3 retrain (~22 SUs) if frozen `z_dna` + `aa_extra` + `dna_stats` still lacks signal or if taxonomy itself needs changes.

### 5.2 Training Corpora: Stage-1 (`corpus_v1`) vs Stage-2 (`refiner_tol_panel.json`)

| Corpus | What Works Well | Concrete Gaps / Risks Identified | When to Touch |
|---|---|---|---|
| **Stage-1 `corpus_v1`** (`configs/tol_v1_corpus.json`, ~8.4M windows) | Broad ToL taxonomy coverage, GTDB + RefSeq + VEuPathDB + MAGs, screened & audited. | `euk_stratified` 35/25/20/20 gives a **60% coding-containing prior** on eukaryotes whose real chromosomes are 1.5–4% coding → severe raw `p_coding` calibration shift at `t=0.5`. | Only if Phase 0A proves PR-AUC is poor (calibration shift alone does **not** require rebuilding `corpus_v1`). |
| **Stage-2 Refiner Panel** (`configs/refiner_tol_panel.json`, 63 train / 15 heldout) | Covers all 9 clade strata, organelles, non-standard genetic codes (4, 6, 12, 25), clean benchmark exclusions. | 1. **Zero Aves (birds)** in `vertebrate_other` train (only fish/frog/lizard), while held-out is *Gallus gallus*.<br>2. **Only 2 monocots** (*Brachypodium*, *Zea mays*) in plants, while held-out is *Oryza sativa*.<br>3. `cache_stage1_panel.py` bulk `max_bp=25 Mb` takes contigs in **FASTA order**, not gene-stratified windows — large plant/vertebrate chromosomes can spend much of their 25 Mb budget on repeat/pericentromeric blocks.<br>4. `_split_items` currently pushes **30.3%** of chunks into val instead of ~10%. | **Keep panel fixed for the first clean screen (`v3a`)** to isolate bugfix/loss gains cleanly. If `v3a` still misses chicken or rice, expand panel (`v3b`: add 1–2 Aves e.g. *Taeniopygia guttata*, 2–3 diverse plants, gene-aware bulk slicing). |

---

## 6. Recommended Action Plan (Simplest, Cheapest, Evidence-Gated)

Steps 0–2 are **complete** (see §1.3 and §4.3 for measured results). What remains, in order:

1. ~~Step 0 — Phase 0 diagnostics~~ **DONE** — analysis in §4.3. Verdict: Stage-1 genuinely weak on large euks; prokaryotic start errors are real and SD-confirmed; all gates point to proceeding with Phase 1 + Phase 2.
2. ~~Step 1 — B19 vectorization~~ **DONE** (commit `420882c`, 93/93 tests pass).
3. ~~Step 2 — throughput probe + real-data smoke~~ **DONE** — v3 bs32 measured 9:48/epoch end-to-end on real data; compute is not the bottleneck.
4. **Step 3 — Phase 1 zero-retrain decoder fixes first (local, ~2–4 h work, 0 SUs):** Phase 0 §4.3-0B strengthens the case for doing these *before* the screen, so the screen's eval numbers already reflect them:
   - **B12** — restrict `GCODE_STARTS[11]`/`[4]` to `ATG/GTG/TTG` (removes ~2.5× spurious candidates; SD sign test proves shifted starts are real model errors).
   - **B9** — unclamped site-logit blending (`eps_site` saturation collapse), `p_int` unweighting calibration, move `STATE_W`/`SITE_POS_WEIGHT` into checkpoint config.
   - **B8, B11, B13, B15–B18** — pure infra/decoder bugfixes already specified in the improvement plan.
   - Re-run `eval_refiner_panel` on the **existing v2 bundle** with fixes applied: any improvement is a free, zero-training-cost gain and re-baselines the screen comparison.
5. **Step 4 — Clean 8-epoch screen (`h=96` first, ~15–20 min on 2× GH200, ~0.5–1 SU):**
   - Train **`v3_minimal` (`hidden=96, dilations=[1..256], tfm_layers=2, nhead=4, tfm_pos_enc=True` — 1.08M params)** with all Phase 2A bugfixes + unified losses on the existing 63-genome panel.
   - Evaluate with `05_eval_release.sbatch` across all 16 held-out units.
   - **Decision gate (updated with Phase 0 knowledge):**
     - If `v3_minimal` clears (or nearly clears) prokaryotic + eukaryotic gates → run 30-epoch full train at `h=96` (or one cheap 8-ep `h=128` comparison). Only touch `h=192` if `h=128` shows a monotonic capacity curve still climbing on held-out exonF1.
     - If prokaryotes fixed but **chicken/rice still lag** — now expected to be the likely outcome, since Phase 0 proved Stage-1 PR-AUC is genuinely weak (0.21/0.27) rather than prior-shifted → go straight to **frozen-backbone Stage-1 coding-head recalibration (~1–2 SUs)**; skip panel expansion unless exonF1 gaps localize to clade-specific (Aves/monocot) rather than signal-strength effects.
     - Full Stage-1 v3 retrain (~22 SUs) only if the frozen head demonstrably lacks signal.

---

## 7. Open Decisions for Review

1. ~~**Throughput fix (B19)**~~ **RESOLVED** — implemented, tested (93/93), measured at 9:48/epoch end-to-end on real data.
2. **Default refiner architecture for the next screen:** still open — `h=96` first (clean bugfix isolation) vs cheap side-by-side 8-epoch `h=96`/`h=128` screen (now genuinely cheap at ~10 min/epoch per config). **Phase 1 decoder fixes (Step 3) should land first either way.**
3. **Discard `refiner_tol_v3screen.resume.pt`?** That 1-epoch checkpoint is at `h=192` and cost 12 hours only because of B19; once B19 is fixed, 1 fresh epoch takes minutes, so there is no sunk-cost reason to stay locked to `h=192`.
4. **Stage-1 CPU speed:** Is end-user CPU annotation speed (`~8 min/Mb` today, >90% Stage-1) a near-term priority, or is GPU / cluster annotation the primary target for now?
