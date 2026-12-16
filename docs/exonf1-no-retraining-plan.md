# Zero-Retraining Plan: Improving Exon-Level Accuracy (`exonF1`) via Inference, Decoder, and Evaluation Fixes

**Status:** Ready for autonomous agent execution (zero model retraining; Stage-1 `OmniPhyl` and Stage-2 `OmniPhylRefiner` weights remain untouched and bit-compatible).  
**Target codebase:** `/home/danielle/Documents/veg/omniphyl` (`src/omniphyl/`, `scripts/`, `tests/`)  
**Validation mode:** Fast decode-only iteration against cached Stage-1 `.res.pkl` files (produced by `scripts/cache_stage1_panel.py` / `OMNIPHYL_DUMP_RES=1`), plus unit tests in `tests/test_inference.py` and `tests/test_tol_arch.py`.

---

## 0. Scope, Invariants, and Ground Rules

1. **No retraining:** Do **not** modify model architectures, checkpoint tensor shapes, or training losses/labels in `scripts/train_omniphyl.py` or `scripts/train_refiner.py`.
2. **Separate confirmed bugs from calibrated decoder hypotheses:**
   - **Tier 1 (Confirmed bugs / parity gaps):** Fix unconditionally with targeted unit tests.
   - **Tier 2 (Calibrated decoder improvements):** Implement cleanly behind module constants or CLI/function defaults, and **gate every change on held-out / train-panel decode ablations** using cached `.res.pkl` files so no change trades precision (`sp`) for false positives or causes runtime blowups.
   - **Tier 3 (Canonical vs. multi-isoform & overlap support):** Implement optional/controlled support with both canonical-only and all-isoform reporting so precision is explicitly tracked.
3. **Follow repo code conventions:**
   - Avoid brittle clade-specific `if/else` forks where unified probabilistic/structural logic works.
   - Document non-obvious thresholds and biological constants inline.
   - Preserve `decode_with_refiner(...)` gene dict schema (`start`, `end`, `strand`, `frame`, `introns`, `n_hint_introns`, `domains`, `score`, `body`, `strand_share`) so `annotate._write_outputs` and downstream callers continue to work.
   - Check `/home/danielle/Documents/veg/omniphyl` Python environment (e.g., `/home/danielle/miniconda3/envs/omniphyl/bin/python` locally, or `$ENV/bin/python` on TACC Vista with `LD_LIBRARY_PATH` if needed).

---

## 1. Tier 1 — Confirmed Bugs & Evaluator Parity Fixes (Implement First)

### 1.1 Fix Evaluator Parity in `scripts/eval_refiner_panel.py` and `scripts/eval_errors.py`
**Problem:**
- In `scripts/eval_refiner_panel.py:199-212`:
  1. `gcode = pkl.get("gcode", 1)` ignores per-contig `getattr(res, "gcode", None)`.
  2. `decode_with_refiner(..., stops=STOPS, ...)` hardcodes standard code-1 stops (`TAA/TAG/TGA`) instead of `_gcode_stops(c_gcode)`. On *Mycoplasma pneumoniae* (code 4, where `TGA` is Trp), internal `TGA` codons shatter almost every gene.
  3. `starts = ("ATG",) if euk else STARTS` ignores `GCODE_STARTS` (e.g., mitochondrial/archaeal/bacterial start sets used by production `annotate.py:563-564`).
  4. `p_state, p_site, _p_phase = refiner_tracks(...)` discards `_p_phase` instead of passing `p_phase=_p_phase` to `decode_with_refiner`.
- In `scripts/eval_errors.py:236-251` (`--redecode` path):
  1. Uses `gcode = pkl.get("gcode", 1)` and `stops = pkl.get("stops", STOPS)` globally instead of per-contig `res.gcode`.
  2. Does not pass `starts` (defaults to `("ATG",)` even on bacteria/archaea!) and does not pass `p_phase`.

**Exact Changes:**
1. **`scripts/eval_refiner_panel.py`:**
   - Import `_gcode_stops` and `GCODE_STARTS` (`from omniphyl.annotate import _gcode_stops` and `from omniphyl.encode import GCODE_STARTS, STARTS`).
   - Add an optional `--gcode` CLI arg (`type=int, default=None`) for explicit overrides, otherwise resolve per contig:
     ```python
     c_gcode = args.gcode or getattr(res, "gcode", None) or pkl.get("gcode", 1)
     c_stops = _gcode_stops(c_gcode)
     dom = res.taxon.names.get("domain") if getattr(res, "taxon", None) else None
     euk = dom == "Eukaryota"
     prok = dom in ("Bacteria", "Archaea", "Viruses")
     mt = getattr(res, "replicon", None) == "mitochondrion"
     starts = (GCODE_STARTS.get(c_gcode, STARTS) if (prok or mt) else ("ATG",))
     ```
   - Pass `gcode=c_gcode` to `refiner_tracks` and `stops=c_stops, euk=(euk and not prok), gcode=c_gcode, p_state=p_state, p_site=p_site, p_phase=p_phase, starts=starts` to `decode_with_refiner`.
   - Record `"gcode": c_gcode` in `row`.
2. **`scripts/eval_errors.py`:**
   - Apply the identical per-contig `c_gcode`, `c_stops`, `prok`, `mt`, `starts`, and `refiner_tracks` -> `p_phase` plumbing in `--redecode`.

---

### 1.2 Fix Premature `break` in 3-Frame ORF Scans (`src/omniphyl/refiner.py` and `src/omniphyl/annotate.py`)
**Problem:**
- In `src/omniphyl/refiner.py:898-905` (`_refiner_orfs`):
  ```python
  for t in range(n - 2):
      if seq_s[t:t + 3] not in starts:
          continue
      u = t + 3
      while u + 3 <= n and seq_s[u:u + 3] not in stops:
          u += 3
      if u + 3 > n:
          break  # no stop downstream for this or any later start
  ```
- Because `t` advances by `1` across **all three reading frames**, `if u + 3 > n: break` aborts the entire locus loop the first time *any* start in *any* frame lacks a downstream stop before `n`. Every later start in the other two frames (and any downstream genes in a merged multi-gene locus) is silently dropped.
- The identical bug exists in `src/omniphyl/annotate.py:1600-1607` (`_emit_spliced_orfs`).

**Exact Changes:**
- Precompute `next_stop` in $O(n)$ backwards per reading frame (`0, 1, 2`) once at the top of `_refiner_orfs` and `_emit_spliced_orfs`, and use `continue` when no downstream stop exists:
  ```python
  next_stop = [-1] * n
  for f in range(3):
      last = -1
      # start at largest index <= n - 3 with idx % 3 == f
      end_i = n - 3 - ((n - 3 - f) % 3)
      for i in range(end_i, -1, -3):
          if seq_s[i:i + 3] in stops:
              last = i
          next_stop[i] = last
  ```
- Inside `for t in range(n - 2):`:
  ```python
  if seq_s[t:t + 3] not in starts:
      continue
  u = next_stop[t + 3] if t + 3 <= n - 3 else -1
  if u < 0:
      continue
  ```
- This preserves 100% identical `(t, u)` pairs to replacing `break` with `continue`, prevents cross-frame truncation, and reduces the per-chain ORF scan from $O(n^2)$ to $O(n)$.

---

### 1.3 Wire Refiner v2 `p_phase` Into Candidate Gene Scoring (`src/omniphyl/refiner.py`)
**Problem:**
- In `src/omniphyl/refiner.py:956-975`, `_refiner_orfs` computes `phase_sup = float(pp[tex, np.arange(b_t - a_t) % 3].mean())` and includes `0.5 * phase_sup` in `g["body"]`, **but `g["score"]` omits `phase_sup` completely** and relies on `frame_sup` from Stage-1's coarse 50-bp `res.p_frame` (which has 0.41–0.57 accuracy on eukaryotes).
- Verify coordinate parity (already aligned):
  - On `+`: `pp = p_phase[:, :3]` (codon positions `0, 1, 2` match `np.arange(b_t - a_t) % 3`).
  - On `-`: `pp = p_phase[::-1, 3:]` (in revcomp space, 5' start sits at `a_t` with label `phase=3` -> index `0`, advancing `0, 1, 2`).

**Exact Changes:**
- In `_refiner_orfs` (`src/omniphyl/refiner.py:956-976`):
  - Compute `phase_ll = float(np.log(np.clip(pp[tex, np.arange(b_t - a_t) % 3], 1e-4, 1.0)).mean())` alongside `phase_sup` when `pp is not None`.
  - Include `phase_sup` (and/or `w_phase * phase_sup` / `phase_ll`) in `g["score"]`, e.g.:
    ```python
    eff_frame = (0.3 * frame_sup + 1.0 * phase_sup) if pp is not None else frame_sup
    ```
    where `(cds_ll + eff_frame) * math.log1p(cds_len)` (and/or a per-exon minimum `phase_sup` check on spliced calls) replaces `(cds_ll + frame_sup) * math.log1p(cds_len)`.
  - Calibrate the relative weights `(w_frame, w_phase)` via a decode-only sweep on cached train-panel `.res.pkl` files (check both `pp` alone and `frame_sup + phase_sup`).
  - Also ensure `annotate.py:553` passes `p_phase=None` only when `refiner_tracks` is called inside `decode_with_refiner` (which already happens at `refiner.py:504-507`), so production `annotate` automatically receives `p_phase`.

---

### 1.4 Include `ST_DUAL` in Strand `p_cds` (`src/omniphyl/refiner.py`)
**Problem:**
- `scripts/train_refiner.py:192-197` assigns overlapping opposite-strand CDS bases exclusively to `ST_DUAL` (`6`), setting `ST_CDS_P` and `ST_CDS_M` to `0` at those positions.
- `src/omniphyl/refiner.py:540-550` (`_refiner_decode_strand`) reads `p_cds = p_state[:, ST_CDS_P]` (and `p_state[::-1, ST_CDS_M]` on `-`), **dropping `ST_DUAL` completely**. Any true gene with opposite-strand CDS overlap sees `p_cds -> 0`, splitting loci or failing the `< 0.50` / `< 0.35` exon purity gates.

**Exact Changes:**
- In `_refiner_decode_strand` (`src/omniphyl/refiner.py:538-559`):
  ```python
  if strand == "+":
      p_cds = p_state[:, ST_CDS_P] + p_state[:, ST_DUAL]
      p_other = p_state[:, ST_CDS_M]
  else:
      p_cds = p_state[::-1, ST_CDS_M] + p_state[::-1, ST_DUAL]
      p_other = p_state[::-1, ST_CDS_P]
  ```
- Keep `p_other` excluding `ST_DUAL` so `share = p_cds / (p_cds + p_other + 1e-9)` does not penalize genuine dual-coding bases.

---

### 1.5 Fix `_rescue_chains` Candidate Ranking and Asymptotic Complexity (`src/omniphyl/refiner.py`)
**Problem:**
1. `_refiner_intron_chains` (`src/omniphyl/refiner.py:756-757`) sorts `cands_p` by **genomic coordinate** `(d, a)` for the DP scan, then `_rescue_chains` (`refiner.py:841-850`) slices `hit[:3]` — selecting the **3 leftmost coordinates** rather than the **3 highest-scoring introns** spanning the stop. On loci with shifted decoy donors upstream of the true donor, the true intron is dropped.
2. `_rescue_chains` iterates `for t0 in range(0, n - 2)` over *every* `ATG` in `[lo, hi)` and walks `for _step in range(n)` base-by-base in Python, rebuilding `tail` and linearly scanning `cands_p` at every stop. On large plant/metazoan loci with `max_intron=50_000` (e.g., *Oryza*), this causes multi-minute to >1h stalls.

**Exact Changes:**
1. Sort `hit` by descending score before slicing:
   ```python
   hit = sorted((cand for cand in cands_p if ...), key=lambda x: -x[0])[:3]
   ```
2. Speed up `_rescue_chains` without changing semantics:
   - Maintain an index pointer or `bisect` over `cands_p` (which is sorted by `d`) so only candidates with `d <= tail[0]` and `a > tail[2]` are inspected instead of scanning all of `cands_p`.
   - Use the precomputed `next_stop` jump array (or `seq.find("ATG", ...)` / codon jumps) so segments with no `cands_p` overlap advance in 3-bp codon strides or jump directly rather than iterating 1 base at a time when no jump is needed, **and** skip `t0` if `p_start[lo + t0] < 1e-3` when `n > 15_000` (or test a `p_start` seed floor on cached *Oryza*/*Homo*/*Gallus* contigs to verify zero recall loss and huge speedup).
   - Deduplicate beam states by `(nxt, tuple(exc))` and cap `t0` walks when `cands_p` has no candidate downstream of `lo + t0`.

---

### 1.6 Fix `annotate._gcode_lookup` Over-Matching `Saccharomyces` as Code 12 (`src/omniphyl/annotate.py`)
**Problem:**
- `src/omniphyl/annotate.py:194` sets:
  ```python
  if "saccharomyc" in names:
      return 12
  ```
- *Saccharomyces cerevisiae* belongs to class `Saccharomycetes` / order `Saccharomycetales` / family `Saccharomycetaceae` / genus `Saccharomyces`, all containing `"saccharomyc"`. Thus *S. cerevisiae* is tagged `gcode = 12` (the *Candida* CTG-clade code!), which flips `cond[9] = 1.0` ("non-standard genetic code") in `build_contig_cond` (`refiner.py:262`). *Saccharomyces* uses **code 1**; only the Debaryomycetaceae / CTG clade (e.g. *Candida*, *Debaryomyces*, *Scheffersomyces*, *Lodderomyces*, *Meyerozyma*, *Metschnikowia*, *Clavispora*, *Spathaspora*, *Wickerhamomyces* — verify against NCBI taxonomy/CTG clade) uses code 12.

**Exact Changes:**
- Replace `"saccharomyc" in names` in `_gcode_lookup` (`src/omniphyl/annotate.py:194`) with explicit CTG-clade taxon matching (`"debaryomycet"`, `"candida"`, `"scheffersomyces"`, `"lodderomyces"`, `"meyerozyma"`, `"metschnikowia"`, `"clavispora"`, `"spathaspora"`) and ensure `Saccharomyces` returns `1`. Add a regression check in `tests/test_tol_arch.py:test_gcode()`.

---

## 2. Tier 2 — Calibrated Decoder Improvements (No Retraining; Benchmark Before Merging)

Each item below must be evaluated individually and cumulatively on cached `.res.pkl` files (both train-split contigs for tuning and held-out panel contigs for reporting) before keeping.

### 2.1 Intron Candidate Generation: Fix Merged-Run Starvation & Locus-Wide Fallback Suppression (`src/omniphyl/refiner.py`)
**Problems:**
1. **Per-run `[:8]` pair cap (`refiner.py:727`):** When `DEC_MIN_EXON = 9` merges adjacent intron state runs (or `p_int` stays `>= 0.15` over a short internal exon), one merged `(i0, i1)` span can cover 3–10 true introns. A single strong intron's shifted `GT..AG` combinations (`3 donors x 3 acceptors = 9`) exhaust the 8-pair cap, starving downstream introns in the same merged run.
2. **All-or-nothing fallback (`refiner.py:661`):** `if not runs:` only runs the site-maxima fallback if the **entire locus** has zero `p_int` runs. In a multi-intron gene where intron 1 has a clear `p_int` run and intron 2 is short/weak (`p_int < 0.25` or `< 0.35 * p_cds`), intron 2 is never proposed.

**Exact Changes to Implement & Sweep:**
1. **Replace per-merged-run `[:8]` with per-donor/acceptor-neighborhood budgeting:**
   - Within each `(i0, i1, rad)` run, group or deduplicate `local_pairs` by donor peak window (e.g., keep top `k_per_don = 3` acceptors per donor, and up to `max(8, 6 * max(1, (i1 - i0) // 250))` pairs per run — or top-`k` per 100-bp bin of `(d, a)`), so one intron cannot starve adjacent introns in a merged run.
2. **Uncovered-region site-maxima fallback:**
   - Instead of `if not runs:`, scan for `p_don` local maxima (`>= site_threshold`) that do **not** fall inside `[i0 - rad, i1 + rad]` of any state-anchored run, and pair each with `p_acc` local maxima within `[d + min_intron, min(hi, d + max_intron_fallback)]` (sweep `DEC_FALLBACK_LEN` or `max_intron_fallback` in `{150, 400, 1000}` on fungal/protist panels like *Coprinopsis*, *P. vivax*, *Dictyostelium*).
3. **Short-exon purity gate relaxation (`refiner.py:920-926`):**
   - Dilated convs bleed `p_int` into short internal exons (`< 50 bp`), tripping `p_cds[cur_e:d].mean() < 0.35`. Test gating internal exons `< 50 bp` by `max(p_cds[cur_e:d].mean(), phase_sup)` or lowering the per-exon floor to `0.20` when flanking `p_don`/`p_acc` and `phase_sup` are high.

---

### 2.2 Start-Codon Arbitration & Operon Separation (`src/omniphyl/refiner.py`)
**Context:** Preliminary *B. subtilis* (`0` introns: `exonF1=0.419, wrong=2247, split=901`) and *M. jannaschii* (`exonF1=0.533, wrong=782`) metrics show that even with zero introns, many single-exon genes miss the exact start coordinate or split inside dense operons.

**Root Causes in `_refiner_orfs` (`refiner.py:963-983`):**
1. **No start-codon prior (`refiner.py:898-900, 970`):** Unlike `annotate._score_orf` (`annotate.py:1127`, which applies `-0.15` for non-`ATG`), `_refiner_orfs` treats `ATG`, `GTG`, `TTG`, `CTG`, `ATT`, `ATC`, `ATA` equally.
2. **Length bias vs. start-site signal inside operons:** In dense operons (`1–20 bp` gap or `1–4 bp` `ATGA` overlap), `p_cds[a-12:a]` is already inside the upstream gene (`~1.0`), so `step_start ≈ 0`. Because `(cds_ll + eff_frame) * math.log1p(cds_len)` increases monotonically with length when `cds_ll > 0`, an upstream in-frame `GTG`/`TTG` can outscore the true downstream `ATG` unless `p_start` carries enough weight.
3. **Locus splitting (`_refiner_loci`):** A brief `p_cds` dip or `100 bp` smoothing valley cuts a long gene across two loci (or merges 10+ operon genes into one giant locus).

**Exact Changes to Implement & Sweep:**
1. Add a start-codon prior term in `_refiner_orfs`: `0.0` for `"ATG"`, `-w_alt_start` (sweep `{0.3, 0.6, 1.0}`) for non-`ATG` starts when `"ATG"` is in `starts`.
2. Add a calibrated weight `w_site` (sweep `{1.0, 1.5, 2.0}`) on `log(p_start) + log(p_stop)`, and test replacing `math.log1p(cds_len)` with a softer length bonus or pure log-odds sum + per-base `log(p_cds / p_bg)` inside a **semi-Markov / Viterbi decoder** (Section 2.3).
3. Test `p_start` local-peak sharpening or minimum `p_start` threshold (`>= 0.01`) when another candidate sharing the same stop has `p_start >= 0.25`.

---

### 2.3 Semi-Markov / Lattice Viterbi Decoder Inside `_refiner_decode_locus` (`src/omniphyl/refiner.py`)
**Why this is the highest-leverage zero-retrain algorithmic upgrade:**
The current pipeline runs 4 decoupled heuristics (`_refiner_loci` -> `_refiner_intron_candidates` -> greedy interval DP + `_rescue_chains` -> `_refiner_orfs` -> `_nonoverlap_select`). A **3-phase boundary-lattice Viterbi DP** over `[lo, hi)` jointly finds the optimal non-overlapping sequence of genes, exons, introns, and intergenic regions using the exact same trained `p_state`, `p_site`, and `p_phase` tensors:

**Exact Specification (per strand in forward coords `[lo, hi)`):**
1. **Precompute prefix sums in $O(L)$** over `[lo, hi)`:
   - `pref_cds[x]`: cumulative `log(clip(p_cds, 1e-4, 1))`
   - `pref_bg[x]`: cumulative `log(clip(p_bg, 1e-4, 1))` (or `log(clip(p_state[:, ST_INTERGENIC], 1e-4, 1))`)
   - `pref_int[x]`: cumulative `log(clip(p_int, 1e-4, 1))`
   - `pref_phase[f, x]` for `f in (0, 1, 2)`: cumulative `log(clip(pp[:, (x - f) % 3], 1e-4, 1))` (so any exon interval `[a, b)` in genomic phase `f` is scored in **$O(1)$** via `pref_phase[f, b] - pref_phase[f, a]`, with no Python per-base loop!).
2. **Candidate boundary nodes:**
   - **Starts:** positions `a` where `s_seq[a:a+3] in starts` and `(p_start[a] >= tau_start or local_max(p_start))`.
   - **Stops:** positions `b` (exclusive end `stop_pos + 3`) where `s_seq[b-3:b] in stops` and `(p_stop[b-3] >= tau_stop or p_cds[b-3:b].mean() >= 0.3)`.
   - **Introns `(d, a)`:** motif-validated (`GT..AG`, `GC..AG`, `AT..AC`) pairs from the improved candidate generator (§2.1), scored in $O(1)$ from prefix sums + `log(p_don[d]) + log(p_acc[a-1]) + step_d + step_a - iprior_penalty`.
3. **DP states at each coordinate `x` (ordered left-to-right):**
   - `IG(x)`: best score ending in intergenic at `x` (transitions from `IG(x-1)` via `bg_ll[x]`, or from a completed `STOP` at `x`).
   - `EX(x, f, len_mod3)` (tracked at candidate nodes: `START(a)` initializes `(f = a % 3, len_mod3 = 0)`; an `INTRON(d, a)` transitions `(f_in, rem)` to `(f_out = (a - ((3 - rem) % 3)) % 3, rem_after = rem)` **only if** no in-frame stop occurs inside the preceding exon `[prev_x, d)` and the split junction codon across `(d, a)` is not in `stops`!).
   - An exon segment `[x0, x1)` between `(START or ACCEPTOR)` and `(DONOR or STOP)` is valid iff `next_stop[x0_codon_aligned] >= x1` (checked in $O(1)$ using §1.2's `next_stop`!).
4. **Emit & Fallback:** Keep `decode_with_refiner(..., decoder="viterbi" | "heuristic")` (or toggle via constant) during benchmarking on the 15-genome cache; switch default once train/held-out ablations confirm gains on both `nucF1` and `exonF1` without regression.

---

### 2.4 Refiner-Backed Genetic-Code Inference (`src/omniphyl/annotate.py` & `src/omniphyl/refiner.py`)
**Problem:**
- `annotate._scan_codon_counts` (`annotate.py:100-129`) reads Stage-1 `res.p_coding > 0.8` and `res.p_frame[:, :6].argmax(1)` on 50-bp bins. On eukaryotes/organelles with lower Stage-1 frame accuracy (`0.41-0.57`) or short organelle contigs (`< 1000` scorable codons), frame errors pollute triplet counts with out-of-frame stop codons.
- `annotate.STOP_REASSIGNED = (2, 4, 5, 6, 25)` omits codes `(16, 22, 23)` already present in `encode.GCODE_STOP_VARIANTS`.

**Exact Changes (No Retraining):**
1. Add `16, 22, 23` to `STOP_REASSIGNED` in `annotate.py:48` with organelle/chlorophyte/stramenopile priors in `_gcode_prior` (negative default prior `-3.0` so nuclear contigs are unaffected unless LLR strongly supports them).
2. Add a helper `infer_gcode_from_refiner(seq, p_state, p_phase, taxon_names, replicon)` that collects in-frame codons where `p_cds > 0.85` and `p_phase_max > 0.70`, using the exact base-level phase `(x, phase_idx)`.
   - In `run_annotate` (`annotate.py:551-565`), when `refiner is not None` and `genetic_code == "auto"`, run `refiner_tracks` once (using initial `res.gcode` for `cond[9]`), optionally re-infer `res.gcode` from the base-exact `p_state`/`p_phase` when `total_refiner >= 300`, and if `res.gcode` changes, pass the updated `_gcode_stops(res.gcode)` and `GCODE_STARTS` to `decode_with_refiner` (recomputing `refiner_tracks` only if `cond[9]` flipped `0 <-> 1`).

---

## 3. Tier 3 — Multi-Isoform & Overlapping-Gene Support (No Retraining, Precision-Guarded)

### 3.1 Separating Three Distinct Cases
1. **Alternative isoforms (same locus, same strand, shared stop or overlapping exons):**
   - Currently suppressed by `_refiner_orfs` (`key = (bnd, tuple(ivs))` at `refiner.py:981`), `_refiner_decode_locus` (`genes[stop_edge]` at `1012-1015`), and `_nonoverlap_select` (`annotate.py:1001-1003`, drops any same-strand overlap `> 50%`).
   - `_write_outputs` (`annotate.py:1883-1911`) emits one `gene` and one `mRNA` (`{gid}.t1`) per entry in `res.genes`.
2. **Same-strand closely packed / overlapping operons (e.g. `ATGA` in bacteria, dense *Cryptosporidium*):**
   - `1–20 bp` overlaps pass `max_overlap_frac=0.5`, **but** `eval_errors.py:106-110` marks even a 1-bp overlap between two adjacent predictions as `merged`/`split_part`, and merged loci with the §1.2 `break` bug fail to emit downstream genes.
3. **Opposite-strand overlapping genes (antisense / dual-coding):**
   - `ST_DUAL` fix (§1.4) restores coding mass; `_nonoverlap_select` (`annotate.py:1010-1012`) already preserves opposite-strand overlaps if `strand_share >= 0.45` and `score >= 0.8 * k["score"]`.

### 3.2 Optional / Controlled Multi-Isoform Emission (Without Retraining)
**Important constraint:** `OmniPhylRefiner` v2 was trained with `canonical_isoform_only: true` (`scripts/train_refiner.py:138-155`). Its `p_state`/`p_site` heads therefore are **not** calibrated as a full transcript mixture distribution; naïvely emitting all top-`K` chains will flood `pred_ex` with false exons and crash `exonF1` specificity.

**If multi-isoform output is enabled (e.g., opt-in `emit_isoforms: bool = False` / `--max-isoforms N`):**
1. **Decoder (`src/omniphyl/refiner.py`):**
   - In `_refiner_decode_locus`, keep top `max_isoforms` chains per locus whose `(introns)` differ and whose score satisfies `g["score"] >= best_locus_score - iso_margin` **and** every exon has `phase_sup >= iso_phase_min` and every splice site in the alternative chain has `p_don >= iso_site_min` and `p_acc >= iso_site_min`.
   - Tag secondary transcripts with `"gene_group"` / `"isoform_rank"` so `_nonoverlap_select` exempts same-locus isoforms sharing a stop or `>= 1` identical exon, while still suppressing arbitrary overlapping false ORFs.
2. **GFF3 Writer (`src/omniphyl/annotate.py:1868-1914`):**
   - Group transcripts sharing `"gene_group"` under one `gene` record spanning `[min(start), max(end)]`, emitting `{gene_id}.t1`, `{gene_id}.t2`, ... `mRNA` children with their own `exon` and `CDS` lines.
3. **Evaluation Parity (`scripts/eval_refiner_panel.py` & `scripts/eval_genes.py`):**
   - Report **both** `all_isoforms` `exonF1` (current union of all RefSeq CDS exons) **and** `canonical_only` `exonF1` (filtering ref GFF via `train_refiner.canonical_txs`: MANE_Select or longest CDS per gene). This separates true boundary accuracy from alternative-splicing multiplicity on metazoans/plants.

### 3.3 Opposite-Strand & Tight Same-Strand Overlap Tuning
- After §1.4 (`p_cds += ST_DUAL`), sweep `_nonoverlap_select` opposite-strand gates (`strand_share >= 0.45`, `score >= 0.8 * k["score"]`) when `p_state[:, ST_DUAL]` is high (`> 0.3` over the overlap) so real antisense genes survive without admitting shadow ORFs.
- On compact genomes (prokaryotes, *Cryptosporidium*, *S. cerevisiae*), do **not** relax same-strand `max_overlap_frac=0.5` for general ORFs — instead keep short (`<= 30 bp`) terminal/operon overlaps allowed and focus on exact start/stop selection (§2.2) and fixing `break -> continue` (§1.2).

---

## 4. Verification & Acceptance Protocol

1. **Unit Tests (CPU, fast):**
   - Run existing suites first and after every edit:
     ```bash
     python3 -m pytest tests/test_inference.py tests/test_tol_arch.py
     ```
   - Add targeted tests to `tests/test_inference.py` and `tests/test_tol_arch.py`:
     - **3-frame `break` regression:** synthetic contig where frame 0 has an `ATG` with no downstream stop, followed by a valid frame-1 or frame-2 gene (both `_refiner_orfs` and `annotate._emit_spliced_orfs` must emit the downstream gene).
     - **`ST_DUAL` overlap regression:** synthetic overlapping `+` and `-` genes labeled with `ST_DUAL` mass in the overlap must both decode intact.
     - **`phase_sup` tiebreak regression:** two spliced candidates differing by a 3-bp exon shift where `p_phase` favors the true frame must select the phase-consistent model even when Stage-1 `p_frame` is flat/zero.
     - **`_rescue_chains` score-order regression:** 4+ decoy donors upstream of a higher-scoring true donor must still yield the true intron chain.
     - **Saccharomyces vs Candida gcode regression:** `infer_gcode` on `{"domain": "Eukaryota", "class": "Saccharomycetes", "genus": "Saccharomyces"}` returns `1`, while `genus="Candida"` returns `12`.
2. **Decode-Only Panel Benchmark (No Stage-1 / Stage-2 Retraining):**
   - Replay cached `.res.pkl` files using `scripts/eval_refiner_panel.py` and `scripts/eval_errors.py --redecode` (and `eval_tol_suite.py` on the cached stage1 dir) across:
     - **Step A:** Tier 1 fixes only (establishes true v2 baseline without `STOPS`/`break`/`ST_DUAL`/ignored `p_phase` bugs).
     - **Step B:** Tier 2 improvements (intron fallback/budget, start-prior, Viterbi decoder) tuned on **train-role** panel caches first, then evaluated once on **heldout-role** panel caches.
     - **Step C:** Tier 3 multi-isoform ablation (only if precision/recall trade-off improves `exonF1` on metazoans/plants without hurting compact genomes), reporting both `all_isoforms` and `canonical_only` `exonF1`.
   - **Strict acceptance rule:** Do not accept any heuristic change that raises `exonF1` solely by dropping precision (`sp`) on extra/overlapping predictions or breaks `test_inference.py` / `test_tol_arch.py`.
