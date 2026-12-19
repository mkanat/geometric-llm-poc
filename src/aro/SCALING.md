# ARO Scaling Methodology

Durable methodology for measuring how Axiomatic Relational Observer (ARO) models scale across parameters, spatial dimension, training data, context length, and inference-time recursion.

---

## 1. Core Design Principle: Separate ARO's Three Capacities

Unlike a standard Transformer, ARO separates three distinct sources of capacity:

1. **Geometric representational capacity:** Vocabulary point clouds `token_emb` with $P_{\text{emb}} = V \cdot C \cdot N$ parameters.
2. **Geometric processing capacity:** $O(N)$-equivariant channel layers with $P_{\text{body}} = O(L \cdot C^2)$ parameters (independent of ambient dimension $N$).
3. **Learned recursive computation:** Iterative geometric construction rounds ($T$) and witness traversal hops ($H$), plus optional explicit occurrence-address pointers and adaptive halting.

**Rule:** Change **one independent variable per experiment**. Never conflate vocabulary size, channel width, depth, spatial dimension, data exposure, or synthetic curriculum inside a single comparison.

---

## 2. Independent Scaling Axes and Required Controls

### 2.1. Model Size (Width $C$ + Depth $L$) & Depth-Only Control
- Because $P_{\text{emb}}$ scales linearly in $C$ while $P_{\text{body}}$ scales quadratically in $C$, small ARO models are heavily embedding-dominated while larger ARO models shift rapidly toward body parameters.
- Always pair a width+depth model ladder with a **depth-only control** (fixed $C$ and $N$, varying only $L$) to separate additional geometric processing from vocabulary capacity.

### 2.2. Ambient Spatial Dimension ($N$)
- Varying $N$ at fixed $(C, L)$ holds $P_{\text{body}}$ strictly identical while changing only the dimensionality of $\mathbb{R}^N$ (and $P_{\text{emb}} = V \cdot C \cdot N$).
- **Mandatory seed isolation:** Drawing $V \cdot C \cdot N$ random embedding coordinates shifts the global RNG stream before layer initialization. Always use **separate RNG streams** for embeddings, backbone, auxiliary branches, and data ordering, and **copy identical initial body weights** from the reference $N$ anchor across every $N$ variant.
- **Keep learning rate fixed** across the primary $N$ sweep so dimensionality effects are not confounded by per-$N$ tuning.
- **Required diagnostic controls for $N$:**
  1. **Exact isometric lifting:** Isometrically embed a trained model's points from $\mathbb{R}^N$ into $\mathbb{R}^{N'}$ ($N' > N$) with copied body weights; predictions must match within strict numerical tolerance (`~1e-5` in `fp32`, `~1e-13` in `fp64`).
  2. **Frozen-vocabulary control:** Freeze initial vocabulary points across candidate $N$ values so *trainable* parameter counts are identical.
  3. **Intrinsic effective dimension ($d_{\text{eff}}$) & subspace pruning:** Compute the centered spatial covariance spectrum $\Sigma = \frac{1}{VC}\sum_{v,c}(E_{vc}-\mu_c)(E_{vc}-\mu_c)^\top$ and effective dimension $d_{\text{eff}} = (\operatorname{tr}\Sigma)^2 / \operatorname{tr}(\Sigma^2)$ across embeddings, contextual states, and displacements; compare principal-subspace projection against random projection without retraining.
- Do **not** rely solely on $C \cdot N = \text{const}$ to isolate $N$: holding $C \cdot N$ fixed dramatically alters $O(C^2)$ body capacity (it is an engineering tradeoff, not a pure $N$ isolation).

### 2.3. Training Tokens ($D$) — Resumable WSD Schedule
- Evaluating intermediate points along a single cosine-decay run confounds token exposure with unfinished learning-rate decay.
- Use **Warmup–Stable–Decay (WSD)**:
  - Run one resumable constant-LR trajectory after linear warmup, consuming a deterministic, identical ordered token prefix across paired runs.
  - Fork an independent **10%-length linear cooldown branch** (down to 10% of peak LR) at 90% of each target token milestone, consuming identical scheduled data on the stable and cooled paths.
  - Resume the main trajectory from the stable checkpoint; use **cooled endpoints** for primary scaling fits and stable checkpoints for lightweight online monitoring.
- **Exact resumability:** Full restart checkpoints must serialize model state, optimizer state, global step, tokens seen, schedule state, data cursor & seed, CPU/CUDA/Python RNG states, model/training configs, tokenizer hash, corpus manifest hash, code revision, and precision. Keep lightweight inference checkpoints separate.
- **Gradient accumulation under CUDA Graphs:** Never capture `opt.zero_grad()` inside a single-microbatch graph that is replayed multiple times per step; either capture a multi-microbatch update or use separate first-microbatch and accumulation graphs, and verify gradient parity against eager accumulation.

### 2.4. Context Length & Extrapolation
- Record `training_seq_len` explicitly and never train on long evaluation examples during an extrapolation test.
- Evaluate on **natural, contiguous held-out documents** (`length >= max_eval_len + 1`, held out by document ID) using **identical final target tokens** across all context lengths ($L \in \{128, 256, 512, 1024, 2048\}$), plus a **rolling training-length window** control and a **corrupted oldest-half prefix** control.
- Always report three distinct properties separately:
  1. **Length tolerance:** Intact $L$-token NLL does not degrade versus the rolling short-context baseline.
  2. **Useful context extension:** $G_{\text{context}}(L) = L_{\text{rolling}} - L_{\text{intact},L} > 0$.
  3. **Causal distant-context use:** $G_{\text{distant}}(L) = L_{\text{corrupted},L} - L_{\text{intact},L} > 0$ with a strictly positive paired confidence interval.

### 2.5. Recursive Computation ($T$ Rounds, $H$ Hops) & Specialization
- Test architectural branches with nested pure-LM ablations sharing identical backbone init, data order, and schedule: bare geometry (`ARO-B`), flat witness (`ARO-W`), and full coexistence (`ARO-C`), isolating $\Delta_{\text{witness}} = L_B - L_W$ and $\Delta_{\text{recursive}} = L_W - L_C$.
- For supervised reasoning specialization, use a two-stage adaptation protocol from pretrained parents (brief frozen-backbone specialization → joint LM+reasoning adaptation) with explicit separate LM and synthetic token/loss accounting, and test mechanism changes one ablation at a time against matched flat-witness and GPT joint-training controls.
- Always separate **oracle-depth** ($H = P$ supplied externally) from **autonomous-depth** (learned/halted traversal) accuracy, require **$\ge 3$ seeds** for recursive claims, and preserve zero-shot emergence suites separately from trained multi-hop compositional generalization.

---

## 3. Fair Baseline Comparisons (ARO vs. GPT)

No single parameter match answers every question. Report three comparison modes:

| Comparison | Question Answered | Role |
|---|---|---|
| Equal total parameters & tokens | Which architecture uses its complete parameter budget better? | Primary headline |
| Equal non-embedding body parameters & tokens | How efficiently does each reasoning body learn? | Secondary diagnostic |
| Equal measured training cost (USD / GPU-s) | Which architecture delivers more per dollar spent? | Primary practical frontier |

Do **not** use the standard Transformer $6PD$ FLOP heuristic for ARO: shared channel weights operate across $N$ spatial coordinates, and the tied Euclidean vocabulary distance readout contributes substantial arithmetic. Record measured operation counts and wall-clock/dollar cost directly.

---

## 4. Corpus and Tokenizer Hygiene

- **Lossless tokenization:** Byte-level BPE tokenizers must include the complete 256-byte alphabet and pass 100% exact Unicode round-trip checks before training.
- **Corpus-matched tokenization.** Fit a lossless tokenizer on training documents from the pretraining corpus only. Freeze and hash it before model selection. Use identical token IDs and merges for every model, seed, split, continuation, adaptation and out-of-domain evaluation of that cohort. Keep the parent tokenizer for transfer and reasoning. Record the fit sample, vocabulary and special IDs, compression on held-out data, embedding/body budgets and measured throughput. Never silently retokenize a checkpoint.
- **Cross-corpus comparisons.** For a controlled change of training corpus alone, add a shared-tokenizer control. With separate corpus-matched tokenizers, attribute differences to the combined recipes. Compare tokenizer variants on identical raw byte spans, report bytes exposed and training cost, and use **bits per byte** with exact byte counts for the scored targets:
  $$\operatorname{BPB} = \frac{\sum_i -\log p(t_i)}{\ln(2)\cdot \text{UTF-8 bytes scored}}.$$
- Exclude artificial padding and boundaries from text BPB and its paired text NLL. Count the raw bytes represented by each scored token, including partial windows and byte fragments. Never prorate truncated documents or use a split-wide ratio for a subset.
- **Document-aware deterministic packing:** Shuffle documents once with a fixed seed, insert explicit `<|endoftext|>` boundaries, pack fixed-length training windows in a reproducible order, track distinct vs. cumulative token exposure, and version all binaries with immutable content hashes (never reuse stale binaries solely because filenames exist).
- **Eval integrity:** Keep training, dev monitoring, and final test splits strictly disjoint by document ID. For synthetic reasoning suites, certify zero lexical/template overlap with training. For bAbI, always build the full task answer vocabulary *before* drawing any compact monitoring subset.

---

## 5. Three-Tier Evaluation Architecture

Evaluate checkpoints locally on CPU in strict saved precision (`fp32`/`fp64`) using three tiers:

| Tier | Cadence | Target Latency | Contents |
|---|---|---:|---|
| **Tier A** | Frequent (e.g. every 250 steps) | `< 2 s` | Training health, loss slope, grad norms, precision/NaN checks |
| **Tier B** | Periodic snapshots along training | `~15 s` (`≤ 30 s` max) | Fixed LM dev panel (incl. frequent/rare token buckets); compact long-doc extrapolation (`128..1024` + rolling + corrupted); compact Deep Reasoning dev panel with `(T, H)` recursion sweeps; answer-stratified fixed-vocab bAbI dev subset; scale-normalized geometric observables |
| **Tier C** | Cooled milestones & promotions | Async | Large fixed LM test panel (`≥ 131K` tokens); `≥ 128` long-doc windows; `≥ 128` counterfactual world groups per primary cell with `10,000` group-level bootstrap resamples; complete official bAbI test sets; 64-group causal donor-swap interventions |

### Tier B Implementation Rules
- Pre-render and tokenize all prompts; batch by right-padding within length buckets and gathering exact answer positions.
- Reuse a **single flat backbone forward pass** across all recursive `(T, H)` conditions; extract intermediate `H = 1, 2, 3` predictions from `hop_traces` and reuse construction states across traversal depths.
- Avoid `forward_with_workspace()` on ordinary scoring paths; certify exact agreement between fast batched evaluation and the reference evaluator before use.

### Required Observability Standard (Mandatory for All Future Runs)

Every training, adaptation, and evaluation campaign must conform to a versioned, validated observability contract before results are accepted or promoted. Diagnostic warning flags are strictly separated from pre-registered pass/fail eligibility gates.

> **Implementation status:** No shared code implements this contract today. The former telemetry-schema, persistence, lineage, warning-band, and gradient-attribution helpers were removed because no runner used them; `aro.telemetry` now provides only exact-target BPB accounting (`build_bpb_accounting`, `exact_target_utf8_bytes`) and uncapped perplexity (`uncapped_ppl`). Each campaign must implement the items below itself.

1. **Persistence, Lineage, Applicability & Counter Semantics (Priority 0):**
   - **Atomic per-run persistence:** Write a versioned per-run telemetry record (`<run_dir>/telemetry.json`) via atomic temporary-file replacement plus durable storage commit after each phase/milestone and on structured failure, with immutable `attempt_id`s so failed gates and diagnostic reproductions are preserved separately and worker crashes never drop completed records.
   - **Explicit counter semantics:** Always record interval, segment, and cumulative step/clip/token counts alongside their exact denominators, predecessor run IDs, and cooldown/fork ancestry; reconcile cumulative totals automatically.
   - **Applicability enum:** Explicitly tag every observable as `applicable`, `inapplicable`, `missing`, `failed`, or `deferred` (e.g., evaluation-only runs have `inapplicable` optimization fields; flat models have `inapplicable` recursive fields).
   - **Frozen probe identity:** Log exact probe token IDs/hashes, attention/target masks, position selection rules, tokenizer SHA-256, panel SHA-256, frozen frequency-bucket definition, model mode, precision, transform seed, and attribution condition.
   - **Exact BPB discipline:** Persist document IDs, target masks, scored target counts, exact token UTF-8 byte lengths, total scored UTF-8 bytes, and summed NLL on **every** LM and long-context panel. Refuse the exact-BPB label (label explicitly as an estimate) whenever subset byte counts are unavailable. Never cap `ppl = math.exp(nll)`.

2. **Universal Observables (Mandatory for EVERY Model — ARO and GPT Baselines Alike):**
   - **Optimization & conditioning:** Per-module pre-clip and post-clip gradient norms (`embedding`, `backbone_attn`, `backbone_ffn`, `witness`, `recursive`, `readout`), global clipping coefficient and clipped group norms, phase clip fractions (`frozen`, `stable`, `joint`, `cooldown`), parameter-relative effective update norms ($\|\Delta\theta\|_2$ and $\|\Delta\theta\|_2 / \|\theta\|_2$, explicitly noting sampling cadence vs. full-step means), Adam vs. weight-decay update components, and cumulative AdamW weight-decay survival $\prod_t (1 - \eta_t \lambda)$ per param group.
   - **Attention & readout calibration:** Per-head & per-layer position-normalized attention entropy, attention distance quantiles, self-attention mass, and long-context (`> 128`) attention mass stratified by query position and context length (for GPT using fused SDPA, reconstruct diagnostic attention from identical post-RoPE queries/keys on the fixed probe with a reference-output parity check). Output distribution entropy, top-1 accuracy, nearest-foil logit/probability margin, mean true-target rank, token norm vs. frequency, frozen-bucket frequent vs. rare NLL/PPL/BPB, and recent-bigram-present vs. absent NLL.

3. **ARO Geometric, Witness, Recursive & Memory Observables:**
   - **13 scale-normalized observables & geometry:** Vocabulary RMS scale, normalized pairwise distance CV, spatial effective dimension $d_{\text{eff}}$ + full spatial eigenvalues (max/min condition ratio), nearest-neighbor separation ratio, correct-vs-foil squared-distance gap, per-head attention entropy & weighted distance, separate scalar/spatial/temporal/role-shift attention distance contributions, learned algebraic time-ruler coefficients (min/median/mean/max), per-layer absolute & relative displacement ($\|x_{\ell+1}-x_\ell\|$ and normalized by `vocab_rms_scale`), learned readout sharpness $\gamma$, and emergent-frame conditioning (`sigma_min`, `sigma_max`, scale-normalized `sigma_min`, condition ratio, `ortho_err`, explicitly tagged MGS vs. QR).
   - **Embedding drift decomposition:** Separate cumulative drift from interval drift, record signed radial movement (inward vs. outward), angular/tangential movement, `centroid_norm_ratio`, and `cov_eff_rank` (do not interpret cumulative `radial_update_frac` against initial embeddings as instantaneous weight-decay share).
   - **Qualified `Sim(N)` invariance:** Always use the qualified probability-space 5-transform evaluator (`rotation`, `reflection`, `translation`, `scale`, `joint`), distinguishing `ortho_matrix_error` (transformation matrix defect) from the 5-transform output maximum (`<= 1e-4`), and record translation magnitude relative to `vocab_rms_scale`. Whenever strict FP32 `Sim(N) > 5e-5` (warning band), permit and record matched-transformation FP32-vs-FP64 diagnostics (including FP32-rounded translated embeddings evaluated in FP64 to isolate input quantization from downstream FP32 arithmetic) without relaxing the strict FP32 `1e-4` gate.
   - **Long-context & witness diagnostics:** Witness-off and witness-on predictions, confidence, blend strength, forward/inverse/null mass, and recent-vs-distant alternative-successor competition.
   - **Multi-loss, recursive & memory adaptation:** Per-loss × per-module gradient norms **and pairwise gradient inner products / cosine similarities** ($\cos(g_L, g_S)$) at step 0, phase transitions, and periodic Tier B snapshots; step-0 architectural upgrade LM shift (`ΔNLL`, `ΔPPL`, `ΔBPB`); head-specific pre- and post-training witness bank weights (`bank_weights()`) and actual source-position contributions; `delta_effective_beta` / `affine_write_tau` trajectories, affine write/suffix-survival distributions, and delta state norms/key conditioning/write residuals; per-suite (not prose-only) matched-hop and autonomous-hop `endpoint_acc`, flat accuracy, blended accuracy, paired prediction flips, raw match confidence, global blend, `eff_gate`, trigger penalty, match distance, dispersion, null cost, direction weights, per-hop supervision loss, boundary localization, and candidate/all-four/twin breakdowns grouped by direction, offset, template, distractors, and write depth wherever evaluation is authorized; comparable matched-position answerable vs. unanswerable templates.

4. **Measurement Cadence, Overhead & Trajectory-Equivalence Invariant:**
   - **Every step:** Device-side clipping, nonfinite checks, and lightweight scalar accumulators.
   - **Tier A:** Interval reductions and sampled effective updates (with explicit snapshot step indices).
   - **Tier B:** Fixed-probe attention/geometry and per-loss gradient norms/cosines at initialization, phase transitions, and periodic snapshots.
   - **Tier C:** Full milestone measurements, numerical/FP64 diagnostics, and paired causal intervention analyses.
   - **Zero-perturbation guarantee:** Measure instrumentation wall-clock overhead separately and verify identical training trajectories with diagnostic sampling enabled vs. disabled (preserving CPU/CUDA RNG state and restoring `model.training` mode).

5. **Calibrated Diagnostic Warning Bands (Informational — Separate from Pre-Registered Eligibility Gates):**
   - Emit structured diagnostic warnings for review before scaling spend on: sustained interval `clip_frac > 0.05` (over intervals `>= 50` steps, excluding single-step warmup spikes, separated by phase), `sim_max_err > 5e-5` (triggers matched FP64 diagnostic), scale-normalized frame `sigma_min` collapse or raw `sigma_min < 0.02`, strong interval signed radial contraction or cumulative `radial_update_frac > 0.70`, recipe-anomalous final-layer `rel_displacement > 0.80` (paired with absolute movement and readout sensitivity), multi-batch weighted `loss_grad_ratio > 5.0` or backbone gradient conflict `cos(g_L, g_S) < -0.20`, `step0_upgrade_delta_nll > 0.02`, or answerable-suite `eff_gate < 0.02` paired with unblended `endpoint_acc` and flat-vs-blended prediction flips.

---

## 6. Scaling-Law Estimation & Fail-Fast Governance

- **Fitting:** Fit validation NLL (in nats) on **cooled endpoints** per corpus:
  $$L(P, D) = E + A P^{-\alpha} + B D^{-\beta}$$
  reported under three parameterizations for ARO (total $P$, non-embedding $P_{\text{body}}$, and measured compute), plus an exploratory decoupled model $E + A P_{\text{body}}^{-\alpha} + B P_{\text{emb}}^{-\gamma} + C D^{-\beta}$ informed by the depth-only and $N$-sweep controls.
- **Validation & uncertainty:** Treat checkpoints from one run as correlated; bootstrap at the document or counterfactual world-group level; test predictive accuracy by **withholding a complete model size or token milestone**; require out-of-sample error `< 0.03 nats/token` before extrapolating to major spend; report sensitivity to the loss floor $E$ and fall back to observed **gains per doubling** ($g_D, g_P$) whenever power-law exponents are unstable:
  $$g_D = \frac{L(D_1) - L(D_2)}{\log_2(D_2/D_1)}, \qquad g_P = \frac{L(P_1, D) - L(P_2, D)}{\log_2(P_2/P_1)}.$$
- **Fail-fast redirection:** Never discard a direction from a tiny Tier B panel alone, and never blindly fund large runs when trends stall. Use explicit pre-registered cutoff gates, and diagnose *which mechanism* failed (e.g. strong endpoint + weak final → gate calibration; strong atomic + weak multi-hop → traversal curriculum; strong oracle depth + weak autonomous depth → halting; depth beating $N$ → body/embedding bottleneck).
- **Execution & spend discipline:** Run restartable training segments (`≤ 1,800 s` per remote call) with committed checkpoints between segments, and admit each job only when:
  $$C_{\text{spent}} + C_{\text{running}} + 1.20 \cdot \left(\frac{\text{remaining tokens}}{\text{measured tok/s}} + t_{\text{overhead}}\right) \cdot r_{\text{sec}} \le C_{\text{available}}.$$
