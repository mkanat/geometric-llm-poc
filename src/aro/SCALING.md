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

### Required Geometric Observables (Scale-Normalized)
Track both absolute values and change from initialization: vocabulary RMS scale, normalized distance CV, spatial effective dimension $d_{\text{eff}}$, nearest-neighbor separation, correct-vs-foil squared-distance gap, per-head attention entropy & weighted token distance, learned time-ruler coefficients, per-layer relative displacement, recursive endpoint dispersion, forward/inverse direction weights, effective write-gate strength by prompt class (ordinary prose vs. answerable vs. unanswerable), and exact `Sim(N)` invariance error.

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
