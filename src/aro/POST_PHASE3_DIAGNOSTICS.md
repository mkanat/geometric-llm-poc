# Post-Phase-3 Scaling Gap Diagnosis & Diagnostic Ladder

Durable record of the locked Phase 3 Step 1/Step 2 LM scaling gap diagnosis and Codex's recommended post-Phase-3 diagnostic plan (recorded after Gate 1B, prior to running Steps 3 & 4). Full verbatim advisory review is archived at `codex_scaling_gap_advice_reply.md`.

## 1. Empirical Baseline (Locked Phase 3 Step 1 FINAL, `V=4,096` FineWeb-Edu, `L=128`, 3-Seed Means)

| Model | Geometry (`C × N`) | Scalar Width | Heads | Embedding | Body | Total | 18M NLL | 36M NLL | 60M NLL | 60M PPL | 60M BPB | Train tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | `24 × 8` | 228 | 6 | 0.786M | 5.091M | 5.877M | 4.1334 | 3.9744 | 3.8713 | 48.00 | 1.5972 | 88,231 |
| `wf_s_chall` | `8 × 64` | 196 | 4 | 2.097M | 3.752M | 5.849M | 3.9867 | 3.8423 | 3.7555 | 42.75 | 1.5494 | 78,683 |
| `gpt_s` | — | 228 | 6 | 0.934M | 4.993M | 5.927M | 3.9668 | 3.7412 | 3.6187 | 37.29 | 1.4930 | 330,229 |
| `wf_m_canon` | `36 × 8` | 330 | 6 | 1.180M | 14.177M | 15.357M | 4.0429 | 3.8374 | 3.7045 | 40.63 | 1.5284 | 53,529 |
| `wf_m_chall` | `8 × 64` | 326 | 4 | 2.097M | 13.273M | 15.370M | 3.9785 | 3.8210 | 3.7218 | 41.34 | 1.5356 | 52,867 |
| `gpt_m` | — | 330 | 5 | 1.352M | 13.945M | 15.296M | 3.9574 | 3.6523 | 3.5021 | 33.18 | 1.4449 | 153,383 |

Key locked diagnostics:
- Canonical `WF-M` vs `GPT-M` NLL gap grows `0.0855 (18M) -> 0.1851 (36M) -> 0.2024 (60M)` (`95% CI [0.2003, 0.2045]`), with `45%` of the gap on frequent tokens (`+0.1658`) and `55%` on rare tokens (`+0.2465`). Almost all divergence appears by **36M**.
- Canonical `WF` and `GPT` have **identical main FFN parameter counts** (`3,742,848` at S; `10,454,400` at M; ~74–75% of body) via `_ScalarFFNBranch` (`src/aro/layers.py`), and `wf_m_canon` has `232K` *more* non-embedding params than `gpt_m` (witness is only `2,635` params).
- On locked Step 2 rolling-128 prose targets regrouped by recent-bigram presence:
  - Recent bigram present (`555` targets): `wf_m_canon − gpt_m = +0.0527`, `wf_m_chall − gpt_m = −0.1064`.
  - Recent bigram absent (`3,541` targets): `wf_m_canon − gpt_m = +0.2198`, `wf_m_chall − gpt_m = +0.2417` (stratum difference `+0.1671`, `95% CI [0.0846, 0.2438]`).
- Historical Phase 1 reference (`results/aro_scaling_phase1_report.md`): hybrid ARO v0.4 recovered **58% of the 60M gap and 75% of the 180M gap** (`0.0459` behind GPT at 180M) while staying Euclidean — strong evidence against an intrinsic `Sim(N)` symmetry ceiling.

## 2. Ranked Root-Cause Hypotheses

1. **Long-horizon optimization & AdamW weight-decay mismatch (top suspect).**
   - 6M pilots picked boundary peak LRs (`0.004` for `wf_m_canon`, `0.008` for `wf_m_chall`/`wf_s`, `0.001` for GPT) with a single unfused AdamW group at `WD = 0.05` (including embeddings, norm gains, time rulers, readout sharpness).
   - Over the 60M WSD schedule, unpushed multiplicative decay `∏(1 − η_t λ)` leaves **49.8%** at `LR=0.001` vs **6.15%** at `LR=0.004` and **0.378%** at `LR=0.008`.
   - Saved trunk telemetry shows late clipping (`1,611–2,098` steps for `wf_s_canon`, `216–281` for `wf_m_canon` vs `26–29` for `gpt_m`) and much larger cooldown drops (`−0.277` / `−0.301` vs `−0.185` nats).
2. **Symmetric scalar attention vs. independent Q/K projections (top architectural suspect).**
   - `_ScalarAttentionBranch` (`src/aro/layers.py`) uses one shared metric projection `‖W s_i − W s_j‖²` (symmetric content similarity, zero self-distance, only a fixed per-head-pair bipolar shift), restricting query-dependent asymmetric retrieval when no recent bigram repeats.
   - **Pure-geometric fix:** separate scalar `Q` and `K` metric projections `‖W_Q s_i − W_K s_j‖²` on emergent-frame invariants (preserves `Sim(N)` equivariance and zero-transcendental inference; explicitly document relaxing shared-metric/bipolar-reversibility if adopted).
3. **Algebraic readout tail (`p=32`), norm bias, and gradient geometry.**
   - Squared-distance readout expands to tied linear logits `(2γ/D²) pᵀe_v − (γ/D²)‖e_v‖²`; `p=32` has heavier polynomial tails and damped large-gap gradients `−γ/(1 + γg/p)` vs exponential Softmax. Increasing `p` (e.g., `32 -> 256`) tests tail sharpness **purely algebraically** before conceding `exp`.
4. **Monotonic quadratic time ruler (`γ_h² |i−j|²`) & scalar/vector coupling.**
   - Strictly monotonic recency penalties cannot favor specific nonzero relative offsets like RoPE; test pure rational multiscale rulers or learned relative-offset preferences if needed.
5. **Throughput engineering (separate from token-matched loss).**
   - ~2.9× tok/s gap (`54k` vs `153k`) widens equal-compute gap from `0.0835` to `0.2045` BPB; requires dedicated kernel/memory profiling independent of loss ablations.

## 3. Recommended Post-Phase-3 Diagnostic Ladder

Freeze larger-scale expansion until this diagnostic ladder runs on canonical `WF-M` (do NOT abandon `Sim(N)` symmetry prematurely; target `0.05` nats pure-geometric recovery as first milestone, `0.10` nats as a strong result).

### Stage A — Zero-Training Checkpoint Diagnostics on DEV (Existing 60M Checkpoints)
- Sweep readout powers `p ∈ {32, 64, 128, 256}` and exponential weighting on identical distance matrices (with and without recalibrated global sharpness `γ`) to separate calibration headroom from retrieval accuracy.
- Measure witness-on vs witness-off (with/without recalibration), token norm vs frequency, target rank, entropy, top-1 accuracy, and NLL stratified by recent-bigram presence.

### Stage B — Six Isolated Training Controls (Screen at `36M`, Confirm Winners at `60M × 3` Seeds)
Reference: canonical `WF-M` (`C=36, N=8`, `scalar_dim=330`, `LR=0.004`, `WD=0.05`, `p=32`, strict IEEE FP32, unfused AdamW, paired inits/batches/WSD forks):

1. **Lower peak LR:** `LR = 0.002`, unchanged `WD = 0.05` (isolates long-horizon LR sensitivity).
2. **Matched cumulative WD:** `LR = 0.004`, `WD = 0.0125` (matches GPT's cumulative AdamW decay exposure).
3. **Pure algebraic readout sharpness:** increase readout power `p: 32 -> 256` only.
4. **Exponential readout only:** Softmax on identical normalized squared distances (preserving `γ` parameterization/init; isolates remaining cost of algebraic output distribution).
5. **Independent scalar Q/K metric projections (pure-geometric):** budget-matched separate `W_Q, W_K` in `_ScalarAttentionBranch`, keeping algebraic attention.
6. **Attention Softmax normalization only:** replace only attention weight normalization with `softmax(-β d²)` while holding distances, time ruler, sharpness parameterization, masks, and value pathways identical. *(Important: do NOT simply flip `attn_kernel="exp_rbf"`, which confounds radial bumps, unsquared distance, temporal init, and scalar metric parameterization.)*

### Follow-Up & Experimental Discipline
- If substantial residual remains after Controls 1–6: test time ruler alone, scalar SiLU alone, vocabulary norm-bias cancellation, and a matched v0.4 reference.
- Combine the leading pure-geometric changes in a small 2-factor check (mechanisms interact), then add the strongest conventional DL mechanism on top to measure true incremental DL gain.
- Track both equal-token and equal-time metrics, keep Step 2 rolling/intact/cache/unmatched-target diagnostics on every confirmed candidate, select on DEV, and verify on a fresh locked panel.
