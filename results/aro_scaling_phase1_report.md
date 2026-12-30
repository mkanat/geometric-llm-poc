# ARO Phase 1 Scaling & Geometric Reasoning Report

**Status:** Phase 1 Complete (all training, locked Stage 3 `TEST` + full official bAbI QA1–3, and one-time `final.bin` unlock finished)  
**Repository:** `/home/mkanat/projects/ai`  
**Frozen Manifest Revision:** `58437294af133c4f801c066dde83b34360ba9cfb` (batched `babi_eval.py` landed at `0812999`, verified `< 4e-6` FP32 parity against serial `batch_size=1` with zero manifest/model/data changes)  
**Reconciled Gross Phase 1 Modal Spend:** **$59.6734** (`$60.2685` MTD billing export minus `$0.5951` recorded pre-Phase-1 baseline; **$40.33** under the `$100.00` ceiling; `0` running containers verified via `modal container list --json`)

---

## 1. Executive Summary & Core Scientific Findings

Phase 1 tested how **Axiomatic Relational Ontology (ARO)** scales across model size (`XS → S → M → L`, `2.5M → 29.2M` parameters), pretraining tokens (`6M → 18M → 60M → 180M` on FineWeb-Edu), ambient spatial dimension (`N = 3, 4, 8, 16, 32`), depth (`3L, 6L, 12L`), zero-shot context extrapolation (`L = 128 → 1024`), and supervised relational/recursive adaptation (TinyStories + counterfactual multi-hop suites + official bAbI QA1–3). Every training and evaluation run used strict IEEE `float32` (`allow_tf32=False`, zero `bf16`).

### Four Core Findings (Updated Through Locked `TEST`, Official bAbI, and `final.bin`)

| Finding | Final Phase 1 Evidence | Verdict |
|---|---|---|
| **1. Parameter–data interaction governs scaling laws (`ARO-WF`, `ARO-v0.4`, `GPT`)** | Confirmed on held-out FineWeb-Edu `final.bin` (`1,999,999` targets, `1,183` docs). Frozen DEV-fitted interaction laws beat additive laws on every family, cutting centered `final.bin` RMSE by **`2.02×`** on `ARO-WF` (`0.0302 → 0.0149` nats), `1.46×` on `ARO-v0.4` (`0.0267 → 0.0183`), and `1.40×` on `GPT` (`0.0311 → 0.0221`). At `180M`, pure zero-transcendental `ARO-WF-M` (`15.36M`) narrows to **`+0.1832` nats** behind `GPT-M` (`2.8661` vs `2.6829`), matches `ARO-WB-M` within **`+0.0112` nats** at `2.81×` throughput, and beats approximately cost-matched `WB-M 60M` (`$1.92` vs `$1.80` GPU-only, `+6.8%` cost) by **`-0.1410` nats**. | **Strong, locked `final.bin`-confirmed** |
| **2. Zero-shot length extrapolation (`128 → 1024`) depends substantially on the flat geometric witness** | On 128 held-out FineWeb-Edu docs, `ARO-WF-M 180M` improves monotonically from rolling-128 (`2.7855`) to intact `L=1024` (`2.7039`, `G_ctx = +0.0815`, `85/128` wins; distant corruption `G_dist = +0.0396`, `81/128`), while `ARO-v0.4-M` degrades (`G_ctx = -0.2856`) and `GPT-M` collapses (`6.4824`, `0/128`). Disabling the flat witness eliminates `85.9–100%` of `G_ctx` (`WF-M 180M` retains `+0.0115`, `14.1%` of its original gain) and nearly all of `G_dist` (`+0.31` to `+0.74` nats penalty). Adding a witness to `ARO-v0.4-M` yields an inactive witness (`G_ctx = +0.0052`, witness-off delta `+0.0001` nats); elevated vocabulary hubness (`hub_max = 0.273, recip5 = 0.004` vs `WF-M` `0.016 / 0.348`) is a candidate explanation. On 99 PG-19 books split by formatting heuristics, `WF-M` shows a descriptive gain on 65 clean prose books (`+0.0154 [-0.0040, +0.0362]`, trailing `GPT roll128` by `+0.137`) and a large advantage on 34 TOC/formatting books (`-2.758` nats vs `GPT roll128`). | **Strong, witness-ablation supported** |
| **3. Flat geometric witnesses learn transferable, order-insensitive relational binding** | Across **6/6 family-seed runs** (`ARO-W` and `ARO-WB`, seeds `42/43/44`) on locked `TEST` (`128` groups), flat witnesses reach **`85.4%` (`W`) / `86.5%` (`WB`)** on `D_bal_v2_u3` (**`+29.9` to `+40.6 pp`** over matched `GPT-S` at `49.8–50.0%`; `flat_w_s42` beats bare `ARO-B` `51.2%` by `+34.6 pp`) and **`65.2%` (`W`) / `85.0%` (`WB`)** on `C_p1_lex`. Disabling witnesses collapses all 7 flat `W/WB` runs to **`49.4–50.8%`**. On the exact-multiset chronological overwrite diagnostic (`D_order_v3_u4/u6`), all flat models score binary chance (**`48.0–50.8%`**) while retaining elevated 5-person candidate accuracy (**`42.4–49.6%`** on `U4` vs `GPT` `21.7–25.2%`; **`25.2–37.3%`** on `U6` vs `GPT` `18.2–19.7%`), consistent with **order-insensitive object–recipient binding rather than chronological state execution**. | **Strong, replicated, mechanism-qualified** |
| **4. Recursive geometric traversal (`J4_norel`) works on 1/3 seeds under oracle depth; learned depth weighting (`J5_norel`) and zero-shot bAbI are negative** | On locked `TEST` (`128` groups), `j4_norel_s42` under **oracle depth** achieves **`81.1%`** `C_p2_lex` (`87.1%` endpoint, `48.4%` all-4, `+31.25 pp` vs `GPT-S`, `+14.84 pp` vs `flat_w 26.4k`), **`77.9%`** `C_p3_lex` (`81.6%` endpoint, `40.6%` all-4, `+28.12 pp` vs `flat_w 26.4k`), **`94.9%`** `C_p2_same_rel`, **`78.3%`** `C_p2_k3_6f`, positive depth interactions (`dD = +11.1/+15.6 pp`), strong causal intermediate-edge swaps (`70.2%` counterfactual vs `48.9%` length/span-matched unrelated donor, `0.0%` conditional self-swap), and **zero LM degradation** (`-0.0009` nats vs untouched parent on TinyStories `final.bin`). Under autonomous `auto_h3` (without oracle depth), `j4_norel_s42` scores `49.2%` `C_p2_lex` / `77.9%` `C_p3_lex`; locked `A_lex` (`71.7%`) misses the `80%` atomic gate, and prose gate (`0.031`) narrowly misses the literal `<= 0.03` threshold. Seeds `43/44` stay near chance (`50–56%`), giving **1/3 replication** associated with a measured parent × initialization interaction. Extending atomic Phase A (`300 → 600` steps) partially recovered `s43` (`A_lex 72.5%`, `C_p2_same_rel 96.5%` on locked `TEST`), but mixed-relation `P2/P3` stayed at chance (`50.6%/51.2%`), triggering an immediate abort. Learned depth weighting (`J5_norel`) failed mixed-relation generalization (`0/3`, `49.6–50.2%`), and full official `3 × 1,000` bAbI QA1–3 shows **no consistent evidence of robust zero-shot transfer** across all families. | **Strong single-seed oracle-depth existence proof; fragile replication; `J5` & bAbI negative** |

---

## 2. Protocol, Geometric Boundary, and Frozen Manifests

### 2.1 Architectural Families & Pure-Geometry Boundary

All models share the same repaired lossless byte-level BPE tokenizer (`V = 4,096`, `0` round-trip errors on 10 MB FineWeb-Edu and TinyStories samples, `0` candidate boundary errors), `training_seq_len = 128`, WSD schedule (`100`-step linear warmup, constant peak LR, independent 10% linear cooldown to `0.1 × peak_lr`), `4,096` effective tokens/step, and strict IEEE `float32` (`allow_tf32=False`, CUDA Graph replay bitwise identical to eager).

- **`ARO-B` / `ARO-W` / `ARO-WB` / `ARO-WF` (Pure Zero-Transcendental Geometry):** Every forward/inference operation in `forward_pure_probs()` uses only Euclidean distances, ratios, algebraic kernels (`1 / (1 + d^2)`), linear time rulers, geometric witness projections, and similarity-invariant normalization—**zero `exp`, `log`, `softmax`, `sigmoid`, `tanh`, or `SiLU`**. Exact `Sim(N)` equivariance is preserved across all checkpoints (`<= 2.1e-4` FP32). External NLL accounting uses `forward()` solely to emit logarithmic scores for cross-entropy evaluation; probability generation stays strictly inside `forward_pure_probs()`.
  - `ARO-B`: Bare geometry (`use_witness=False, scalar_dim=0`), `E ∈ R^{V × C × N}` (`C = 72/144/288/384`).
  - `ARO-W`: `ARO-B` + flat geometric witness (`use_witness=True, scalar_dim=0`).
  - `ARO-WB`: `ARO-W` + emergent spatial frame + bipolar directional role frames (`use_bipolar_roles=True, use_spatial_frame=True, scalar_dim=0`).
  - **`ARO-WF`** *(promoted primary pure-algebraic scaling family)*: Dual-stream pure-algebraic Euclidean architecture (`C = 24/36/42` geometric channels paired with a `Sim(N)`-invariant scalar stream `scalar_dim = 228/330/378` using algebraic `RMSNorm` `x / sqrt(mean(x^2)+eps)` and algebraic `alg_sigmoid`/`alg_tanh` gates, emergent spatial frame, bipolar roles, linear time ruler, `alg_gap` attention/readout, and flat witness)—keeping embedding size compact (`1.18M` at `M` vs `9.44M` for `WB-M`) while reallocating parameters to the body at `2.81×` higher throughput than `ARO-WB-M`.
- **`ARO-v0.4` (Hybrid Euclidean Reference):** Exact same dual-stream layout (`C = 24/36/42, scalar_dim = 228/330/378`), but with legacy `exp_rbf` + `softmax` attention, `sigmoid`/`tanh`/`SiLU` gates, `log` time ruler, `softmax` readout, and `use_witness=False` by default.
- **`GPT` (Standard Pre-Norm RoPE Transformer):** Matched on total parameters (`S: 5.93M`, `M: 15.30M`, `L: 28.99M`), plus body-matched controls (`GPT-S-body: 1.56M`, `GPT-M-body: 6.86M`).

### 2.2 Frozen Manifests, SHA-256 Hashes, and Diagnostic Labeling

Before opening **any** locked Stage 3 `TEST` suite, full official bAbI task, or `final.bin` file, manifests, DEV-fitted scaling coefficients, per-checkpoint predictions, and prespecified contrasts were serialized and SHA-256 hashed at `git_rev = 58437294af133c4f801c066dde83b34360ba9cfb`:

- **Stage 3 Wave 3 Locked Manifest (`28` checkpoints):** `sha256 = 33051493574c4d755eec718c9c6ae9f247b880f9e511a220b3ade5539ba82aa3`
  - `pool_split="test"`, `num_groups=128` (`512` questions per core suite), `swap_groups=64`, `num_resamples=10,000` (for Wave 3 paired CIs), `babi_max_examples=0`, `strict_official_babi=True` (enforcing exact `1,000` examples per task for QA1, QA2, QA3).
  - **Secondary diagnostic cap:** `B_256` (256-token distant retrieval) and `F_dist_p2` (distant 2-hop) were evaluated at `24` groups (`96` questions) per `modal_eval.py` and are reported explicitly as **24-group secondary diagnostics**, never primary gates.
  - **bAbI exposure disclosure:** Full official bAbI QA1–3 (`3 × 1,000`) evaluation was deferred until Wave 3. Earlier subset exposure occurred in two places: Stage 1 sampled 24 examples/task from bAbI *training* files, Stage 2E sampled 24 examples/task from the official *test* files as an exploratory diagnostic (never used for model selection), and Stage 3 DEV skipped bAbI entirely (`babi_max_examples=-1`); earlier non-scaling checkpoints from a prior phase were also evaluated in `results/deep_reasoning_v1_report.md`.
  - **`J5` terminology:** `J5_norel` evaluates a **learned depth-weighting** affine mixture ($\hat X = \sum_t w_t X_t$, $w_t = h_t \prod_{j<t}(1-h_j)$) over fixed max depth `H=3` (`auto_h3`), rather than dynamic compute-saving early exit.
- **Step 9 `final.bin` Unlock Manifest (`40` FineWeb-Edu + `33` TinyStories checkpoints):** `sha256 = 95d4f8aac3c349a1b5bff12383bb03752bb3755602f31b71fd21fc2fa001c15b`
  - FineWeb-Edu `final.bin`: exact **`1,999,999` scored targets** across **`1,183` held-out documents** (`seq_len=128` including partial tail; frequency/rare split frozen to DEV top-256 token IDs).
  - TinyStories `final.bin`: exact **`999,999` scored targets** across **`4,944` held-out documents**.
  - **Bootstrap parameters:** Step 9 `final.bin` paired document-bootstrap CIs use `10,000` resamples (`seed=42`); Wave 3 locked `TEST` paired CIs use `10,000` resamples; Stage 2 long-context and geometry CIs in Sections 5–6 use `2,000` resamples.

---

## 3. FineWeb-Edu Language-Modeling Scaling Frontiers (DEV & One-Time `final.bin`)

### 3.1 Complete 40-Checkpoint Cooled Matrix (`final.bin`, `1,999,999` Targets)

*GPU-only L40S cost is computed at `$1.95/hr` (`tokens / steady_tps * 1.95/3600`, matching `fit_scaling_laws_phase1.py`; actual Modal billing including container/CPU/RAM/startup overhead and cooldown forks is reconciled separately in Section 8).*

| Model | Total Params | Body Params | L40S tok/s | Est. GPU Cost | DEV `131k` NLL | **`final.bin` NLL** | **`final.bin` BPB** | **`final.bin` PPL** | **Top-1** | Freq / Rare NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GPT-S 6M` | 5,927,316 | 4,993,428 | 311,000 | $0.01 | 3.6685 | **3.5755** | 1.8643 | 35.71 | 32.57% | 2.6972 / 5.6178 |
| `GPT-S 18M` | 5,927,316 | 4,993,428 | 311,000 | $0.03 | 3.3352 | **3.2709** | 1.7055 | 26.33 | 36.78% | 2.4414 / 5.1998 |
| `GPT-S 60M` | 5,927,316 | 4,993,428 | 311,000 | $0.10 | 3.0321 | **2.9747** | 1.5510 | 19.58 | 41.63% | 2.1880 / 4.8041 |
| `GPT-S 180M` | 5,927,316 | 4,993,428 | 311,000 | $0.31 | 2.8656 | **2.8232** | 1.4721 | 16.83 | 43.98% | 2.0714 / 4.5715 |
| `GPT-M 6M` | 15,296,490 | 13,944,810 | 172,500 | $0.02 | 3.6030 | **3.5219** | 1.8364 | 33.85 | 33.30% | 2.6459 / 5.5590 |
| `GPT-M 18M` | 15,296,490 | 13,944,810 | 172,500 | $0.06 | 3.1935 | **3.1470** | 1.6409 | 23.27 | 38.99% | 2.3239 / 5.0613 |
| `GPT-M 60M` | 15,296,490 | 13,944,810 | 172,500 | $0.19 | 2.8937 | **2.8482** | 1.4851 | 17.26 | 43.60% | 2.0861 / 4.6202 |
| `GPT-M 180M` | 15,296,490 | 13,944,810 | 172,500 | $0.57 | 2.7204 | **2.6829** | 1.3989 | 14.63 | 46.07% | 1.9631 / 4.3567 |
| `GPT-L 6M` | 28,991,466 | 27,443,178 | 90,000 | $0.04 | 3.5950 | **3.5103** | 1.8303 | 33.46 | 33.48% | 2.6341 / 5.5478 |
| `GPT-L 18M` | 28,991,466 | 27,443,178 | 90,000 | $0.11 | 3.2075 | **3.1503** | 1.6426 | 23.34 | 38.55% | 2.3360 / 5.0440 |
| `GPT-L 60M` | 28,991,466 | 27,443,178 | 90,000 | $0.36 | 2.8410 | **2.7963** | 1.4580 | 16.38 | 44.35% | 2.0465 / 4.5398 |
| `v0.4-S 6M` | 5,876,509 | 5,090,077 | 102,300 | $0.03 | 3.7670 | **3.6963** | 1.9273 | 40.30 | 31.38% | 2.7796 / 5.8281 |
| `v0.4-S 18M` | 5,876,509 | 5,090,077 | 102,300 | $0.10 | 3.3984 | **3.3497** | 1.7466 | 28.49 | 36.14% | 2.4977 / 5.3309 |
| `v0.4-S 60M` | 5,876,509 | 5,090,077 | 102,300 | $0.32 | 3.0810 | **3.0411** | 1.5857 | 20.93 | 40.53% | 2.2584 / 4.8613 |
| `v0.4-S 180M` | 5,876,509 | 5,090,077 | 102,300 | $0.95 | 2.8927 | **2.8566** | 1.4895 | 17.40 | 43.06% | 2.1215 / 4.5660 |
| `v0.4-M 6M` | 15,354,531 | 14,174,883 | 63,200 | $0.05 | 3.7146 | **3.6404** | 1.8981 | 38.11 | 32.10% | 2.7265 / 5.7656 |
| `v0.4-M 18M` | 15,354,531 | 14,174,883 | 63,200 | $0.15 | 3.3200 | **3.2822** | 1.7114 | 26.63 | 36.99% | 2.4381 / 5.2450 |
| `v0.4-M 60M` | 15,354,531 | 14,174,883 | 63,200 | $0.51 | 2.9656 | **2.9263** | 1.5258 | 18.66 | 42.23% | 2.1647 / 4.6975 |
| `v0.4-M 180M` | 15,354,531 | 14,174,883 | 63,200 | $1.54 | 2.7604 | **2.7288** | 1.4228 | 15.32 | 44.97% | 2.0217 / 4.3731 |
| `v0.4-L 6M` | 29,170,627 | 27,794,371 | 39,500 | $0.08 | 3.6972 | **3.6286** | 1.8920 | 37.66 | 32.25% | 2.7173 / 5.7479 |
| `v0.4-L 18M` | 29,170,627 | 27,794,371 | 39,500 | $0.25 | 3.2877 | **3.2531** | 1.6962 | 25.87 | 37.49% | 2.4113 / 5.2107 |
| `v0.4-L 60M` | 29,170,627 | 27,794,371 | 39,500 | $0.82 | 2.9141 | **2.8771** | 1.5001 | 17.76 | 43.00% | 2.1235 / 4.6293 |
| `ARO-WF-S 6M` | 5,877,380 | 5,090,948 | 82,000 | $0.04 | 3.6977 | **3.6567** | 1.9066 | 38.73 | 32.23% | 2.7866 / 5.6800 |
| `ARO-WF-S 18M` | 5,877,380 | 5,090,948 | 82,000 | $0.12 | 3.4262 | **3.3817** | 1.7633 | 29.42 | 35.77% | 2.5541 / 5.3063 |
| `ARO-WF-S 60M` | 5,877,380 | 5,090,948 | 82,000 | $0.40 | 3.1908 | **3.1548** | 1.6449 | 23.45 | 38.95% | 2.3555 / 5.0134 |
| `ARO-WF-S 180M` | 5,877,380 | 5,090,948 | 82,000 | $1.19 | 3.0723 | **3.0282** | 1.5789 | 20.66 | 40.58% | 2.2511 / 4.8353 |
| `ARO-WF-M 6M` | 15,356,734 | 14,177,086 | 50,700 | $0.07 | 3.7393 | **3.6707** | 1.9139 | 39.28 | 31.58% | 2.7894 / 5.7202 |
| `ARO-WF-M 18M` | 15,356,734 | 14,177,086 | 50,700 | $0.19 | 3.3525 | **3.3054** | 1.7235 | 27.26 | 36.75% | 2.4800 / 5.2250 |
| `ARO-WF-M 60M` | 15,356,734 | 14,177,086 | 50,700 | $0.64 | 3.0738 | **3.0347** | 1.5823 | 20.79 | 40.60% | 2.2549 / 4.8481 |
| **`ARO-WF-M 180M`** | **15,356,734** | **14,177,086** | **50,700** | **$1.92** | **2.9124** | **2.8661** | **1.4944** | **17.57** | **42.86%** | **2.1283 / 4.5819** |
| `ARO-WF-L 6M` | 29,173,382 | 27,797,126 | 32,500 | $0.10 | 3.6743 | **3.6226** | 1.8888 | 37.43 | 32.59% | 2.7480 / 5.6563 |
| `ARO-WF-L 18M` | 29,173,382 | 27,797,126 | 32,500 | $0.30 | 3.3265 | **3.2879** | 1.7143 | 26.79 | 37.07% | 2.4670 / 5.1969 |
| `ARO-WF-L 60M` | 29,173,382 | 27,797,126 | 32,500 | $1.00 | 3.0467 | **3.0084** | 1.5686 | 20.25 | 41.00% | 2.2332 / 4.8110 |
| `ARO-WB-S 6M` | 6,007,232 | 1,288,640 | 47,200 | $0.07 | 3.6081 | **3.5529** | 1.8525 | 34.92 | 33.28% | 2.7210 / 5.4876 |
| `ARO-WB-S 18M` | 6,007,232 | 1,288,640 | 47,200 | $0.21 | 3.3445 | **3.3062** | 1.7239 | 27.28 | 36.44% | 2.5186 / 5.1377 |
| `ARO-WB-S 60M` | 6,007,232 | 1,288,640 | 47,200 | $0.69 | 3.1491 | **3.1034** | 1.6181 | 22.27 | 39.34% | 2.3328 / 4.8952 |
| `ARO-WB-M 6M` | 16,206,492 | 6,769,308 | 18,050 | $0.18 | 3.5665 | **3.5144** | 1.8324 | 33.59 | 33.85% | 2.6820 / 5.4501 |
| `ARO-WB-M 18M` | 16,206,492 | 6,769,308 | 18,050 | $0.54 | 3.2815 | **3.2430** | 1.6910 | 25.61 | 37.36% | 2.4618 / 5.0598 |
| `ARO-WB-M 60M` | 16,206,492 | 6,769,308 | 18,050 | $1.80 | 3.0491 | **3.0071** | 1.5680 | 20.23 | 40.74% | 2.2588 / 4.7473 |
| `ARO-WB-M 180M` | 16,206,492 | 6,769,308 | 18,050 | $5.40 | 2.8929 | **2.8549** | 1.4886 | 17.37 | 42.77% | 2.1373 / 4.5235 |

**Additional Stage 1–2D DEV Anchor Controls (`131k` DEV):**
- **Bare vs Witness promotion (`S`, `lr=0.006`):** `ARO-W-S 18M` (`3.3699`) beats `ARO-B-S 18M` (`3.4398`) by `-0.0700` nats (and at `lr=0.009` on seeds `42/43`: `-0.0581 / -0.0566`). At `60M`: `ARO-WB-S 3.1491`, `ARO-W-S 3.1756`, `ARO-B-S 3.1761` (where `ARO-B-S` fails `L=1024`, `G_ctx = -0.1579`).
- **XS (`2.55M`) & Body-Matched GPT controls (`18M` DEV):** `ARO-W-XS` (`3.4839`) vs `GPT-XS` (`3.4449`) vs `v0.4-XS` (`3.5193`); `GPT-S-body` (`1.56M`, `1.12M` body) scores `3.5425` (trailing `ARO-W-S` `3.3699` by `+0.1726`); `GPT-M-body` (`6.86M`, `5.98M` body) scores `3.3260` (trailing `ARO-W-M` `3.3081` and `ARO-WB-M` `3.2815`). This confirms that large unfactored `C×N` embeddings initially gave `ARO-W/WB` an advantage over body-matched `GPT` at `6M–18M`, whereas `ARO-WF`'s compact geometric constellation + invariant scalar stream unlocks steeper high-data scaling at `60M–180M` (`2.81×` faster than `WB-M`).
- **Training stability:** `ARO-WF-M 180M` and `ARO-WF-L 60M` completed with zero NaNs/infs. Across their complete training segments, `ARO-WF-M 180M` recorded `67` clipped steps (whole-run max grad norm `1.351`; sampled log max `0.91`), and `ARO-WF-L 60M` recorded `1` clipped step (whole-run max `1.022`; sampled log max `0.80`).

### 3.2 Prespecified Held-Out Contrasts on `final.bin` (`10,000` Document-Bootstrap Resamples, `seed=42`)

| Prespecified Contrast | `final.bin` Δ NLL | 95% Bootstrap CI | Interpretation |
|---|---:|---:|---|
| **`WF-M 180M` vs `WB-M 180M`** | **`+0.0112`** | **`[+0.0088, +0.0136]`** | Entire 95% CI strictly `< 0.02` nats while `WF-M` runs `2.81×` faster (`$1.92` vs `$5.40` GPU-only) |
| **`WF-M 180M` vs `WB-M 60M` (approx. cost-matched)** | **`-0.1410`** | **`[-0.1448, -0.1373]`** | Decisive cost-efficiency win for `ARO-WF` (`$1.92` vs `$1.80` GPU-only, `+6.8%` GPU cost) |
| `v0.4-M 180M` vs `GPT-M 180M` | `+0.0459` | `[+0.0434, +0.0484]` | Hybrid Euclidean attention within `0.046` nats of standard RoPE GPT |
| `WF-M 180M` vs `GPT-M 180M` | `+0.1832` | `[+0.1793, +0.1874]` | Pure zero-transcendental gap narrows at `M/180M` (vs `+0.2049` at `S/180M` and `+0.2121` at `L/60M`) |
| `v0.4-S 180M` vs `GPT-S 180M` | `+0.0334` | `[+0.0308, +0.0358]` | Hybrid gap at `S/180M` |
| `WF-S 180M` vs `GPT-S 180M` | `+0.2049` | `[+0.2014, +0.2085]` | Pure zero-transcendental gap at `S/180M` |
| `v0.4-L 60M` vs `GPT-L 60M` | `+0.0808` | `[+0.0781, +0.0835]` | `L` scale at `60M` (under-trained regime) |
| `WF-L 60M` vs `GPT-L 60M` | `+0.2121` | `[+0.2087, +0.2156]` | `L` scale at `60M` |
| `WF-L 60M` vs `WF-M 60M` | `-0.0263` | `[-0.0276, -0.0249]` | Positive `M→L` gain at `60M` (half of `GPT`'s `-0.0519` at `60M`, consistent with `WF`'s stronger `P×D` interaction) |
| `v0.4-L 60M` vs `v0.4-M 60M` | `-0.0493` | `[-0.0509, -0.0478]` | Matches `GPT`'s `M→L` gain at `60M` |
| `GPT-L 60M` vs `GPT-M 60M` | `-0.0519` | `[-0.0536, -0.0502]` | Baseline `M→L` gain at `60M` |

---

## 4. Additive vs. Interaction Scaling Laws

We fit both standard Chinchilla-style additive laws and a bilinear base-2 log-interaction law to the 11 cooled DEV points per complete family (`S/M` at `{6M, 18M, 60M, 180M}` + `L` at `{6M, 18M, 60M}`, centered at $P_0 = 15\text{M}$ for `p_total` and $P_0 = 14\text{M}$ for `p_body`, with $D_0 = 60\text{M}$):

$$L_{\text{add}}(P, D) = E + A(P/P_0)^{-\alpha} + B(D/D_0)^{-\beta}, \qquad L_{\text{int}}(P, D) = L_{\text{add}}(P, D) + \gamma \log_2(P/P_0)\log_2(D/D_0).$$

### 4.1 Frozen DEV Fits, Forward Holdouts, and `final.bin` Held-Out Document Generalization

*Interpretive note:* Evaluating the frozen DEV fits on `final.bin` tests generalization to **held-out documents from the same corpus** across all 11 checkpoints (where `final.bin` is uniformly easier than `DEV` by `-0.045` to `-0.060` nats). The **DEV forward `180M` holdout** (fit exclusively on the 9 points `{6M, 18M, 60M}`, predicting unseen `180M`) supplies the direct evidence for **long-horizon data extrapolation**.

| Family | DEV Fit RMSE (Add / Int) | DEV `p_body` RMSE (Add / Int) | DEV Forward `180M` Err `S / M` (Add → Int) | DEV Forward `L` `60M` Err (Add → Int) | `final - DEV` Shift | **Frozen DEV→`final.bin` Raw RMSE (Add → Int)** | **Frozen DEV→`final.bin` Centered RMSE (Add → Int)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`GPT`** | `0.0247 / 0.0130` | `0.0247 / 0.0129` | `-0.088 / -0.047` → **`-0.024 / -0.061`** | `+0.007` → `-0.013` | `-0.0595` | `0.0669` → **`0.0634`** | `0.0311` → **`0.0221`** (`1.40×`) |
| **`ARO-v0.4`** | `0.0204 / 0.0071` | `0.0204 / 0.0071` | `-0.093 / -0.043` → **`-0.042 / -0.050`** | `+0.030` → `+0.019` | `-0.0471` | `0.0542` → **`0.0506`** | `0.0267` → **`0.0183`** (`1.46×`) |
| **`ARO-WF`** | `0.0334 / 0.0171` | `0.0334 / 0.0170` | `-0.091 / +0.015` → **`-0.020 / +0.006`** | `+0.005` → `-0.011` | `-0.0450` | `0.0541` → **`0.0474`** | `0.0302` → **`0.0149`** (**`2.02×`**) |

- **Why the negative interaction $\gamma < 0$ matters empirically:** On `final.bin`, the observed `S → M` NLL gain grows substantially with training tokens for `ARO-WF` (**`-0.0140` at `6M` → `+0.0763` at `18M` → `+0.1201` at `60M` → `+0.1621` at `180M`**, surpassing `GPT`'s `+0.1403` and `v0.4`'s `+0.1278` at `180M`). Meanwhile, `WF-M`'s late-stage data gain (`60M → 180M`) reaches **`g_D = 0.1063` nats/doubling** (edging `GPT-M` at `0.1043`; `v0.4-M` `0.1246`, `WB-M` `0.0961`). Pure zero-transcendental `ARO-WF` exhibits a higher early-token penalty at larger sizes (`6M`), followed by steeper marginal returns at higher token counts (`60M–180M`).
- **Loss-floor (`E`) identifiability profile (DEV, `p_total`):** Because 11 points cannot uniquely pin $E$ without `1B+` tokens, we profiled fixed $E \in \{1.5, 1.8, 2.0, 2.2, 2.5\}$. Across `E = 1.5..2.2`, the interaction term stays tightly negative and cuts RMSE roughly in half on every family:
  - `GPT`: $\gamma \in [-0.0161, -0.0125]$, interaction RMSE `0.0136–0.0168` vs additive `0.0249–0.0292`.
  - `ARO-v0.4`: $\gamma \in [-0.0137, -0.0095]$, interaction RMSE `0.0071–0.0128` vs additive `0.0209–0.0219`.
  - `ARO-WF`: $\gamma \in [-0.0195, -0.0187]$, interaction RMSE `0.0171–0.0176` vs additive `0.0338–0.0340`.
- **USD Pareto Frontier Fits (DEV, GPU-only `$1.95/hr`):** $L(\$) = E + K \cdot \$^{-\kappa}$ gives `GPT`: $\kappa = 0.210$ (`rmse=0.041`), `v0.4`: $\kappa = 0.160$ (`rmse=0.074`), `WF`: $\kappa = 0.120$ (`rmse=0.064`). Note that `WF`'s slower uncompiled throughput (`50.7k` vs `GPT`'s `172.5k` tok/s) currently dominates its USD exponent—motivating the Phase 2 compiler optimizations in Section 8.2.

### 4.2 Retrospective Refits on `final.bin` *(Clearly Labeled Retrospective — Post-Unlock)*

Refitting the 11-point surface directly on `final.bin` yields similar interaction strength and RMSE reductions:

| Family (`final.bin`, `p_total`) | Additive (`E, alpha, beta, rmse`) | Interaction (`E, alpha, beta, gamma, rmse`) | Max Abs Err (Add → Int) |
|---|---|---|---|
| `GPT` *(retrospective)* | `E=2.20, a=0.910, b=0.325, rmse=0.0251` | `E=1.99, a=0.715, b=0.280, g=-0.0145, rmse=0.0131` | `0.0451 → 0.0209` |
| `ARO-v0.4` *(retrospective)* | `E=2.03, a=0.780, b=0.265, rmse=0.0223` | `E=1.63, a=0.325, b=0.230, g=-0.0134, rmse=0.0109` | `0.0381 → 0.0178` |
| `ARO-WF` *(retrospective)* | `E=2.50, a=0.810, b=0.345, rmse=0.0295` | `E=2.11, a=0.310, b=0.290, g=-0.0180, rmse=0.0132` | `0.0582 → 0.0287` |

---

## 5. Zero-Shot Length Extrapolation (`L = 128 → 1024`) & Stratified PG-19

Every model was trained strictly at `L = 128` and evaluated zero-shot on identical target tokens (`32`-token target windows at position `992..1024`) under: (i) **Rolling-128** (exact in-distribution 128-token sliding context), (ii) **Intact `L=1024`**, and (iii) **Corrupt-Oldest-Half `L=1024`** (replacing tokens `0..512` with unrelated text to test causal distant use). $G_{\text{ctx}} = \text{NLL}_{\text{roll128}} - \text{NLL}_{1024}$ (positive = better than rolling-128); $G_{\text{dist}} = \text{NLL}_{\text{corrupt}} - \text{NLL}_{1024}$ (positive = causal distant reliance). CIs in Section 5 use `2,000` document-bootstrap resamples unless noted.

### 5.1 FineWeb-Edu Natural Documents (`128` Held-Out Long Docs, `L = 1024`)

| Checkpoint | Rolling-128 | Intact `L=512` | Intact `L=1024` | **$G_{\text{ctx}}$ [95% CI]** | Wins | **$G_{\text{dist}}$ [95% CI]** | Pos |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ARO-WF-M 180M`** | `2.7855` | `2.7282` | **`2.7039`** | **`+0.0815 [+0.052, +0.116]`** | **`85/128`** | **`+0.0396 [+0.021, +0.062]`** | **`81/128`** |
| `ARO-WB-M 180M` | `2.7668` | `2.7120` | **`2.6880`** | `+0.0789 [+0.050, +0.112]` | `84/128` | `+0.0398 [+0.022, +0.062]` | `91/128` |
| `ARO-WF-S 180M` | `2.9586` | `2.9020` | **`2.8857`** | `+0.0729 [+0.039, +0.113]` | `75/128` | `+0.0495 [+0.030, +0.075]` | `85/128` |
| `ARO-WF-L 60M` | `2.9504` | `2.8939` | **`2.8698`** | `+0.0806 [+0.052, +0.113]` | `81/128` | `+0.0427 [+0.025, +0.065]` | `84/128` |
| `ARO-v0.4-M 180M` | `2.6257` | `2.7341` | `2.9113` | `-0.2856 [-0.343, -0.232]` | `11/128` | `+0.0609 [+0.045, +0.077]` | `103/128` |
| `ARO-v0.4-S 180M` | `2.7747` | `2.8435` | `3.0245` | `-0.2499 [-0.299, -0.202]` | `11/128` | `+0.0965 [+0.075, +0.119]` | `107/128` |
| `ARO-v0.4-L 60M` | `2.7923` | `2.7952` | `2.8695` | `-0.0771 [-0.117, -0.042]` | `38/128` | `+0.0529 [+0.039, +0.068]` | `98/128` |
| `GPT-M 180M` | `2.5847` | `6.0838` | `6.4824` | `-3.8978 [-4.036, -3.760]` | `0/128` | `+0.1228 [+0.053, +0.194]` | `83/128` |
| `GPT-S 180M` | `2.7470` | `7.0887` | `7.0021` | `-4.2551 [-4.394, -4.117]` | `0/128` | `+0.1347 [+0.079, +0.194]` | `82/128` |
| `GPT-L 60M` | `2.7285` | `4.4108` | `4.7107` | `-1.9823 [-2.088, -1.872]` | `0/128` | `+0.2517 [+0.203, +0.299]` | `105/128` |

### 5.2 Formatting-Heuristic Stratified PG-19 (`99` Books = `65` Clean Prose vs `34` TOC/Formatting)

Because PG-19 books mix clean literary prose with repetitive table-of-contents / chapter-formatting headers, we split the 99 books into formatting-heuristic subsets (model-independent text rules) before reporting:

| Formatting-Heuristic Subset & Model (`180M` / `L-60M`) | Rolling-128 Mean | Intact `L=1024` Mean | $G_{\text{ctx}}$ (Wins) | Intact `L=1024` vs `GPT roll128` (Wins) |
|---|---:|---:|---:|---:|
| **65 Clean Prose (`180M`) — `GPT-M`** | **`3.3866`** | `7.5313` | `-4.1447` | *(baseline)* |
| **65 Clean Prose (`180M`) — `ARO-WF-M`** | `3.5390` | **`3.5237`** | `+0.0154` *(descriptive)* (`31/65`) | `+0.1371` (`13/65`) |
| **65 Clean Prose (`180M`) — `ARO-WB-M`** | `3.5463` | `3.5323` | `+0.0140` *(descriptive)* (`38/65`) | `+0.1457` (`15/65`) |
| **65 Clean Prose (`180M`) — `ARO-v0.4-M`** | `3.3977` | `3.5648` | `-0.1672` (`12/65`) | `+0.1783` (`16/65`) |
| **34 TOC / Formatting (`180M`) — `GPT-M`** | `5.2808` | `6.5496` | `-1.2687` | *(baseline)* |
| **34 TOC / Formatting (`180M`) — `ARO-WF-M`** | `2.9252` | **`2.5233`** | **`+0.4020`** (`28/34`) | **`-2.7576`** (`29/34`) |
| **34 TOC / Formatting (`180M`) — `ARO-WB-M`** | `3.9409` | `3.8650` | `+0.0759` (`19/34`) | `-1.4158` (`28/34`) |
| **34 TOC / Formatting (`180M`) — `ARO-v0.4-M`** | `2.1929` | `2.3655` | `-0.1727` (`11/34`) | `-2.9153` (`30/34`) |
| **65 Clean Prose (`L-60M`) — `WF-L` vs `v0.4-L` vs `GPT-L`** | `3.735 / 3.545 / 3.454` | `3.718 / 3.619 / 5.466` | `+0.017 / -0.074 / -2.012` | `+0.264 / +0.165` vs `GPT-L roll` |
| **34 TOC / Formatting (`L-60M`) — `WF-L` vs `v0.4-L` vs `GPT-L`** | `2.589 / 2.691 / 3.741` | `2.514 / 2.399 / 5.449` | `+0.075 / +0.291 / -1.707` | `-1.228 / -1.342` vs `GPT-L roll` |

**Honest takeaway:** Unstratified PG-19 (`WF-M 3.180` vs `GPT-M roll128 4.037`) overstates prose performance due to repetitive TOC/formatting books. On the 65 clean-prose subset, `GPT-M` with rolling-128 leads `WF-M L=1024` by `0.137` nats, and `WF-M`'s clean-prose `L=1024` gain (`+0.0154 [-0.0040, +0.0362]` under 10k bootstrap) is descriptive (CI spans zero), whereas on FineWeb-Edu `WF-M 180M` achieves a clear statistically positive `+0.082` nats (`+0.0815 [+0.052, +0.116]`).

---

## 6. Geometric Diagnostics: Dimension `N`, Depth Synergy, Witness Ablation & Hubness

### 6.1 Ambient Spatial Dimension Sweep (`N = 3, 4, 8, 16, 32`, Copied Initial Body Weights)

Holding body architecture fixed (`C = 144, 6L`, `1.164M` body params for `ARO-W` and `1.289M` for `ARO-WB`) and copying initial body weights across `N`:

| Config (`seed=42`) | Total Params | `6M` DEV NLL | `18M` DEV NLL | $d_{\text{eff}}$ (`d_eff / N`) | `Sim(N)` Err | `L=1024` $G_{\text{ctx}}$ (`18M`) |
|---|---:|---:|---:|---:|---:|---:|
| `ARO-W N=3` | `2.93M` | `3.6992` | — | `2.998` (`99.9%`) | `2.1e-5` | — |
| `ARO-W N=4` | `3.52M` | `3.6668` | `3.4257` | `3.960` (`99.0%`) | `3.1e-5` | `+0.1195` |
| `ARO-W N=8` *(anchor)* | `5.88M` | `3.6228` | `3.3699` | `7.859` (`98.2%`, 60M) | `6.5e-5` | `+0.1007` (60M) |
| `ARO-W N=16` | `10.60M` | `3.5925` | `3.3173` | `15.446` (`96.5%`) | `9.9e-5` | `+0.1174` |
| `ARO-W N=32` | `20.04M` | `3.5566` | `3.2682` | `30.004` (`93.8%`, 18M) | `7.2e-5` | `+0.1133` |
| `ARO-WB N=4 / 8 / 16` (`s42`) | `3.65 / 6.01 / 10.73M` | `3.6289 / 3.6081 / 3.5750` | `3.3831 / 3.3445 / 3.3143` | `98.9% / 98.2% / 95.5%` | `<= 5.9e-5` | `+0.113 / +0.109 / +0.107` *(s43 N=8: `+0.118`)* |
| **Frozen-Vocab `ARO-W N=4 / 8 / 16`** (`6M`) | fixed random $E_v$ | **`4.5192 → 4.2910 → 4.1927`** | — | `100.0%` | `<= 2.1e-4` | — |

- **Monotonic paired gains (`18M`, `2,000` bootstrap resamples):** `W N=16 vs N=8 = -0.0525 [-0.0583, -0.0449]`; `W N=4 vs N=8 = +0.0558 [+0.0506, +0.0624]`; `W N=32 vs N=16 (6M) = -0.0359 [-0.0408, -0.0305]`; `WB N=16 vs N=8 = -0.0301 [-0.0445, -0.0152]`.
- **Genuine geometric bandwidth, not merely embedding capacity:** Even with **frozen random vocabularies**, `N = 4 → 16` improves NLL by **`-0.3265 [-0.3395, -0.3096]` nats**, and trained models utilize `93.8–99.9%` of ambient spatial rank ($d_{\text{eff}}/N$).
- **Exact isometric lifting verified on trained checkpoints:** Lifting trained models into higher ambient dimension (`3→8`, `4→8`, `8→16`, `8→32`, `16→32`) preserves predictions to **`fp32 max prob err = 5.4e-6 .. 4.1e-5`**, **`fp64 max prob err = 4.5e-15 .. 3.6e-14`**, and **`100.0%` top-1 agreement**.
- **Subspace pruning (`stage2bc_eval_report.json`):** Projecting trained `N=8`, `N=16`, and `N=32` embeddings onto their top-$k$ principal components degrades NLL sharply (e.g., `N=16` `k=16→12→8→4`: `3.439 → 3.619 → 4.226 → 6.593`, comparable to random $k$-subspaces `3.674 / 4.142 / 6.195`), supporting distributed representation across spatial dimensions rather than low-rank collapse (without proving strict isotropy).

### 6.2 Depth × Bipolar Role Synergy (`3L → 6L → 12L`, Fixed `4.72M` Embeddings, `18M` Tokens)

| Family (`C=144, N=8`) | `3L` (`18M`) | `6L` (`18M`) | `12L` (`18M`) | `3L → 12L` Gain | `6L → 12L` Paired CI |
|---|---:|---:|---:|---:|---:|
| `ARO-W` | `3.4016` | `3.3699` | `3.3559` | `-0.0457` | `-0.0140 [-0.0195, -0.0093]` |
| **`ARO-WB`** | `3.3813` | `3.3445` | **`3.3128`** | **`-0.0685`** (**`1.50×`**) | **`-0.0316 [-0.0379, -0.0266]`** |

At `12L`, `ARO-WB` beats `ARO-W` by **`-0.0430 [-0.0483, -0.0361]` nats**; compared against `GPT-S 18M`, the paired difference is `-0.0224 [-0.0486, +0.0085]` (CI spans zero—no detected difference, noting `WB-12L` has `7.26M` total / `2.54M` body params vs `GPT-S` `5.93M` / `4.99M` body).

### 6.3 Q3 Diagnostic: Witness-Off Ablation & Vocabulary Hubness Observations

| Checkpoint | `L=1024` Intact (Witness ON) | `L=1024` Intact (Witness OFF) | $G_{\text{ctx}}$ (ON → OFF) | $G_{\text{dist}}$ (ON → OFF) | Vocab `hub_max` | Unique NN | Reciprocal NN |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ARO-WF-M 60M` | `2.8898` | `3.3926` (`+0.503`) | `+0.0827 → -0.0001` | `+0.0396 → +0.0011` | **`0.020`** | **`0.852`** | **`0.336`** |
| `ARO-WF-M 180M` | `2.7039` | `3.0113` (`+0.307`) | `+0.0815 → +0.0115` | `+0.0396 → +0.0005` | **`0.016`** | **`0.898`** | **`0.348`** |
| `ARO-WF-L 60M` | `2.8698` | `3.6117` (`+0.742`) | `+0.0806 → +0.0027` | `+0.0427 → +0.0018` | **`0.016`** | **`0.879`** | **`0.313`** |
| `ARO-WB-M 60M` | `2.8317` | `3.3530` (`+0.521`) | `+0.0908 → -0.0010` | `+0.0474 → +0.0006` | `0.082` | `0.488` | `0.152` |
| `ARO-WB-M 180M` | `2.6880` | `3.1866` (`+0.499`) | `+0.0789 → +0.0034` | `+0.0398 → +0.0003` | `0.063` | `0.422` | `0.098` |
| **`v0.4-M + witness 18M`** *(239/239 shared init)* | `3.2834` | `3.2835` (`+0.0001`) | `+0.0052 → +0.0047` | `+0.0243 → +0.0242` | **`0.273`** | **`0.223`** | **`0.004`** |
| `v0.4-L 60M` (no witness) | `2.8695` | — | `-0.0771` | `+0.0529` | `0.332` | `0.203` | `0.027` |

**Interpretation:** Witness-off ablations demonstrate substantial dependence on the flat witness in `ARO-WF` and `ARO-WB`: disabling it removes `85.9%` (`WF-M 180M`, retaining `+0.0115` of `+0.0815`) to `~100%` (`WF-M 60M`, `WB-M 60M`) of `G_ctx`, removes virtually all of `G_dist`, and degrades `L=1024` NLL by `0.31–0.74` nats. Conversely, attaching the same witness to `ARO-v0.4-M` leaves the witness functionally inactive (`+0.0001` nats witness-off delta). Elevated vocabulary hubness in `v0.4` (`27.3%` top-1 hub share, `0.4%` reciprocal NN at `18M`) is a strong **candidate explanation** for witness inactivity, though this experiment does not isolate softmax attention from other `v0.4` differences as the sole causal driver.

---

## 7. Stage 3: Locked `TEST` (`128` Groups), Official bAbI QA1–3 & TinyStories `final.bin`

All Stage 3 models were adapted from cooled `6M`-token TinyStories `S` parents (`seeds 42, 43, 44`). Wave 3 unlocked the frozen `TEST` vocabulary/templates (`128` counterfactual groups = `512` binary questions per core suite; `24` groups for secondary `B_256`/`F_dist_p2`), `64`-group causal swaps with all 5 donor controls, and the full official `3 × 1,000` bAbI QA1–3 test sets.

### 7.1 Flat Geometric Witnesses: Replicated Relational Binding — Order-Insensitive Pattern

| Model Family (Locked `TEST`, `128` grps) | `A_lex` | `C_p1_lex` | `C_p2_lex` | `D_bal_v2_u3` (`all4` \| `c5`) | `D_bal_v2_u5` (`all4` \| `c5`) | `D_order_v3_u4` (`c5`) | `D_order_v3_u6` (`c5`) | `D_bal_v2_u3` Witness-OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`flat_w` (`19.2k`, s42/43/44)** | `58.6/60.2/58.2` (59.0) | `63.9/65.4/66.2` (65.2) | `49.8/50.2/50.8` (50.3) | **`85.7/83.6/86.7`** (`85.4` \| `63/61/65` \| `65/71/69`) | **`78.3/76.0/76.2`** (`76.8` \| `48/42/41` \| `45/48/37`) | **`49.8/50.0/48.0`** (`47.5/42.4/43.8`) | `49.6/49.6/50.4` (`28.5/28.1/29.9`) | **`50.2 / 49.6 / 49.8`** |
| **`flat_w_s42` (`26.4k` ctrl)** | `62.1` | `71.3` | `66.2` (`21.9` a4) | **`88.3`** (`69.5` \| `71.3`) | **`80.3`** (`49.2` \| `49.4`) | `49.6` (`48.2`) | `49.6` (`31.4`) | **`50.4`** |
| **`flat_wb` (`19.2k`, s42/43/44)** | `65.8/65.0/68.8` (66.5) | **`81.6/80.9/92.6`** (`85.0`) | `62.7/50.0/70.7` (61.1) | **`79.9/90.4/89.3`** (`86.5` \| `48/73/67` \| `58/74/72`) | **`75.8/90.6/76.0`** (`80.8` \| `39/71/36` \| `32/51/42`) | **`50.2/50.6/50.4`** (`49.6/48.2/44.1`) | `49.6/50.8/50.8` (`37.3/28.5/25.2`) | **`49.8 / 49.4 / 50.8`** |
| `flat_b_s42_eq` (bare ARO-B) | `50.2` | `50.2` | `49.0` | `51.2` (`0.0` \| `25.2`) | `50.4` (`0.0` \| `14.8`) | `50.6` (`39.6`) | `50.0` (`22.1`) | — |
| `gpt_s` (`19.2k`, s42/43/44) | `50.4/49.8/49.8` (50.0) | `50.6/49.8/50.4` (50.3) | `49.8/50.0/49.8` (49.9) | `50.0/49.8/49.8` (`0.0` \| `21–22`) | `50.0/49.6/50.0` (`0.0` \| `21`) | `49.8/50.0/50.0` (`25.2/23.0/21.7`) | `49.8/50.0/50.0` (`19.7/18.2/19.7`) | — |
| `gpt_s42` (`26.4k` ctrl) | `49.4` | `50.0` | `49.8` | `50.0` (`0.0` \| `24.0`) | `50.0` (`0.0` \| `20.9`) | `50.0` (`25.0`) | `50.0` (`17.6`) | — |
| Untouched Parents (`W/WB/GPT s42`) | `50.6/50.4/50.4` | `51.8/50.0/49.8` | `50.4/50.2/49.8` | `50.6/52.5/49.6` | `49.2/51.4/49.8` | `49.6/50.6/49.8` | `50.2/48.8/49.8` | — |

**Paired 10k-Resample Locked `TEST` Contrasts:**
- `D_bal_v2_u3`: `flat_w` vs `gpt` = **`+35.74 pp [+32.23, +39.26]`** (`s42`), **`+33.79 pp [+30.08, +37.50]`** (`s43`), **`+36.91 pp [+33.40, +40.23]`** (`s44`); `flat_wb_s42` vs `gpt_s42` = **`+29.88 pp [+26.17, +33.59]`** (across all 6 `W/WB` runs, matched-GPT advantages span **`+29.9` to `+40.6 pp`**); `flat_w_s42` vs `flat_b_s42_eq` = **`+34.57 pp [+30.86, +38.28]`**.
- `C_p1_lex`: `flat_w_s42` vs `gpt_s42` = **`+13.28 pp [+10.35, +16.41]`**; `flat_wb_s44` vs `gpt_s44` = **`+42.19 pp [+39.65, +44.73]`**.
- `D_order_v3_u4`: `flat_w_s42` vs `gpt_s42` = **`+0.00 pp [-1.37, +1.37]`**.

**Interpretation of `D_order_v3`:** During Wave 2 review, a local audit showed `D_bal_v2` admitted an unordered substring heuristic (`100% U3 / 99.4% U5` on DEV). Adding `D_order_v3` (source-free transfers with **exact identical unordered sentence multisets** across counterfactual twins) showed that flat geometric witnesses score binary chance (`48.0–50.8%`) while lifting 5-person candidate accuracy well above matched `GPT-S` (**`42.4–49.6%`** vs `21.7–25.2%` on `U4`, and **`25.2–37.3%`** vs `18.2–19.7%` on `U6`). This pattern is consistent with **transferable, order-insensitive object–recipient binding** (identifying candidate owners linked to the queried object without resolving which assignment occurred later), rather than chronological overwrite execution.

### 7.2 Recursive Geometric Traversal (`J4_norel`), Wave 2.5 Rescue, and Learned Depth Weighting (`J5_norel`)

| Checkpoint (`Mode`, `128` grps) | `A_lex` | `C_p1_lex` | `C_p2_lex` (`all4`) | `C_p3_lex` (`all4`) | `C_p2_same_rel` | `C_p2_k3_6f` | `C_p4_extrap` | `E_d0 / E_d2` | `B_256 / F_dist` *(24g)* | Prose / Unans Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`j4_norel_s42`** *(oracle)* | **`71.7`** (`82.2` ep) | **`77.7`** (`90.6` ep) | **`81.1`** (`48.4` \| `87.1` ep) | **`77.9`** (`40.6` \| `81.6` ep) | **`94.9`** (`82.8`) | **`78.3`** (`35.9`) | `50.0` | `61.9 / 55.1` | `54.2 / 53.1` | `0.031 / 0.422` |
| `j4_norel_s42` *(auto_h3, no oracle)* | — | — | `49.2` | `77.9` | — | — | — | — | — | `0.031 / 0.422` |
| `j4_norel_s43` *(oracle)* | `53.9` | `52.5` | `50.8` (`0.0`) | `50.2` (`0.0`) | `49.6` | `50.0` | `49.8` | `54.9 / 50.4` | `51.0 / 50.0` | `0.060 / 0.294` |
| `j4_norel_s44` *(oracle)* | `52.1` | `55.7` | `50.4` (`0.0`) | `50.2` (`0.0`) | `50.0` | `50.0` | `50.0` | `51.6 / 50.8` | `53.1 / 50.0` | `0.048 / 0.263` |
| **`j4_norel` 3-seed mean** *(oracle)* | `59.2` | `62.0` | `60.7` | `59.4` | `64.8` | `59.4` | `49.9` | `56.1 / 52.1` | `52.8 / 51.0` | `0.046 / 0.326` |
| `j4_norel_longA_s43` *(W2.5, oracle)* | **`72.5`** | `54.5` | `50.6` (`0.0`) | `51.2` (`0.0`) | **`96.5`** (`89.8`) | `50.6` | `49.8` | `70.7 / 53.7` | `51.0 / 50.0` | `0.043 / 0.354` |
| `j5_norel_s42` *(auto_h3)* | `71.7` | **`79.5`** | `49.6` (`0.0`) | `50.2` (`0.0`) | **`95.1`** (`89.1`) | `49.8` | `49.8` | `59.8 / 50.8` | `54.2 / 50.0` | `0.051 / 0.318` |
| `j5_norel_s42` *(oracle)* | `71.5` | `79.5` | `49.8` (`0.0`) | `50.0` (`0.0`) | `95.9` (`89.1`) | — | — | — | — | — |
| `j5_norel_s43 / s44` *(auto_h3)* | `53.3 / 54.1` | `52.1 / 54.5` | `50.0 / 50.2` | `49.8 / 50.0` | `50.0 / 50.0` | `50.4 / 50.0` | `50.0 / 50.2` | `54.5/51.2; 52.0/50.8` | `51.0/51.0; 54.2/50.0` | `0.067/0.299; 0.060/0.287` |
| `j4_curr_s42 / 43 / 44` *(oracle)* | `76.2 / 68.2 / 52.9` | `52.0 / 51.8 / 55.1` | `50.4 / 50.8 / 50.2` | `50.2 / 50.4 / 50.0` | **`100.0 / 98.6`** / `49.8` | `49.4 / 50.6 / 50.2` | `49.6..50.0` | `81.4/62.5 (s42)` | `52–54 / 50` | `0.049–0.069 / 0.292–0.307` |
| `wb_j4_norel_s42` *(oracle)* | `54.3` | `50.6` | `49.8` (`0.0`) | `50.0` (`0.0`) | `49.8` | `50.0` | `49.8` | `49.4 / 51.0` | `50.0 / 50.0` | `0.063 / 0.301` |

#### Detailed Audit of `j4_norel_s42` on Locked `TEST`
1. **Paired multi-hop superiority over controls (oracle depth, `10k` bootstrap):**
   - `C_p2_lex`: **`+31.25 pp [+27.73, +34.77]`** vs `gpt_s42`, **`+14.84 pp [+10.16, +19.34]`** vs `flat_w_s42_26400`.
   - `C_p3_lex`: **`+27.93 pp [+24.22, +31.64]`** vs `gpt_s42`, **`+28.12 pp [+24.61, +31.65]`** vs `flat_w_s42_26400`.
   - Note that `j4_norel_s42` is a fixed-depth (`oracle`) model; when evaluated at fixed depth `H=3` (`auto_h3`), `C_p3_lex` remains `77.9%` while `C_p2_lex` drops to `49.2%` (overshooting by one hop).
2. **Depth interactions & hop contrasts (locked `TEST`, oracle depth):**
   - `p1_vs_p2_lex`: $R_{\text{deep}} = +23.0\text{ pp}$, $C_{\text{deep}} = +23.6\text{ pp}$, $\Delta_{\text{depth}} = +11.1\text{ pp}\;[+6.2, +15.8]$; `H2 - H1` = **`+30.7 pp [+26.8, +34.4]`**.
   - `p1_vs_p3_lex`: $R_{\text{deep}} = +27.5\text{ pp}$, $C_{\text{deep}} = +27.7\text{ pp}$, $\Delta_{\text{depth}} = +15.6\text{ pp}\;[+11.1, +19.9]$; `H3 - H2` = **`+27.0 pp [+22.9, +31.1]`**.
   - `d0_vs_d2_lex` (syntax): negative ($\Delta_{\text{depth}} = -4.3\text{ pp}$), and `C_p4_extrap` (4-hop zero-shot depth extrapolation) remains chance (`50.0%`).
3. **DEV→TEST generalization gap & missed literal gates:** On `DEV` (`64` groups), `j4_norel_s42` scored `82.4% A_lex`, `96.9% C_p1_lex`, `96.9% C_p2_lex`, `98.0% C_p3_lex`. On locked `TEST` (`128` groups), final accuracy drops ~`11–20 pp` (`71.7% / 77.7% / 81.1% / 77.9%`), missing the `80%` locked atomic-competency gate (`71.7% < 80%`), although the recursive endpoint itself remains substantially stronger (`82.2% / 90.6% / 87.1% / 81.6%`, endpoint-minus-final gap `+3.7 pp` on `P3`, `+6.1 pp` on `P2`, `+10.5 pp` on `A_lex`). Prose effective gate is **`0.031`** (narrowly missing the original literal `<= 0.03` plan threshold by `0.001` while achieving zero LM degradation on TinyStories `final.bin`).
4. **Causal intermediate-edge swaps on locked `TEST` (`64` groups, all 5 controls + retained denominators):**

| `j4_norel_s42` Locked `TEST` Swap Condition | Retained `n` (`base_ok`) | Post-Swap Error Rate | **Conditional Flip (given base-ok)** | Mean Donor Margin Shift |
|---|---:|---:|---:|---:|
| **`P3_int` Counterfactual Donor** | `64` (`47`) | `75.0%` | **`70.2%`** | **`+4.884`** |
| `P3_int` Unrelated Matched Span *(same span & len)* | `64` (`47`) | `57.8%` | `48.9%` (`-21.3 pp` vs cf) | `+3.437` |
| `P3_int` Irrelevant Clause | `64` (`47`) | `40.6%` | `29.8%` (`-40.4 pp`) | `+1.765` |
| `P3_int` Unrelated Matched Role *(length-filtered)* | `38` (`28`) | `39.5%` | `25.0%` (`-45.2 pp`) | `+0.562` |
| `P3_int` Self-Swap | `64` (`47`) | `26.6%` | **`0.0%`** *(cond.)* | `+0.000` |
| **`P2` Counterfactual Donor** | `64` (`56`) | `62.5%` | **`57.1%`** | **`+4.870`** |
| `P2` Unrelated Matched Span *(same span & len)* | `64` (`56`) | `51.6%` | `44.6%` (`-12.5 pp` vs cf) | `+3.941` |
| `P2` Irrelevant Clause | `64` (`56`) | `34.4%` | `25.0%` (`-32.1 pp`) | `+2.472` |
| `P2` Unrelated Matched Role *(length-filtered)* | `40` (`35`) | `15.0%` | `2.9%` (`-54.3 pp`) | `+0.327` |
| `P2` Self-Swap | `64` (`56`) | `12.5%` | **`0.0%`** *(cond.)* | `+0.000` |

*Honest swap interpretation:* "Post-Swap Error Rate" includes examples already answered incorrectly before patching (hence `26.6%` / `12.5%` on self-swap); conditional on base correctness, self-swap produces **`0.0%` flips**. Patching the exact intermediate span with a length- and span-matched **unrelated** donor still disrupts the representation (`48.9%` on `P3_int`, `44.6%` on `P2`), proving why that stricter control was essential—yet the counterfactual donor consistently beats it by **`+21.3 pp` (`+1.45` margin) on `P3_int`** and **`+12.5 pp` (`+0.93` margin) on `P2`**.

5. **Fragile `1/3` replication & Wave 2.5 abort:** Controlled local CPU crossovers on the cooled `s42/s43` TinyStories parents demonstrated a strong **parent × initialization interaction** (at frozen step 300: `parent42 + init3043` hit `hop_loss = 1.662`, whereas `parent43 + init3042` and `parent43 + init3043` both stalled at `4.231 / 4.152`). Unnormalized contextual displacement scales feeding `w_z_in` relative to static vocabulary scale is a leading **hypothesis** for this parent sensitivity, though the specific causal statistic has not yet been isolated. In Wave 2.5 (`j4_norel_longA_s43`, extending Phase A `300 → 600` steps with legacy `30a0df0` init and an independent extra RNG stream), `s43` recovered atomic and same-relation traversal (`A_lex 53.5% → 76.6%` DEV / `72.5%` TEST; `C_p2_same_rel 50.0% → 99.2%` DEV / `96.5%` TEST), but missed Gate A at step 600 (`ep = 68.8% < 75%`) and failed Gate B on mixed-relation `C_p2_lex / C_p3_lex` (`50.4% / 50.4%` DEV; `50.6% / 51.2%` TEST). Per our preregistered abort rule, Wave 2.5 stopped immediately (`$0` spent on `s44/s42` or Wave 4).
6. **`J5_norel` mixed-relation negative (`0/3`):** Even on `s42`, `j5_norel_s42` solves `C_p1_lex` (`79.5%`) and `C_p2_same_rel` (`95.1%` auto / `95.9%` oracle) on locked `TEST`, but collapses to chance (`49.6% / 49.8%` on `P2`, `50.2% / 50.0%` on `P3`) under **both** `auto_h3` and `oracle` evaluation. Early-training interference between learning the second mixed-relation traversal and simultaneously weighting immature endpoints is a leading **hypothesis** consistent with this oracle-mode failure, motivating a two-stage `J4 → J5` test in Phase 2.

### 7.3 Full Official `3 × 1,000` bAbI QA1–3 Results (No Consistent Zero-Shot Transfer)

All checkpoints were evaluated autonomously on the complete official `1,000`-example test sets (`QA1`, `QA2`, `QA3`; recency baseline `52.7% / 39.9% / 14.0%`):

| Checkpoint (Official `n=1000` each) | QA1 `full` / `1-tok` (`q_only`) | QA2 `full` / `1-tok` (`q_only`) | QA3 `full` / `1-tok` (`q_only`) |
|---|---:|---:|---:|
| `j4_norel_s42 / s43 / s44` | `19.8/23.4 (18.9)` · `30.1/35.5 (18.7)` · `22.1/26.0 (18.8)` | `14.7/17.5 (14.6)` · `19.9/23.7 (18.7)` · `15.1/18.0 (14.6)` | `12.4/14.9 (14.8)` · `12.9/15.5 (2.4)` · `14.2/11.0 (9.4)` |
| `j5_norel_s42 / s43 / s44` | `19.3/22.7 (18.9)` · `26.9/31.8 (18.7)` · `22.5/26.5 (18.9)` | `14.1/16.8 (14.6)` · `18.8/22.4 (18.7)` · `15.6/17.9 (14.6)` | `10.9/13.1 (9.4)` · `12.9/15.5 (2.4)` · `15.8/9.7 (10.5)` |
| `flat_w_s42 / s43 / s44` | `22.6/26.4 (18.9)` · `23.4/27.4 (18.9)` · `18.2/21.5 (18.8)` | `16.6/19.8 (14.6)` · `16.9/20.1 (14.8)` · `17.3/20.0 (14.6)` | `12.6/15.1 (13.0)` · `15.2/18.2 (4.4)` · `13.2/14.3 (10.6)` |
| `flat_wb_s42 / s43 / s44` | `17.8/21.0 (16.9)` · `29.3/34.5 (18.9)` · `26.7/30.5 (18.1)` | `16.8/20.0 (17.5)` · `19.1/22.7 (14.6)` · `23.4/24.6 (16.8)` | `15.1/18.1 (15.5)` · `11.4/13.7 (6.1)` · `16.1/18.1 (15.4)` |
| `flat_b_s42_eq` | `19.3/22.8 (15.6)` | `18.7/22.3 (17.5)` | `14.7/17.6 (10.5)` |
| `gpt_s42 / s43 / s44` | `18.7/22.1 (18.7)` · `18.7/22.1 (18.7)` · `19.6/23.2 (18.7)` | `18.7/22.3 (18.7)` · `18.7/22.3 (18.7)` · `18.7/22.3 (18.7)` | `21.5/25.8 (21.5)` · `21.5/25.8 (21.5)` · `20.7/24.8 (21.5)` |
| Untouched Parents (`W / WB / GPT s42`) | `16.1/19.0 (18.2)` · `21.9/25.9 (18.2)` · `20.3/24.0 (17.1)` | `15.2/18.1 (14.6)` · `19.3/23.0 (14.6)` · `15.0/17.9 (16.7)` | `4.2/5.0 (0.5)` · `10.3/12.4 (7.8)` · `13.9/16.7 (15.4)` |

- **Verdict:** There is **no consistent evidence of robust zero-shot transfer** from our synthetic curriculum to natural-prose bAbI stories. Although isolated seeds rise modestly above their question-only baseline (e.g., `j4_norel_s43` `30.1%` vs `18.7%` `q_only` and `flat_wb_s43` `29.3%` vs `18.9%` on QA1), the best synthetic-reasoning checkpoint (`j4_norel_s42`) sits near its `q_only` prior (`19.8% / 14.7% / 12.4%`), every model stays far below the simple recency baseline (`52.7%` QA1 / `39.9%` QA2), and `GPT-S`'s apparent `21.5%` on QA3 equals its own `21.5%` `q_only` prior (`babi_qa3_flat_w_s42_vs_gpt_s42 = -8.9 pp [-12.5, -5.3]`).

### 7.4 TinyStories `final.bin` LM Retention (`999,999` Targets, `4,944` Docs)

All 33 TinyStories checkpoints (**23 adapted models and 10 untouched `6M` parents**) were evaluated on `final.bin` and paired (`10,000` bootstrap resamples, `seed=42`):

- **Recursive models (`11/11` checkpoints) preserve LM quality well inside the `<= +0.02` nat gate:**
  - **`j4_norel_s42`:** `2.3348` (`0.8518` BPB, `PPL 10.33`) vs untouched `parent_w_s42` (`2.3358`) → **`-0.0009 [-0.0017, -0.0001]` nats** (zero degradation).
  - `j4_norel_s43 / s44`: `+0.0053 [+0.0044, +0.0061]` / `+0.0056 [+0.0048, +0.0065]`; `j4_norel_longA_s43`: `+0.0042 [+0.0033, +0.0050]`.
  - `j5_norel_s42 / s43 / s44`: `+0.0044` / `+0.0058` / `+0.0043` nats; `j4_curr_s42 / s43 / s44`: `+0.0011` / `+0.0049` / `+0.0032`; `wb_j4_norel_s42`: `+0.0036` vs `parent_wb_s42` (`2.2874`).
- **Jointly adapted flat models improve TinyStories `final.bin` slightly due to extra LM steps:** `flat_w_s42/43/44` (`2.3130 / 2.3046 / 2.3062`, `-0.0195` to `-0.0228` vs parents), `flat_wb_s42/43/44` (`2.2740 / 2.2712 / 2.2686`, `-0.0077` to `-0.0144` vs parents `2.2874/2.2789/2.2831`), `gpt_s42/43/44` (`2.2726 / 2.2770 / 2.2847`, `-0.0076` to `-0.0118` vs parents `2.2843/2.2846/2.2949`), `flat_w_s42_26400` (`2.3049`, `-0.0309`), `gpt_s42_26400` (`2.2504`, `-0.0339`), `flat_b_s42_eq` (`2.3242`, `-0.0244` vs `parent_b_s42` `2.3486`).

---

## 8. Reconciled Modal Spend Ledger & Phase 2 Recommendations

### 8.1 Reconciled Modal Billing Ledger (Live CLI Export, 59 Apps)

| Modal App | Reconciled Gross Cost | Notes |
|---|---:|---|
| `aro-train` | `$44.5435` | Stages 0–2E pretraining (incl. `180M` & `L-60M` grids, `N`-sweep, depth, `v0.4`, `WF/WB`) + Stage 3 adaptation |
| `aro-eval` | `$14.5655` | `131k` DEV sweeps, `L=1024`, 99-book PG-19, Q3 witness/hubness, Stage 3 DEV, locked Wave 3 `TEST` + bAbI, Step 9 `final.bin` |
| `aro-eval-stage2-gpu` | `$0.3422` | Early Stage 2 GPU evaluation |
| `aro-fp64-train` | `$0.3290` | FP64 verification checks |
| `aro-eval-stage2bc` | `$0.2477` | `N`-sweep, isometric lifting, subspace pruning & depth eval |
| `aro-gpu-diagnose` | `$0.1062` | Stage 0 GPU microbenchmarking |
| `aro-corpus-prep` | `$0.0639` | 500M FineWeb-Edu, 200M TinyStories, 99 PG-19 books, bAbI prep |
| `aro-eval-stage1p5-lc` | `$0.0564` | Stage 1.5 long-context verification |
| `aro-eval-stage2b-diag` | `$0.0141` | Early `N`-sweep diagnostics |
| **Total MTD (59 apps)** | **`$60.2685`** | Exact sum of live `modal billing report` export (`$60.26850181`) |
| *Less Pre-Phase-1 baseline* | `-$0.5951` | Recorded prior to Phase 1 launch in `tmp/aro-scaling-plan.md` |
| **Net Phase 1 Gross Spend** | **`$59.6734`** | **`$40.33` headroom remaining below `$100.00` ceiling** |

*(Zero running containers verified separately via `modal container list --json == []`.)*

### 8.2 Phase 2 Recommendations

#### Scientific Priorities
1. **Test parent-conditioning fixes to stabilize recursive replication (`J4` `1/3 → 3/3`):** Test contextual-cloud scale normalization into `w_z_in` (preserving exact `Sim(N)` equivariance) alongside controlled parent diagnostics to isolate which parent geometric property drives the `s42` vs `s43/44` crossover, requiring a 3-seed gate before scaling to `M` or `N=16`.
2. **Two-stage `J4 → J5` learned depth weighting:** Initialize the learned depth-weighting head from a verified `3/3`-replicated `J4` checkpoint, fit depth weights on frozen traversal states first, then run brief low-LR joint refinement.
3. **Order-sensitive witness mechanisms for `D_order_v3` & noncommuting state tracking:** Equip the flat witness with an explicit geometric recency/order-sensitive competition kernel (e.g., asymmetric causal distance weighting or latest-match witness inhibition) and validate on `D_order_v3` before scaling flat witnesses across pretraining exposure (`6M→18M`), `N` (`8→16`), and model size (`S→M`).
4. **Extend pure `ARO-WF` to `L-180M` and `XL` + higher `N`:** `ARO-WF`'s `60M→180M` data gain (`0.1063` nats/doubling) and negative `P×D` interaction motivate testing `L-180M` and `XL`, plus scaling spatial dimension `N > 32` (`N = 16, 32, 64, 128, 256...`) and testing minimal-channel (`C → 1`) geometric regimes (`d_eff` showed no rank collapse up to `N=32`).

#### Runtime Optimizations for Phase 2 (Recorded in `src/aro/AGENTS.md`)
1. **`torch.compile` with strict FP32 numerics for runs `>= 10` minutes:** Enable `TORCHINDUCTOR_NUMERICS=strict`, `TRITON_DEFAULT_FP_FUSION=0`, and a persistent `TORCHINDUCTOR_CACHE_DIR` on the `/runs` Modal volume to amortize compilation across resumed segments—gated on an automated eager-vs-compiled FP32 parity and `Sim(N)` invariance test (`<= 1e-4`).
2. **Padded sequence buckets + CUDA Graph/compile for Stage 3:** Stage 3 variable-length synthetic batches currently run eager; bucketing to `{32, 64, 96, 128}` tokens enables graph replay or compiled kernels without dynamic-shape recompilation.
3. **Batched `babi_eval.py` (already landed in `0812999`):** Length-sorted dynamic batching (`<= 32` seqs / `<= 4,096` tok, long singletons `> 768`) + unique-prompt/question deduplication cut full `3 × 1,000` bAbI from `12,000` serial passes to **`489` batched forward passes** (`66 / 80 / 343` batches across `QA1 / QA2 / QA3`, `< 4e-6` FP32 parity) and stays the permanent default.
