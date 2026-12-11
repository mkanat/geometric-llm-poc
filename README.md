# Axiomatic Relational Observer (ARO)

A prototype neural architecture in **arbitrary $N$ dimensions** ($\mathbb{R}^N$, $N \ge 1$) derived directly from the relational axioms of *Space From Reason Alone* (`../axioms/scalene_space/space_from_any_triangle.md`, §§1–24).

Rather than handing a neural network a warped, basis-privileged representation space and hoping gradient descent approximates logic, ARO enforces the paper's geometric and relational axioms **by construction**—100% formally verified in **Lean 4** (`lean/AxiomaticAI.lean`, Parts 1–11, zero `sorry`s) and empirically evaluated head-to-head against parameter-matched Standard Transformers and GPT baselines on a CPU-only AMD Ryzen 9 9950X (Python 3.15, PyTorch 2.15 CPU, AVX-512 BF16 + `torch.compile`).

---

## Core Architectural Principles (v0.3)

Every geometric layer operates on anonymous multi-channel point clouds $X \in \mathbb{R}^{n \times C \times N}$ in arbitrary dimension $N$, preserving exact equivariance under the full **Euclidean similarity group** $\text{Sim}(N) = \mathbb{R}^N \rtimes (\mathbb{R}_{>0} \times O(N))$:

1. **Unified Paired-Bipolar Metric-Gap Attention (`src/aro/layers.py`, §§3–9, 13–14, 18–20):**
   - Both the spatial vector stream AND the $\text{Sim}(N)$-invariant scalar stream use shared per-pair metric subspaces with opposite bipolar role poles $(+r_k, -r_k)$, computed via a single $O(L^2)$ Gram matrix using the exact Lean Part 11 identity $\|U_j - (U_i \pm r_k)\|_F^2 = \|U_j - U_i\|_F^2 + \|r_k\|_F^2 \pm 2(\langle U_i, r_k\rangle - \langle U_j, r_k\rangle)$ (`bipolarHeadDistSq_expansion`), guaranteeing exact twin reversal across the **entire fused vector + time + scalar metric** (`fusedBipolarMetric_reversal`).
   - Fast per-head quadratic radial gap kernel $-\beta_1 \hat{d} - \beta_2 \hat{d}^2$ with single-`sqrt` evaluation, strictly causal prefix RMS pairwise distance normalization (§10 No Imaginary Points + §22 Flatness), and an orthogonal 1D straight time ruler product metric ($\sqrt{D_{\text{sem}}^2 + (\gamma \bar{D} \log(1 + |i-j|))^2}$).
2. **Flat & Round Vector-Neuron Geometric Blocks (`src/aro/layers.py`, §§22–23):**
   - **Zero LayerNorm on geometry** (no fixed-radius hypersphere curvature) and **zero coordinate-wise MLP activations** (no privileged $L_1/L_4$ basis axes).
   - Exact $O(N)$-equivariant and positive-1-homogeneous cosine-gated Vector-Neuron updates (`vnGateBounded`), coupled with a strictly $\text{Sim}(N)$-invariant scalar stream.
3. **Emergent §§20–21 Orthonormal Spatial Reference Frame — Zero Pre-Determined Concept Orthogonality (`src/aro/geometry.py`, `src/aro/observer.py`):**
   - **Spatial reference frame vs. learned concepts:** Following §§20–21 of the paper, *only* the spatial coordinate axes $Q(E) \in \mathbb{R}^{N \times N}$ are perpendicularized via Modified Gram–Schmidt over zero-sum contrasts of the existing anonymous vocabulary points $E$.
   - Task and semantic concepts (`BipolarAxisBank`, `token_emb`) are **completely unconstrained**—independent concepts (soup vs. forests) freely discover near-perpendicular angles from data, while correlated concepts (soup vs. stew) freely learn their true acute tilt.
   - Relative to $(Q(E), \sigma_{\text{coord}}(E), \mu_{\text{vocab}}(E))$, the Observer measures exact $\text{Sim}(N)$-invariant relational coordinates $\langle x - \mu, q_m \rangle / \sigma$ and places predicted next-token points across the full $\mathbb{R}^{C \times N}$ metric space (`spatialFrameReadout`).
4. **Constructive Observer Workspace & Axiom Energy (`src/aro/observer.py`, §§1, 10, 13.5, 16–18):**
   - Sequentially creates $\text{Sim}(N)$-equivariant witness points before committing decisions (`spawnWitness`), enforces §17 Non-Coincidence separation (`nonCoincidenceStep`), and uses Axiom Energy to detect global ordering contradictions.
5. **Weight-Tied Euclidean Nearest-Point Readout (`src/aro/models/aro_lm.py`, §§2, 22–23):**
   - Predicts the geometric position of the next concept point and scores every vocabulary token by scale-normalized negative squared Euclidean distance (`squaredMetricReadout`), making the entire end-to-end language model distribution strictly $\text{Sim}(N)$-invariant.

---

## Formal Verification (Lean 4)

Every mathematical component implemented in PyTorch is formally verified with **0 errors, 0 warnings, and 0 `sorry`s** in [`lean/AxiomaticAI.lean`](lean/AxiomaticAI.lean) (Lean `v4.36.0` + Mathlib, Parts 1–11, ~1,980 lines):

- **Parts 1–4:** Metric-Gap Attention symmetry, triangle inequality, space-time product metric triangle inequality, pure gap-dependence of softmax, exact $\text{Sim}(E)$-equivariance of arbitrary-depth `aroStack`, exact **§23 Roundness Bisector Unbiasedness** (`aroStack_bisector_unbiased`), **§22 Flatness Distance-Ratio Scale Invariance**, exact bipolar reversibility (`bipolar_reversal_exact`), transitivity, directed-cycle impossibility, perpendicular vs. tilted axis interference, and betweenness energy soundness.
- **Part 5:** Bounded norm ratio, `vnGateBounded`, and dual-stream geometric invariants (`geomRelNorm`, `geomAdjCos`) under $\text{Sim}(E)$.
- **Part 6:** Strictly causal prefix centroid and RMS scale non-leakage (`causalPrefixCentroid_nonleak`, `causalPrefixScale_nonleak`, §10 No Imaginary Points) and $\text{Sim}(E)$-equivariance.
- **Part 7:** Emergent frame axis and paired bipolar role attention (`bipolarHeadDist_reversal`, exact $\text{Sim}(E)$ invariance, and triangle inequality).
- **Parts 8–9:** Dynamic equivariant readout, squared metric readout (`squaredMetricReadout_preserves_nearest`), constructive witness spawning (`spawnWitness`), and Non-Coincidence repulsion (`nonCoincidenceStep`).
- **Part 10:** Emergent §§20–21 orthonormal spatial reference frame (`zeroSumContrast`, `gramSchmidtResidual`, `normalizeVec`), exact $\text{Sim}(E)$-invariant relational coordinates (`relationalCoord`), and full-rank `spatialFrameReadout` equivariance.
- **Part 11:** Single-GEMM bipolar squared-distance expansion (`bipolarHeadDistSq_expansion`, `bipolarHeadDistSq_neg_expansion`) and unified fused vector + time + scalar twin reversal (`fusedBipolarMetric_reversal`, plus `translate`/`rotate`/`scale` invariance).

---

## Experimental Results (AMD Ryzen 9 9950X, CPU-Only)

### Track 1: Controlled Axiom Stress-Test Suite (ARO-R v0.2 vs. Matched Transformer)

Saved in [`results/benchmark_results.json`](results/benchmark_results.json) and visualized in [`results/track1_benchmarks.svg`](results/track1_benchmarks.svg):

| Benchmark | Dimension | ARO-R v0.2 (Free Concept Angles) | Baseline (Transformer / Bilinear / MLP) |
| --- | :---: | --- | --- |
| **1. Reversal Curse (§7, §20.2)** — Train forward-only, zero-shot reverse | $\mathbb{R}^{16}$ | Fwd **100.0%** / Rev **100.0%** (free mean angle `76.6°`) | Fwd 100.0% / Rev **71.9%** |
| **2. Transitivity & Cycles (§§8, 14, 18)** — Unseen 2–11 hops + 3..6-cycles | $\mathbb{R}^{12}$ | Unseen hops **100.0%**; Energy `0.0000` vs `1.0000` (**100%** cycle detection) | N/A (no global consistency energy) |
| **3. Geometric OOD (§§22–23)** — Train $1\times$; test $100\times$ scale + `+500` shift + $O(10)$ | $\mathbb{R}^{10}$ | **5,526 params:** Val **`0.00070`** → OOD **`0.00020`** | 70,522 params: Val `1.413` → OOD **`9.115`** |
| **4. Bisector Unbiasedness (§23)** — S-curve drift `\|d(M',A') - d(M',B')\|` | $\mathbb{R}^{12}$ | **`5.96e-17`** (exact zero) | `1.39e-02` |
| **5a. Soup vs. Forests (§20.1)** — 4 independent factors under `100×` distractor (no forced orth) | $\mathbb{R}^{16}$ | ID **99.4%** / 100× OOD **71.3%** (discovered **`83.8°`**) | ID 99.1% / 100× OOD **56.8%** |
| **5b. Soup vs. Stew (§20.1)** — Correlated `35.0°` tilted concepts (no forced orth) | $\mathbb{R}^{16}$ | Acc **99.1%** (discovered **`34.9°`** vs. `35.0°` ground truth) | N/A |
| **6. Entity Binding (§17 Non-Coincidence)** — 6-pair binding under confusion | $\mathbb{R}^{8}$ | Val **82.0%** (`nc_E = 0.0000`) | RoPE Transformer Val **29.3%** |

### Track 2: Real Natural-Language Modeling on TinyStories (ARO-LM v0.3 vs. Matched GPT)

Trained on **6.14M tokens** (`1,500` steps, `batch_size=32`, `seq_len=128`, 4,096 BPE vocab from 80 MB TinyStories train / 4 MB val) using AVX-512 BF16 + `torch.compile`. Results saved in [`results/aro_lm_summary.json`](results/aro_lm_summary.json), [`results/gpt_lm_summary.json`](results/gpt_lm_summary.json), [`results/track2b_reasoning.json`](results/track2b_reasoning.json), and [`results/track2_lm_curves.svg`](results/track2_lm_curves.svg):

| Metric | ARO-LM v0.1 | ARO-LM v0.2 | **ARO-LM v0.3** ($\mathbb{R}^8 \times 24$ ch) | Matched GPT (RoPE + SwiGLU) |
| --- | --- | --- | --- | --- |
| Parameters | `5,796,445` | `5,872,765` | **`5,717,479`** (`-210K` vs. GPT) | `5,927,316` |
| Throughput (`torch.compile` + BF16, 16 cores) | `10.9K tok/s` (`612s`) | `13.6K tok/s` (`498s`) | **`13.9K tok/s` (`487s`, `15.7K` peak)** | `33.7K tok/s` (`192s`) |
| Step 250 Val Loss / Perplexity | `3.877` / `48.27` | `3.533` / `34.24` | **`3.532` / `34.19`** | `3.610` / `36.97` |
| Step 1250 Val Loss / Perplexity | `2.832` / `16.98` | `2.440` / `11.47` | **`2.448` / `11.57`** | `2.517` / `12.39` |
| **Final Step 1500 Val Loss / Perplexity** | `2.772` / `16.00` | `2.381` / `10.81` | **`2.391` / `10.93`** | `2.455` / `11.65` |
| End-to-End $\text{Sim}(8)$ Invariance ($50\times$ scale + `+100` shift + $O(8)$) | `7.25e-05` | `8.39e-05` | **`3.81e-05`** (fp32; `< 1e-10` fp64) | Not invariant |

### Track 2B: Natural-Language Reasoning & Length Extrapolation (`src/aro/train/eval_lm_reasoning.py`)

Evaluating the trained `L = 128` checkpoints head-to-head beyond in-distribution validation perplexity:

| Evaluation | **ARO-LM v0.3 (`5.72M`)** | Matched GPT (`5.93M`) |
| --- | --- | --- |
| **Length Extrapolation `L = 128`** (Full / Tail PPL) | **`9.97`** / **`9.80`** | `10.56` / `10.67` |
| **Length Extrapolation `L = 256` (`2×`)** (Full / Tail PPL) | **`9.90`** / **`9.06`** | `13.57` / `18.65` |
| **Length Extrapolation `L = 384` (`3×`)** (Full / Tail PPL) | **`11.02`** / **`10.77`** | `18.64` / `30.56` |
| **Length Extrapolation `L = 512` (`4×`)** (Full / Tail PPL) | **`10.20`** / **`11.13`** (**`3.55×` better**) | `20.67` / `39.54` |
| **Zero-Shot Contradiction** (24 pairs) | `66.7%` (`+2.45` margin) | **`75.0%`** (`+3.28`) |
| **Zero-Shot 2-Hop Transitivity** (32 pairs) | `50.0%` (`+0.01`) | `50.0%` (`+0.03`) |
| **Zero-Shot 4-Entity Binding** (32 pairs) | `53.1%` (`-0.09`) | `53.1%` (`+0.12`) |
| **Zero-Shot Asymmetric Role Comprehension** (24 pairs) | **`66.7%`** (`+1.44`, **+29.2 pts**) | `37.5%` (`+0.43`) |
| **Overall 112-Pair Minimal-Pair Accuracy** | **`58.0%`** (`65/112`) | `53.6%` (`60/112`) |
| **NL Reversal Curse** (6 fwd-only facts, 12-way recall) | Fwd `100.0%` / Rev **`0.0%`** | Fwd `100.0%` / Rev **`0.0%`** |

**Key Findings:**
- **Zero-collapse $4\times$ length extrapolation (§§18–19):** ARO's monotonic Euclidean log time-ruler stays rock solid at `L = 512` (`10.20` full / `11.13` tail ppl, virtually unchanged from `L = 128`), while RoPE GPT degrades `3.7×` on the final quarter (`10.67 → 39.54`).
- **Higher accuracy & data efficiency with 210K fewer params:** ARO-LM v0.3 beats GPT on in-distribution perplexity (`10.93` vs. `11.65`), overall 112-pair reasoning (`58.0%` vs. `53.6%`), and asymmetric role comprehension (`66.7%` vs. `37.5%`).
- **Honest next frontier:** Both purely autoregressive models still show `0%` zero-shot reversal on unidirectional text facts and ~50% on zero-shot 2-hop transitivity at 5.7M / 6M TinyStories tokens—motivating the next milestone (integrating the Constructive Observer Workspace and relational consistency directly into `ARO-LM`).

```text
Concept Triangles in R^8 x 24ch (normalized by vocab RMS scale):
  d(mom,   dad)   = 0.8365  vs  d(mom,   tree)   = 0.9111,  d(dad,   tree)   = 0.9920
  d(cat,   dog)   = 0.7778  vs  d(cat,   sun)    = 0.8769,  d(dog,   sun)    = 0.9099
  d(happy, sad)   = 0.7865  vs  d(happy, park)   = 0.9364,  d(sad,   park)   = 0.9525
  d(soup,  food)  = 0.9083  vs  d(soup,  forest) = 0.9615,  d(food,  forest) = 0.9947
  d(big,   small) = 0.7205  vs  d(big,   house)  = 0.8707,  d(small, house)  = 0.9269
  d(red,   blue)  = 0.7583  vs  d(red,   girl)   = 0.8849,  d(blue,  girl)   = 0.8729
```

---

## Quick Usage

### 1. Interactive CLI & Workspace Inspector

```bash
# Generate text from the trained 5.8M ARO-LM checkpoint
.venv/bin/aro-cli generate \
  --checkpoint checkpoints/aro_lm.pt \
  --tokenizer data/tokenizer.json \
  --prompt "Once upon a time, a little girl named Lily" \
  --max-tokens 48

# Inspect live Euclidean workspace distances, gaps, and Non-Coincidence energy
.venv/bin/aro-cli inspect \
  --checkpoint checkpoints/aro_lm.pt \
  --tokenizer data/tokenizer.json \
  --prompt "Once upon a time, a little girl named Lily"

# Measure any concept triangle (A, B, C) in the trained R^8 Euclidean space
.venv/bin/aro-cli triangle \
  --checkpoint checkpoints/aro_lm.pt \
  --tokenizer data/tokenizer.json \
  --a " mom" --b " dad" --c " tree"

# Run the Observer consistency relaxer to infer transitive order or detect cycles
.venv/bin/aro-cli check-order --edges "Alice<Bob,Bob<Carol,Carol<Dave" --dim 12
.venv/bin/aro-cli check-order --edges "Alice<Bob,Bob<Zed,Zed<Alice" --dim 12
```

### 2. Quality Gates (Ruff, Basedpyright, 100% Branch Coverage, Lean 4)

```bash
# Maximally strict Ruff lint (ALL + preview + define2 rules)
.venv/bin/ruff check src tests

# Maximum-strictness basedpyright (typeCheckingMode = "all", Python 3.15)
.venv/bin/basedpyright src tests

# Pytest with 100% full statement & branch coverage enforcement
.venv/bin/pytest --cov=aro --cov-branch --cov-report=term-missing

# Formal Lean 4 verification
cd lean && lake build
```
