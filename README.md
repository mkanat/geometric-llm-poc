# Axiomatic Relational Observer (ARO)

A prototype neural architecture in **arbitrary $N$ dimensions** ($\mathbb{R}^N$, $N \ge 1$) derived directly from the relational axioms of *Space From Reason Alone* (`../axioms/scalene_space/space_from_any_triangle.md`, §§1–24).

Rather than handing a neural network a warped, basis-privileged representation space and hoping gradient descent approximates logic, ARO enforces the paper's geometric and relational axioms **by construction**—formally verified in **Lean 4** (`lean/AxiomaticAI.lean`) and empirically evaluated head-to-head against parameter-matched Standard Transformers and GPT baselines on a CPU-only AMD Ryzen 9 9950X (Python 3.15, PyTorch 2.15 CPU, AVX-512 BF16 + `torch.compile`).

---

## Core Architectural Principles

Every geometric layer operates on anonymous multi-channel point clouds $X \in \mathbb{R}^{n \times C \times N}$ in arbitrary dimension $N$, preserving exact equivariance under the full **Euclidean similarity group** $\text{Sim}(N) = \mathbb{R}^N \rtimes (\mathbb{R}_{>0} \times O(N))$:

1. **Symmetric Metric-Gap Attention (`src/aro/layers.py`, §§3–9, 13–14, 18–19):**
   - Shared metric projection $W_{\text{proj}}$ applied identically to both points ($D_{ij} = D_{ji}$, exact Symmetry §7 and Triangle Inequality $|D_{ik} - D_{ij}| \le D_{jk}$ §14).
   - Scale-adaptive normalization by strictly causal prefix RMS pairwise distance (§10 No Imaginary Points + §22 Flatness) plus an orthogonal 1D straight time ruler product metric ($\sqrt{D_{\text{sem}}^2 + (\gamma \bar{D} \log(1 + |i-j|))^2}$).
   - Softmax weights depend *solely* on dimensionless pairwise gaps.
2. **Flat & Round Vector-Neuron Geometric Blocks (`src/aro/layers.py`, §§22–23):**
   - **Zero LayerNorm on geometry** (no fixed-radius hypersphere curvature) and **zero coordinate-wise MLP activations** (no privileged $L_1/L_4$ basis axes).
   - Exact $O(N)$-equivariant and positive-1-homogeneous cosine-gated Vector-Neuron updates (`vnGate`), optionally coupled with a strictly $\text{Sim}(N)$-invariant scalar stream for full LM parameter parity.
3. **Dynamic Orthogonal Bipolar Concept Frames (`src/aro/observer.py`, §§7, 8, 18, 20–21):**
   - Differentiable Modified Gram–Schmidt orthogonalization of $K \le N$ mutually perpendicular bipolar axes $\{(-v_m, +v_m)\}$ crossing at a neutral midpoint $B$.
   - Structurally eliminates the Reversal Curse ($d(b, a + v) = d(a, b - v)$), directed circular reasoning, and superposition distractor bleed.
4. **Constructive Observer Workspace & Axiom Energy (`src/aro/observer.py`, §§1, 10, 13.5, 16–18):**
   - Sequentially creates $\text{Sim}(N)$-equivariant witness points before committing decisions, enforces §17 Non-Coincidence separation, and uses Axiom Energy to detect global ordering contradictions.
5. **Weight-Tied Euclidean Nearest-Point Readout (`src/aro/models/aro_lm.py`, §§2, 22–23):**
   - Predicts the geometric position of the next concept point and scores every vocabulary token by scale-normalized negative squared Euclidean distance, making the entire end-to-end language model distribution strictly $\text{Sim}(N)$-invariant.

---

## Formal Verification (Lean 4)

All core invariants are formally verified with **0 errors, 0 warnings, and 0 `sorry`s** in [`lean/AxiomaticAI.lean`](lean/AxiomaticAI.lean) (Lean `v4.36.0` + Mathlib):

- Metric-Gap Attention symmetry, triangle inequality, space-time product metric triangle inequality, pure gap-dependence of softmax, and exact $\text{Sim}(E)$-equivariance.
- Arbitrary-depth concrete `aroStack` composition proving exact **§23 Roundness Bisector Unbiasedness** (`aroStack_bisector_unbiased`) and exact **§22 Flatness Distance-Ratio Scale Invariance** (`aroStack_distance_ratio_scale_invariant`).
- Exact bipolar reversibility (`bipolar_reversal_exact`), transitivity (`bipolar_axis_transitive`), impossibility of directed cycles (`bipolar_cycle_impossible`), exact zero distractor interference for perpendicular axes (`orthogonal_axis_zero_interference`), and the converse proof that tilted axes flip judgments (`tilted_axis_flips_judgment`).
- End-to-end $\text{Sim}(E)$-invariance of the metric readout (`metricReadout_translate/rotate/scale`) and zero-iff soundness of betweenness energy (`betweennessEnergy_zero_iff`).

---

## Experimental Results (AMD Ryzen 9 9950X, CPU-Only)

### Track 1: Controlled Axiom Stress-Test Suite (ARO-R vs. Matched Transformer)

Saved in [`results/benchmark_results.json`](results/benchmark_results.json) and visualized in [`results/track1_benchmarks.svg`](results/track1_benchmarks.svg):

| Benchmark | Dimension | ARO-R | Baseline (Transformer / Bilinear / MLP) |
| --- | :---: | --- | --- |
| **1. Reversal Curse (§7, §20.2)** — Train forward-only, zero-shot reverse | $\mathbb{R}^{16}$ | Fwd **100.0%** / Rev **100.0%** (orth defect `1.2e-7`) | Fwd 100.0% / Rev **71.9%** |
| **2. Transitivity & Cycles (§§8, 14, 18)** — Unseen 2–11 hops + 3..6-cycles | $\mathbb{R}^{12}$ | Unseen hops **100.0%**; Energy `0.0000` vs `1.0000` (**100%** cycle detection) | N/A (no global consistency energy) |
| **3. Geometric OOD (§§22–23)** — Train $1\times$; test $100\times$ scale + `+500` shift + $O(10)$ | $\mathbb{R}^{10}$ | **5,654 params:** Val **`0.00012`** → OOD **`0.00009`** | 70,522 params: Val `1.413` → OOD **`9.115`** |
| **4. Bisector Unbiasedness (§23)** — S-curve drift `\|d(M',A') - d(M',B')\|` | $\mathbb{R}^{12}$ | **`7.36e-17`** (exact zero) | `1.39e-02` |
| **5. Soup vs. Forests (§20.1)** — 4 independent factors under `100×` distractor | $\mathbb{R}^{16}$ | ID **99.8%** / 100× OOD **90.4%** | ID 99.1% / 100× OOD **56.8%** |
| **6. Entity Binding (§17 Non-Coincidence)** — 6-pair binding under confusion | $\mathbb{R}^{8}$ | Val **86.7%** (`nc_E = 0.0000`) | RoPE Transformer Val **28.9%** |

### Track 2: Real Natural-Language Modeling on TinyStories (ARO-LM vs. Matched GPT)

Trained on **6.14M tokens** (`1,500` steps, `batch_size=32`, `seq_len=128`, 4,096 BPE vocab from 80 MB TinyStories train / 4 MB val) using AVX-512 BF16 + `torch.compile`. Results saved in [`results/aro_lm_summary.json`](results/aro_lm_summary.json), [`results/gpt_lm_summary.json`](results/gpt_lm_summary.json), and [`results/track2_lm_curves.svg`](results/track2_lm_curves.svg):

| Metric | ARO-LM ($\mathbb{R}^8 \times 24$ ch) | Matched GPT Baseline (RoPE + SwiGLU) |
| --- | --- | --- |
| Parameters | `5,796,445` | `5,927,316` |
| Throughput (`torch.compile` + BF16, 16 cores) | `~10,900 tok/s` (`612s`) | `~33,700 tok/s` (`192s`) |
| Final Validation Loss / Perplexity | `2.7724` / **`16.00`** | `2.4549` / **`11.65`** |
| End-to-End $\text{Sim}(8)$ Logit Invariance ($50\times$ scale + `+100` shift + $O(8)$) | **`7.25e-05`** (float32 exact) | Not invariant |

**Honest Tradeoff:** Under identical parameter and token budgets, strict Euclidean ARO-LM trades ~`0.32 nats` of perplexity (`16.00` vs. `11.65`) and ~`3.1×` training compute (lacking a custom fused C++ SDPA kernel) in exchange for exact end-to-end $\text{Sim}(N)$ invariance, symmetric metric-gap attention, and an inspectable Euclidean concept space where semantic triangles (*mom/dad/tree*, *happy/sad/park*, *cat/dog/sun*) emerge directly as acute isosceles triangles matching Figures 6–7 of the paper:

```text
Concept Triangle in R^8 (normalized by vocab RMS scale):
  d( mom,  dad)  = 0.7359
  d( mom,  tree) = 0.8496
  d( dad,  tree) = 0.8813

  d( happy,  sad)  = 0.7547
  d( happy,  park) = 0.9158
  d( sad,    park) = 0.9317

  d( cat,  dog) = 0.7314
  d( cat,  sun) = 0.7928
  d( dog,  sun) = 0.8178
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
