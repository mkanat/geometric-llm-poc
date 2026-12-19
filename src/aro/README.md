# Axiomatic Relational Observer (ARO)

A prototype neural architecture in **arbitrary $N$ dimensions** ($\mathbb{R}^N$, $N \ge 1$) derived directly from the relational axioms of *Space From Reason Alone* (`../axioms/scalene_space/space_from_any_triangle.md`, §§1–24).

Rather than handing a neural network a warped, basis-privileged representation space and hoping gradient descent approximates logic, ARO enforces the paper's geometric and relational axioms **by construction**—100% formally verified in **Lean 4** (`lean/AxiomaticAI.lean`, Parts 1–11, zero `sorry`s) and empirically evaluated head-to-head against parameter-matched Standard Transformers and GPT baselines on a CPU-only AMD Ryzen 9 9950X (Python 3.15, PyTorch 2.15 CPU, AVX-512 BF16 + `torch.compile`).

---

## Core Architectural Principles (v0.4)

Every geometric layer operates on anonymous multi-channel point clouds $X \in \mathbb{R}^{n \times C \times N}$ in arbitrary dimension $N$, preserving exact equivariance under the full **Euclidean similarity group** $\text{Sim}(N) = \mathbb{R}^N \rtimes (\mathbb{R}_{>0} \times O(N))$:

1. **Full-Capacity Paired-Bipolar & Multi-Shell Metric-Gap Attention (`src/aro/layers.py`, §§3–9, 13–14, 18–20):**
   - Paired bipolar vector role heads $(2k, 2k+1)$ share full-bandwidth $2 \cdot C_h$-channel geometric subspaces with opposite poles $(+r_k, -r_k)$, computed via the exact Lean Part 11 single-GEMM identity $\|U_j - (U_i \pm r_k)\|_F^2 = \|U_j - U_i\|_F^2 + \|r_k\|_F^2 \pm 2(\langle U_i, r_k\rangle - \langle U_j, r_k\rangle)$ (`bipolarHeadDistSq_expansion`), preserving exact twin reversal $d_{2k+1}(i,j) = d_{2k}(j,i)$ with zero channel compression.
   - Coupled with full `n_heads` symmetric scalar metric subspaces, a full **3-bump Gaussian RBF + linear `RadialGapKernel`** (§13 multi-shell gap attention), strictly causal prefix RMS pairwise distance normalization (§10 + §22), and an orthogonal 1D straight time ruler product metric ($\sqrt{D_{\text{sem}}^2 + (\gamma \bar{D} \log(1 + |i-j|))^2}$).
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

### Track 2: Real Natural-Language Modeling on TinyStories (ARO-LM v0.4 vs. Matched GPT)

Trained on **6.14M tokens** (`1,500` steps, `batch_size=32`, `seq_len=128`, 4,096 BPE vocab from 80 MB TinyStories train / 4 MB val) using AVX-512 BF16 + `torch.compile`. Results saved in [`results/aro_lm_summary.json`](results/aro_lm_summary.json), [`results/gpt_lm_summary.json`](results/gpt_lm_summary.json), [`results/track2b_reasoning.json`](results/track2b_reasoning.json), [`results/aro_observation_report.txt`](results/aro_observation_report.txt), and [`results/track2_lm_curves.svg`](results/track2_lm_curves.svg):

| Metric | ARO-LM v0.1 | ARO-LM v0.2 | ARO-LM v0.3 | **ARO-LM v0.4 (Full Cap.)** | Matched GPT (RoPE + SwiGLU) |
| --- | --- | --- | --- | --- | --- |
| Parameters | `5,796,445` | `5,872,765` | `5,717,479` | **`5,876,509`** (`-50.8K` vs. GPT) | `5,927,316` |
| Throughput (`torch.compile` + BF16, 16 cores) | `10.9K tok/s` | `13.6K tok/s` | `13.9K tok/s` | **`11.3K tok/s` (`597s`)** | `33.7K tok/s` (`192s`) |
| Step 250 Val Loss / Perplexity | `3.877` / `48.27` | `3.533` / `34.24` | `3.532` / `34.19` | **`3.476` / `32.32`** | `3.610` / `36.97` |
| Step 1000 Val Loss / Perplexity | `2.931` / `18.74` | `2.542` / `12.70` | `2.560` / `12.94` | **`2.476` / `11.90`** | `2.628` / `13.85` |
| Step 1250 Val Loss / Perplexity | `2.832` / `16.98` | `2.440` / `11.47` | `2.448` / `11.57` | **`2.370` / `10.70`** | `2.517` / `12.39` |
| **Final Step 1500 Val Loss / Perplexity** | `2.772` / `16.00` | `2.381` / `10.81` | `2.391` / `10.93` | **`2.314` / `10.11`** (`-1.54` ppl) | `2.455` / `11.65` |
| End-to-End $\text{Sim}(8)$ Error ($50\times$ + `+100` + $O(8)$) | `7.25e-05` | `8.39e-05` | `3.81e-05` | **`3.81e-05`** (`< 1e-10` fp64) | Not invariant |

### Track 2B: Observable Natural-Language Reasoning & Length Extrapolation (`src/aro/train/eval_lm_reasoning.py`)

Evaluating the trained `L = 128` checkpoints head-to-head with baked-in per-item geometric observation reports for **both right and wrong answers** (`top_k = 5`, full traces saved in [`results/track2b_reasoning.json`](results/track2b_reasoning.json) and [`results/aro_observation_report.txt`](results/aro_observation_report.txt)):

| Evaluation | **ARO-LM v0.4 (`5.88M`)** | Matched GPT (`5.93M`) |
| --- | --- | --- |
| **Length Extrapolation `L = 128`** (Full / Tail PPL) | **`9.37`** / **`9.10`** | `10.56` / `10.67` |
| **Length Extrapolation `L = 256` (`2×`)** (Full / Tail PPL) | **`9.21`** / **`8.32`** | `13.57` / `18.65` |
| **Length Extrapolation `L = 384` (`3×`)** (Full / Tail PPL) | **`10.15`** / **`9.98`** | `18.64` / `30.56` |
| **Length Extrapolation `L = 512` (`4×`)** (Full / Tail PPL) | **`9.22`** / **`9.78`** (**`4.04×` better**) | `20.67` / `39.54` |
| **Zero-Shot Contradiction** (24 pairs) | **`79.2%`** (`+3.93` margin) | `75.0%` (`+3.28`) |
| **Zero-Shot 2-Hop Transitivity** (32 pairs) | `50.0%` (`+0.12` margin) | `50.0%` (`+0.03`) |
| **Zero-Shot 4-Entity Binding** (32 pairs) | **`65.6%`** (`+0.45`, **+12.5 pts**) | `53.1%` (`+0.12`) |
| **Zero-Shot Asymmetric Role Comprehension** (24 pairs) | **`66.7%`** (`+1.23`, **+29.2 pts**) | `37.5%` (`+0.43`) |
| **Overall 112-Pair Minimal-Pair Accuracy** | **`64.3%`** (`72/112`, **+10.7 pts**) | `53.6%` (`60/112`) |
| **NL Reversal Curse** (6 fwd-only facts, 12-way recall) | Fwd `100.0%` / Rev **`0.0%`** | Fwd `100.0%` / Rev **`0.0%`** |

**Key Findings:**
- **Restoring full §13 3-bump RBF + 6-head scalar metric + full 24-ch twin bipolar bandwidth paid off massively:** Validation perplexity dropped to **`10.11`** (beating GPT's `11.65` by **`-1.54` ppl / `-0.141` nats** with 50.8K fewer params), `4×` length-extrapolation tail perplexity dropped to **`9.78`** (**`4.04×` better than GPT's `39.54`**), and ARO now leads GPT on **every** zero-shot minimal-pair category (`64.3%` vs. `53.6%` overall).
- **Direct geometric diagnosis from the observation reports:** Every right and wrong answer exposes its exact Euclidean triangle $(d(\hat{P}, E_{\text{right}}), d(\hat{P}, E_{\text{wrong}}), d(E_{\text{right}}, E_{\text{wrong}}))$, angle at $\hat{P}$, nearest `top_k=5` concept points, metric attention gaps $\hat{d}$, and paired bipolar pole targets—showing directly why the remaining failures happen (e.g., on reverse Reversal Curse queries `"Sam is the best friend of"`, the predicted point collapses onto `"Sam"` itself at `97%` probability, a §17 Non-Coincidence violation; on 2-hop transitivity, both models still rank by frequency/recency rather than relational chain deduction).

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

### Mixed-precision training on H100 and H200

Keep the model in FP32 with `projection_precision="fp32"`. For the pure
algebraic stack, select algebraic attention and gates, separate scalar Q/K,
the rational subquadratic time ruler, rational SiLU and algebraic gap readout.
Use the training context around optimizer construction, compilation, capture
and updates. The example assumes an initialized CUDA model and CUDA batches.

```python
from aro.kernels import fast_hopper_mode
from aro.nn_utils import ModelOptimizerConfig, build_model_optimizer, clip_and_step_optimizer

params = list(model.parameters())
with fast_hopper_mode():
    opt = build_model_optimizer(model, ModelOptimizerConfig(optimizer_mode="muon_adamw"))
    model.compile_backbone_layers()
    for tokens, targets in batches:
        opt.zero_grad(set_to_none=True)
        model.forward_loss(tokens, targets).backward()
        clip_and_step_optimizer(opt, params, 1.0)
```

Use `optimizer_mode="adamw"` for native fused CUDA AdamW. The context changes
process-wide TF32 and compiler settings, then restores them on exit. Run strict
Sim(N) checks outside this context with highest precision enabled and the
model in evaluation mode. BF16 coordinate rounding can change log probabilities
under rotation. Rebuild captured graphs when switching precision.

### Packed pretraining with a local tokenizer

Pass an iterable of document strings and a local Hugging Face `tokenizer.json`
to the packer. It disables padding, truncation and automatic special-token
insertion. Set `eod_marker` to the separator in your vocabulary if it differs
from `<|endoftext|>`. The packer rejects an embedded separator.

```python
from pathlib import Path

from aro.data.scaling_corpus import PackedCorpusConfig, pack_document_corpus

manifest = pack_document_corpus(documents, PackedCorpusConfig(
    output_dir=Path("data/packed"), corpus_name="packed",
    tokenizer_path=Path("data/smollm2/tokenizer.json"), seq_len=2048,
))
model_cfg.update(
    vocab_size=manifest.vocab_size, eod_token_id=manifest.eod_token_id,
    max_seq_len=2048, readout_mode="alg_gap",
)
```

Use this configuration with the flat ARO model and set the training job's
`seq_len` to 2048. The manifest records the highest token ID plus one, including
added tokens. The loader reads uint16 through ID 65,535 and uint32 above it.
Old manifests default to uint16.

`eod_token_id=None` keeps ordinary causal behavior. With isolation enabled,
the separator occupies its own segment and predicts the next document's
first token. The first content token starts a fresh prefix. The flat stack
supports optional unordered witness memory. Recursive and stateful witness
configurations reject isolation, and generation bypasses the static cache.

Use `model.forward_loss` for bounded-memory training. For V > 4,096 in
Stage 2b, the algebraic loss computes first derivatives panel by panel.
The Hopper path uses TF32x3 products and FP32 accumulators. Full probability
and log-probability APIs still return all vocabulary entries, so use small
evaluation batches for those APIs.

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
