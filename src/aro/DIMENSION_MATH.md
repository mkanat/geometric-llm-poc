# ARO Pre-Training Dimension & Capacity Math

*Audited and verified against [aro_lm.py](models/aro_lm.py), [layers.py](layers.py), [geometry.py](geometry.py), [kernels.py](kernels.py), and [_triton_ops.py](_triton_ops.py) (`codex_dim_math_check.md`, `codex_spatial_dim_advice.md`).*

Let:
- $V$ = vocabulary size
- $C$ = `num_channels`, $N$ = `spatial_dim`, $D = C N$ = total geometric point-cloud dimension per token
- $K$ = `emergent_frame_dim` ($1 \le K \le \min(N, V - 1)$)
- $H$ = `n_heads`, $h = \max(1, \lfloor C / H \rfloor)$ = geometric channels per head
- $d = d_s$ = `scalar_dim`, $b = \max(4, \lfloor d / H \rfloor)$ = scalar value width per head
- $m_\ell$ = scalar metric width per head at layer $\ell$, $f_\ell$ = scalar FFN hidden width at layer $\ell$, $L$ = `n_layers`

**Key structural separation:**
- **$C N$** controls the ambient vocabulary/readout Euclidean geometry.
- **$C K$** controls the scalar-to-frame interface width ($W_s \in \mathbb{R}^{CK \times d_s}$).
- **$d_s$** controls invariant scalar processing capacity.
There is no mathematical requirement that $C N = C K = d_s$.

---

## 1. Exact Readout Equation & Rank Bounds

Let $s' = \operatorname{RMSNorm}(s)$ and $Q \in \mathbb{R}^{K \times N}$ be the sign-canonicalized orthonormal emergent frame built from the vocabulary point cloud (`aro_lm.py:288-383`, `geometry.py:304-328`). The spatial-frame readout is:

$$\hat X = \mu_E + W_{\mathrm{loc}} \operatorname{diag}(g)\,(X_{\mathrm{final}} - \mu_{\mathrm{causal}}) + \sigma\,\operatorname{reshape}_{C,K}(W_s s')\,Q$$

where $g = 1 + \tanh_*(W_g s')$, $W_{\mathrm{loc}} \in \mathbb{R}^{C \times C}$, $W_s \in \mathbb{R}^{CK \times d_s}$, and $\sigma = D_{\mathrm{vocab}} / \sqrt{2 C N}$. All $C$ predicted points are retained (no channel pooling).

Flattening centered predictions and embeddings to $Y \in \mathbb{R}^{M \times CN}$ and $E \in \mathbb{R}^{V \times CN}$ gives the squared-distance matrix:

$$A = \frac{a \mathbf{1}^\top + (1 - \lambda)\mathbf{1} b^\top - 2 Y E^\top}{D_{\mathrm{vocab}}^2}, \qquad a_i = \|Y_i\|^2,\; b_v = \|E_v\|^2$$

followed by the nonlinear algebraic-gap transform (`aro_lm.py:519-605`, `geometry.py:908-919`):

$$\Delta_{iv} = A_{iv} - \min_j A_{ij}, \qquad \log P_{iv} = -p \log\!\left(1 + \frac{\gamma \Delta_{iv}}{p}\right) - \log Z_i.$$

| Quantity | Exact algebraic rank upper bound |
|---|---|
| Scalar-to-frame displacement $\operatorname{reshape}_{C,K}(W_s s')Q$ | $\min(M, d_s, C K)$ |
| Squared-distance matrix $A$ (and gap matrix $\Delta$) | $\min(M, V, C N + 2)$ (or $CN + 1$ when $\lambda = 1$) |
| Final `alg_gap` log-probability matrix $\log P$ | $\min(M, V)$ (potentially **full rank**, because the elementwise $\log(1 + \gamma \Delta / p)$ breaks the $CN + 2$ linear bound) |

---

## 2. Geometry, Concentration, and Why JL Does Not Fix $N$

- **Johnson–Lindenstrauss caveat:** While $\ln(49{,}152)/\ln(4{,}096) = 1.2987$, JL bounds projection of a *fixed* finite set; ARO learns its vocabulary geometry directly in $\mathbb{R}^{CN}$, so JL gives neither a necessary $N$ nor an optimal $CN$.
- **Concentration of measure:** For isotropic Gaussian embeddings in $\mathbb{R}^{CN}$, the coefficient of variation of squared pairwise distances shrinks as $\sqrt{2 / (CN)}$ (`6.25%` at $CN = 512$, `5.10%` at $CN = 768$, `4.42%` at $CN = 1024$).
- **Kernel sensitivity:** $\frac{\partial \log w}{\partial \Delta} = -\frac{\gamma}{1 + \gamma \Delta / p}$. Near the minimum ($\Delta \to 0$) the slope is $-\gamma$ independent of $p$; raising $p$ (e.g. `readout_log2_power = 7` $\Rightarrow p = 128$) sharpens heavy tails toward exponential weighting without reversing high-$D$ concentration.
- **Empirical rank diagnostic (`3.0B` ARO `8×64` checkpoint vs init):** Training *reduces* effective rank rather than hitting a hard ceiling — per-channel effective rank moved `63.96 → 58.54 / 64` and flattened `512D` vocabulary effective rank moved `509.32 → 374.52 / 512` (vs `224.6 / 768` for `3.0B` OLMo 3). Intrinsic dimension should be tracked via participation ratio $d_{\mathrm{eff}} = (\operatorname{tr}\Sigma)^2 / \operatorname{tr}(\Sigma^2)$.

---

## 3. Exact Parameter Formula (Flat, Tied, Spatial-Frame, Bipolar, Algebraic)

For the production SOTA configuration (tied `token_emb`, spatial frame, bipolar roles, separate scalar Q/K, rational-subquadratic time ruler, algebraic gates, standard geometric FFN, no midpoint refinement):

$$P = V C N + C^2 + 1 + d(2 C K + C + 1) + \sum_{\ell=1}^{L} P_\ell$$

$$P_\ell = 4 C H h + 6 C^2 + 6 C + 4 H + 4 + d\big[H(2 m_\ell + 2 b + 2) + 8 C + 3 f_\ell + 2\big].$$

With $m_\ell = b = d/H$ and $f_\ell = 4d$, the dominant body term is $16 L d^2$.

At $P \approx 150\text{M}$ and $V = 49{,}152$:

| $C N$ | Tied `token_emb` params | Share of $150\text{M}$ |
|---:|---:|---:|
| `512` | `25,165,824` | `16.78%` |
| `768` | `37,748,736` | `25.17%` |
| `1024` | `50,331,648` | `33.55%` |

---

## 4. Compute Cost & Exact Hopper Triton Kernel Eligibility

- **Emergent QR frame construction (`geometry.py:291-329`):** Forms $(K, V)(V, N) \to (K, N)$, runs reduced QR on the transpose $(N, K)$, and returns sign-canonicalized rows $(K, N)$. Total cost is $O(V C N + V K N + N K^2)$ ($O(N K^2)$ for QR alone). Full vocabulary readout scoring costs $O(M V C N)$.
- **Exact Hopper Triton kernel predicates (`_triton_ops.py:3290-3305`, `kernels.py:921-939, 1509-1524`):**

| Kernel path | Exact dimensional eligibility |
|---|---|
| General fused bipolar attention | $h N \le 128$ (metric width $\le 256$, vector value $\le 256$, scalar metric $\le 256$, scalar value $\le 512$) |
| **Specialized staged Hopper attention** | **$h N = 128$** ($d_u = 256, d_v = 128$) and $(m, b) \in \{(96, 192), (128, 256)\}$, $64 \mid T$, $64 \le T \le 2048$, $H T^2 \le 2^{25}$ |
| **Native BF16 panel readout** | $V \ge 8192$, $128 \mid V$, $64 \mid C N$ (no hard $CN = 512$ limit; $64 \times 128 \times 64$ tiles) |
| **Fast Hopper fused geometric FFN** | **Exact match $(C, 2C, N) = (8, 16, 64)$** |

*Consequence:* At $H = 4$, `8×96`, `8×128`, and `12×64` miss staged Hopper attention (`hN != 128`), whereas `8×64`, `4×128`, and `6×128` (where $h = \lfloor 6/4 \rfloor = 1 \implies hN = 128$) all stay on the fast staged Hopper attention kernel!

---

## 5. Pre-Training Sizing Procedure

There is no closed-form accuracy optimum from $(P, V, H)$ alone. Before a training run:

1. **Cap embedding share $\rho$** (typically $15\%\text{–}25\%$): $C N \le \lfloor \rho P / V \rfloor$ with $64 \mid C N$.
2. **Respect Hopper staged attention:** satisfy $h N = 128$ (when $H \mid C$, this gives $C N = 128 H$; e.g. $H = 4 \Rightarrow 8\times 64$ or $4\times 128$, or non-divisible $C = 6, N = 128$ with $h = 1$).
3. **Size the frame interface $K$:** $1 \le K \le \min(N, V - 1)$. Using $K = \min(N, V - 1, \lfloor d_s / C \rfloor)$ maximizes frame width while keeping the scalar-to-frame projection $W_s \in \mathbb{R}^{CK \times d_s}$ surjective (e.g. $6 \times 128 \implies CK = 768 = d_s$).
4. **Solve the exact parameter equation** for $(L, d_s, f_\ell)$ with $(m, b) \in \{(96, 192), (128, 256)\}$.
5. **Keep ambient $N$ fixed rather than dynamic:** varying $N$ per layer breaks common-space residual transport, raw Matryoshka truncation breaks rotational invariance, and static shapes are required for Hopper kernels. Let intrinsic dimension emerge naturally inside a fixed ambient $N$.

---

## 6. Empirical Calibration (`aro_dim_sweep_v1`) & General Sizing Principle

The 5-way matched `~150M` ARO-only sweep on `scaling_v4/sota_v4_21b` (`V=49,152`, `H=4`, `L=512`, `4,500` main + `500` WSD cooldown = `327.7M` tokens, `peak_lr=5e-3`) cleanly isolated every variable in the equations above:

| Arm | Config (`C×N, K, L, d_s, FFN`) | `CN` | `CK / d_s` | Uncooled BPB | Cooled BPB | `tok/s` | PR (`ch0 / flat`) |
|---|---|---:|---:|---:|---:|---:|---|
| **C** | **`6×128, K=128, 14L, d=768, FFN=2688`** | **`768`** | **`1.00`** | **`1.13755`** | **`1.08292`** | `123.3k` | `126.8 / 723.1` |
| **D** | `6×128, K=64, 14L, d=768, FFN=2688` | `768` | `0.50` | `1.13982` | `1.08614` | `124.0k` | `126.7 / 721.4` |
| **B** | `4×128, K=128, 14L, d=768, FFN=3072` | `512` | `0.67` | `1.14436` | `1.08930` | `136.3k` | `125.7 / 484.8` |
| **E** | `8×64, K=64, 8L, d=1024, FFN=3968` | `512` | `0.50` | `1.15334` | `1.09870` | **`214.9k`** | `63.3 / 482.0` |
| **A** | `8×64, K=64, 14L, d=768, FFN=3072` | `512` | `0.67` | `1.15014` | `1.11592` | `162.4k` | `63.2 / 482.3` |

### General Pre-Training Sizing Principle (Empirically Calibrated)

For any future ARO run with target parameter budget $P$, vocabulary size $V$, and scalar width $d_s$:

1. **Match the geometric interface to the scalar backbone (`CN = CK ≈ d_s`), capped by embedding budget:**
   $$C N = C K \approx \min\!\left(d_s,\; \left\lfloor \frac{\rho_{\max} P}{V} \right\rfloor_{64}\right), \qquad \rho_{\max} \approx 0.25.$$
   - *Evidence:* Raising `CN` from `512 → 768` (`C` vs `B`, matching `CK = d_s = 768`) improved BPB by `-0.0068` uncooled / `-0.0064` cooled even after paying `12.6M` parameters out of the scalar FFNs.
2. **Keep the emergent QR frame full rank (`K = N`):**
   - *Evidence:* Truncating `K = 64` at `6×128` (`D` vs `C`) saved `<0.6%` wall-clock time and `0.39%` parameters while costing `+0.0023` BPB uncooled / `+0.0032` cooled and higher grad norms (`0.565` vs `0.456`). Never starve $K < N$ when $C N \le d_s$.
3. **Favor ambient spatial width $N$ over channel multiplicity $C$ (subject to $C \ge H$):**
   - *Evidence:* At fixed `CN = 512` and identical body (`B` `4×128` vs `A` `8×64`), doubling $N$ and halving $C$ beat `8×64` by `-0.0058` uncooled / `-0.0266` cooled, and ARO populated nearly all 128 spatial directions (`PR = 125.7–126.8 / 128`).
4. **Separate architecture selection from kernel specialization:**
   - Do not let an existing specialized kernel (like the `(8, 16, 64)`-only fused geometric FFN) lock the model into $N = 64$. Choose $(C, N, K, d_s)$ by Rules 1–3, keep staged Hopper attention alignment ($h N = 128$ where feasible), and generalize the fused geometric FFN kernel to the winning $(C, N)$ shape.
5. **Depth vs scalar width trade-off:**
   - Shallower, wider scalar stacks (`E`: `8L × 1024d`) deliver dramatic throughput and VRAM wins (`215k tok/s`, `41 GiB`), but per-token quality at `150M` favors depth + `N=128` geometry (`C` beats `E` by `-0.0158` BPB).

### Scope Boundary (Falsifiable Predictions for Next Scale)
- Confirmed empirically at $P \approx 150\text{M}$, $V = 49{,}152$, $N \in \{64, 128\}$, $CN \in \{512, 768\}$.
- **Next falsifiable predictions** of Rules 1–3:
  - At **$P \approx 350\text{M}$, $d_s = 1024$, $V = 49{,}152$**: `CN = CK = 1,024` (`14.4%` embedding share, e.g. `8×128, K=128` with `H=8` or generalized `hN=256` at `H=4`) should strictly outperform keeping `8×64` (`CN = 512`).
  - Whether $N = 256$ continues beating $N = 128$ at fixed $CN = 1,024$ (`4×256` vs `8×128`) remains to be tested once $P \ge 350\text{M}$ (or once `N=256` attention kernels are supported).
