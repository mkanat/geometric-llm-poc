# ARO Pre-Training Dimension & Capacity Math

*Audited and verified against [aro_lm.py](models/aro_lm.py), [layers.py](layers.py), [geometry.py](geometry.py), [kernels.py](kernels.py), and [_triton_ops.py](_triton_ops.py) (`codex_dim_math_check.md`, `codex_spatial_dim_advice.md`, `codex_arm_e_speed_transfer.md`, `codex_perf_sizing_rule.md`).*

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
| **Fast Hopper fused geometric FFN** | **Allowlist $(C, 2C, N) \in \{(8, 16, 64), (6, 12, 128), (4, 8, 128)\}$** (`kernels.py:_HOPPER_GEOM_BLOCK_DIMS`); next scale targets `(8, 16, 128)` and tiled `(12, 24, 128)` |

*Consequence:* At $H = 4$, `8×96`, `8×128`, and `12×64` miss staged Hopper attention (`hN != 128`), whereas `8×64`, `4×128`, and `6×128` (where $h = \lfloor 6/4 \rfloor = 1 \implies hN = 128$) all stay on the fast staged Hopper attention kernel!

---

## 5. Pre-Training Sizing Procedure

There is no closed-form accuracy optimum from $(P, V, H)$ alone. Optimize **expected cooled validation quality per H100-hour / dollar**:

$$\min_{x} \; \widehat{\mathrm{BPB}}_{\mathrm{cooled}}\!\left(x,\; n(x)\right), \qquad n(x) = \frac{3600\, D_{\$}}{p_{\$}}\, R(x)$$

where $R(x)$ is achieved steady tokens/sec on the target GPU, $D_{\$}$ is training budget, and $p_{\$}$ is GPU $/hr.

1. **Select geometry $(C, N, K)$ and scalar capacity $(d_s, f, L)$ independently:**
   - Start with $N = 128$ and full emergent QR frame $K = N$.
   - Test staged-compatible channel counts with $CK / d_s \in [0.5, 1.0]$ rather than forcing $CN = CK = d_s$ (which excludes efficient wide-scalar designs like $d_s = 1024, 6\times 128$ where $CN < d_s$).
   - Treat embedding share $V C N / P$ as a cost to optimize, not a hard $15\%\text{–}25\%$ wall.
2. **Preserve staged Hopper attention head dimensions through 1B:**
   - Keep $h N = 128$ and $(m, b) \in \{(96, 192), (128, 256)\}$ with $H T^2 \le 2^{25}$.
   - Scale scalar width cleanly via $(H, d_s, m, b) = (4, 1024, 128, 256) \to (6, 1536, 128, 256) \to (8, 2048, 128, 256)$ (all eligible through $T = 2{,}048$).
3. **Solve the exact parameter budget across multiple depths $L$:**
   - Write $P = P_0 + L (A + 3 d_s f)$ where $P_0 = V C N + C^2 + 1 + d_s(2 C K + C + 1)$ and $A = 4 C H h + 6 C^2 + 6 C + 4 H + 4 + d_s[H(2 m + 2 b + 2) + 8 C + 2]$, and solve:
     $$f = \operatorname{round}_{64}\!\left(\frac{P - P_0 - L A}{3 L d_s}\right).$$
   - Search depths keeping $f / d_s \in [2.5, 4.0]$ (plus nearby candidates such as `H11`); fewer layers with wider $d_s$ give substantially higher Hopper GEMM arithmetic intensity and lower per-layer launch/scan/attention overhead.
4. **Screen logical activation memory and kernel dispatch before launching:**
   - With aligned scalar heads ($m = b/2, b = d_s / H, h N = 128$) and microbatch tokens $q = B_\mu T$:
     $$M_{\mathrm{logical}} = B_\mu T L \left[ 10 d_s + 6 f + 1046 H + (4 + 24 I_{\mathrm{fallback}}) C N \right] \quad \text{(bytes)}$$
     plus training state $M_{\mathrm{state}} \approx 12 P_{\mathrm{Muon}} + 16 P_{\mathrm{AdamW}}$ and layer-reused staged attention scratch ($M_{\mathrm{pair,fwd}} = 8 c H T^2 \le 256\text{ MiB}$, $M_{\mathrm{pair,bwd}} = 16 c H T^2 \le 512\text{ MiB}$).
   - Verify actual fused kernel dispatch (`geom_block_fwd/bwd`, `hopper_staged`, native BF16 vocab readout) and single-segment peak reserved VRAM.
5. **Keep ambient $N$ fixed rather than dynamic:** varying $N$ per layer breaks common-space residual transport, raw Matryoshka truncation breaks rotational invariance, and static shapes are required for Hopper kernels. Let intrinsic dimension emerge naturally inside a fixed ambient $N$.

---

## 6. Empirical Calibration (`aro_dim_sweep_v1`) & Quality-per-H100-Hour Rule

### 6.1 5-Way `150M` Dimension Sweep (`aro_dim_sweep_v1`)

Matched `~150M` ARO-only sweep on `scaling_v4/sota_v4_21b` (`V=49,152`, `H=4`, `T=512`, `B_mu=64, GA=2`, `4,500` main + `500` WSD cooldown = `327.7M` tokens, `peak_lr=5e-3`, measured before generalizing the fused geometric FFN beyond `(8,16,64)`):

| Arm | Config (`C×N, K, L, d_s, FFN`) | `CN` | `CK / d_s` | Uncooled BPB | Cooled BPB | `tok/s` (sweep) | `M_logical` | PR (`ch0 / flat`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **C** | **`6×128, K=128, 14L, d=768, FFN=2688`** | **`768`** | **`1.00`** | **`1.13755`** | **`1.08292`** | `123.3k` | `21.15 GiB` | `126.8 / 723.1` |
| **D** | `6×128, K=64, 14L, d=768, FFN=2688` | `768` | `0.50` | `1.13982` | `1.08614` | `124.0k` | `21.15 GiB` | `126.7 / 721.4` |
| **B** | `4×128, K=128, 14L, d=768, FFN=3072` | `512` | `0.67` | `1.14436` | `1.08930` | `136.3k` | `19.07 GiB` | `125.7 / 484.8` |
| **E** | `8×64, K=64, 8L, d=1024, FFN=3968` | `512` | `0.50` | `1.15334` | `1.09870` | **`214.9k`** | **`9.83 GiB`** | `63.3 / 482.0` |
| **A** | `8×64, K=64, 14L, d=768, FFN=3072` | `512` | `0.67` | `1.15014` | `1.11592`\* | `162.4k` | `13.82 GiB` | `63.2 / 482.3` |

*\*Caveat on Arm A cooldown:* Arms B/C/D/E dropped `-0.0537` to `-0.0551` BPB during WSD cooldown, whereas Arm A dropped only `-0.0342` (accounting for `78.3%` of B's cooled lead over A). Uncooled `B` vs `A` is `-0.0058` BPB; the clean, well-behaved comparisons are **`C > B` (`-0.0064`), `C > D` (`-0.0032`), and `C > E` (`-0.0158`)**.

*Key sweep takeaways:*
- **Full QR frame (`K = N`) pays for itself:** `C` beats `D` by `-0.0023` uncooled / `-0.0032` cooled with `<0.6%` time difference and lower grad norms (`0.456` vs `0.565`).
- **`N = 128` dominates `N = 64` per token:** ARO populated `125.7–126.8 / 128` spatial directions per channel; `C` (`6×128`) led every arm on equal-token quality.
- **Dense FLOPs do not explain `E`'s `1.74×` speed lead over unfused `C`:** `E` does only `1.23%` fewer dense FLOPs/token (`899.2` vs `910.4` MFLOPs/tok). Along the observed configuration path `C → B → A → E` (`-226.5 ms/update`), the accounting split is **43.6% depth/width (`14L×768 → 8L×1024`)**, **34.1% spatial reconfiguration + missing geometric FFN fusion (`B → A`, confounded across `C`, `N`, and fusion)**, and **22.4% wider `CN=768` readout/spatial stream (`C → B`)**.

### 6.2 Quality-per-H100-Hour Break-Even Rule

For a faster candidate $x$ vs a slower reference $y$ with equal-token gap $\Delta_{\mathrm{quality}} = \mathrm{BPB}_x(n) - \mathrm{BPB}_y(n)$ and local log-learning slope $\mathrm{BPB}_x(n) \approx a - s_x \ln n$, $x$ wins at equal H100-hours whenever:

$$\Delta_{\mathrm{quality}} < s_x \ln\!\left(\frac{R_x}{R_y}\right).$$

In `aro_dim_sweep_v1`, late-main slopes (steps `3,500–4,500`) were tightly clustered at $s \approx 0.078\text{–}0.080$ BPB per $e\times$ tokens. Applying that late-main slope to cooled endpoints is a local extrapolation (not a measured equal-time run), and should be re-estimated at longer horizons (`3B+` tokens) where flatter slopes weight equal-token quality more heavily. Against unfused `C` (`123.3k tok/s`), `E` (`214.9k tok/s`, `1.74×`) only needed $s > 0.0285$ to break even on its `+0.0158` cooled deficit (and was already ahead of `C` at equal wall-clock seconds on the uncooled curve).

### 6.3 Measured H100 Verification of Generalized `(6, 12, 128)` Fused Geometric FFN

Generalizing `kernels.py` / `_triton_ops.py` fused geometric FFN to `(6, 12, 128)` and `(4, 8, 128)` passed H100 BF16-fallback parity (`max_out_vs_fb = 1.24e-4` / `5.1e-5`, `max_grad_vs_fb = 4.67e-3` / `1.91e-3`, all finite, `1` fwd + `1` bwd kernel launch; note that fused backward stores `g_vc` in BF16 like the original `(8, 16, 64)` kernel, whereas the fallback `_BF16Linear.backward()` returns FP32 `g_vc`). Single-segment H100 training throughput & peak VRAM on `sota_v4_21b` (`T=512`, `B_mu=64, GA=2`, CUDA graphs, `tmp/geom_ffn_6x128_bench.json`; throughput/VRAM only, equal training quality is verified by full sweeps):

| Candidate | Config (`C×N, K, L, d_s, FFN`) | Geom FFN | Params | Steady `tok/s` | Speed vs Unfused `C` | Single-Seg Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| **C (before)** | `6×128, K=128, 14L, d=768, FFN=2688` | Unfused | `151.04M` | `120.9k` | `1.00×` | `37.88 GiB` |
| **C (fused)** | `6×128, K=128, 14L, d=768, FFN=2688` | **Fused** | `151.04M` | **`139.0k`** | **`1.15×`** | **`28.79 GiB`** (`-9.09 GiB`) |
| **H10 (fused)** | **`6×128, K=128, 10L, d=1024, FFN=2560`** | **Fused** | **`150.03M`** | **`168.6k`** | **`1.39×`** | **`24.45 GiB`** (`-13.43 GiB`) |
| **H8 (fused)** | **`6×128, K=128, 8L, d=1024, FFN=3456`** | **Fused** | **`149.91M`** | **`189.1k`** | **`1.56×`** | **`22.99 GiB`** (`-14.89 GiB`) |

*Note on sweep vs single-segment VRAM:* `aro_dim_sweep_v1` ran `main` and `cool` sequentially in one process, causing CUDA graph pools from both segments to overlap in peak reserved memory (`72.76 GiB` for unfused `C`). Clean single-segment peak reserved VRAM is `37.88 GiB` unfused and `28.79 GiB` fused (`-9.09 GiB`, matching the `7.875 GiB` logical geometric fallback elimination plus allocator overhead).

Using the break-even equation ($s \approx 0.078$) against **fused `C` (`139.0k tok/s`)**:
- **`H10` (`168.6k`, `1.21×`)** breaks even at any equal-token deficit **$\Delta \le +0.0150$ BPB**;
- **`H8` (`189.1k`, `1.36×`)** breaks even at any equal-token deficit **$\Delta \le +0.0240$ BPB**.

### 6.4 Verified Hopper Scaling Ladder (`150M` → `1B`, `V = 49,152`, `K = N = 128`)

Every candidate below preserves `hopper_staged()` eligibility at both $T = 512$ and $T = 2{,}048$ with $(m, b) = (128, 256)$ and $h N = 128$ (exact parameter counts verified by constructing `AROLanguageModel`):

| Target | Candidate | $L$ | $d_s$ | $f$ | $H$ | $C\times N$ | Exact Params | Emb Share | Initial Batch (`T=512` / `T=2048`) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| 150M | **H10 (balanced)** | 10 | 1024 | 2560 | 4 | `6×128` | `150,026,885` | `25.16%` | `64×2` / `8×4` |
| 150M | H8 (speed) | 8 | 1024 | 3456 | 4 | `6×128` | `149,907,365` | `25.18%` | `64×2` / `8×4` |
| 150M | H11 (deeper) | 11 | 1024 | 2240 | 4 | `6×128` | `150,283,253` | `25.12%` | `64×2` / `8×4` |
| 350M | **Balanced** | 10 | 1536 | 4864 | 6 | `8×128` | `349,607,865` | `14.40%` | `32×4` / `8×4` |
| 350M | Geometry control | 10 | 1536 | 5120 | 6 | `6×128` | `347,783,861` | `10.85%` | `32×4` / `8×4` |
| 700M | **Efficiency** | 12 | 2048 | 6656 | 8 | `8×128` | `698,296,881` | `7.21%` | `16×8` / `4×8` |
| 700M | Wider geometry | 12 | 2048 | 6272 | 8 | `12×128` | `698,050,593` | `10.82%` | `16×8` / `4×8` |
| 1B | **Efficiency** | 17 | 2048 | 6976 | 8 | `8×128` | `999,950,421` | `5.03%` | `16×8` / `4×8` |
| 1B | Wider geometry | 15 | 2048 | 7872 | 8 | `12×128` | `999,565,317` | `7.55%` | `16×8` / `4×8` |

*Note:* Scaling to `8×128` (`350M+`) and `12×128` (`700M/1B`) requires generalizing the fused geometric FFN kernel to `(8, 16, 128)` (trivial allowlist + `num_warps=4` parity check) and tiled `(12, 24, 128)` (exceeds the current 16-row tile). All staged attention and native BF16 vocabulary kernels already support every row in this table.
