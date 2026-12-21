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
| **Fast Hopper fused geometric FFN** | **Allowlist $(C, 2C, N) \in \{(8, 16, 64), (6, 12, 128), (8, 16, 128), (4, 8, 128)\}$** (`kernels.py:_HOPPER_GEOM_BLOCK_DIMS`); next scale target tiled `(12, 24, 128)` |

*Consequence:* At $H = 4$, `8×96`, `8×128`, and `12×64` miss staged Hopper attention (`hN != 128`), whereas `8×64`, `4×128`, and `6×128` (where $h = \lfloor 6/4 \rfloor = 1 \implies hN = 128$) all stay on the fast staged Hopper attention kernel!

---

## 5. Architecture & Sizing Equation of Record (Favoring Arm C)

**Primary objective:** Maximize **per-token model quality** at fixed parameter budget $P$ and vocabulary $V$, then optimize kernel speed for the winning architecture rather than sacrificing depth or geometry to fit legacy kernels.

### Equation of Record (Arm C Sizing Principle)

Choose $(C, N, K, H, d_s, L, f)$ as follows:

1. **Spatial geometry & full emergent frame ($N = 128,\; K = N$):**
   - Use $N = 128$ and full-rank QR frame $K = N$ (never truncate $K < N$).
   - Choose staged-attention-compatible channel count $C$ with $h = \max(1, \lfloor C/H \rfloor)$ satisfying $h N = 128$ (for $N = 128$, $h = 1 \implies 1 \le C < 2H$, preferring $H \le C < 2H$).
   - At $P \approx 150\text{M},\; V = 49{,}152,\; H = 4$: **`C = 6, N = 128, K = 128`** ($CN = CK = 768$, `25.17%` tied embedding share).
2. **Preserve depth & healthy FFN expansion ($d_s / L \approx 50\text{–}70$, $f / d_s \in [3.0, 4.0]$):**
   - Keep staged Hopper scalar head dimensions $(m, b) \in \{(96, 192), (128, 256)\}$ with $H T^2 \le 2^{25}$.
   - Solve the exact parameter budget $P = P_0 + L (A + 3 d_s f)$ where:
     $$P_0 = V C N + C^2 + 1 + d_s(2 C K + C + 1),$$
     $$A = 4 C H h + 6 C^2 + 6 C + 4 H + 4 + d_s\big[H(2 m + 2 b + 2) + 8 C + 2\big],$$
     $$f = \operatorname{round}_{64}\!\left(\frac{P - P_0 - L A}{3 L d_s}\right).$$
   - **Why `C` wins at `150M`:** Choosing $d_s = 768$ (`H=4, m=96, b=192`) allows **both** deep `L = 14` ($d_s / L = 54.9$) **and** generous `f = 2688` ($f / d_s = 3.50$) alongside full `6×128, K=128` geometry (`CK / d_s = 1.00`, `151,039,301` exact params). Widening to $d_s = 1024$ at `150M` forces either fewer layers (`8L`, $d_s/L = 128$) or a squeezed FFN (`10L` at $f/d_s = 2.50$, `11L` at $2.19$), both of which lose `0.0059–0.0075 BPB` per token.
3. **Screen logical activation memory and specialize kernels for the winning shape:**
   - With aligned scalar heads ($m = b/2,\; b = d_s / H,\; h N = 128$) and microbatch tokens $q = B_\mu T$:
     $$M_{\mathrm{logical}} = B_\mu T L \left[ 10 d_s + 6 f + 1046 H + (4 + 24 I_{\mathrm{fallback}}) C N \right] \quad \text{(bytes)}$$
     plus training state $M_{\mathrm{state}} \approx 12 P_{\mathrm{Muon}} + 16 P_{\mathrm{AdamW}}$ and layer-reused staged attention scratch ($M_{\mathrm{pair,fwd}} = 8 c H T^2 \le 256\text{ MiB}$, $M_{\mathrm{pair,bwd}} = 16 c H T^2 \le 512\text{ MiB}$).
   - Specialize fused geometric FFN (`_HOPPER_GEOM_BLOCK_DIMS`) for the chosen $(C, 2C, N)$ rather than downgrading $N$ to fit `(8, 16, 64)`.
4. **Keep ambient $N$ fixed rather than dynamic:** varying $N$ per layer breaks common-space residual transport, raw Matryoshka truncation breaks rotational invariance, and static shapes are required for Hopper kernels. Let intrinsic dimension emerge naturally inside a fixed ambient $N$.

### Arm C Reference Specification (`150M` Production Target)

$$C = 6,\; N = K = 128,\; L = 14,\; H = 4,\; d_s = 768,\; f = 2688,\; m = 96,\; b = 192 \;\Longrightarrow\; P = 151{,}039{,}301.$$

- Tied embeddings: `37,748,736` (`24.99%`), body: `113,290,565`.
- Hopper kernels: `hopper_staged()` at $T = 512$ and $T = 2{,}048$, fused geometric FFN `(6, 12, 128)`, native BF16 vocab readout (`CN = 768`).
- Single-segment H100 (`T = 512, B_mu = 64, GA = 2`): **`139.0k tok/s`**, **`28.79 GiB` peak VRAM**.

---

## 6. Empirical Calibration (`aro_dim_sweep_v1` + `aro_dim_sweep_v2_hybrid`) & Trade-Off Equations

### 6.1 Complete 8-Arm Matched `150M` Dataset (`327.7M` Tokens)

All 8 arms ran on `scaling_v4/sota_v4_21b` (`V=49,152`, `H=4`, `T=512`, `B_mu=64, GA=2`, `500` warmup + `4,000` constant LR + `500` WSD cooldown = `327.68M` tokens, `peak_lr=5e-3`, `seed=42`). Arms `A–E` ran before fusing `(6, 12, 128)`; arms `H8/H10/H11` ran on `H100!` with fused `(6, 12, 128)` and clean inter-segment VRAM release (`pre_cool_reserved = 0.0 MiB`):

| Arm | Config (`C×N, K, L, d_s, f`) | $d_s/L$ | $f/d_s$ | Uncooled BPB | Cooled BPB | vs `C` | `tok/s` (`H100!`) | Single-Seg VRAM | PR (`ch0 / flat`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **C** | **`6×128, K=128, 14L, d=768, f=2688`** | **`54.9`** | **`3.50`** | **`1.13755`** | **`1.08292`** | **`0.0000`** | **`139.0k`**\* | **`28.8 GiB`**\* | `126.8 / 723.1` |
| **D** | `6×128, K=64, 14L, d=768, f=2688` | `54.9` | `3.50` | `1.13982` | `1.08614` | `+0.0032` | `124.0k` | — | `126.7 / 721.4` |
| **H10** | `6×128, K=128, 10L, d=1024, f=2560` | `102.4` | `2.50` | `1.14236` | `1.08884` | `+0.0059` | **`169.3k`** | **`24.4 GiB`** | `126.6 / 722.0` |
| **H11** | `6×128, K=128, 11L, d=1024, f=2240` | `93.1` | `2.19` | `1.14189` | `1.08906` | `+0.0061` | `160.0k` | `26.0 GiB` | `126.8 / 722.1` |
| **B** | `4×128, K=128, 14L, d=768, f=3072` | `54.9` | `4.00` | `1.14436` | `1.08930` | `+0.0064` | `136.3k` | — | `125.7 / 484.8` |
| **H8** | `6×128, K=128, 8L, d=1024, f=3456` | `128.0` | `3.38` | `1.14428` | `1.09038` | `+0.0075` | **`190.5k`** | **`23.0 GiB`** | `126.7 / 722.2` |
| **E** | `8×64, K=64, 8L, d=1024, f=3968` | `128.0` | `3.88` | `1.15334` | `1.09870` | `+0.0158` | **`214.9k`** | `~20 GiB` | `63.3 / 482.0` |
| **A** | `8×64, K=64, 14L, d=768, f=3072` | `54.9` | `4.00` | `1.15014` | `1.11592`\*\* | `+0.0330` | `162.4k` | — | `63.2 / 482.3` |

*\*`C`'s BPB is from `aro_dim_sweep_v1` (unfused `123.3k tok/s`); its fused `139.0k tok/s` / `28.8 GiB` are from `tmp/geom_ffn_6x128_bench.json`.*
*\*\*Caveat on Arm A cooldown:* Arms B/C/D/E/H8/H10/H11 dropped `-0.0528` to `-0.0551` BPB during WSD cooldown, whereas Arm A dropped only `-0.0342` (accounting for `78.3%` of B's cooled lead over A).

### 6.2 Step-by-Step Evidence: `C` Pulls Ahead Over Training

| Step (Tokens) | `C` (`14L×768`) | `H10` (`10L×1024`) | `H10 − C` | `H8` (`8L×1024`) | `H8 − C` |
|---|---:|---:|---:|---:|---:|
| `500` (`33M`) | `1.56531` | `1.55976` | `-0.00555` | `1.56693` | `+0.00161` |
| `1500` (`98M`) | `1.26357` | `1.26439` | `+0.00082` | `1.26838` | `+0.00481` |
| `2500` (`164M`) | `1.19314` | `1.19671` | `+0.00356` | `1.20006` | `+0.00692` |
| `3500` (`229M`) | `1.15726` | `1.16178` | `+0.00452` | `1.16393` | `+0.00668` |
| `4500` (`295M`) | `1.13755` | `1.14236` | `+0.00482` | `1.14428` | `+0.00673` |
| **`5000` (cooled)** | **`1.08292`** | **`1.08884`** | **`+0.00592`** | **`1.09038`** | **`+0.00746`** |

*Empirically established findings across the 8 arms:*
1. **`C` (`6×128, K=128, 14L, d=768, f=2688`) is the clear equal-token winner:** `H10` started ahead at `33M` tokens, and `C` overtook it by `98M` tokens and widened its lead through cooldown (`-0.0059 BPB` vs `H10`, `-0.0075 BPB` vs `H8`, `-0.0158 BPB` vs `E`).
2. **`6×128, K=128` wins independent of depth:** At identical `8L, d=1024`, `H8` (`6×128`) beat `E` (`8×64`) by **`-0.0083 BPB`** (`1.09038` vs `1.09870`), and `C` (`K=128`) beat `D` (`K=64`) by `-0.0032 BPB` with `<0.6%` time overhead.
3. **Do not starve FFN expansion below $f / d_s \approx 2.5$:** `H11` (`f/d_s = 2.19`) was strictly dominated by `H10` (`f/d_s = 2.50`) on cooled BPB (`1.08906` vs `1.08884`), speed, VRAM, and gradient norm (`0.490` vs `0.431`).
4. **Depth matters even without FFN starvation:** `H8` had nearly the same FFN ratio as `C` (`3.38` vs `3.50`) and identical `6×128, K=128` geometry, yet `14L` `C` beat `8L` `H8` by `-0.0075 BPB`.

### 6.3 Speed, VRAM & Equal-GPU-Hour Trade-Off Equations

When comparing a faster candidate $x$ against reference $y$ (`C`) with equal-token deficit $\Delta_{\mathrm{quality}} = \mathrm{BPB}_x(n) - \mathrm{BPB}_y(n)$ and local log-learning slope $\mathrm{BPB}_x(n) \approx a - s_x \ln n$, $x$ breaks even at equal H100-hours when:

$$\Delta_{\mathrm{quality}} < s_x \ln\!\left(\frac{R_x}{R_y}\right).$$

Crucially, **$s_x$ shrinks sharply as training horizon grows**—shifting the balance strongly back toward **`C`**:

| Training horizon | Observed slope $s$ | `H10` (`1.22×` fused `C`, $\Delta=+0.0059$) | `H8` (`1.37×` fused `C`, $\Delta=+0.0075$) |
|---|---:|---|---|
| Short (`328M` tok, `aro_dim_sweep_v1/v2`) | `0.078` | Break-even `0.0154` → `H10` ahead at equal time | Break-even `0.0247` → `H8` ahead at equal time |
| **Chinchilla (`1.31B → 2.62B`, `aro_sota_150m_3b_v4`)** | **`0.030`** | **Break-even `0.0060` → dead tie at equal time** (`C` wins per token by `-0.0059`) | **Break-even `0.0095` → thin `~0.002` equal-time edge** (only if `8L` does not fall further behind `14L` past `328M` tok) |

*Note on the fused `(6, 12, 128)` kernel:* Generalizing `kernels.py` / `_triton_ops.py` fused geometric FFN to `(6, 12, 128)` and `(4, 8, 128)` passed H100 BF16-fallback parity (`max_out_vs_fb = 1.24e-4` / `5.1e-5`, `max_grad_vs_fb = 4.67e-3` / `1.91e-3`, all finite, `1` fwd + `1` bwd launch; note fused backward stores `g_vc` in BF16 like `(8, 16, 64)`), boosting `C` from `120.9k → 139.0k tok/s` (`+15.0%`) and cutting single-segment peak VRAM from `37.88 → 28.79 GiB` (`-9.09 GiB`).

### 6.4 Open Hypotheses for Larger Scales (`350M` → `1B`, `V = 49,152`, `K = N = 128`)

No `350M+` ARO model has been empirically benchmarked yet. Because `C` (`d/L = 55`) beat wider/shallower `H10` (`d/L = 102`) and `H8` (`d/L = 128`) at `150M`, **both** deep `C`-like aspect-ratio candidates and wide speed candidates should be tested head-to-head before committing to a multi-billion-token `350M+` run (all rows preserve `hopper_staged()` at $T = 512$ and $T = 2{,}048$):

| Target | Candidate Family | $L$ | $d_s$ | $f$ | $H$ | $(m, b)$ | $C\times N$ | $d_s/L$ | $f/d_s$ | Notes |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|
| **150M** | **Arm C (Equation of Record)** | **14** | **768** | **2688** | **4** | `(96, 192)` | **`6×128`** | **`54.9`** | **`3.50`** | **Verified winner (`1.0829` BPB, `139k tok/s`, `28.8 GiB`)** |
| 350M | Deep `C`-like (untested) | 18 | 1024 | 3968 | 4 | `(128, 256)` | `6×128` | `56.9` | `3.88` | Preserves `C`'s aspect ratio & existing `(6,12,128)` fused FFN |
| 350M | Wide speed (untested) | 10 | 1536 | 4864 | 6 | `(128, 256)` | `8×128` | `153.6` | `3.17` | Faster GEMMs; needs `(8,16,128)` FFN fusion & depth test |
| 700M | Efficiency (untested) | 12 | 2048 | 6656 | 8 | `(128, 256)` | `8×128` | `170.7` | `3.25` | Compare vs deeper `~20L, d=1536, H=6` before locking |
| 1B | Efficiency (untested) | 17 | 2048 | 6976 | 8 | `(128, 256)` | `8×128` | `120.5` | `3.41` | Compare vs wider `15L, 12×128` (needs tiled `(12,24,128)`) |

---

## 7. 717M Arm C Production Specification & Scaling Audit

*Verified against PyTorch meta instantiation, SM90a `ptxas` offline kernel compilation (Triton 3.9), AOTAutograd saved-activation traces, and experimental `V=49,152` vs `V=65,536` tokenizer fits (`codex_717m_math_and_tok.md`).*

### 7.1 Production Default & 3-Arm Pilot Candidates (`V = 49,152`, `K = N = 128`)

| Arm | Config (`C×N, L, d_s, f, H, m, b`) | $CK/d_s$ | $d_s/L$ | $f/d_s$ | Total Params | Body Params | Emb Share | Hopper Fast Path |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A — Primary** | **`6×128, 22L, d=1536, f=5120, H=6, m=128, b=256`** | `0.50` | `69.8` | `3.33` | **`716,981,909`** | `679,233,173` | `5.265%` | ✅ All kernels |
| **Arm B — Geometry** | **`8×128, 22L, d=1536, f=4992, H=6, m=128, b=256`** | `0.67` | `69.8` | `3.25` | **`717,923,913`** | `667,592,265` | `7.011%` | ✅ All kernels (`(8,16,128)` compiled: `8 KiB` shmem, `79/231` regs, `0` spills) |
| **Arm C — Speed** | `6×128, 14L, d=2048, f=5760, H=8, m=128, b=256` | `0.375` | `146.3` | `2.81` | `714,420,837` | `676,672,101` | `5.284%` | ✅ All kernels |

*Implementation invariants:*
- Always pass `scalar_metric_head_dims=(128,) * L` explicitly (omitting it defaults to `256` and drops staged Hopper attention).
- Safe FP8 (`_swiglu_fwd_fp8_kernel`) uses single-pass quantization for `f <= 4096` and spill-free 2-pass tiling (`block = 4096`) for `f > 4096` (`4992`, `5120`, `5760`).

### 7.2 AOTAutograd VRAM Budget (80 GiB H100) — Why `q = 16,384` Is Mandatory

The simplified analytical formula in §5.3 underestimates real PyTorch AOTAutograd saved block storage by `~1.54×` at 717M. Actual traced reservations:

| Memory component (GiB) | `q = 16,384` (`GA=4` for 65k) | `q = 32,768` (`GA=2` for 65k) |
|---|---:|---:|
| Training state (`676.8M` Muon + `40.2M` AdamW) | `8.16` | `8.16` |
| Traced saved block activations (22 layers) | **`29.21`** | **`57.16`** |
| Native BF16 readout + Muon temp + strict eval (`<=2,048` chunked) | `5.6–7.3` | `5.7–7.4` |
| **Total modeled reservation** | **`43.0–44.7 GiB` (plan `45–52 GiB` ✅)** | **`71.0–72.7 GiB` (OOM risk ❌)** |

- **Rule:** Train 717M at **`q = 16,384`** (`B_micro = 32` at `L = 512`, `B_micro = 8` at `L = 2,048`; `GA = 4` for `B = 65,536`, `GA = 8` for `B = 131,072`). Exact masked text BPB evaluation chunks rows to `<= 2,048` tokens per forward pass (`< 0.4 GiB` logits buffer instead of `10.7 GiB`).

### 7.3 Muon / AdamW Learning Rate Scaling (`14L → 22L`)

Because `residual_scale = 0.5 / sqrt(L)` reduces output-projection initialization std by `1.73–1.77×` (`0.00482 → 0.00272` attn out, `0.00258 → 0.00149` FFN `w3`) while Muon's `0.2 * sqrt(max(a, b))` keeps absolute per-entry update RMS constant (`~0.185 * lr`), keeping `peak_lr = 5.0e-3` is `~1.75×` too hot.
- **Default 717M LR:** **`peak_lr = 3.0e-3`** (sweep `[2e-3, 3e-3, 4e-3, 5e-3]`), `weight_decay = 0.05`, `emb_weight_decay = 0.0`, `beta2 = 0.95`, `grad_clip = 1.0`, `1,000` warmup steps at `B = 65,536` (`500` at `B = 131,072`), final 10% linear WSD cooldown to `0.1 * peak_lr`. Optional `adamw_lr_scale` supports testing split LR (`Muon 3e-3 / AdamW 2e-3`).

### 7.4 Throughput, Cost (`$4.2912 / H100-hr`) & Tokenizer Lock

| Assumed H100 Throughput | `717M @ 7B` (1× H100) | `717M @ 21B` (1× H100) | `717M @ 21B` (4× H100 DDP @ 85% eff) |
|---|---:|---:|---:|
| `40k tok/s` | `48.6 h / $209` | `145.8 h / $626` | `42.9 h / $736` |
| `52k tok/s` | `37.4 h / $160` | `112.2 h / $481` | `33.0 h / $566` |
| `60k tok/s` | `32.4 h / $139` | `97.2 h / $417` | `28.6 h / $491` |

- **Tokenizer v5 locked at `V = 49,152`** (`32` special tokens `0..31`, Qwen-style ` ?\p{N}` regex, `1.0 GB` stratified train-only fit): moving to `V = 65,536` saved only `1.71%` FineWeb tokens while leaving `10,393 / 16,384` new rows unused on FineWeb and adding `+33.3%` readout FLOPs into ARO's shared emergent spatial frame.

### 7.5 Zero-Transcendentals Invariant Boundary

ARO's **probability-producing model** (`forward_pure_probs`, `probs_from_points`, all geometric projections, algebraic attention, rational SwiGLU, and Safe FP8 activation kernels) is strictly algebraic: **zero** exponential, logarithmic, trigonometric, or hyperbolic calls (`exp`, `log`, `tanh`, `sin`, `cos`, `erf`, `softmax`, `silu`, `gelu`) exist anywhere in the probability path or its Triton kernels.

The **only** permitted `log` calls in `src/aro/` implement the external cross-entropy training/evaluation objective $-\log p(y)$ (`tl.log` exclusively inside `_vocab_alg_gap_nll_fwd_kernel` in `src/aro/_triton_ops.py`, plus `torch.log` in `alg_gap_nll` / `lm_log_probs` for NLL scoring). An automated AST audit test (`tests/test_v5_edges.py`) enforces this exact boundary on every CI run.
