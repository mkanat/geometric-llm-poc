# ARO Phase 3 Scaling, Long-Context Mechanism, and Reasoning Report

- **Status:** Phase 3 Complete — All four pre-registered experimental tracks (`Steps 1–4`) executed to their formal Codex-adjudicated gates (`Gate 0A`, `Gate 0B`, `Gate 1A`, `Gate 1B`, and `Gate 2 Closeout`) with zero unresolved items and zero remaining GPU work.
- **Protocol & Methodology:** [src/aro/PHASE3.md](../src/aro/PHASE3.md), [src/aro/SCALING.md](../src/aro/SCALING.md), dated failure-handling addendum (`phase3_step3a_step4_failure_addendum_20261215.md`, SHA-256 `6111c92207fcdbd5dcb1fb3bfe346ac8b257c4dcf52a3f3a7a04cae50aa1e0e9`), post-Phase-3 LM diagnosis [src/aro/POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md), and the Codex-audited full observability & failure root-cause report [aro_phase3_observability_root_cause_report.md](aro_phase3_observability_root_cause_report.md).
- **Hardware & Numerical Hygiene:** Ephemeral Modal NVIDIA L40S containers (`<= 5` active aggregate, zero retries, zero deploy/detach, 2s scaledown), strict IEEE `float32` (`allow_tf32=False`, zero `bf16`/autocast, `TRITON_DEFAULT_FP_FUSION=0`, `TORCHINDUCTOR_NUMERICS=strict`), unfused `AdamW` (`use_fused=False`), zero pure-forward transcendentals, hard FP32 `Sim(N) <= 1e-4` ceiling, and `compile_backbone=False` on CUDA `StaticInferenceSession`.
- **Reconciled Modal Spend:** **`$57.6908`** (`$57.69084721` settled across `35` `aro-p3-*` Modal apps; **`$92.3092`** remaining under the `$150.00` ceiling; `0` active containers verified live by Codex via `modal container list --json == []`).
- **Software Hygiene (`src/aro/` & `tests/`):** `ruff check --no-cache --no-force-exclude src/aro tests` (`0` findings), `basedpyright src/aro` (`0` errors, `0` warnings, `0` notes), `pytest --cov=aro --cov-branch tests/` (`220/220` passed, **`100.00%`** statement and branch coverage across `14,295` statements and `2,572` branches).

---

## 1. Executive Summary & Codex-Adjudicated Dispositions

Every experimental branch in Phase 3 was gated prospectively by independent adversarial Codex audits (`codex exec -C /home/mkanat/projects/ai --ephemeral`) that replayed reconcilers, analyzers, bootstrap intervals, SHA-256 manifests, and live Modal billing/container state. All four tracks reached conclusive gate dispositions:

- **Step 1 (`60M` Scaling on Corpus-Matched FineWeb-Edu `V=4,096` BPE) — PROMOTION REJECTED (NO `180M` CONTINUATION):**
  - On locked `FINAL` (`1,891` docs, `2,000,000` text targets, `6,993,486` bytes, `3.4967` bytes/token), the full-frame challenger `wf_m_chall` (`C=8, N=64, K=64` QR) **trailed** canonical `wf_m_canon` (`C=36, N=8, K=8` MGS) at `M/60M` on **all 3 seeds**: seed-mean `chall − canon = +0.0174` nats (`95% CI [+0.0151, +0.0196]`; per-seed `+0.0336`, `+0.0040`, `+0.0145`, all positive) and equal-compute Δ BPB at `1,112.21s` = `+0.00794 [+0.00700, +0.00888]`.
  - All three L58 promotion criteria failed (`promote_to_180m = False`). Notably, the small-scale ranking (`wf_s_chall` beating `wf_s_canon` by `−0.1158 [−0.1178, −0.1138]` nats at `S/60M`) **reversed** at `M/60M`.
  - Both pure-ARO `M` recipes trailed matched `gpt_m` (`3.5021` NLL / `33.18` PPL / `1.4449` BPB) by `+0.2024 [+0.2003, +0.2045]` (`wf_m_canon`) and `+0.2197 [+0.2163, +0.2232]` (`wf_m_chall`) nats at `60M`, and by `+0.2045` / `+0.1844` BPB at matched wall-clock compute (`390.04s`). Codex's root-cause analysis and 6-control diagnostic ladder are recorded in [src/aro/POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md).
- **Step 2 (`L=1024` Causal Copy Ablation on Locked `TEST`) — RESIDUAL & BEYOND-CACHE GATES FAILED; WITNESS ATTRIBUTION & REMOVAL SENSITIVITY PASSED:**
  - On the primary clean-prose panel (`prose_test`, `128` docs, `4,096` targets, `8` prehashed draws, `100.0%` removal feasibility `826/826`, `95.81%` answer-blind successor breakage, all 3 power checks satisfied), primary `wf_m_chall` gained `+0.0395 [+0.0179, +0.0633]` nats overall (`L=128` `3.6621` / PPL `38.94` -> `L=1024` `3.6226` / PPL `37.43`), whereas `gpt_m` degraded severely (`3.4676` / PPL `32.06` -> `5.0822` / PPL `161.13`, `G = −1.6146`).
  - However, **all three residual-context criteria FAILED** on `wf_m_chall`: unmatched targets `G_unm = −0.0282 [−0.0400, −0.0167]`, answer-blind edit `G_ab = −0.0458 [−0.0606, −0.0315]`, and target-conditioned bigram removal `G_rm = −0.1941 [−0.2405, −0.1496]`.
  - The **beyond-cache gate FAILED**: `Intact − Cache = −0.0156 [−0.0362, +0.0039]` (`wf_m_canon`: `−0.0042 [−0.0245, +0.0146]`).
  - **Witness attribution PASSED** (`G_witness_on_minus_off = +0.0562 [+0.0392, +0.0746]`) and **removal sensitivity PASSED** (`removal − sham = +0.5007 [+0.4293, +0.5730]`).
  - *Calibrated scientific conclusion (Gate 1B):* The data confirm witness-mediated sensitivity to distant transitions, while the stronger claim that exact bigram copying is the *sole* mechanism remains unproven. On `pg19_p3`, `76.28%` (`846/1,109`) removal feasibility is below the `95%` threshold and precludes a confirmatory removal claim there.
- **Step 3 (`3A` 2×2 Contextual Normalization Factorial -> `3B` Learned Depth Weighting) — NO QUALIFYING ARM; STEP 3B BLOCKED & CLOSED:**
  - All `23/23` recovered checkpoints passed `pure_ops = True` and FP32 `Sim(N) <= 1e-4` (`2.29e-5` to `5.74e-5`). Run `24/24` (`p3_3a_on_on_p44_a3043`) permanently failed FP32 `Sim(N)` (`2.755e-04 > 1e-4`), permanently disqualifying `on_on` under the dated failure-handling addendum.
  - Isolated reproduction `diag_repro_1` reproduced `translation_error = 2.75463e-04` (`other 4 <= 2.11e-05`), which dropped to `1.09746e-13` under exact matched FP32 shift evaluated in FP64 (`native FP64 = 5.63e-14`), establishing transform-dependent FP32 sensitivity under random `100 * randn` translation (without isolating input rounding from downstream FP32 arithmetic).
  - **`0/4` conditions qualified for Step 3B** (`selected_arm_for_3b = None`, `step3b_blocked_no_eligible_arm = True`): `0/4` rescued `p43` (`48–50%` historical P2/P3); every eligible condition improved TinyStories DEV LM NLL (`ΔNLL = −0.0040 to −0.0138`) but failed `prose_gate <= 0.03` on all three parent means (`0.0325–0.0558`) and `bal_atomic >= 80%` on `p42`/`p44` (`68.4–74.8%`); balanced `P3_eq` stayed at chance (`48.0–52.3%`) across all `24` runs.
  - Largest absolute balanced main effects were **`0.703`** pp (5-block descriptive) and **`0.749`** pp (6-block diagnostic sensitivity only).
  - **Unexecuted:** Step 3B frozen-legacy DEV check, legacy transfer, router retraining, matched balanced J5 retraining, and sealed Step 3B TEST.
- **Step 4 (Local Binding & Chronological Overwrite, `possession` Only) — UNIVERSAL CLIPPING FAILURE AT L101 SCREEN; READINESS & OVERWRITE BLOCKED:**
  - All `27/27` runs (`9` arms × `3` LRs on `parent 42`, `300` steps) reconciled and passed strict FP32 `Sim(N) <= 1e-4` (`2.78e-5` to `7.64e-5`) and `pure_ops = True`, with `0/27` overwrite DEV results exposed (`color` certified blocked for 4-candidate disjointness under `PHASE3.md` L95).
  - **`0/9` arms qualified under L101:** **`8,100/8,100` (`100.0%`)** training steps hit gradient clipping across all `27` runs, and minimum 1-write DEV accuracy stayed near chance (`46.09%–55.08%`).
  - Diagnostics showed initial synthetic-to-LM backbone gradient norms of **`24.12–43.49×`** (median `30.94×`; `syn_bb = 8.06–10.26` vs `lm_bb = 0.24–0.34`) and large step-0 replacement shocks for `affine_overwrite` (`+0.0902 to +0.0909` nats) and `delta_rule` (`+0.1826 to +0.1828` nats) vs `≈0` for `unordered`.
  - *Calibrated scientific conclusion (Gate 2 Closeout):* L101 qualification failure is conclusive. Gradient imbalance and replacement shock are well-supported diagnostic findings whose individual causal shares (including conditioning effects) remain unresolved. Phase 3 establishes **no conclusion about chronological overwrite capability**; any remediation requires a separately registered protocol.
  - **Unexecuted:** Step 4 `--dev-readiness` (`1,200`-step 3-seed runs), overwrite scoring, and sealed Step 4 TEST.

---

## 2. Gate 0A & Gate 0B: Data, Tokenizer, and Strict-FP32 Qualification

### 2.1 Corpus, Tokenization, and Split Certification (Gate 0A)
- **FineWeb-Edu `V=4,096` byte BPE tokenizer:** Trained on the first `50,000,000` UTF-8 bytes in deterministic hash order (`salt = aro-p3-v1`) from eligible shard-0 training documents; SHA-256 `f6eba210391539d4589c2b0c46f8796f82131124d3830d2f9e64ab34ca8da199`; verified byte-exact round trips (leading whitespace, literal markers, Unicode, mid-character boundaries).
- **Achieved compression:** `3.5355` bytes/token on locked `DEV 2M` (`2,000,000` targets) and `3.4967` bytes/token on locked `FINAL 2M` (`1,891` docs, `2,000,000` text targets, `6,993,486` bytes; SHA-256 `c74c5b1d39dfd1969c12456e8b02b318480fb5a8e148975ccc9e3b606840faee`).
- **Training stream & long-context panels:** `200M`-token packed `train.bin` (SHA-256 `c03deab88e02d5b47bfc716614c113e21e671ef74d57d2f2519cee3f7cda572f`), common strided batch schedule (SHA-256 `0497f008ec83f7f5ccbd1d55bdc9e4bc46800a552902aa132c70db0137344709`), `512` long FineWeb-Edu docs (`long_docs.json` SHA-256 `8b3b56961c71f0ff743cc370b02a0b10ee8b6a0ecd82b0fb4ffec04e1672c5b6`; allocation `64` cache DEV / `128` unfiltered TEST / `128` clean prose TEST / `191` active reserve + `1` quarantined reserve `fw_eval_14905`), and `128` unexamined PG-19 books (`pg19_p3`, SHA-256 `b45400fa628c6f79640529252322d5dc8f3127d04c94c11784a051c30bf89f28`).
- **TinyStories reasoning tokenizer:** Original parent tokenizer verified against all three ARO-W parent checkpoints (`p42`, `p43`, `p44`, `step=1500`, `6,144,000` tokens, canonical `model_cfg` SHA-256 `530682f1dcffe91ccd2518f5dbf64cc49a2e7fdb2e19a5ac818527853f911c35`, tokenizer SHA-256 `5cf0ba770fba15fa0899ddcc4e1d818cdb669ac00a35b0c15fd9a2390b5b53d1`).

### 2.2 Strict-FP32 Numerical Qualification (Gate 0B)
- All `18/18` Step 1 initialization and lifecycle recipes (`6` architectures × `3` LRs) and `9/9` Step 4 arms (`36/36` execution attempts) reconciled with `0` errors (`qualify_gate0b_l40s_final.json`).
- **Codex-approved execution paths:**
  - All `6` Step 1 architectures, Step 4 `unordered`, and Step 4 `delta_rule`: `eager_graph` (eager ops inside CUDA Graph replay, unfused `AdamW`), avoiding Inductor compiled-vs-eager FP32 QR/summation drift (`18/18` passed; Step 4 max `Sim(N) = 2.1793e-7`, max static-session diff `3.9581e-9`).
  - Step 4 `affine_overwrite`: `eager` (unfused `AdamW`).
  - Step 2 CUDA `StaticInferenceSession`: `compile_backbone=False`.
- All `18/18` confirmation-seed recipes (`6` architectures × seeds `42–44` at frozen pilot LRs) passed full continuous + reset cross-evaluation parity and real save/load restart parity prior to `60M` launch.

---

## 3. Step 1: Matched-Budget Scaling (`6M` Pilots -> `60M` Locked `FINAL`)

### 3.1 `6M` Pilot LR Selection (Seed `41`, Locked `DEV 2M`)

All `18/18` `6M` pilot runs (`1,465` steps, `6,000,640` positions, `4,096` targets/update, `L=128`, `AdamW` `WD=0.05`, `beta2=0.999`, `clip=1.0`, WSD cooldown to `0.1×` peak) passed strict FP32 qualification (`max ARO Sim(N) = 2.426e-5 <= 1e-4`). Every family hit a grid boundary optimum on `DEV 2M` BPB and was frozen without grid extension per `PHASE3.md` L43:

| Model | Selected Peak LR | Pilot DEV NLL (Best) | Pilot DEV PPL (Best) | Pilot DEV BPB (Best) | Grid BPB (`LR 1 / LR 2 / LR 3`) | Pilot Train tok/s |
|---|---:|---:|---:|---:|---|---:|
| `wf_s_canon` | `0.008` | `4.5283` | `92.60` | `1.8478` | `1.8608 / 1.8770 / 1.8478` | `88,281` |
| `wf_s_chall` | `0.008` | `4.3643` | `78.59` | `1.7809` | `1.8176 / 1.7927 / 1.7809` | `78,791` |
| `gpt_s` | `0.001` | `4.5021` | `90.21` | `1.8371` | `1.8371 / 1.8955 / 1.9416` | `347,108` |
| `wf_m_canon` | `0.004` | `4.4595` | `86.44` | `1.8197` | `1.8197 / 1.8298 / 1.8300` | `53,902` |
| `wf_m_chall` | `0.008` | `4.3693` | `78.99` | `1.7829` | `1.8061 / 1.7894 / 1.7829` | `52,262` |
| `gpt_m` | `0.001` | `4.4761` | `87.89` | `1.8265` | `1.8265 / 1.9079 / 1.9683` | `157,147` |

### 3.2 Locked `FINAL` Scaling Curve (`18M -> 36M -> 60M`, Seeds `42–44` Means)

All `54/54` cooled endpoints (`6` models × `3` horizons × `3` seeds) reconciled exactly (`step1_60m_final_analysis.json`, SHA-256 `d35b64ec2e6a24c3c89b7866e97e1781061c82609461cfb27072bfadb7a737c8`; Gate 1A manifest body SHA-256 `3fb6655996a45a07f52fe2ff579bd35b2327c6ecebf478c4612a9d9b842c9e09`).

| Model | Params (Total / Body) | 18M NLL | 36M NLL | 60M NLL | 60M PPL | 60M BPB | 60M Top-1 (%) | 60M Freq NLL | 60M Rare NLL | 60M Train s | Train tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | `5.877M / 5.091M` | `4.1334` | `3.9744` | `3.8713` | `48.00` | `1.5972` | `30.24` | `2.9004` | `5.0403` | `680.1` | `88,231` |
| `wf_s_chall` | `5.849M / 3.752M` | `3.9867` | `3.8423` | `3.7555` | `42.75` | `1.5494` | `31.11` | `2.8326` | `4.8666` | `762.6` | `78,683` |
| `gpt_s` | `5.927M / 4.993M` | `3.9668` | `3.7412` | `3.6187` | `37.29` | `1.4930` | `33.18` | `2.6951` | `4.7307` | `181.7` | `330,229` |
| `wf_m_canon` | `15.357M / 14.177M` | `4.0429` | `3.8374` | `3.7045` | `40.63` | `1.5284` | `32.18` | `2.7722` | `4.8269` | `1,121.0` | `53,529` |
| `wf_m_chall` | `15.370M / 13.273M` | `3.9785` | `3.8210` | `3.7218` | `41.34` | `1.5356` | `31.55` | `2.7995` | `4.8324` | `1,135.3` | `52,867` |
| `gpt_m` | `15.296M / 13.945M` | `3.9574` | `3.6523` | `3.5021` | `33.18` | `1.4449` | `34.66` | `2.6064` | `4.5805` | `391.2` | `153,383` |

### 3.3 Paired `FINAL` Contrasts, Seed Ranges & L58 Promotion Gate (`10,000` Doc Bootstrap Draws)

| Contrast (`60M` Locked `FINAL`, `1,891` Docs) | Seed Mean | 95% CI Low | 95% CI High | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|---:|---:|---:|
| `wf_m_chall − wf_m_canon` (NLL) | `+0.0174` | `+0.0151` | `+0.0196` | `+0.0336` | `+0.0040` | `+0.0145` |
| `wf_m_chall − wf_m_canon` (BPB) | `+0.0072` | `+0.0062` | `+0.0081` | `+0.0139` | `+0.0016` | `+0.0060` |
| `wf_m_chall − wf_m_canon` (Equal-Compute BPB @ `1,112.21s`) | `+0.0079` | `+0.0070` | `+0.0089` | `+0.0129` | `+0.0028` | `+0.0081` |
| `wf_s_chall − wf_s_canon` (NLL) | `−0.1158` | `−0.1178` | `−0.1138` | `−0.1157` | `−0.1187` | `−0.1130` |
| `wf_m_canon − gpt_m` (NLL) | `+0.2024` | `+0.2003` | `+0.2045` | `+0.1963` | `+0.2080` | `+0.2029` |
| `wf_m_chall − gpt_m` (NLL) | `+0.2197` | `+0.2163` | `+0.2232` | `+0.2299` | `+0.2119` | `+0.2174` |
| `wf_s_chall − gpt_s` (NLL) | `+0.1367` | `+0.1337` | `+0.1398` | `+0.1411` | `+0.1318` | `+0.1373` |
| `wf_m_canon − gpt_m` (Equal-Compute BPB @ `390.04s`) | `+0.2045` | `+0.2022` | `+0.2069` | `+0.2082` | `+0.2099` | `+0.1955` |
| `wf_m_chall − gpt_m` (Equal-Compute BPB @ `390.04s`) | `+0.1844` | `+0.1818` | `+0.1872` | `+0.1887` | `+0.1802` | `+0.1844` |

- **L58 Promotion Decision (`promote_to_180m = False`):** `0/3` criteria met (`all_3_seeds_le_neg003 = False`, `all_3_seeds_ci95_hi_lt_0 = False`, `eqc_bpb_ci95_hi_le_0 = False`). No direct equal-compute verification forks were required because every interpolated WF curve lay within `5%` of its nearest measured endpoint.
- **Why the challenger reversed between `S` and `M` (and why pure `ARO-WF` trails `GPT`):** At `S`, `wf_s_chall` (`N=64`) beat `wf_s_canon` (`N=8`) across `18M -> 60M`, but at `M`, `wf_m_canon` (`LR=0.004`) overtook `wf_m_chall` (`LR=0.008`) between `36M` and `60M`. As analyzed with Codex in [src/aro/POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md), `LR=0.008` with `WD=0.05` shrinks unpushed weights to `0.378%` over `60M` steps (vs `6.15%` at `LR=0.004` and `49.8%` at GPT's `LR=0.001`), while symmetric scalar attention (`‖W s_i − W s_j‖²`) and algebraic readout tail sharpness (`p=32`) are the top architectural suspects behind the `0.2024`-nat `wf_m_canon − gpt_m` gap.

---

## 4. Step 2: `L=1024` Causal Copy Ablation (Locked `TEST`)

All `54/54` locked `TEST` runs (`6` models × `3` seeds × `3` panels) and `18` frozen cache fits (`a_full=0.0, b_full=0.15` for all `WF` models on cache DEV) reconciled exactly (`step2_test_analysis.json`, SHA-256 `4324fda8cc541595f1eff5275f0d758f2a0bedf8255b15f1adc3e166f28c26a2`). Each panel scores `4,096` targets (`128` docs × last `32` targets, equal `1,024`-token history vs `128`-token rolling baseline). All gains `G` are defined as `rolling_128 NLL − condition NLL` (positive = long context helps).

### 4.1 Primary Clean-Prose Panel (`prose_test`, `8` Prehashed Draws on Primary, `100.00%` Feasibility `826/826`, `95.81%` AB Breakage)

| Model | Roll-128 NLL | Roll-128 PPL | Intact-1024 NLL | Intact-1024 PPL | Cache-Full NLL | `G_intact` (95% CI) | `G_dist` | `G_unm` | `G_ab` | `G_rm` | `rm − sham` | `Wit on−off` | `Intact − Cache` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wf_m_chall`** | `3.6621` | `38.94` | `3.6226` | `37.43` | `3.6070` | `+0.0395 [+0.0179, +0.0633]` | `+0.6263` | `−0.0282` | `−0.0458` | `−0.1941` | `+0.5007` | `+0.0562` | `−0.0156` |
| `wf_m_canon` | `3.6648` | `39.05` | `3.6141` | `37.12` | `3.6099` | `+0.0506 [+0.0272, +0.0764]` | `+0.6930` | `−0.0227` | `−0.0491` | `−0.2523` | `+0.5940` | `+0.0587` | `−0.0042` |
| `wf_s_chall` | `3.6851` | `39.85` | `3.7077` | `40.76` | `3.6299` | `−0.0227 [−0.0447, −0.0007]` | `+0.3593` | `−0.0364` | `−0.0782` | `−0.2867` | `+0.3163` | `+0.0438` | `−0.0778` |
| `wf_s_canon` | `3.8378` | `46.42` | `3.7715` | `43.44` | `3.7660` | `+0.0663 [+0.0385, +0.0967]` | `+0.8280` | `−0.0273` | `−0.0732` | `−0.3402` | `+0.7758` | `+0.0686` | `−0.0054` |
| `gpt_m` | `3.4676` | `32.06` | `5.0822` | `161.13` | `3.4222` | `−1.6146 [−1.7338, −1.5079]` | `−1.2862` | `−1.5587` | `−1.6235` | `−1.8669` | `+0.0329` | — | `−1.6600` |
| `gpt_s` | `3.5841` | `36.02` | `5.3522` | `211.07` | `3.5313` | `−1.7681 [−1.8879, −1.6576]` | `−1.4636` | `−1.7102` | `−1.7748` | `−2.0400` | `+0.0418` | — | `−1.8209` |

*Primary `wf_m_chall` `prose_test` 95% CIs (`10,000` draws) and additional strata:*
- `G_unm`: `−0.0282 [−0.0400, −0.0167]` (`3,270` targets, `128` docs); `G_ab`: `−0.0458 [−0.0606, −0.0315]` (`4,096` targets, `ab − sham = +0.0848 [+0.0635, +0.1083]`); `G_rm`: `−0.1941 [−0.2405, −0.1496]` (`826` feasible targets, `123` docs).
- `rm − sham`: `+0.5007 [+0.4293, +0.5730]`; `Wit on−off`: `+0.0562 [+0.0392, +0.0746]`; `Intact − Cache`: `−0.0156 [−0.0362, +0.0039]`.
- Fine strata: `G_dist` (`489` targets) `+0.6263 [+0.5243, +0.7240]`, `G_recent_only` (`218`) `−0.2942 [−0.3419, −0.2462]`, `G_both` (`337`) `−0.1542 [−0.1926, −0.1172]`, `G_neither` (`3,052`) `−0.0093 [−0.0189, +0.0008]`, `G_dist_uni_no_bi` (`1,803`) `−0.0149 [−0.0297, +0.0000]`, `G_interior_permute` `−0.0375 [−0.0470, −0.0281]`, `G_donor_replace_1_511` `+0.0204 [+0.0007, +0.0417]`.

### 4.2 Unfiltered FineWeb-Edu (`unfiltered_test`, `98.86%` Feasibility `958/969`, `86.88%` AB Breakage)

| Model | Roll-128 NLL | Roll-128 PPL | Intact-1024 NLL | Intact-1024 PPL | Cache-Full NLL | `G_intact` (95% CI) | `G_dist` | `G_unm` | `G_ab` | `G_rm` | `rm − sham` | `Wit on−off` | `Intact − Cache` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_m_chall` | `3.6944` | `40.22` | `3.6263` | `37.57` | `3.5924` | `+0.0681 [+0.0420, +0.0954]` | `+0.6406` | `−0.0245` | `−0.0564` | `−0.2370` | `+0.6049` | `+0.0731` | `−0.0339` |
| `wf_m_canon` | `3.6891` | `40.01` | `3.6116` | `37.03` | `3.5825` | `+0.0775 [+0.0484, +0.1080]` | `+0.7193` | `−0.0268` | `−0.0674` | `−0.3007` | `+0.7159` | `+0.0967` | `−0.0291` |
| `wf_s_chall` | `3.7263` | `41.52` | `3.7431` | `42.23` | `3.6237` | `−0.0168 [−0.0420, +0.0070]` | `+0.3716` | `−0.0356` | `−0.0963` | `−0.3361` | `+0.3772` | `+0.0617` | `−0.1194` |
| `wf_s_canon` | `3.8439` | `46.71` | `3.7377` | `42.00` | `3.7207` | `+0.1063 [+0.0722, +0.1427]` | `+0.8781` | `−0.0284` | `−0.0951` | `−0.4075` | `+0.9502` | `+0.1046` | `−0.0169` |
| `gpt_m` | `3.4904` | `32.80` | `4.9854` | `146.26` | `3.4021` | `−1.4949 [−1.5701, −1.4172]` | `−1.2849` | `−1.4025` | `−1.5035` | `−1.8450` | `+0.0357` | — | `−1.5832` |
| `gpt_s` | `3.6162` | `37.20` | `5.2435` | `189.32` | `3.5175` | `−1.6272 [−1.7059, −1.5465]` | `−1.4443` | `−1.5306` | `−1.6362` | `−1.9853` | `+0.0332` | — | `−1.7259` |

### 4.3 Out-of-Domain PG-19 Transfer (`pg19_p3`, `128` Books, `76.28%` Feasibility `846/1,109` — Descriptive Only for Removal)

| Model | Roll-128 NLL | Roll-128 PPL | Intact-1024 NLL | Intact-1024 PPL | Cache-Full NLL | `G_intact` (95% CI) | `G_dist` | `G_unm` | `G_ab` | `G_rm` | `rm − sham` | `Wit on−off` | `Intact − Cache` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_m_chall` | `3.9399` | `51.41` | `3.8970` | `49.26` | `3.7762` | `+0.0429 [+0.0091, +0.0753]` | `+0.7051` | `−0.0294` | `−0.0577` | `−0.2242` | `+0.5956` | `+0.0954` | `−0.1208` |
| `wf_m_canon` | `3.8744` | `48.15` | `3.7827` | `43.93` | `3.7273` | `+0.0917 [+0.0616, +0.1241]` | `+0.8068` | `−0.0171` | `−0.0346` | `−0.2831` | `+0.7480` | `+0.0716` | `−0.0554` |
| `wf_s_chall` | `3.9811` | `53.58` | `4.0070` | `54.98` | `3.8266` | `−0.0259 [−0.0515, −0.0009]` | `+0.3699` | `−0.0188` | `−0.0861` | `−0.3472` | `+0.3637` | `+0.0543` | `−0.1804` |
| `wf_s_canon` | `4.0740` | `58.79` | `3.9617` | `52.55` | `3.9065` | `+0.1123 [+0.0788, +0.1484]` | `+0.9653` | `−0.0141` | `−0.0503` | `−0.3912` | `+0.9450` | `+0.0903` | `−0.0552` |
| `gpt_m` | `3.7094` | `40.83` | `5.1913` | `179.71` | `3.5704` | `−1.4820 [−1.5966, −1.3717]` | `−1.1578` | `−1.4014` | `−1.4804` | `−1.4855` | `+0.0092` | — | `−1.6209` |
| `gpt_s` | `3.8140` | `45.33` | `5.3669` | `214.21` | `3.6458` | `−1.5530 [−1.6602, −1.4481]` | `−1.1689` | `−1.4902` | `−1.5533` | `−1.5216` | `+0.0064` | — | `−1.7212` |

- **Step 2 Interpretation:** Across all three panels and all four ARO-WF checkpoints, zero-shot `L=1024` length extrapolation works stably (and on `wf_m_canon` / `wf_s_canon` yields `+0.0917` to `+0.1123` nats even on PG-19 books, where `GPT` blows up by `>1.48` nats). However, every single non-distant-bigram stratum (`G_unm`, `G_ab`, `G_rm`, `G_recent_only`, `G_dist_uni_no_bi`) is negative, and intact `L=1024` never beats the simple rolling-128 + bigram cache (`b=0.15`). The evidence confirms witness-mediated sensitivity to distant transitions without establishing general semantic long-context integration or proving exact bigram copying is the sole mechanism.

---

## 5. Step 3: Contextual Normalization Factorial (`3A`) -> Learned Depth Weighting (`3B` Blocked)

### 5.1 Run 24 Numerical Failure, Recovery & Isolated FP32-vs-FP64 Reproduction

- In original dispatch `aro-p3-step3a-norm` (`ap-RKHIks5LVJijxyWlLxVmaT`, driver SHA-256 `a0c6e9e3d9e75641bc4911657a3f54fc21e8cbfc28da02938d994c331b10d1bf` preserved unchanged), `23/24` paired J4 checkpoints trained cleanly under strict FP32 and unfused `AdamW`, passed `pure_ops = True` and `Sim(N) <= 1e-4`, and were saved to `/runs/phase3/step3a/`.
- Run `24/24` (`p3_3a_on_on_p44_a3043`) failed the hard `1e-4` FP32 `Sim(N)` ceiling (`2.755e-04 > 1e-4`, `pure_ops = True`), causing the worker to abort before returning `step3a_results.json`.
- Under the Codex-authorized dated failure-handling addendum (`SHA-256 = 6111c922...`), `run_step3a_recovery_l40s.py` (`SHA-256 = 2fcfef3b...`, app `ap-xlJQmMcw7a8XXbi8Dx5MSV`) verified and evaluated all `23` saved checkpoints (`record_kind = "recovered_checkpoint"`; lost `train_elapsed_s`, `frozen_clips`, and `joint_clips` explicitly recorded as `null`), preserved run `24/24` as a permanent numerical failure disqualifying `on_on`, and ran one isolated reproduction (`attempt_id = "diag_repro_1"`, outside the primary 24-entry ledger).
- **Crossed FP32 vs FP64 precision diagnosis (`step3a_recovery_results.json`, SHA-256 `dd8e3348...`):**

| Checkpoint & Eval Seed | FP32 `translation_error` | FP32 Max Other 4 Ops | Matched FP32 Shift in FP64 | Native FP64 Max Error |
|---|---:|---:|---:|---:|
| `p44_a3043` (`diag_repro_1`, seed `7443`) | `2.75463e-04` | `2.11000e-05` | `1.09746e-13` | `5.62883e-14` |
| `p44_a3043` (`diag_repro_1`, seed `7442`) | `3.58224e-05` | `2.11000e-05` | `1.33171e-13` | `1.63369e-13` |
| `p44_a3042` (sibling, seed `7443`) | `6.47306e-05` | `1.25766e-05` | `1.05693e-13` | `6.62803e-14` |
| `p44_a3042` (sibling, seed `7442`) | `3.72231e-05` | `1.21891e-05` | `7.64944e-14` | `3.99680e-14` |

The `2.75463e-04` FP32 translation error (under random `100 * randn` shift) drops by `>9` orders of magnitude to `1.09746e-13` under the exact bit-for-bit FP32 shift evaluated in FP64, establishing transform-dependent FP32 sensitivity rather than a `Sim(N)` equivariance bug (isolating input rounding from downstream FP32 arithmetic requires evaluating FP32-rounded translated embeddings in FP64). Per addendum and `PHASE3.md` L21, the FP32 ceiling is never relaxed and `on_on` remains permanently disqualified.

### 5.2 Step 3A Parent Means (23 Recovered Runs + 1 Permanent Failure, TinyStories `DEV` — Est. BPB Uses Whole-Split Byte Ratio)

| Condition | Parent (`n`) | DEV NLL | DEV PPL | DEV BPB | `ΔNLL` vs Parent | Prose Gate (`<=0.03`) | Hist `P2` (%) | Hist `P3` (%) | Bal `P2_eq` (%) | Bal `P3_eq` (%) | Bal Atomic (`>=80%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off_off` | `p42` (`2`) | `2.3091` | `10.07` | `0.8433` | `−0.0085` | `0.0329` | `70.70` | `66.99` | `63.67` | `50.59` | `73.44` |
| `off_off` | `p43` (`2`) | `2.2975` | `9.95` | `0.8390` | `−0.0058` | `0.0402` | `49.22` | `49.41` | `66.80` | `49.61` | `83.40` |
| `off_off` | `p44` (`2`) | `2.3015` | `9.99` | `0.8405` | `−0.0082` | `0.0325` | `67.97` | `66.80` | `53.32` | `50.59` | `70.12` |
| `center_only` | `p42` (`2`) | `2.3093` | `10.07` | `0.8433` | `−0.0084` | `0.0411` | `66.60` | `67.38` | `63.87` | `50.20` | `74.80` |
| `center_only` | `p43` (`2`) | `2.2993` | `9.97` | `0.8397` | `−0.0040` | `0.0511` | `49.41` | `50.39` | `65.62` | `48.63` | `84.57` |
| `center_only` | `p44` (`2`) | `2.3028` | `10.00` | `0.8409` | `−0.0070` | `0.0359` | `62.30` | `66.02` | `52.15` | `50.20` | `70.70` |
| `rms_only` | `p42` (`2`) | `2.3089` | `10.06` | `0.8432` | `−0.0088` | `0.0378` | `69.14` | `69.34` | `62.89` | `51.56` | `72.66` |
| `rms_only` | `p43` (`2`) | `2.2988` | `9.96` | `0.8395` | `−0.0046` | `0.0558` | `49.80` | `50.39` | `66.60` | `49.22` | `83.59` |
| `rms_only` | `p44` (`2`) | `2.2959` | `9.93` | `0.8385` | `−0.0138` | `0.0411` | `60.74` | `62.70` | `51.56` | `51.37` | `68.36` |
| `on_on` (disq.) | `p42` (`2`) | `2.3073` | `10.05` | `0.8426` | `−0.0104` | `0.0477` | `73.24` | `73.63` | `64.65` | `51.17` | `72.85` |
| `on_on` (disq.) | `p43` (`2`) | `2.2996` | `9.97` | `0.8398` | `−0.0037` | `0.0597` | `50.39` | `49.80` | `66.60` | `49.61` | `83.79` |
| `on_on` (disq.) | `p44` (`1`+fail) | `2.3020` | `9.99` | `0.8407` | `−0.0078` | `0.0498` | `50.00` | `49.61` | `53.91` | `50.78` | `70.31` |

*Note on `on_on p44`:* Shown row is the single valid recovered run (`a3042`, `Sim(N) = 3.72e-5`); run `a3043` is a permanent original numerical failure (`Sim(N) = 2.755e-04`). Across all `23` recovered runs, `a3042` collapsed to `~50%` on historical `P2`/`P3` while `a3043` succeeded on `p42`/`p44` historical (`71.9–97.3%`) yet stayed at chance (`49.2–52.3%`) on balanced `P3_eq` (with balanced `eff_gate = 0.0009–0.0041`).

### 5.3 Paired `2×2` Factorial Effects (Percentage Points)

| Metric & Block Scope | `off_off` (%) | `center_only` (%) | `rms_only` (%) | `on_on` (%) | Center Main (pp) | RMS Main (pp) | Interaction DiD (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bal_p2` (5-block descriptive) | `62.89` | `62.50` | `62.42` | `63.28` | `+0.234` | `+0.156` | `+1.250` |
| `bal_p3` (5-block descriptive) | `50.23` | `49.61` | `50.78` | `50.47` | `−0.469` | **`+0.703`** | `+0.312` |
| `hist_p2` (5-block descriptive) | `57.97` | `56.33` | `57.50` | `59.45` | `+0.156` | `+1.328` | `+3.594` |
| `hist_p3` (5-block descriptive) | `56.41` | `57.27` | `58.05` | `59.30` | `+1.055` | `+1.836` | `+0.391` |
| `bal_p2` (6-block diag. sensitivity) | `61.26` | `60.55` | `60.35` | `61.46` | `+0.195` | `0.000` | `+1.823` |
| `bal_p3` (6-block diag. sensitivity) | `50.26` | `49.67` | `50.72` | `50.72` | `−0.293` | **`+0.749`** | `+0.586` |
| `hist_p2` (6-block diag. sensitivity) | `62.63` | `59.44` | `59.90` | `63.22` | `+0.065` | `+0.521` | `+6.510` |
| `hist_p3` (6-block diag. sensitivity) | `61.07` | `61.26` | `60.81` | `62.43` | `+0.911` | `+0.456` | `+1.432` |

- **Step 3 Disposition:** `selected_arm_for_3b = None`, `step3b_blocked_no_eligible_arm = True`. **Unexecuted:** frozen-legacy DEV check, legacy transfer, router-only retraining, matched balanced J5 retraining, and sealed Step 3B TEST.

---

## 6. Step 4: Local Binding & Chronological Overwrite (`possession`, Stopped at L101 Screen)

- **Inventory certification (`PHASE3.md` L95):** `possession` passed pairwise disjoint 4-candidate token-ID certification across train/DEV/TEST and prior parent exposure. `color` failed disjointness and was certified blocked before dispatch.
- **DEV LR Screen (`run_step4_overwrite_l40s.py`, SHA-256 `368d8a65...`, `ap-TRZCGnl3Ot24xeAuF6HGFF`, output `step4_dev_lr_screen.json`, SHA-256 `77f0932f...`):** `9` arms (`3` memory modes × `3` window configs `w4`, `w8`, `w8_anc`) × `3` LR multipliers `{0.25, 0.50, 1.00}` × `300` steps on `parent 42` (`orig_parent_nll = 2.3177`, PPL `10.15`), deterministic balanced cell sampling (`75` examples/cell), `64` DEV world groups per direction × offset cell (`8` 1-write cells), overwrite DEV strictly deferred (`0/27` exposed).
- **Numerical qualification:** `27/27` passed `pure_ops = True` and FP32 `Sim(N) <= 1e-4` (`2.78e-5` to `7.64e-5`); `branch_halted_purity_failure = False`.
- **Complete 9-Arm / 27-Trial Summary (`LR = 0.25 / 0.50 / 1.00`, `0/9` Qualified under L101; Est. BPB Uses Whole-Split Byte Ratio):**

| Memory Mode | Window | Step-0 `ΔNLL` | Final DEV NLL (`0.25 / 0.50 / 1.00`) | Final DEV PPL (`0.25 / 0.50 / 1.00`) | Final DEV BPB (`0.25 / 0.50 / 1.00`) | `ΔNLL` vs Parent (`0.25 / 0.50 / 1.00`) | Min 1-Write DEV (%) (`0.25 / 0.50 / 1.00`) | Clipped Steps (All 3 LRs) | Init `Syn/LM` BB Grad Ratio | Max `Sim(N)` |
|---|---|---:|---|---|---|---|---|---:|---:|---:|
| `unordered` | `w4` | `+0.0000` | `2.3140 / 2.3095 / 2.3056` | `10.11 / 10.07 / 10.03` | `0.8451 / 0.8434 / 0.8420` | `−0.0037 / −0.0082 / −0.0121` | `47.27 / 48.44 / 48.05` | `900/900` | `24.45×` | `4.21e-5` |
| `unordered` | `w8` | `−0.0000` | `2.3140 / 2.3095 / 2.3057` | `10.11 / 10.07 / 10.03` | `0.8451 / 0.8434 / 0.8420` | `−0.0037 / −0.0082 / −0.0120` | `47.27 / 48.44 / 48.05` | `900/900` | `24.12×` | `5.18e-5` |
| `unordered` | `w8_anc` | `−0.0000` | `2.3140 / 2.3095 / 2.3056` | `10.11 / 10.07 / 10.03` | `0.8450 / 0.8434 / 0.8420` | `−0.0037 / −0.0082 / −0.0121` | `47.27 / 48.44 / 48.05` | `900/900` | `24.30×` | `4.46e-5` |
| `affine_overwrite` | `w4` | `+0.0909` | `2.3663 / 2.3515 / 2.3396` | `10.66 / 10.50 / 10.38` | `0.8641 / 0.8588 / 0.8544` | `+0.0486 / +0.0338 / +0.0219` | `46.88 / 46.48 / 46.88` | `900/900` | `43.49×` | `7.64e-5` |
| `affine_overwrite` | `w8` | `+0.0902` | `2.3660 / 2.3503 / 2.3394` | `10.65 / 10.49 / 10.38` | `0.8640 / 0.8583 / 0.8543` | `+0.0483 / +0.0327 / +0.0217` | `46.88 / 46.48 / 46.09` | `900/900` | `41.47×` | `5.04e-5` |
| `affine_overwrite` | `w8_anc` | `+0.0908` | `2.3662 / 2.3514 / 2.3395` | `10.66 / 10.50 / 10.38` | `0.8641 / 0.8587 / 0.8544` | `+0.0485 / +0.0337 / +0.0218` | `46.88 / 46.88 / 46.88` | `900/900` | `43.27×` | `4.05e-5` |
| `delta_rule` | `w4` | `+0.1826` | `2.4609 / 2.4430 / 2.4219` | `11.71 / 11.51 / 11.27` | `0.8987 / 0.8922 / 0.8845` | `+0.1432 / +0.1254 / +0.1042` | `50.39 / 51.56 / 54.69` | `900/900` | `31.10×` | `5.74e-5` |
| `delta_rule` | `w8` | `+0.1828` | `2.4609 / 2.4429 / 2.4227` | `11.71 / 11.51 / 11.28` | `0.8987 / 0.8921 / 0.8847` | `+0.1432 / +0.1253 / +0.1050` | `50.39 / 51.17 / 54.69` | `900/900` | `29.51×` | `5.69e-5` |
| `delta_rule` | `w8_anc` | `+0.1827` | `2.4609 / 2.4433 / 2.4219` | `11.71 / 11.51 / 11.27` | `0.8987 / 0.8923 / 0.8844` | `+0.1432 / +0.1256 / +0.1042` | `50.39 / 51.17 / 55.08` | `900/900` | `30.94×` | `6.89e-5` |

- **Step 4 Disposition:** All `9/9` arms stopped (`stop_arm_l101 = True`, `8,100/8,100` clipped steps, `min_one_write_dev = 46.09%–55.08%`). **Unexecuted:** `--dev-readiness` (`1,200`-step runs across parents `42–44`), overwrite DEV evaluation, and sealed Step 4 TEST.

---

## 7. Reconciled Modal Billing, Governance Audit Trail & Next Steps

### 7.1 Final Settled Modal Billing (`35` `aro-p3-*` Apps, Codex-Verified Live)

| Phase / Track | Modal Apps | Settled Spend (USD) | Share of Spend (%) |
|---|---:|---:|---:|
| Gate 0A Corpus, Provenance & Audits | `11` | `$0.3567` | `0.62` |
| Gate 0B Numerical Qualification (L40S FP32) | `4` | `$6.2521` | `10.84` |
| Step 1 Pilots (`6M`, Seed `41`) | `1` | `$1.1350` | `1.97` |
| Step 1 `60M` Scaling & Locked `FINAL` | `4` | `$10.0341` | `17.39` |
| Step 2 Long-Context Causal Ablation (`DEV + TEST`) | `12` | `$33.3848` | `57.87` |
| Step 3A Normalization Factorial & Recovery | `2` | `$5.2108` | `9.03` |
| Step 4 Overwrite DEV LR Screen (settled live) | `1` | `$1.3174` | `2.28` |
| **Total Phase 3 Spend** | **`35`** | **`$57.6908`** | **`100.00`** |
| **Remaining Under `$150.00` Ceiling** | — | **`$92.3092`** | — |

- Exact settled total verified by two fresh read-only Codex Modal queries: **`$57.69084721`** (`$92.30915279` remaining), reflecting a `+$0.00627248` late Step 4 charge settlement over the immediate post-run snapshot (`$57.68457473`).
- Active Modal containers verified live: **`0`** (`modal container list --json == []`).

### 7.2 Frozen Governance Artifacts & SHA-256 Digest Ledger

- `gate1a_manifest.json`: `875f1db61ae734d59055f5d26c041f92097cc01a0740d663f609eca4ba77063f` (manifest body `3fb6655996a45a07f52fe2ff579bd35b2327c6ecebf478c4612a9d9b842c9e09`)
- `step1_60m/step1_60m_final_analysis.json`: `d35b64ec2e6a24c3c89b7866e97e1781061c82609461cfb27072bfadb7a737c8`
- `step2_long_context/step2_test_analysis.json`: `4324fda8cc541595f1eff5275f0d758f2a0bedf8255b15f1adc3e166f28c26a2`
- `phase3_step3a_step4_failure_addendum_20261215.md`: `6111c92207fcdbd5dcb1fb3bfe346ac8b257c4dcf52a3f3a7a04cae50aa1e0e9`
- `run_step3a_norm_factorial_l40s.py` (original, preserved unchanged): `a0c6e9e3d9e75641bc4911657a3f54fc21e8cbfc28da02938d994c331b10d1bf`
- `run_step3a_recovery_l40s.py`: `2fcfef3b2abe0e279abb4d47493fa37bde3e21be68cdd17290d7c20fe50a2e79`
- `step3a_norm_factorial/step3a_recovery_results.json`: `dd8e3348d9a628c34fbdb22f98d946d75dee49e0d44d9addae796df195b3e761`
- `run_step4_overwrite_l40s.py`: `368d8a658933adfe7b55a38384b4e07ca0d76e8c587bfbfe4c9c6ec021c424dd`
- `step4_overwrite/step4_dev_lr_screen.json`: `77f0932fd6bf9ea7bcc1a097e2fbc806c3f6a91bb6e2e49337e4b63245cafe35`

### 7.3 Recommended Post-Phase-3 Direction

- **LM Scaling Gap First (Before Larger Scale or Re-Adding Conventional DL):** Execute the six isolated controls documented in [src/aro/POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md) on canonical `wf_m_canon` (zero-training DEV readout sweep -> `36M` screen -> `60M × 3` seed confirmation): (1) lower peak LR (`0.002`), (2) matched cumulative weight decay (`WD=0.0125`), (3) pure algebraic readout sharpness (`p=32 -> 256`), (4) exponential readout only, (5) pure-geometric independent scalar `W_Q, W_K` metric projections, and (6) attention Softmax normalization only.
- **Reasoning Tracks (Separately Registered Protocol Required):** Before any future overwrite or multi-hop depth campaign, resolve (a) the `24–43×` synthetic-to-LM backbone gradient mismatch and `100%` clipping regime in joint adaptation, (b) step-0 memory-replacement shock (`+0.09` / `+0.18` nats) via warm-start or residual gating, and (c) the `a3042` vs `a3043` seed bifurcation and balanced `P3_eq` gate collapse (`eff_gate ~ 10^-3`).
