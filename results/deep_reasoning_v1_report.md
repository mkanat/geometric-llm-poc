# ARO Deep Reasoning Evaluation v1 — Phases 1–3 Complete Report

Strictly read-only evaluation (zero architecture changes, zero training, zero weight updates; parameter checksum invariance verified on all 10 checkpoints). Full raw JSON archived at `/tmp/aro_deep_eval/deep_reasoning_v1_results.json`.

- **Code quality gates (at commit time):** `ruff` 0 errors (including `--no-force-exclude` on `src/aro/data/deep_reasoning*.py` and `babi_eval.py`, zero `# noqa`), `basedpyright` 0 errors/warnings/notes (zero `# type: ignore`), `pytest --cov=aro --cov-branch` = **100.00%** (`6,672/6,672` stmts, `984/984` branches, 113 tests), Lean 4 `lake build` = **6,676/6,676** jobs.
- **Disjoint lexical certification:** All 72 test-pool words are strictly disjoint from Step 2/3 training manifests and well-represented in `train.bin` (min frequency = `225`, median = `730`, zero OOV). Color adjectives overlap Step 3 training and are flagged accordingly. TinyStories backgrounds use odd documents of `val.bin` (held out from training, with prior LM eval exposure).
- **Step 2 reproducibility audit (`H=0`):** All three frozen Step 2 pilots (`pilot_v4_s42/43/44`) agree **bit-for-bit (`max_margin_delta = 0.00e+00`)** on identical serialized prompts when the recursive branch is disabled.
- **Runtime & memory (CPU FP32):** Phase 1–2 = `2,264s`, Phase 3 (including all 3,000 official bAbI QA1–QA3 test examples) = `3,000s`, peak RSS = `2.44 GB`.

---

## 1. Headline Model Comparison (`N=128` world groups / 512 questions per primary cell)

Every non-recursive baseline (GPT, ARO v0.4, ARO-Pure, and both Flat Witness controls) scores at pure **~50% binary chance** across all counterbalanced families (`A`, `B`, `C`, `D`, `E`, `F`).

| Checkpoint | `A_id` (seen) | `A_lex` (disj. ent) | `A_tmpl` (held-out) | `E_d0` | `E_flat2` | `E_pp1` | `E_d1` | `E_d2` | `E_d3` (ep) | `E_d4` (ep) | `B_256p10` | `B_1024` (ep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt_lm` (`max=128`) | 50.8% | 49.6% | 50.0% | 50.8% | 50.0% | 49.8% | 50.2% | 50.4% | 48.8% | 49.6% | 50.0% | 50.0% |
| `aro_v4` (`max=128`) | 50.2% | 50.0% | 50.0% | 50.4% | 50.0% | 49.6% | 49.0% | 51.0% | — | — | — | — |
| `aro_pure` (`max=256`) | 50.0% | 49.2% | 50.0% | 50.2% | 50.0% | 50.0% | 50.0% | 50.0% | — | — | — | — |
| `aro_pure_witness` (Flat) | 52.1% | 52.9% | 50.0% | 51.6% | 50.4% | 49.8% | 52.0% | 50.8% | 50.0% | 50.4% | 50.4% | 50.0% |
| `flat_joint_ctrl_s42` | 48.2% | 49.4% | 50.0% | 49.8% | 50.2% | 49.4% | 50.6% | 51.2% | 51.2% | 51.6% | 50.0% | 50.0% |
| `pilot_v4_s42` (frozen Flat) | 100.0% | 99.4% | 52.5% *(ep 93.8%)* | 99.8% | 91.6% | 74.8% | 68.4% | 63.7% | — | — | — | — |
| `pilot_v4_s43` (frozen Flat) | 100.0% | 93.6% | 54.5% *(ep 91.4%)* | 94.5% | 90.0% | 72.3% | 59.8% | 64.8% | — | — | — | — |
| `pilot_v4_s44` (frozen Flat) | 100.0% | 98.2% | 59.0% *(ep 88.3%)* | 99.4% | 89.5% | 72.3% | 60.0% | 54.3% | — | — | — | — |
| **`coexist_joint_s42`** | 91.2% | **96.9%** | 61.3% *(ep 57.8%)* | **97.5%** | **93.4%** | **73.6%** | **73.4%** | **65.0%** | 61.3% *(71.9%)* | 58.6% *(68.0%)* | 61.3% | 53.1% *(66%)* |
| **`coexist_joint_s43`** | **100.0%** | 88.9% | **87.5%** *(ep 98.2%)* | 93.4% | 88.1% | 67.6% | 63.1% | 61.9% | **68.0%** *(82.4%)* | **62.1%** *(80.5%)* | **61.7%** | **57.8%** *(66%)* |

---

## 2. Primary Discovery: Zero-Shot Multi-Hop Compositional Diagonal Emergence (`C_p1/2/3_tmpl`)

Despite **never being trained on multi-hop joins (`P >= 2`), never trained on `H > 1`, and never seeing the held-out templates or disjoint test entities**, `coexist_joint_s43` (and at `P=2`, `coexist_joint_s42`) exhibits sharp diagonal emergence when inference hops `H` match path depth `P` (`N = 128` world groups = 512 questions per cell):

| Suite (`template_transfer`, disjoint test entities) | `H=0` | `H=1` (trained) | **`H=2`** | **`H=3`** | `H=4` |
|---|---:|---:|---:|---:|---:|
| **`coexist_joint_s43` — `C_p1_tmpl` (`P=1`)** | 49.8% | **88.9%** (`all4=61.7%`) | 48.6% | 38.1% | 57.0% |
| **`coexist_joint_s43` — `C_p2_tmpl` (`P=2`)** | 50.0% | 48.2% (`all4=2.3%`) | **94.9%** (**`all4=84.4%`**) | 46.5% | 64.6% |
| **`coexist_joint_s43` — `C_p3_tmpl` (`P=3`, intermed. CF)** | 49.8% | 50.0% (`all4=0.0%`) | 48.8% (`all4=0.0%`) | **74.6%** (**`all4=28.1%`**) | 51.2% |
| `coexist_joint_s42` — `C_p2_tmpl` (`P=2`) | 50.2% | 48.0% (`all4=0.0%`) | **80.3%** (`all4=43.0%`, `ep=85.2%`) | 66.8% | 52.0% |
| `coexist_joint_s42` — `C_p3_tmpl` (`P=3`) | 50.0% | 50.0% | 48.8% | 51.8% | 51.8% |

### Construction Round Dependence (`T=1,2,3,4` & `recFalse`) Along the Diagonal (`coexist_joint_s43`)

| Cell | `T=1` | `T=2` | **`T=3, recTrue`** | `T=3, recFalse` | `T=4` | `R_d` [95% CI] | `C_d` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C_p1_tmpl @ H=1` | 49.6% | 88.5% | **88.9%** | 49.6% | 78.5% | `+39.3%` [`+36.1, +42.4`] | `+39.3%` |
| `C_p2_tmpl @ H=2` | 50.4% | 70.5% | **94.9%** (`all4=84.4%`) | 49.6% | 92.6% | **`+45.3%`** [`+43.0, +47.5`] | **`+44.5%`** |
| `C_p3_tmpl @ H=3` | 49.6% | 52.5% | **74.6%** (`all4=28.1%`) | 49.8% | 72.3% | **`+24.8%`** [`+21.5, +28.1`] | **`+25.0%`** |

- **`P1@H1 -> P2@H2` passes ALL preregistered Codex gates on `coexist_joint_s43`:**
  - Atomic competence (`C_p1_tmpl`): `88.9% >= 80%` (**PASS**)
  - Construction dependence (`R_deep`, `C_deep`): `+45.3%`, `+44.5%` >= `10%`, 95% CI strictly positive (**PASS**)
  - Positive depth interaction (`Delta_depth = R_deep - R_shallow`): **`+6.1%` (`95% CI: [+2.1%, +10.0%]`)** (**PASS**)
  - Round-3 marginal gain grows with join depth: `P=1` gains `+0.4 pp` (`T2 -> T3`), `P=2` gains `+24.4 pp`, `P=3` gains `+22.1 pp`.
- **Why `C_p2/3_lex` stayed at ~50% while `C_p2/3_tmpl` hit 94.9% / 74.6%:** In `tmpl`, all 3 edges (`"The coin belonged to Mary"`, `"Inside the case sat the coin"`, `"Everyone noticed a brown case"`) orient right-to-left (matching the model's `inv` witness direction on `"It was"`), whereas `lex` (`"Mary carried the coin"`, `"The coin was brown"`) orients left-to-right (`fwd`), and the untrained `"It was"` query defaulted to `inv`.

---

## 3. Intermediate-Edge Causal Donor Swaps vs Negative Controls

### 3A. 3-Hop Compositional Join `C_p3_tmpl @ H=3` (`coexist_joint_s43`, `n=64` groups, `ok=52/64`)
Swapping **ONLY** the intermediate edge (`"Inside the case sat the coin"`), leaving the first edge, terminal colors, and question untouched:

| Intervention | Round | `n` (`ok`) | Unconditional Flip | Conditional Flip (given correct) | Donor Margin Shift |
|---|---:|---:|---:|---:|---:|
| **`intermediate` edge (`all_points`)** | `r=0` | 64 (52) | **71.9%** | **65.4%** | **`+6.29`** |
| **`intermediate` edge (`all_points`)** | `r=2` | 64 (52) | **78.1%** | **73.1%** | **`+6.87`** |
| `irrelevant` clause control | `r=0` | 64 (52) | 18.8% | **1.9%** | `+0.13` |
| `irrelevant` clause control | `r=2` | 64 (52) | 18.8% | **1.9%** | `-0.05` |
| `self_swap` identity control | `r=0,2` | 64 (52) | 18.8% | **0.0%** | **`0.00`** |

### 3B. Recursive Syntax `E_d2_lex @ H=1` (`n=64` groups)
- `coexist_joint_s42` (`ok=36/64`): `supporting r=0` = **69.4% cond flip (`+3.64`)**, driven primarily by **`partner` (`55.6%`, `+2.42`)** over `referent` (`27.8%`, `+1.18`); `irrelevant` = **0.0% (`-0.37`)**; `self_swap` = **0.0% (`0.00`)**; `query` = **0.0% (`0.00`)**.
- `coexist_joint_s43` (`ok=32/64`): `supporting r=0` = **59.4% cond flip (`+2.88`)**, driven primarily by **`referent` (`59.4%`, `+2.33`)** over `partner` (`0.0%`, `+0.38`) — opposite role polarity from seed 42; `irrelevant` = **0.0% (`-0.04`)**; `self_swap` = **0.0% (`0.00`)**.
- *(Methodological note: `same_answer_donor` in 4-variation groups picks `e3`, which has the same final answer as `e0` via `swap_bit=1` + flipped query; swapping `e3`'s supporting clause injects the swapped fact for `e0`'s queried entity, so flipping is expected.)*

---

## 4. Recursive Syntax Depth Interaction (`E_d0 -> E_d1 -> E_d2`, fixed `H=1`, 10,000-resample 95% CIs)

| Checkpoint | Transition | Atomic | `R_shallow` [95% CI] | `R_deep` [95% CI] | `Delta_depth` [95% CI] | `C_deep` | Gates `(at, dep, d+)` |
|---|---|---:|---:|---:|---:|---:|---|
| `coexist_joint_s42` | `E_d0 -> E_d1` | 96.9% | `+34.8%` [`+30.7,+38.7`] | `+16.2%` [`+11.9,+20.5`] | `-18.6%` [`-24.2,-12.7`] | `+20.3%` | `(T, T, F)` |
| `coexist_joint_s42` | `E_d0 -> E_d2` | 96.9% | `+34.8%` [`+30.7,+38.7`] | `+11.9%` [`+8.4,+15.4`] | `-22.9%` [`-27.9,-17.4`] | `+13.1%` | `(T, T, F)` |
| `coexist_joint_s43` | `E_d0 -> E_d1` | 88.9% | `+38.9%` [`+35.0,+42.6`] | `+10.2%` [`+5.9,+14.5`] | `-28.7%` [`-34.4,-22.9`] | `+11.5%` | `(T, T, F)` |
| `coexist_joint_s43` | `E_d0 -> E_d2` | 88.9% | `+38.9%` [`+35.0,+42.6`] | `+11.7%` [`+8.2,+15.2`] | `-27.1%` [`-32.2,-21.9`] | `+11.3%` | `(T, T, F)` |
| `pilot_v4_s42` | `E_d0 -> E_d2` | 99.4% | `+5.3%` [`+3.1,+7.6`] | `+7.4%` [`+4.1,+10.7`] | `+2.1%` [`-1.8,+6.2`] | `+5.3%` | `(T, F, F)` |
| `pilot_v4_s43` | `E_d0 -> E_d2` | 93.6% | `+33.0%` [`+28.1,+37.5`] | `+14.5%` [`+10.5,+18.4`] | `-18.6%` [`-24.6,-12.5`] | `+14.1%` | `(T, T, F)` |
| `pilot_v4_s44` | `E_d0 -> E_d2` | 98.2% | `+33.4%` [`+29.1,+37.5`] | `+0.6%` [`-2.5,+3.7`] | `-32.8%` [`-37.9,-27.5`] | `+1.0%` | `(T, F, F)` |

- **Why `Delta_depth` is negative on syntax at fixed `H=1`:** (1) Even `D=0` relies on rounds 2–3 (`T=1` is ~51% vs `T=3` 93–98%), making `R_shallow` already huge (`+35–39%`); (2) all saved checkpoints have `recursive_use_addr_pointers=False`, so deep center embedding lacks explicit push/pop stack pointers; (3) write-gate shrinkage causes a massive endpoint-vs-final gap (`coexist_joint_s43` on `E_d3/E_d4`: **endpoint `82.4% / 80.5%`** vs final `68.0% / 62.1%`!).

---

## 5. Branch Controls, Gate Selectivity, Families B/D/F, and Official bAbI QA1–QA3

- **Branch controls (`coexist_joint_s42` / `s43`):**
  - Disabling Flat Witness (`witness_hops=0`) changes reasoning accuracy by **≤1.4 pp** (`96.9% -> 96.5%`, `88.9% -> 89.1%`).
  - Disabling Recursive Branch (`H=0`) collapses all tasks to **~50%**.
  - Disabling Contextual `L5` structural input (`recursive_use_contextual_struct=False`) collapses all tasks to **~50%**.
- **Gate selectivity:** On ordinary `val.bin` TinyStories prose, the recursive write gate stays shut (`eff_alpha = 0.0034` on `s42`, `0.0167` on `s43`, `0.0004–0.0116` on Step 2 pilots) vs `0.53–0.82` on answerable structured questions and `0.15–0.19` on unanswerable questions.
- **Family B (Long retrieval, TinyStories `val.bin` odd docs, `L=64..1024`):**
  - `coexist_joint_s43` stays flat from `L=64` (`63.3%`, `ep=71%`) to `L=512` (`60.9%`, `ep=67%`) and holds `57.8%` (`ep=66%`) at `L=1024` (4× trained context!), with `bnd_err = 0.0` tokens, while `recFalse` / `T=1` / `H=0` / Flat / GPT all sit at **50.0%**. Low write gate (`gate=0.18–0.24`) limits final accuracy vs endpoint.
- **Family D (Sequential state updates) & Family F (Distributed composition at `H=1`):** All models are at **~50% chance** (state updates & multi-relation joins were never in the Step 3 curriculum; Family F uses `lexical_transfer` left-to-right templates at `H=1`).
- **Official Zero-Shot Candidate-Ranked bAbI (`1,000` test examples per task, protocol `zero_shot_candidate_ranked_babi`):**

| Model | QA1 Full (`1-tok`) | QA2 Full (`1-tok`) | QA3 Full (`1-tok`) | QA1 `q_only` / `recency` |
|---|---:|---:|---:|---:|
| `gpt_lm` | 17.1% (20.2%) | 16.7% (19.9%) | 15.4% (18.5%) | 17.1% / 52.7% |
| `aro_pure_witness` | 21.7% (25.7%) | 20.3% (24.2%) | 17.5% (21.0%) | 14.9% / 52.7% |
| `flat_joint_ctrl_s42` | 23.0% (27.2%) | 20.1% (23.9%) | 18.2% (21.8%) | 15.4% / 52.7% |
| `coexist_joint_s42` | **31.6%** (**37.4%**) | **22.5%** (**26.8%**) | 15.2% (18.2%) | 14.8% / 52.7% |
| `coexist_joint_s43` | 27.3% (32.3%) | 20.8% (24.8%) | 15.0% (18.0%) | 14.1% / 52.7% |

*(At `H=0`, `coexist_joint_s42/43` QA1 drops to `26.5% / 25.5%`. Zero-shot QA2 `H=1/2/3` stays flat at ~34–35% on 200 examples because bAbI movement/possession syntax was never trained.)*

---

## 6. Codex Section 9 Decision Diagnosis & Recommended Next Training Experiment

Every failure mode mapped cleanly to Codex's Section 9 table:
1. **Multi-hop traversal already works geometrically zero-shot (`94.9%` at `P=2, H=2`; `74.6%` at `P=3, H=3`; `73.1%` intermediate-edge causal flip!)**, proving the Recursive Mediator's geometric pointer-chaining mechanism is genuine — **not** an artifact of short-context benchmarks.
2. **Four clear, cleanly diagnosed gaps to fix in the next training run (pure FP32, 3+ seeds, e.g. on Modal L4):**
   - **Multi-relation & bidirectional template curriculum** (fixes `C_p1/2/3_lex` direction mismatch and Family D state updates).
   - **Explicit multi-hop training (`H=1,2,3`) + adaptive halting / direction selection** (so the model chooses `H` and `fwd/inv` dynamically per hop rather than requiring manual `H=P` and matching edge direction).
   - **Write-gate calibration over distance & depth** (closes the `+11 to +18 pp` endpoint-vs-final gap seen on `A_tmpl`, `E_d3/d4`, and `B_L256..1024`).
   - **Enable `recursive_use_addr_pointers=True`** in a matched comparison for deep center-embedded syntax (`E_d1..d4`).
