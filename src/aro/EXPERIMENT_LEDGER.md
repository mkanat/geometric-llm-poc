# ARO Experiment & Architecture Decision Ledger

Canonical, compact record of every validated architectural/training gain, deferred or confounded past win, confirmed dead end, and running scaling frontier across Phases 1–3 and Stage B.

**Standing rule:** Read this file at the start of any ARO design/scaling session (and after context compaction), update it after every completed experimental stage, and **include its path in every Codex strategy/design prompt** so stateless reviews retain full multi-day institutional memory.

**Primary goal:** Optimize **scaling properties at larger scales** (data-scaling exponent $\alpha$, parameter-size slope `S -> M -> L+`, context-length scaling `L=128 -> 1,024+`, and equal-compute throughput), not just one-off fixed-size bumps.

**Scale-breakpoint screening rule (match test scale to the mechanism's breakpoint):** ARO mechanisms show real regime shifts at specific physical breakpoints, not smooth extrapolation from tiny runs:
- **Embedding/geometry saturation (`>= 18M–60M` tokens):** Higher spatial dimension (`N=64`) trails `N=8` at `6M` (`+0.013` NLL) and reverses sharply by `18M` (`-0.057` NLL) once tokens saturate the larger geometric space.
- **Optimization / WD half-life (`>= 36M` tokens) & sharpness/clipping onset (`>= 45M–60M` tokens):** `6M` pilots miss WD collapse completely (`LR=0.008` looked optimal at `6M` then collapsed to `0.38%` survival at `60M`), and `b2_qk_wd0125` had `0.22%` clipping through `36M` before crossing a late-training clipping breakpoint at `~45M` tokens (`step ~11,000`).
- **Parameter-size / depth regime (`S=5.9M` vs `M=15.3M` vs `L>=45M`; `3L -> 12L`):** Depth × bipolar synergy doubled by `12L`, `N=64` vs `N=8` behaved differently at `S` vs `M`, and `v0.4` gap recovery rose `58% -> 75%` from `60M -> 180M`.
- **Context-length regime (`L > 128` -> `512 / 1,024+`):** Witness collapse (`c5_sep_qk` on `2/3` seeds), backbone extrapolation, and RoPE failure only manifest past training context length.
- **Rule:** Never reject a mechanism below its relevant physical breakpoint; separate **structural dead ends** from **sub-breakpoint / single-regime negative screens**.

**User-mandated lean spend & baseline-reuse policy (2026-12-17 — binding across all future sessions and Codex reviews):**
1. **Run only what is needed to confirm real gains — 3-zone close-call seed rule:**
   - Screen new ideas on **1 seed (`s42`) first** at the relevant physical breakpoint (e.g., Large `46.2M` / `60M` tokens with `36M` + `60M` cooled endpoints to measure both endpoint NLL/BPB and `36M→60M` late slope; skip redundant `18M` cooldown forks during screening unless needed).
   - **Clear loss (`> +0.005` NLL worse, no slope or long-context upside):** Reject on 1 seed; spend `$0` more.
   - **Clear slam-dunk win (`<= -0.020` NLL better, healthy numerics, no slope or long-context regression):** Adopt on 1 seed and keep moving without spending 2 extra seeds immediately.
   - **Close call (roughly `-0.020` to `+0.005` NLL, mixed signals across NLL / slope / long-context / stability, or a tight head-to-head vs `OLMo 3`):** Run seeds `43–44` to separate real gains from seed noise (`±0.003–0.008` NLL).
   - **Major milestone checkpoint:** Confirm the combined finalist once across 3 seeds before a major jump (e.g., `74M` XL or an external/headline claim), rather than paying 3× on every intermediate step.
   - Skip formal multi-seed runtime certification suites (such as remaining `s45–48` reference-vs-fast equivalence trunks) unless the user explicitly requests production-default certification; our 36-GPU v2 parity suite (`872de45`, `100%` pass on exact backward, optimizer oracles, and active resumed parity) plus completed Medium `s45–48` fast runs already validate the hardened runtime for exploratory work.
2. **Do NOT retrain existing baselines except when explicitly asked by the user:**
   - Compare ourselves directly to our own persisted baselines (and archived `OLMo 3` baselines) on the exact same pinned evaluation panels (`DEV 2M`, `disjoint_128`, `r4_comp_succ`, `cache_dev`):
     - Archived decoupled `8×64` parent (`s42` / 3-seed mean): `M 60M = 3.45933 / 3.45953` NLL (`31.80` PPL / `1.41169` BPB; `36M s42 = 3.58316`), `L 60M = 3.36160 / 3.36307` NLL (`28.84 / 28.88` PPL / `1.37173 / 1.37233` BPB; `36M s42 = 3.49400`; committed `stable_18m.pt` snapshots already exist on Modal `aro-runs` for branching late-only interventions).
     - Archived unmodified `OLMo 3` (`s42` / 3-seed mean): `M 60M = 3.46668 / 3.47041` NLL (`32.03 / 32.15` PPL / `1.41461 / 1.41613` BPB; `36M s42 = 3.60665`), `L 60M = 3.34303 / 3.34446` NLL (`28.30 / 28.35` PPL / `1.36416 / 1.36474` BPB; `36M s42 = 3.49235`).
   - **NEVER train any new `OLMo 3` run (even at a brand-new model size or token budget) or retrain any existing baseline unless the user explicitly tells you to.**
3. **Mandatory Codex gate before every step and before any run after fixes:** Always have Codex review both the step design AND any code/runner/harness fixes before starting any GPU run, and follow its binding instructions.
4. **Preserve honesty and operational hygiene:** Label 1-seed screens explicitly as exploratory screens (promote only after 3-seed confirmation), verify basic purity/health on every run, and enforce zero lingering Modal containers.

---

## 1. Active Validated Gains (Never Drop Without an Explicit Negative Ablation)

1. **Dual-stream pure-geometric `ARO-WF`** *(Phase 1 — [aro_scaling_phase1_report.md](../../results/aro_scaling_phase1_report.md))*: Compact geometric channels (`C × N`) paired with a `Sim(N)`-invariant scalar stream (`scalar_dim`), emergent spatial frame, bipolar directional role frames, linear time ruler, and algebraic kernels (`1 / (1 + d²)`, zero pure-forward transcendentals). Runs `2.81×` faster than bare `ARO-WB` at matched quality while keeping embeddings compact as body size grows.
2. **Flat geometric witness memory** *(Phases 1–2)*: Drives zero-shot `L=128 -> 1,024` long-context improvement (`-0.085` NLL on Baseline while RoPE `GPT-M` collapses `+1.615` NLL) and `+30–40 pp` relational binding over matched `GPT`.
3. **Corpus-matched lossless byte BPE (`V=4,096`) + exact target-byte BPB** *(Phase 3 — [aro_scaling_phase3_report.md](../../results/aro_scaling_phase3_report.md))*: Eliminates tokenizer mismatch on FineWeb-Edu (`3.50–3.54` bytes/token) and scores exact document-level UTF-8 bytes.
4. **Separate scalar Q/K metric projections (`scalar_separate_qk=True`)** *(Stage B 60M + Step 2 DEV — exploratory control)*: Eliminates symmetric-metric self-attention collapse (`self_attn` `51.1% -> 14.4%`), unlocks genuine **backbone-only** long-context scaling (`-0.0265` NLL from `L=128 -> 1,024` with witness OFF), and improves 60M DEV 2M by `-0.0925` NLL vs Baseline. *(Critical caveats under `WD=0.05`: NLL gain per token doubling dropped to `0.1576` vs Baseline `0.1837`; `2/3` seeds (`s43, s44`) drove the flat witness into functional near-dormancy (`eff_gate = 0.0029 / 0.0028`, `delta_wit_1024 = -0.0001`); `41` severe warnings; equal-compute confirmation intentionally left incomplete.)*
5. **Matched lower weight decay (`WD=0.0125` at `LR=0.004`) paired with Separate Q/K (`b2_qk_wd0125`) — Codex-Verified Pure-Geometric `WF-M` Baseline at 60M Tokens (2026-12-16)** *(Stage B 60M + Step 2 DEV + Fresh Locked Verification `stage_b_verify_v2` PASS)*:
   - *Confirmatory fresh locked verification (`stage_b_verify_v2`, 43/43 jobs, `$23.22` reconciled = `$3.47` A / `$19.75` B, `$0.00` outstanding; Codex confirmatory PASS in `stage_b_verify_v2_final_codex_review.md`):*
     - **Fresh 2M LM panel (`1,398` unseen docs, `2,000,000` targets, `6,912,670` UTF-8 bytes):** Replicated DEV 2M to `0.00014` nats — **`-0.13972` NLL (`[-0.14248, -0.13705]`; seeds `-0.13973`, `-0.14521`, `-0.13422`) / `-0.05832` BPB (`[-0.05977, -0.05697]`) / `-5.52` PPL (`36.82` vs `42.34`)** vs Baseline, passing **every primary gate including strong recovery (`<= -0.100`)**. Survived equal-compute BPB at `1,114.47 s` under both 6-curve log-time interpolation (**`-0.05633 [-0.05776, -0.05501]`**) and direct fork substitution (**`-0.05655 [-0.05808, -0.05517]`**, `0.704%` time deviation).
     - **Verified matched-panel fixed-token `GPT-M` gap closure (`69.15%`):** On the identical fresh 2M panel at `60M`, `GPT-M` scored `3.5438` NLL (`34.60` PPL / `1.4792` BPB), Baseline trailed by `+0.20205` NLL (`[+0.19841, +0.20570]`), and `b2_qk_wd0125` narrowed the gap to **`+0.06233` NLL (`[+0.06008, +0.06451]`) / `+0.02602` BPB (`[+0.02511, +0.02690]`)** (`69.15%` recovery). *(Caveats: `36M->60M` slope gain over Baseline is only `+0.00323` NLL/doubling [`0.18042` vs `0.17720`, dependent on seed 44] vs `GPT-M` `0.20135`, and throughput remains `~2.96×` slower than `GPT-M` `153.4k` tok/s.)*
     - **Fresh 128-doc Prose (`8` draws, `99.90%` complete feasibility `982/983`) & Unfiltered (`draw 0`) Track B confirmatory decisions:** (1) Intact context extension **SUPPORTED** (`+0.06812 [+0.04652, +0.09189]`, `L=1,024` `3.3041` NLL / `27.22` PPL vs Baseline `3.4769` / `32.36` PPL; paired `-0.17278` prose / `-0.15726` unfiltered); (2) Witness attribution **SUPPORTED** (`delta_wit_1024 = +0.04808 [+0.03237, +0.06549]`); (3) Residual beyond-bigram use **NOT SUPPORTED** (`unmatched_distant = -0.00979 [-0.01686, -0.00284]`, `G_ab_edit = -0.02213 [-0.03130, -0.01343]`, `G_rm_edit = -0.11422 [-0.15081, -0.08106]`); (4) Beyond-frozen-cache superiority **NOT SUPPORTED** (`cache - intact = -0.00972 [-0.02480, +0.00519]`, statistically tied with frozen bigram cache `3.2944`).
     - **Key mechanistic breakpoints discovered in verification:** (a) **Backbone context gain saturates by `L=512`** (`G_off` `128->512 = +0.01994`, `512->1024 = +0.00010 [-0.00014, +0.00035]`, unmatched-distant backbone `+0.00011`), while witness-ON continues gaining `+0.01626` from `512->1024`; (b) **Competing-successor interference replicated** (`-0.18365 [-0.22961, -0.14530]` on `138` targets / `66` docs, `-0.07826` witness-OFF, `-0.16205` unfiltered, vs Baseline `-0.44148` — exploratory pending `>= 256`-target panel); (c) **FFN late-clipping lead:** at step `13,185`, the FFN accounted for **`96.4%`, `90.6%`, `90.6%`** of squared gradient norm across B2 seeds!
     - **Permanent provenance disclosures:** Mid-run **Erratum 1** cleared sole pre-scoring scientific failure `ref_s42_60m` att1 (over-tight `1e-9` check on promoted FP32 draws); att2 passed full fresh qualification (`FP32 max = 7.319e-5`, native FP64 `5.079e-14`, matched max `1.860e-7`, sole warning-band entry across all 25 full ARO qualifications). Post-collection companion exporter (`export_stage_b_verify_v2_analysis.py`) kept the frozen evaluator unmodified and emitted null unconditional + labeled conditional CIs exclusively for the 3-doc/8-target `seam_bigram` diagnostic stratum (`481/10,000` zero-denom resamples). Retain `ref_s44` endpoint frame-weakness note (`scale_norm_sigma_min = 0.003816`) and B2 late-clipping scope limit (verified through `60M` only, NOT cleared for `180M`).
6. **Higher-dimensional full-frame QR geometry (`8×64 K=64 QR`, `p1_b_8x64_qr`) — Codex-Approved Working `WF-M` Baseline Entering Priority 2 (2026-12-16)** *(Priority 1 `p1_geometry_20261216`, `$13.89` / `$40.00` reconciled, 0 lingering; Codex sign-off in `p1_codex_review.md`; preserves `b2_qk_wd0125` as the independently fresh-locked verified baseline)*:
   - *Exact `DEV 2M` (3 seeds, `18M / 36M / 60M`):* `8×64 K=64 QR` reached **`3.48934` NLL (`32.76` PPL / `1.42386` BPB / `34.64%` Top-1)** vs `36×8 K=8 MGS` `3.55610` (`35.03` PPL / `1.45110` BPB) — paired **`-0.06677 [-0.06780, -0.06573]` NLL / `-0.02724 [-0.02769, -0.02680]` BPB**, equal-time BPB **`-0.02375 [-0.02418, -0.02332]`** at `1,157.9s` (`4.88% <= 5%` shift). All 3 seeds (`3.48674, 3.49564, 3.48563`) beat historical `GPT-M` seed-42 `DEV 2M` (`3.49997`), though GPT superiority remains unconfirmed and contemporaneous `GPT-M` trains `3.05×` faster (`157,468` vs `51,549` tok/s).
   - *Efficiency runner-up (`12×32 K=32 QR`, `p1_c_12x32_qr`):* Trains **`+14.0%` faster** than `36×8` (`59,679` vs `52,330` tok/s) and hits `3.51003` NLL (`33.45` PPL / `1.43230` BPB, `-0.04607` NLL vs `36×8`). Direct `8×64 − 12×32` equal-time interpolation favors `12×32` by `+0.000872` BPB (`10.92%` shift -> requires direct forks before declaring an efficiency winner); retain `12×32` as efficiency challenger.
   - *Step 2 DEV long-context (`cache_dev`, 64 docs, `L=128/256/512/1024`, 3-seed means at `60M`):* `8×64` wins at every length (`3.35131` NLL / `28.54` PPL vs `36×8` `3.40415` / `30.09` PPL; paired `-0.05284 [-0.08613, -0.01802]`), runs **28% faster** (`471s` vs `650s`), beats `36×8` WITH witness even with witness **OFF** (`3.37564` / `29.24` PPL; `-0.34896` vs `36×8` OFF `3.72459`), doubles backbone context extension (`G1024_off = +0.04729` vs `+0.02111`), and unlocks the **first strictly positive beyond-bigram context use across 3/3 seeds** (`unmatched_G1024_on = +0.01639 [+0.00586, +0.02868]` vs `-0.00300`).
   - *Late-stage clipping root cause & `69×` reduction (`steps > 10,000`, exact event filter):* `scalar_ffn` accounted for `90–95%` of squared grad norm (`100%` counterfactual unclip across all 9 runs; `L0.scalar_ffn` alone resolved `1,515` clips on `36×8` and `21/22` on `8×64`). Switching `36×8 -> 8×64` slashed exact post-10k clips **`69×`** (`1,515 -> 22`, `0.07%` in 60M cooldown).
   - *Mandatory caveats & open mechanisms:* (a) Recipe-level DEV win (geometry, QR frame, head count, embedding allocation, and `witness_match_channels=4` changed together); (b) `36→60M` slope deficit is real (`0.17527` vs `36×8` `0.18655`, `-0.01128/doubling`; `8×64` has `903,868` fewer body params and `917,504` more emb params, with cumulative centered signed radial fraction `-0.49359`); (c) witness dormancy on `2/3` `8×64` seeds (`s42/s43` `delta_wit ≈ 0`, whereas `s44` stayed alive and hit `3.3218` NLL / `27.71` PPL at `L=1,024`); (d) exact `L=256` backbone plateau (`8×64` OFF `256→1024 = -0.00166 [-0.00424, +0.00093]`, mirroring the `$1.49` Frozen Witness Gate Sweep on verified `36×8` where `98%` of backbone gain occurred by `L=256` and learned `1.00×` gate was the exact global optimum on `3/3` seeds); (e) `8×64 s43` square-frame conditioning spike (`κ = 1,148.9`, `σ_min = 0.00049` at `60M`); (f) competing-successor evidence remains exploratory at `57` targets (`-0.0848` vs `-0.1985`); (g) `24/27` endpoints passed strict `trained_static_parity_v2`, `27/27` passed exact FP64 (`<= 2.68e-13`) & target MAE `<= 4.39e-6` (`8×64 s43_18m` worst eager-vs-FP64 log-prob `1.43524e-4` at L512 OFF, static `9.96549e-5`).
7. **Strict-FP32 runtime & verification stack (`PR 1–3.5` + `StaticInferenceSession` + `trained_static_parity_v2`)** *(Phase 2 & Stage B)*: Strict IEEE `float32` (`allow_tf32=False`, unfused AdamW), CUDA Graph replay (`~2×` speedup), exact `O(t)` incremental decode (`1,230 tok/s` GPU / `177 tok/s` CPU), and two-tier FP64 (`<= 1e-12`) + calibrated FP32 (`<= 2e-5` prob / `<= 1e-4` log-prob) parity verification. Exploratory P2/Rank 4 gate: `fp64_passed` + FP32 target MAE `<= 2e-5` + prob-sum `<= 1e-5` + max prob error `<= 2e-5` (full strict v2 logged; required before confirmatory verification).
8. **Rational subquadratic time ruler on P1-B, working DEV context recipe (2026-12-16)** — Rank 4 passed its registered mechanism gate. Preserve the linear P1-B control and the fresh-locked baseline in §1.5. See `tmp/scripts/p1_p2_results/p2_r4_codex_review.md` and the `p2_r4_20261216` analysis and state JSON files.
   - DEV 2M at 60M improved by −0.003152 [−0.003775, −0.002522] versus P1-B. Equal-time ΔBPB was +0.00026. No general promotion. Step 2 intact L1024 improved by −0.02662 [−0.04865, −0.00454]. OFF G256→1024 was +0.01165 (3/3), paired improvement +0.01330 [+0.00087, +0.02902], OFF G512→1024 +0.00325.
   - Long-panel paired gain +0.01520 uses new windows on 62 of the same 64 cache_dev documents. DEV 2M max document length 2,046 cannot supply the required 2,080 tokens. Independent replication remains open. OFF G1024→2048 was −0.00158 [−0.00358, +0.00036]. Competing-successor G128→1024 deteriorated −0.14788 ON and −0.15943 OFF on 321 targets in 182 docs. Direct L1024 loss increased +0.16634 ON and +0.15230 OFF. Address this first after P3.
   - P2 and R4 together passed exploratory qualification 63/63 and strict v2 58/63. All five misses were seed 43 FP32 versus FP64 reference, including R4 at 18M (2.03847e−4 eager log-probability error). Investigate before confirmation. Document intervals condition on the three trained seeds.

---

## 2. Codex-Ordered Post-Locked Roadmap & Queued Past Wins (Do Not Forget!)

*(Execution & budget policy as of 2026-12-16 post-verification: account concurrency upgraded to **50 concurrent GPUs**; Codex-recommended inclusive ceilings: **P1 Primary Geometry + Profiling `$30` + P1 Intermediate `12×32` Challenger `$10` (`$40` P1)** -> **P2 Optimization / Clipping / Witness Controls `$50`** (`$90` immediate P1+P2 envelope) -> **Rank 4 Independent Pilot `$15`** -> **P3 Bounded `S -> M -> L` Frontier `$75`** -> **Contingency `$20`** = **`$200` total**, max wave exposure `$40`, `<= 50` active GPUs account-wide, ephemeral L40S, `900s` preferred / `1,800s` max segments, mandatory preflight + 120% admission + post-wave billing/container reconciliation.)*

1. **[Priority 1 — COMPLETE, `$13.89` / `$40.00` reconciled] Higher spatial dimension geometry comparison (`36×8` vs `8×64 K=64 QR` vs `12×32 K=32 QR`) + Profiling + Per-Update Clipping Attribution** — Promoted **`8×64 K=64 QR`** (`p1_b_8x64_qr`) as working `WF-M` baseline (Section 1.6); retained `12×32` as efficiency challenger.
2. **[Priority 2 — COMPLETE, `$28.852856 / $50` incl. `$1.49` frozen gate sweep] Optimization, Selective WD, `PerPointRMSAdamW`, Witness Dormancy Rescue & Witness-Off Control on `8×64`** *(Codex binding matrix 2026-12-16, 6 fresh 3-seed arms = 18 trunks, `18M/36M/60M`, seeds `42–44`)*:
   - **Arms vs `P2-A` (reuse `p1_b_8x64_qr` unchanged):** `P2-B1` (`WD=0` on `token_emb` alone), `P2-B2` (`B1` + `WD=0` on RMSNorm weights, `layers.*.attn.log_gamma_time`, `log_gamma`; keep witness `WD=0.0125`), `P2-C` (`PerPointRMSAdamW` on `token_emb` only + unfused AdamW body, seed-41 LR multiplier `m in {0.5, 1, 2}` with emb `WD=0.0125/m` preserving `0.498049` survival, frozen before seeds `42–44`), `P2-D1` (`WD=0` exclusively on `witness_layer.*` and `witness_blend_raw`), `P2-D2` (`witness_match_channels=8`, unchanged init/WD), `P2-E` (witness disabled from init, identical shared param hashes).
   - **Deferred interventions (monitored, not branched):** Clipping intervention deferred after `69×` drop (`22` post-10k clips on `8×64`; add fine-grained `_ScalarFFNBranch` sub-module instrumentation; trigger only if `>= 2` seeds exceed `1%` over `1,000` late steps); frame stabilization deferred (monitor every `250` steps, warn `κ>500` or `σ_min<0.005`, escalate on replicated `κ>1,000` across `>= 2` seeds or qual failure).
   - **Preregistered joint promotion gates vs `A` (Holm-corrected, 10k paired doc bootstrap):** `60M DEV NLL Δ <= -0.010` (3/3 seeds, 95% upper `< 0`), `36→60M slope >= 0.17027` (`>= 0.17527` preferred), equal-time `BPB Δ <= -0.002` (direct fork if shift `> 5%`), `L1024 ON` regression `<= 0.005`, full numerical health. Witness rescue designation: `delta_wit_1024 >= 0.010` in `3/3` seeds + `L1024 ON` improvement `>= 0.015`. Include `WD ≈ 0.00417` decay-exposure control before any `180M` run.
   - **Final decision** — 0/6 general wins, 0/6 witness rescues. D1/D2 improved only −0.00131/−0.00175. E saved training time but lost +0.00592 at L1024 versus intact A, with +0.04019 on seed 44. Direct time forks remain due for efficiency claims. C froze m=1 by the registered step rule. Seed 41 m=2 used DEV 131K and matched decay with PerPointRMSAdamW.
   - B2 crossed the clipping trigger (1,348 exact late clips versus 28 B1 and 24 R4). Scalar FFN residual gains account for 71–87% of late squared norms in block averages. A causal fix remains untested. B1/B2 had sampled κ<90 and 18/18 strict passes, but B1 reached normalized σmin 0.00441. R4 reached κ≈19,266 on seed 43. Keep gain and frame diagnostics.
3. **[Rank 4 — COMPLETE, mechanism PASS, `$6.433954 / $15`] Pure-algebraic subquadratic time ruler (`R4-A` on `8×64`)** *(Codex approved 2026-12-16)*:
   - *Exact formula:* $d_t^2(\Delta) = (\gamma_h d_{\mathrm{scale}} \Delta)^2 / (1 + |\Delta|/\tau_h)$ with $\tau_h = 256(u_h + \sqrt{1 + u_h^2}) = 512\,\mathrm{alg\_positive}(u_h)$, one learned $u_h$ per layer/head initialized to `0` (`τ=256`, `WD=0`), preserving existing $\gamma_h$ init/WD, zero-transcendental forward, checkpoint round-trip, and identical implementation across training, `StaticInferenceSession` prefill, incremental decode, and midpoint refinement.
   - *Eval & mechanism gates:* Score ON/OFF at `L=128/256/512/1024` + separately pinned matched-target `L=2048` panel (on both `R4-A` and `P2-A`) + expanded competing-successor panel (`>= 256` targets across `>= 64` docs). Mechanism success: `OFF 256→1024` gain `>= 0.010` NLL (3/3 seeds, paired CI `> 0`), positive `512→1024` gain, `L128` regression `<= 0.005`; require positive `1024→2048` gain to claim continued extrapolation.
4. **[Priority 3 — COMPLETE, `$39.859307 / $75.00` reconciled (after `$8.88` Pre-P3 screen); cumulative `$97.908341 / $200.00`, `$102.091659` remaining] Bounded `S -> M -> L` size-scaling frontier & depth ladder (`3L -> 6L -> 8L -> 12L`)** *(Phases 1–2; Codex binding closeout in `tmp/scripts/p1_p2_results/p3_codex_review.md`)*:
   - **Pre-P3 Stability Screen COMPLETE (`pre_p3_screen_20261216`, `$8.876064 / $12.00` reconciled, `$0.00` outstanding; Codex ruling in `pre_p3_codex_review.md`):** Automated 12-gate selector returned fallback `R4-A` (`Z` passed `7/12`, `Z15` passed `10/12`). By **explicit prospective Codex amendment**, Priority 3 froze **`Z15`** (`R4-A` `8×64 K=64 QR` + `rational_subquad`, `token_emb WD=0`, `emb_lr=0.006` [`1.5×`], body `LR=0.004/WD=0.0125`, `tau WD=0`, flat witness ON, all 4 residual gains learned; reusing `pre_p3_z15_emb_wd0_lr1p5` as `M`). Preserve `R4-A` as mechanism control, `P1-B` as linear control, and `b2_qk_wd0125` as verified fresh-locked baseline. Four-family residual-gain instrumentation confirmed `all.ffn_res_alpha_s` drives `71.1–78.3%` of late (`>10k`) block-average squared gradient norm (`L0` `31.5–35.7%`, `all.attn_res_alpha_s` `9.3–11.3%`, vector gains `<2.1%`).
   - **Codex Binding P3 Closeout (`p3_frontier_20261216`, 2026-12-17):**
     1. **P3 COMPLETE — `p3_frontier_20261216` (2026-12-17), empirical frontier PASS with conditioning-governance exception.** 21 apps, `$39.859307/$75` reconciled, `$0` outstanding, cumulative `$97.908341/$200`, `$102.091659` remaining. Preserve Wave 0 GPT logits→softmax harness erratum.
     2. **Z15 remains working DEV scaling baseline** (prospective amendment, original selector `10/12`), `8×64 K=64 QR`, `rational_subquad`, `emb WD=0/LR=0.006`, body `LR=0.004/WD=0.0125`, `tau WD=0`, witness ON, four learned gains. `R4-A` remains mechanism control, `P1-B` linear control, `b2_qk_wd0125` fresh-locked verified baseline.
     3. Exact DEV 2M S/M/L 60M NLL `3.57575/3.48142/3.42192`, BPB `1.45912/1.42062/1.39635`, PPL `35.72/32.51/30.63`, `36→60M` gain/doubling `0.15240/0.17310/0.19015`. `ARO-L` improves `M` by `−0.05949` NLL, `3/3` seeds.
     4. Matched-token `ARO−GPT` ΔNLL `−0.03360/−0.01102/−0.07882`, all Holm `p=0.00030`. S/M pass registered DEV superiority, M magnitude seed-sensitive (`−0.02442/−0.00442/−0.00423`). L exploratory only (`8/9` strict, GPT-L fixed-LR transfer failure). Parameter gains/doubling diminish `0.06847→0.03745` at 60M.
     5. M-width `3/6/8/12L` NLL `3.58635/3.51004/3.48142/3.46015`, slopes `0.15742/0.16788/0.17310/0.17764`, exact late clips `3/15/21/0`. No replicated clipping trigger. Bipolar interaction remains untested.
     6. Prospective `S+M→L` FAILED both families, max absolute errors ARO `0.05154` (body `0.03478`), GPT `0.20684` vs `<0.030`. Both frozen canonical hashes verified. Observed scaling only, no `180M` authorization.
     7. Direct equal-training-time S/M/L attempt 2 deviations `0.005/0.179/0.208%`, `ARO−GPT` BPB `+0.13096/+0.11253/+0.06956`. GPT wins all. Training speed disadvantage `4.42×/3.17×/2.56×`. Preserve `12×32` efficiency challenger.
     8. DEV `disjoint_128` (128 docs/4,096 targets, disjoint from `cache_dev`, shares DEV 2M and 32 competing docs) M OFF `G256→1024 +0.01361 [+0.00702,+0.02097]`, `3/3`. L unmatched OFF `+0.00690` CI crosses zero. No beyond-cache claim. Competing ON M/L `−0.16093/−0.19437`, direct L1024 `L−M +0.04966`.
     9. Exploratory `63/63`, strict `57/63` (`D3 s42` all, `L s42 18M`, direct `S s43`/`L s42` misses). Retain historical S `κ` waiver and `s42` cooled 18M warning. NEW direct `S s43 κ=2522` at step 3,500→363 at 3,597 missed mandatory re-escalation. Preserve exploratory result, repair single-event and per-trajectory latching before spending.
     10. **User-Approved Post-P3 Revised Execution Plan (2026-12-17 — "1, 2, 3 first, then speed-optimize & re-integrate all past wins before searching for new wins"; user has Modal account-level cost cap — reason through costs to avoid runaway spend, do NOT penny-pinch or block clean experiments over small dollar ceilings):**
         - **Stage 1 (Codex Order 0):** Runner & safety-guard fixes (single-event & per-trajectory conditioning latching, qualification persistence at every worker site, prediction-freeze qualification gate, timing vs numerical eligibility separation, disk SHA & timestamped history verification, regression tests).
         - **Stage 2 (Codex Order 2):** Strict-FP32 maximum training speed sprint — profile M & L steady-state training PLUS midpoint refinement & recursive-mediator kernels upfront so every re-integrated component is speed-optimized first; finish PR 4's remaining 4/10 strict parity edge cases; evaluate exact analytic backward kernels & kernel fusions (`>= 1.20×` adoption gate, `>= 1.50×` target).
           1. **Stage 2b — Codex Order 2 CONDITIONAL (2026-12-17).** Throughput engineering PASS. Experimental opt-in approved, production default withheld pending strict qualification closeout (`tmp/scripts/p1_p2_results/stage2b_codex_review.md`).
           2. L40S M Z15 104,143 tok/s steady, L 54,479, 12×32 116,542, midpoint 92,159, recursive 45,161. Estimated 60M-amortized speedups 1.656–1.945×.
           3. Matched 3-seed M 60M measured 1,277.77→585.15s pure (2.184×), 645.59s including compilation/warmup (1.979×).
           4. DEV 60M 3.48476 vs archived P3 3.48142, Δ+0.00335 [+0.00276,+0.00396], ΔBPB +0.00137. Gain/doubling 0.17341 vs 0.17310.
           5. M 9/9 strict v2, late clips 21→12, max κ99.55, s43 σmin0.00389 warning. Disjoint OFF G256→1024 +0.01654, competing ON G128→1024 −0.16040.
           6. PR4 5/10 full passes, production cold 0/4 and resumed 1/4. All 19 identical-weight initial gradient checks pass. Preserve existing thresholds pending prospective review.
           7. Historical trained probes 3/4 supplied pass. Direct L s42 static-reference probability 2.3534e−5 FAIL. D3 s42 18M/36M still require retest.
           8. Diagnostics support FP32 trajectory sensitivity. Zero systematic bias remains unproven. Require explicit reference/runtime separation, CUDA safety fixes and executed-path qualification.
           9. Use same-runtime Stage 2b Z15 for exploratory ablations, archived P3 for historical continuity. 12×32 qualifies for direct equal-time study.
           10. Stage 3 frozen M/L causal editing GO, including Stage 2b M replication. Preserve specialist gates. Reported Stage 2 spend $13.578691 reconciled, $0 outstanding.
           11. **Stage 2b closeout CONDITIONAL (2026-12-17, `stage2b_closeout_stage3a_codex_review.md`).** Hardened opt-in GO for exploratory Stages 3B/4. Production default withheld. Reported closeout spend `$2.544071`.
           12. Dedicated L40S M Z15 `102,220` tok/s steady / `93,110` amortized, `12×32` `115,607` / `104,100` (`+13.1%` steady).
           13. Historical strict v2 recovered `4/6`, all four M decode checkpoints PASS. Both L endpoints retain FP64-reference and incremental FP32 failures.
           14. Prospective synchronized Stage 2b eager + FP64 gradient contract approved. Three compiled FP64 comparisons PASS. Full matrix, fused-shadow dispatch, adversarial distance backward and independent quality equivalence (`s45/46`) remain open.
         - **Stage 3 (Codex Order 3):** Competing-successor causal study on frozen M/L checkpoints + local-context compatibility factor on distant backbone attention weights.
           1. **Stage 3A causal DEV COMPLETE (2026-12-17).** `1,440` targets / `336` non-R4 docs, five strata, nine frozen checkpoints. Reported spend `$3.704874`.
           2. Competing-with-recent `removal − sham` ON/OFF: M `−0.0538/−0.0428`, L `−0.0541/−0.0309`, Stage 2b M `−0.0570/−0.0524`. Residual ON harm vs `L128`: M `+0.1114`, L `+0.1614`.
           3. Correct distant sites match `prev2`/`prev3` `4.3×`/`6.9×` more often (`40.4%`/`21.0%` vs `9.5%`/`3.1%`). Successor-focused mid-depth attention supports induction hypothesis. Background dilution mechanism remains provisional.
           4. **Stage 3B GO:** Factorized successor-aligned local-context compatibility (`P_h ∈ R^{16×D_s}`, `Q_h, K_h ∈ R^{16×48}`, `r(Δ)=Δ²/(Δ²+32²)`, `λ_h=alg_positive(u_h)`, `u_h=-1.5`, `WD=0` on `u_h`): **Arm A multiplicative primary**, **Arm B additive secondary**, refreshed same-runtime `Z15` controls, `3` seeds × `60M` (`9` matched trunks). Preserve all specialist gates + distance-binned mean `d2_ctx` diagnostic.
           5. **Stage 3B COMPLETE (2026-12-17) — FAIL / RETIRE both competing-successor specialists.** `stage3b_local_ctx_compat_20261217`, `e5d19d8`, 9 matched M trunks. Reported spend `$24.109814` across two apps including timeout recovery, `$0` outstanding.
           6. R4 (321 targets, 182 docs) ΔG128→1024 ON/OFF vs refreshed Z15 was −0.3846/−0.4289 for A and −0.4596/−0.5255 for B (required ≥+0.050). Direct ΔL1024 +0.3861/+0.4167 and +0.4651/+0.4994, worse on every seed. Stage 3A competing-with-recent removal−sham ON/OFF was −0.0564/−0.0435 control, −0.2457/−0.2600 A, −0.3397/−0.3744 B.
           7. DEV ΔNLL A/B +0.00537/+0.00331. Both miss the OFF G256→1024 positive lower bound on both panels. On `disjoint_128`, B ΔL1024 ON −0.4412 on 861 distant-bigram matches and +0.0810 on 3,235 others (net −0.0288). B cache−intact +0.04832 [+0.00546,+0.09636] on `cache_dev` only, exploratory document CI conditional on seeds.
           8. Large learned discrepancies and removal effects support stronger bigram induction. Mean replacement disrupts L128 too. Lag-0 mediation and individual layers remain unisolated. **No 3C.** Defer bounded penalties and lag ablations until after Stage 5 Track C.
           9. **Stage 4a/4b GO in parallel.** Reuse `ctrl_z15` for matched exploratory work with frozen arithmetic and lineage. Exploratory 27/27, strict v2 25/27 (control s44 18M/36M misses), 9/9 strict at 60M. Retain σmin warnings (control s43, B s44). Production withheld. Stage 4b matches per-seed pure training seconds with separate cooled fixed-token and equal-time endpoints.
         - **Stage 4 (Past-Win Re-Integration on Optimized Runtime):** Before new mechanism searches, verify and cleanly integrate (or definitively retire) all remaining pure-geometric past wins under the newly optimized runtime:
           - **4a/4b COMPLETE (2026-12-17, exploratory DEV).** `stage4ab_midpoint_and_12x32_20261217`, six L40S trunks vs refreshed Stage 3B `ctrl_z15`, s42–44. All 15 standalone forks inherited conditioning. New strict v2 21/21, control 60M 3/3. No sampled κ>1,000. Both arms σmin<0.005 on s42/s44, midpoint s42 κ≈550. Reported spend `$13.777455`, `$0` outstanding. Paired 95% document intervals condition on the three seeds.
           - **4a RETIRE midpoint as implemented.** 60M ΔNLL +0.08256 [+0.08165,+0.08349], worse 3/3 at 0.896× speed. Disjoint L1024 ON/OFF +0.10990/+0.25456, OFF G256→1024 −0.02312 vs +0.01305. Competing L1024 ON/OFF +0.66242/+1.19020. Pass two omits direct scalar Q/K distance. Causality unisolated. Scalar-preserving refinement is outside Stage 4.
           - **4b NO EFFICIENCY FRONTIER WIN. RETIRE `12×32 K=32 QR`.** 1.113× speed, independent 60M and equal-time cooldowns. At 65.89–67.35M (max pure time error 0.024%), ΔBPB −0.000534 [−0.001015,−0.000046], only s42 favorable. Disjoint OFF ΔG256→1024 −0.00603 [−0.00999,−0.00241], weaker 3/3. Fixed 60M ΔNLL +0.02121, ΔBPB +0.00865, worse 3/3.
           - **Freeze Z15 as sole flat parent for 4c and Stage 5 vs `Olmo3ForCausalLM`.** `8×64 K=64 QR`, `rational_subquad`, separate Q/K, flat witness ON, no midpoint or compatibility. **4c Steps 1–2 GO** for recursive optimization and strict L40S qualification. Compare to identical cooled 60M `ctrl_z15` weights with recursion disabled. Require BPE window checks, balanced gradients, zero step-0 shock, Sim(N) ≤1e−4 and competing-successor non-regression. Replicate J4 oracle depth before J5 autonomous depth, official bAbI QA1–3 and zero LM BPB regression. Production withheld.
           - **4c Step 3 CLOSED (2026-12-17) — strong exploratory oracle-depth result, registered DEV readiness FAIL (0/3 parents).** `stage4c_j4_20261217`, frozen Stage 3B `ctrl_z15` s42–44 × a3042/3043, 51,949 trainable parameters, all six cooled step-2,000 endpoints retained. On seen templates, five runs spanning all parents scored 98.96–100% binary accuracy across P2, P3 and SC_multi d2/d3 vs 48.8–51.4% flat. The same five ranged from 66.4–96.9% on unseen syntax. Including both seeds, all 24 construction contrasts passed (T3−T1 and access on−off at matched hops, +31.0 to +50.8 pp, minimum paired 95% lower bound +26.4 pp). Oracle depth permits a shortcut on equalized chains. SC_multi and ablations support construction dependence. Autonomous depth and transfer remain open.
           - **Frozen gates retained.** Parent means in s42/s43/s44 order failed all-hop unanswerable ≤0.15 (0.2806/0.4024/0.2327), DEV 2M ΔBPB ≤0 (+0.000601/+0.001883/+0.000329, three runs also exceeded +0.0005), and competing L1024 ON ΔNLL ≤+0.005 (+0.007805/+0.035331/+0.006972). Disjoint L1024 ON +0.003752/+0.006860/+0.000559 failed on s43 only. s43/a3042 also missed individual P3 ≥70% (67.45%, 1,857 clips including 1,098/1,100 in phase C). Prose gate passed throughout. Clipping and leakage mechanisms remain hypotheses.
           - **Execution and provenance.** `2d7f80d` → `def4da5`, strict FP32 `reference_eager_unfused`. Preserve v1–v5, training and final state, analysis and runner under `tmp/scripts/` (results in `p1_p2_results/`). v5 `ap-lWJ1ydsC5xWbKcDzeX3Zby` passed 18/18 synchronized checks and 6/6 step-0 checks. Retain `preflight_passed=false` for the unsharded timeout. Accept separate sharded admission (`ap-R5uUKTE2yrjQD4hFYKyjEr`, 21→45 DEV workers, 9 reasoning + 6 LM + 6×[321 competing targets and 4×1,024 disjoint targets]). All six passed numerical health and frozen-backbone checks. Final state records zero lingering containers. Operator reports $17.473320 reconciled across Step 3, $0 outstanding.
           - **Option B — Wave 5A GO now** with recursion disabled on the ARO side. Audit, qualify and profile upstream `Olmo3ForCausalLM` before admitting the seed-41 screens. Defer recursive repair to Rank 6. Withhold J5, locked synthetic TEST, official bAbI QA1–3, joint adaptation and production promotion.
         - **Stage 5 (Codex binding comparator ruling `post_p3_comparator_codex_review.md`, retiring mandatory homemade GPT-L fix):** Adopt unmodified upstream **`Olmo3ForCausalLM` (latest stable `transformers >= 5.14.0`, pinned to exact version at Stage 5 start with regression test verifying distinct local vs. global rotary embeddings)** pretrained from scratch on our exact FineWeb-Edu stream, `4,096` byte BPE tokenizer, strict IEEE FP32, unfused AdamW, and `±0.5%` matched total trainable parameters (`M=15.40M [8L/384d/6h/816ff]`, `L=46.22M [12L/576d/9h/1232ff]`, `XL=73.77M [16L/640d/10h/1376ff]`; untied emb, MHA, SwiGLU, QK-Norm, post-RMSNorm, 3:1 sliding-window-128 / global attention, RoPE θ=`500000`). Require independent seed-41 inverse-WD (`WD=0.00005/peak_lr`) 60M LR screens (`M: {5e-4,1e-3,2e-3}`, `L: {3e-4,6e-4,1.2e-3}`) before freezing seeds `42–44`. Measure ALL THREE long-context tracks: (A) native zero-shot `128→1024`, (B) fixed global-only `8×` YaRN zero-shot, and (C) matched `M` `54M@L128 → 6M@L1024` long-context continuation on both families (3 seeds). Separate follow-up tracks queued after Stage 5: (i) full-stack practical SOTA Transformer ladder (`OLMo 3 + Muon/AdamW FP32` → `Muon BF16` → canonical `nanochat` matched total params), and (ii) **unmodified upstream SOTA MoE comparator** (no custom hand-rolled MoE layers — use unmodified Hugging Face `Qwen3MoeForCausalLM` or `OlmoeForCausalLM` matched to active & total params, and later unmodified `DeepseekV4ForCausalLM` once at larger active-param/token scale).
         - **Stage 5 COMPLETE (2026-12-17, exploratory DEV).** Upstream `Olmo3ForCausalLM` 5.27.1, eager strict FP32, unfused AdamW. Wave 5A v3 passed, 8/8 healthy seed-41 screens including 5F. Interior M/L peaks 0.0005/0.0003. Preserve v1/v2, all states and [audit corrections](STAGE6_DESIGN.md#stage-5-audit). Paired 95% document intervals condition on s42–44.
           - **OLMo 3 wins DEV 2M at 60M.** ARO−OLMo M/L +0.01479 [+0.01313,+0.01640] / +0.07747 [+0.07571,+0.07919] NLL, +0.00604/+0.03161 BPB. M→L gain per parameter doubling 0.03983 vs 0.07942. ARO-M uses Stage 3B, L uses archived P3 at unscreened LR 0.004. Outside top 256 accounts for 65% of widening. Optimizer, runtime and vocabulary effects remain unresolved.
           - **Zero-shot disjoint L1024 A/B** (native/global-only YaRN). ARO−OLMo M −0.24986/−0.08593, L −0.03217/+0.03006. L YaRN wins the primary endpoint. ARO-L wins competing successors, cache_dev difference inconclusive.
           - **Matched M Track C, 54M@128 + 6M@1024.** Disjoint 128 docs/4,096 targets, ARO ON 3.22979 vs 3.33399, Δ−0.10420 [−0.14775,−0.06542], 3/3. OFF Δ−0.00460 inconclusive. ARO cache−intact +0.07924 [+0.05964,+0.10039]. Distant bigram matches explain 96% of intact context gain arithmetically. Unmatched gain inconclusive. Competing Δ−0.29235 but own G128→1024 −0.20518. Short DEV worsened +0.00559/+0.00726. OLMo trained 3.56× faster at 4×1024. Equal-time superiority untested.
           - **Operator-reconciled $13.262105 across eight apps, $0 outstanding**, $1.262105 above the $12 plan. Displayed line items sum to $13.262104. Preserve 5E shutdown error (one container) and subsequent operator-reported empty list. No new sampled conditioning events, inherited ARO s43 σmin warning retained.
         - **[Stage 6 GO for exploratory work](STAGE6_DESIGN.md)** (Codex Order 4). Parallel ARO-L optimizer screen and isolated M Rank 5 B1/B2. Refresh same-runtime controls, test matched-budget vocabulary allocation at L and replicate across sizes. Separate hybrid diagnostics. Close all four Stage 2b requirements before Stage 7.
           1. **Stage 6 exploratory COMPLETE (2026-12-17), with numerical and provenance exceptions.** Live Modal 17 apps, $164.725750 reconciled, empty container list. Final HEAD `65bb73c`. Wave 1 began before that commit timestamp and campaign SHA was refreshed later. Preserve original-revision uncertainty and Wave 3 heartbeat recovery.
           2. **Adopt decoupled tied 8×64 QR as working exploratory DEV scaling parent.** Body M/L LR 0.002/0.001, WD 0.025/0.05, embedding peak 0.006, embedding and τ WD 0, rational subquad, separate Q/K, witness ON, recursion OFF. Preserve Z15 historical control and fresh-locked `b2_qk_wd0125`.
           3. Exact DEV 2M 60M M/L NLL 3.45953/3.36307, PPL 31.80/28.88, BPB 1.41169/1.37233, 102,624/53,043 tok/s. ΔNLL vs refreshed Z15 −0.02329/−0.06272 and vs OLMo 3 −0.01087/+0.01861, all 3/3. Closes 76.0% of historical L gap.
           4. M→L gain/doubling 0.03590→0.06072 (body 0.05565) vs OLMo 0.07942. Late M/L gains 0.16853/0.17928 vs OLMo 0.18770/0.19898. M misses 0.17027 on all seeds. Radius causality unresolved. No general promotion or direct equal-time win.
           5. Zero-shot disjoint L1024 L ON/OFF 3.21646/3.21646 vs OLMo native/YaRN 3.30415/3.24193 (YaRN win 2/3). Competing L1024 1.70543, own G −0.12209. OFF G256→1024 M/L +0.00890/+0.00576.
           6. Matched M Track C Z ON/OFF 3.21832/3.21840 vs OLMo 3.33399, Δ−0.11567 [−0.15386,−0.08132]/−0.11559 [−0.15379,−0.08126], 3/3. Cache−intact +0.06900. Witness dormant, unmatched gain inconclusive, short DEV +0.00543, competing +0.04962 vs refreshed Track C Z15. Boundary batch SHAs and deterministic reader matched. Correct missing `_long`/OLMo array lookup in exporter.
           7. Retain tied 16×64 W fixed-token challenger (3.44081/3.35857, Track C 3.18622), slower M/L by 30%/23%, size slope 0.05179 and late slopes 0.16182/0.17499. Retire tested U/U-body and B1. B2 M Δ+0.00020, late gain +0.00290, coupled L Δ−0.00205, mechanism lead only.
           8. Wave 3 coupled L diagnostics ΔNLL readout-exp −0.01132, FFN-SiLU −0.01001, QK-RMS −0.00539, scalar-dot −0.00255, attention-softmax +0.00037. All 15 recovered 60M strict PASS from step 13,185. Prior scalar-dot s42 max parameter difference 0.016348. Recovered clip counts cover cooldown only.
           9. Three-milestone exploratory 241/243, strict v2 211/243 (60M 72/81), Track C 9/9 and 7/9. Exploratory failures coupled M U s43 60M and W s44 36M. Latched κ>1000 coupled M Z s43 1744, decoupled M Z s44 1728 and W s43 1769, L QK-RMS s43 2231. Preserve all failures and repair eligibility aggregation.
           10. **Stage 2b FIRST.** Shadow flag fix landed `e5d19d8`, verify executed dispatch and PerPointRMS oracle, direct difference backward, full synchronized qualification and independent s45/46 ±0.005 equivalence. Then bounded 6b GO on refreshed Z with isolated p128 readout, rational FFN gate and lagged inverse-radius embedding schedule. Retain original promotion gates. Freeze Stage 7 XL predictions before any XL loss. Production, fresh verification and 180M withheld.
           11. **Stage 2b v2 Qualification + Stage 6b Large `s42` Pure-Algebraic Screen COMPLETE (2026-12-18; Codex binding review in `stage6b_screen_codex_review.md`).**
               - *Stage 2b v2 36-GPU qual (`872de45`, `$1.97`, `stage2b_final_qual_v2_20261218.json`):* Optimizer/shadow/direct-backward/purity PASS (`9/9` adversarial/production backward `<= 4.49e-7`, optimizer oracle `<= 2.38e-7`), active compiled-vs-eager parity PASS (`2.05e-6` M / `2.39e-6` L), `11/18` cold / `4/7` resumed full synchronized FP64 contract (resumed L `witness_layer.w_ent` `1.81e-5` vs `1e-5`), historical P3 strict recovery `4/6`; steady speed M `94,935` (`2.08×`), L `51,667` (`1.87×`). Partial `s45–48` M fast trunks (`3.464054` NLL, `7/12` strict, `3/4` at 60M) paused under lean policy; remaining equivalence skipped. Hardened runtime approved **exploratory GO only**; production default withheld.
               - *Stage 6b Large `s42` lean screen (`b432e2a`, `$5.544662` across original + `donor_pool` recovery, `stage6b_pure_algebraic_20261218_state.json`; 6/6 strict v2, 0 late clips, 0 transcendentals):* vs archived L decoupled Z `s42` (`3.36160` NLL / `28.84` PPL / `1.37173` BPB, slope `0.17966`, disj `L1024 = 3.21105`, comp `1.73762`):
                 - **`6b-R` (`readout_log2_power=7`, `p=128`):** `60M = 3.35347` (`−0.00813` NLL, `28.60` PPL, `1.36842` BPB), slope `0.17803`, disj `L1024 = 3.20586` (`−0.00520`), comp `1.72316` (`−0.01446`). **Advance into combined `RF`.**
                 - **`6b-F` (`scalar_ffn_activation="rational_silu"`, smooth degree-4 Horner rational sigmoid `1/P(|z|)` for `z<0` else `1-1/P(|z|)` with `P(t)=2+t+t²/2+t³/6+t⁴/24`, no `abs` kink at 0):** `60M = 3.35174` (`−0.00987` NLL, `28.55` PPL, `1.36771` BPB — `98.6%` of hybrid SiLU), slope `0.17808`, disj `L1024 = 3.19751` (`−0.01355`, `24.47` PPL), comp `1.74854` (`+0.01092`, noisy CI `[-0.050, +0.072]`). **Advance into combined `RF`.**
                 - **`6b-E` (lagged inverse-radius emb schedule, branched from archived `stable_18m.pt`):** `60M = 3.36093` (`−0.00067` NLL), disj `L1024 +0.00737`, comp `+0.01880`. **SHELVED (`$0` more).**
               - *Breakthrough Codex diagnostic:* **99.6% of Large ARO's late data-scaling slope deficit vs `OLMo 3` (`0.179` vs `0.199`) is in rare tokens (outside top 256):** top-256 slopes tie (`0.13487` vs `0.13503`), while rare-token slope trails (`0.23254` vs `0.27567`; coupled `0.0015` emb LR already reached `0.27003`) because `0.006` emb peak LR moves rare-token geometry `2.43×` faster during late training (`36M→60M`).
               - *Codex binding next steps:* (1) Fix 3 runner telemetry/preflight/analyzer bugs and run **combined `RF` (`p=128` + `rational_silu`)** on M + L `s42` (`~$3`); (2) after Codex reviews Wave 1, conditional **`RF-T` late embedding-LR taper (`0.006→0.0015` over steps `7,911→13,185`, then `0.0015*f_t` cooldown)** branched from Large `RF` `s42` step `7,911` (`~$1–$1.50`); (3) after Codex reviews Wave 2, 3-seed confirmation (`s43–44`) of the single combined finalist at M + L (`~$5.50–$6.60`); (4) hold bigger-scale jump until finalist confirmation & user decision on size + token budget (no new `OLMo 3` unless explicitly requested).
           12. **Stage 6b RF Confirmation COMPLETE (2026-12-18), exploratory DEV (`stage6b_step3_closeout_step4_codex_review.md`).**
               - **Adopt `6b_rf` as fixed-token scaling and prediction parent.** Preserve decoupled Z as context/control comparator and fresh-locked `b2_qk_wd0125`. Tied `8×64` QR, separate Q/K, rational subquad, `p=128` readout, `rational_silu`, emb peak `0.006`, body M/L `0.002/0.001`, WD `0.025/0.05`.
               - **Strong fixed-token improvement:** M/L 60M NLL `3.44757/3.34668`, PPL `31.42/28.41`, BPB `1.40681/1.36564`. Δ vs Z `−0.01196/−0.01639`, favorable `3/3` each, adjusted upper bounds `<0`. Δ vs archived OLMo `−0.02283/+0.00222`. Historical L gap recovery `97.1%`.
               - **Observed parameter scaling PASS:** M→L `0.06351` vs Z `0.06072`, interaction `+0.00279`, adjusted CI `[+0.00219,+0.00339]`, positive `3/3`. Late M/L `0.16754/0.17664`, within `0.005` deterioration allowance. Improved late scaling, `0.180` candidate, and `0.17027` general-promotion gates FAIL.
               - **Context safety FAIL:** Disjoint L1024 ON Δ `−0.02654/−0.01110` vs Z. Competing Δ `+0.04353/+0.03722`, ΔG `−0.05555/−0.03096`, similar OFF. Preserve recent-context dilution hypothesis (`recent-only vs distant-only` interaction `−0.09083` M / `−0.03426` L) and frequency decomposition. `RF-T` (`6b_rf_t`, L s42 DEV `3.33915` / `−0.00424` vs RF, rare `−0.00513`, disj `+0.00552`, comp `ΔG −0.00679`, hubness `0.777`, `$1.2717`) shelved as single-seed mechanism lead.
               - **Numerics:** Exploratory `18/18`, strict v2 `15/18`. M `s43` FP64-reference misses at all milestones (`1.12e-4 / 1.07e-4 / 1.51e-4` log-prob vs `1e-4`, native FP32/FP64 pass). Zero late clips, zero optimizer fallbacks, zero sampled `κ>1,000`. Preserve initialization `σmin` warnings, `s43 κ=851`, and archived Z M `s44 κ=1,728`. Equal-time superiority unestablished, interpolated ΔBPB `+0.00640/+0.00487` (`~10.6%` pure throughput penalty vs Z).
               - **Live billing reconciled:** Step 3 `$6.45816868`, Steps 1–3 `$10.91174447`, entire Stage 6b `$16.45640601`. Empty error-free Modal container list. General promotion, production, Track C, and fresh verification withheld.
               - **Step 4 HOLD for explicit user approval:** Codex recommends prospective `150.11M` (`18L/736d/h92`) `RF/60M s42` size holdout (`~$5–7`, body LR `0.0005`, WD `0.10`, emb LR `0.006`, blind forecast SHA `d017b290...`: `18M=3.610651, 36M=3.401049, 60M=3.265482`), followed by gated `46M/90M` duration bridge and conditional matched `46M + 150M` at `180M` tokens. No unrequested OLMo training.
         - **Stage 7 (Pre-150M Kernel/SASS/Hardware Optimization Sprint + Gate C + 150.11M Preflight — COMPLETE 2026-12-18):**
           1. **Packing audit (`stage7_pre150m_opt_codex_review.md`):** Cross-document packing at `L=128` costs only `+0.00026` aggregate NLL (`4.60%` target exposure on `train.bin`, `+0.00559` conditional NLL on frozen RF-L) across 7 cross-doc ARO paths — defer document segmentation until `L=512–1,024` training.
           2. **Pass 1 static + Pass 2 SASS-driven kernel optimizations (`src/aro/_triton_ops.py`, `geometry.py`, `inference.py`, `kernels.py`, `layers.py`, `models/aro_lm.py`, `telemetry.py`, `train/phase3_eval.py`, `train/train_lm.py`):** Fused Triton `rational_swiglu_packed` fwd (`29` regs) + analytic bwd (`56` regs, `0` spills, BF16 boundary stores, erasing the rational FFN penalty `-5.4% -> -1.0%`), specialized `D=92` causal exact squared-distance kernels (`1.48×` faster bwd), `StrictFusedAdamW` slashed `196–202 -> 37` regs on L40S (`32` on SM90) with 128-bit vector loads/stores, eliminated 523 first-bwd `AccumulateGrad` launches, opt-in projection-local selective BF16 (`bf16_a`: FFN; `bf16_b`: FFN + packed scalar QKV/out; strict FP32 remains default), paired witness-ON/OFF evaluator, vectorized DEV reductions, and append-only `200M`-block `StridedBlockReader` (`FINEWEB_BLOCK_ZERO`, preserving 60M SHA `0497f008...` & 180M SHA `a60782e9...`).
           3. **150.11M (`32×128`) throughput & Hopper SM90 SASS audit (`bench_150m_gpus_20261218T095121Z/summary.json`, `stage7_codex_hopper_and_gatec.md`):**
              - L40S: FP32 `21,152 -> 23,073 tok/s`, `BF16-B` `36,045 -> 43,672 tok/s` (`2.065×` vs Pass 1 FP32, VRAM `12.02 -> 10.35 GB`).
              - `H100!`: FP32 `32,178`, `BF16-A` `60,195`, **`BF16-B` `78,479 tok/s`** (`2.44×` H100 FP32, `3.71×` vs Pass 1 L40S FP32; `38.2 min`, `$3.02/180M` pure train).
              - `H200`: `BF16-B` **`84,876 tok/s`** (`+8.2%`; `35.3 min`, `$3.20` paid / `$2.79` via Modal free auto-upgrade on unpinned `gpu="H100"`). All 12 custom cubins compiled byte-identically on H100 & H200 (`sm_90a`, `0` spills, `0` fallbacks).
           4. **Gate C `46.23M / 60M` `BF16-B` quality validation (`stage7_gate_c/20261218T105020369358Z/`, `s42`, pinned `H100!`, strict FP32 reload):** All 4 attribution screens passed (`max rel L2 = 0.00550 <= 0.03`, `min cos = 0.999959`, `0` late clips, `0` fallbacks), strict FP32 reload `strict_passed = True` (`Sim(N) 4.98e-6`, `κ = 42.5`). vs archived FP32 `l_6b_rf_s42`: `60M DEV = 3.34459` vs `3.34338` (`+0.00120` NLL / `+0.00049` BPB, PASS `<= +0.005`), frequent `-0.00068` (better), rare `+0.00347` (PASS), `36M→60M` slope `0.17744` vs `0.17639` (`+0.00104` better), `disjoint_128 L1024 ON = 3.19403` vs `3.19847` (`-0.00444` better), `r4_comp_succ L1024 ON = 1.75925` vs `1.73086` (`+0.02838`, CI `[-0.0361, +0.1024]`, inside FP32 3-seed range `[1.72969, 1.76739]`). User chose Option 2 (skip `s43–44`, proceed directly to `150.11M / 180M`).
           5. **Cross-host init & preflight hardening (`rf-s42-v4` PASS on pinned `H100!`, `ap-B2IVjWUhwMi5WGCU2EMXrF`):** Widened init-time `zero_sum_contrast_matrix` normalization `sqrt` to FP64->FP32 (`src/aro/geometry.py`, `legacy_frame_sqrt` preserves archived checkpoints) eliminating `AVX2`/`AVX512` 1-ULP `frame_contrasts` drift (`95d8a7b0...` canonical). Added fail-closed exact FP32 vocab-tie counterfactual certification (solving `2.783e-5` row-2348 `k_min=2->1` tie without loosening `1e-5`), isolated `mixed_controls` optimizer copy, common-parent restart verification (`0.0` first resumed step loss diff, `4.01e-5` max 50-step loss diff, `6.34e-4` / `1.67e-4` parameter error, `226 ms` cache restore, `0/1,024` capability overlap), and seamless unpinned `gpu="H100"` Hopper (`H100`/`H200`) SM90 lineage with per-SKU compile caches. Launching `150.11M / 180M`-token `ARO-WF` (`BF16-B`, `rf-s42-v5`, `--gpu H100`, `--segment-updates 14650`, immutable pre-cooldown continuation checkpoint at `step 39,555` / `162M` tokens).
           6. **Stage 7 `150.11M / 180M` COMPLETE (2026-12-18, exploratory DEV, `rf-s42-v5`, `ap-KAmgpq4YdfdlAnPr30bWPC`, `$4.4517` train+eval / `$0.3677` preflight / `$9.8053` entire Stage 7 sprint, `0` active containers):**
              - *Integrity & lineage:* `150.11M` RF `18L/736d`, `BF16-B`, `180,019,200` tokens (`43,950` updates, `58m 5s` total wall time, `44.4 min` across 6 training segments). All `17/17` receipt SHAs and six training segments verified, survival `0.498048913`, **zero late clips (`[0, 0]`)**, strict FP32 endpoint PASS (`Sim(N) = 4.23e-6`, `κ = 149.1`, `fp32_prob = 3.93e-6`, `FP64 inc decode = 3.05e-15`). Non-bitwise tolerance-qualified restart and initial/endpoint `σ_min` (`0.00164 -> 0.00367`) warnings retained. Immutable `39,555` / `162,017,280` continuation checkpoint (`training SHA 02e93f02...`, `master SHA 0b33f012...`) preserved for future `500M -> 1B+` continuation.
              - *Prospective scaling PASS:* `DEV 2M` uncooled `60/90/120M` NLL `3.38954 / 3.29201 / 3.22662` (`29.65 / 26.90 / 25.19` PPL), cooled `180M` **`3.01563` NLL / `20.40` PPL / `1.23056` BPB** (freq `2.25872`, rare `3.92328`), prospectively registered forecast `3.016874` -> error **`-0.001243` NLL (`0.04%`)**! Single-seed working fixed-token scaling baseline (`1.20` tokens/param).
              - *Long-context mixed:* `disjoint_128` `L128→1024` `2.89822 → 2.88087` (`18.14 → 17.83` PPL), `OFF G256→1024 = -0.00022`. Competing-successor `L1024 = 1.52684` (`4.60` PPL), `G128→1024 = -0.11673`. Witness activity `1.265 → 1.001 → 0.686 → 0.0129`, negligible `disjoint_128` witness delta. Vocabulary hubness `0.654`, mean token radius `34.15`, FFN residual gains `0.075 → 0.792`.
              - *Frozen capability diagnostics:* 4-choice DEV passage completion `58.98% → 67.58%` (`173/256`, endpoint margin effect `+2.106`, context-removed `26.56%`). Synthetic exact training overlap `0/1,024`, binding/overwrite `53.13%`, two-/three-hop `49.61% / 50.39%`. Passage improvement established descriptively; compositional reasoning unresolved at `180M` tokens.
              - *Next priorities (Codex-ranked):* (1) Resume immutable `step 39,555` (`162M`) continuation toward prospectively registered **`500M → 1B+` tokens**; (2) screen matched **`L=512–1,024` long-context continuation** branched from `step 39,555`; (3) run frozen `120M/162M/180M` causal diagnostics on witness dormancy & vocabulary hubness (before screening Rank 5 norm-bias cancellation or witness intervention). Retain lean-spend and baseline-reuse policy; no unrequested comparator training.
           7. **Stage 8A COMPLETE (2026-12-18, RF `150.11M s42` frozen diagnostics & `180M` public benchmarks — `stage8a/f0dba6d1...`, `results/public_evals/rf-s42-v5-180m/report.json`):**
              - *Stage 8A frozen diagnostics (`29,300 / 39,555 / 43,950`, 3 parallel `H100` workers, `9m 32s`, `0` omitted, `17/17` parent receipts verified; Codex overrides automated HOLD):*
              - *Park flat-witness rescue:* `disjoint_128 L1024 OFF−ON = +0.00597 / -0.00006 / -0.00002`, standalone witness accuracy `1.00% / 0.12% / 0.12%` (vs model `39.92% / 41.09% / 42.36%`). Early `120M` gain was pure smoothing on `neither` targets while harming every matched bigram stratum and competing successors (`-0.06304`). Causal prefix probes at `180M`: oldest-half donor swap `+0.00058` NLL (zero use past `L=512`), within-prefix permutation `+0.03926` NLL (`+0.1737` on `distant_only`); raw-span frozen bigram cache confirmed (`-0.00665 [-0.02717, +0.01108]`).
              - *Park frozen norm-bias `±0.05`:* Endpoint verify `+λ` tail/frequent `-0.02771 / +0.02457`, `-λ` `+0.02951 / -0.02268` — zero-sum trade-off worsening aggregate NLL across all 6 probes; top kNN hub (`id=284`) mean predicted rank `175–177` (not stealing predictions). **Stage 8B matched `18M`-token `L=1,024` cooldown fork from `step 39,555` DESIGN GO** (conditional on `4×1,024` H100 preflight).
              - *`180M` public zero-shot baseline (`public_eval.py`, `3m 15s` on `H100`, strict FP32):* `SciQ` `72.7%` (`64.4%` byte-norm), `ARC-Easy` `36.2%` (`34.4%`), `PIQA` `55.8%` (`55.0%`), `HellaSwag` `27.2%` (`28.2%` norm, `1.1857` BPB), `LAMBADA` `17.8%` (`1.2199` BPB), `WinoGrande` `50.5%`, `ARC-Challenge` `17.2%` (`21.4%` norm); `WikiText-103` matched BPB `1.42804 / 1.40825 / 1.40941 / 1.41021` at `L=128/256/512/1,024` (independently echoing the `L>256` plateau). Release-scale `350M–500M` remains on HOLD until Smart Gate passes.
         - **Stage 7 Follow-Up (Codex Order 5):** Unseen larger-size prospective scaling holdout / continuation (`150.11M -> 1B–3B` tokens from immutable `step 39,555` checkpoint) and future comparator runs ONLY when explicitly requested by the user (no unrequested `OLMo 3` training).
5. **[Rank 5] Vocabulary norm-bias cancellation** *(Phases 1–3 & [POST_PHASE3_DIAGNOSTICS.md](POST_PHASE3_DIAGNOSTICS.md))*:
   - *Why queued:* Squared-distance readout `(2γ/D²) pᵀe_v − (γ/D²)‖e_v‖²` adds norm bias, and rare-token gains (`-0.1708` vs frequent `-0.1141` on `B2 - ref`) confirm high leverage on rare tokens. Preserve `ARO-WF`'s `15×` lower vocabulary hubness (`0.016–0.020` vs `v0.4` `0.273–0.332`), which keeps the flat witness active.
6. **[Rank 6 — After the practical dense and MoE comparisons] Step 5 recursive multi-hop (`J4 -> J5`) & chronological overwrite** *(Phases 1–3 & [deep_reasoning_v1_report.md](../../results/deep_reasoning_v1_report.md))*:
   - **Re-entry after 4c.** Preregister a full six-run J4 repair and retain the original gates for comparison. Separate valid prefix, first broken edge, post-break drift and final output. Include a depth-three edge-two break, absent from the mixed DEV panel. On the five strong endpoints, valid prefixes alone contributed 0.141–0.143 to the all-hop mean and the example-weighted broken-hop mean was 0.0038–0.0211 (post hoc). Test optimization stability and prose leakage at both lengths. Require replicated readiness and separate head qualification before J5. Keep all six seeds in scope.
   - *Prior win:* Phase 1/2 proved `J4` multi-hop works (`81%` P2 / `78%` P3 oracle-depth; `77–89%` frozen `J4 -> J5` autonomous depth; zero-shot diagonal `C_p1/2/3_tmpl`) with zero LM degradation.
   - *Sequencing adjustment:* Do NOT make recursive reasoning a prerequisite for measuring the upgraded LM's initial size-scaling frontier; advance CPU generators, symbolic checks, and registration design in parallel, then dispatch as a separate registered track preserving all 5 Phase 2/3 root-cause fixes: (a) BPE token-offset >4 window mismatch (`"gi|ven"` -> offset 5), (b) `30×` synthetic-vs-LM backbone gradient imbalance, (c) step-0 replacement shock (`+0.09–0.18` nats) on `affine_overwrite`/`delta_rule`, (d) Step 3A `recursive_ctx_norm` `on_on` FP32 `Sim(N)` failure (`2.755e-4`), `p43` collapse, `a3042/a3043` bimodality, and `P3_eq` gate collapse (`0.0009–0.0041`), and (e) competing-successor interference.
7. **[Rank 7 — RETIRED in Stage 4a] Midpoint attention refinement (`midpoint_refinement=True`)** failed the Z15 M 60M screen. Keep the implementation for reproducibility.
8. **[Continuous Track] Throughput & equal-compute kernel engineering (`~2.9×` tok/s gap vs `GPT` + strict-FP32 `torch.compile` PR 4)** *(Phase 2 & [POST_PHASE3_DIAGNOSTICS.md](POST_PHASE3_DIAGNOSTICS.md))*:
   - `ARO-WF` trains at `~51.8k` tok/s vs historical `GPT-M` `153k` tok/s; Phase 2 PR 4 passed `6/10` strict-FP32 `torch.compile` parity checks. Profile alongside architectural stages and resolve the `4/10` parity edge cases independently of loss ablations.
   - **Aligned fast Hopper profile (H100 80 GB, Torch 2.16.0+cu132, `tmp/scripts/p1_p2_results/hopper_profile_bf16_full/report.json`).** All 12 configurations passed initial parity with no OOMs. AdamW reached 135,757 tok/s at 150M B256 L128 and 81,751 tok/s at 350M B128 L128. Three algebraic attention kernels consumed 38.7% and 32.5% of those steps, rising to 87.5% at 150M L2048. Muon improved final loss in these 120-step screens. Longer-run quality remains open.
   - **Staged BF16 attention follow-up, offline only.** The aligned bipolar rational-subquad path shares spatial Gram matrices and reuses causal pair scratch (256 MiB forward, 512 MiB backward maximum) across chunks. No quadratic activation is saved. Triton 3.9 SM90a lowering of the sweep shapes emitted BF16 WGMMA for all matrix kernels, with zero spills. Hardware timing, peak memory and training parity remain unverified. Preserve the preceding report and write new sweeps under `hopper_profile_wgmma`.

---

## Packed V=49,152 preparation (2026-12-19, local only)

- The flat algebraic stack now supports optional isolated EOD segments and bounded vocabulary panels. At L=128, the synthetic CPU parity probe for 150,627,833 and 350,190,481 parameters measured zero suffix probability change and zero prefix activation gradient in both modes. Strict maximum Sim(N) errors were 8.58e-6 and 9.54e-6. These are implementation checks only.
- Triton 3.9 and ptxas SM90a lowered 120 signatures with zero spill loads or stores and at most 82,944 B shared memory. TF32x3 readout products emitted m64n64k8 WGMMA. The separate `tmp/scripts/profile_h100_sota_v49k.py` targets `hopper_profile_sota_v49k/report.json`. It defaults to synthetic documents and accepts a verified packed corpus via `--corpus-subdir`. GPU parity, capture, throughput, memory and training quality remain unverified.

## Packed H100 throughput follow-up (2026-12-19)

- The pinned H100 80GB HBM3 baseline in `tmp/scripts/p1_p2_results/hopper_profile_sota_v49k/report.json` passed parity and EOD isolation in all 12 configurations with zero OOMs. With synthetic documents every 97 tokens, AdamW reached 97.7k/77.1k/56.0k tok/s at 150M and 70.4k/55.7k/40.3k at 350M for L=128/1024/2048. Its 65,536-row readout took 377.2 ms at 1.05 GiB peak allocation.
- **Local candidate, pending H100 measurements.** Fast panel readout reuses BF16 high and residual planes for three products per dot with FP32 accumulation and splits the long vocabulary reduction eight ways. Packed attention skips unreachable 64-token tiles and uses a 256-entry reduction for rows whose causal document prefix fits, retaining full reductions otherwise. Triton 3.9 SM90a compilation and disassembly covered 212 signatures with zero spill stores or loads and at most 82,944 B shared memory. The CPU interpreter measured exactly zero prefix gradients and suffix changes at L=1024 and 2048. A CPU simulation at V=49,152 and 65,537 passed the pinned readout loss and five derivative tolerances. GPU parity, graph replay, peak memory, throughput and training quality remain unmeasured for these changes. Preserve the pinned report when timing this candidate.

## Packed V49k native BF16 candidate (2026-12-19, local only)

- The newer pinned `tmp/scripts/p1_p2_results/hopper_profile_sota_v49k/report.json` supersedes the earlier timing at that path. H100 80GB HBM3, synthetic EOD every 97 tokens, 12/12 parity, zero leakage and no OOMs. At L=128/1024/2048 the compensated implementation reached 159.5/147.1/142.7k AdamW and 154.5/142.9/139.0k Muon tok/s at 150M, 97.9/91.6/89.0k and 88.6/83.6/81.6k at 350M. Its 65,536-row readout took 117.1 ms at 1.14 GiB.
- Fast candidate uses single-product BF16 panels with FP32 accumulation, saved tie correction, BF16 dot gradients, a fused 8×64 geometric FFN with 16 hidden channels, packed projection splits and grouped long-prefix fallback checks. Preserve FP32 residuals, geometry reductions and master parameters. The profiler writes to `hopper_profile_sota_v49k_native`, includes L=512, and uses two ordered 32,768-token graph microbatches for 350M 65,536-token updates.
- Offline Triton 3.9 SM90a PTX and SASS passed 236 signatures, zero spills, at most 82,944 B shared. Single-sequence CPU probes at both full sizes and L=128/512 passed the pinned gates (worst relative gradient L2 0.00515, strict/fast Sim(N) errors 1.15e-5/0.01732 or less). Both EOD metrics were exactly zero, also in separate packed Triton interpreter checks at L=512/2048. A reduced CPU screen (two layers, 8×8 geometry, scalar width 64, V49k, B1 L16, seed 42, synthetic, 120 steps) showed finite gradient norms and final-20 mean fast minus strict loss +0.00090 AdamW and −0.00184 Muon. This checks operand rounding only. H100 throughput, peak memory, graph replay, full-scale convergence and real-data quality are pending.

## Packed V49k scalar residual and attention follow-up (2026-12-19)

- **Pinned native baseline.** `tmp/scripts/p1_p2_results/hopper_profile_sota_v49k_native/report.json` records 32/32 passes on H100 80GB HBM3 with synthetic EOD every 97 tokens. At 65,536 tokens per update, L=512/2048 reached 182.3/175.6k AdamW and 179.1/172.7k Muon tok/s at 150M, 110.4/107.3k and 106.9/104.0k at 350M. Preserve this report for comparison.
- **Local candidate.** Fast Hopper stores scalar residuals and attention/FFN output projections in BF16. Spatial residuals, RMSNorm arithmetic, residual gain reductions and master weights stay FP32. Packed attention adds a half-tile-aligned 128-key window with 256-key and full fallbacks, and combines scale gradients in the bipolar kernel. Geometric FFN backward now accumulates four tokens per partial. Native NLL gathers its target and uses 2,048-entry forward tiles. A 4,096-entry backward tile consumed 254 registers, so retain 1,024. Muon math and the two 32,768-token microbatches for 350M at 65,536 are unchanged.
- **Local evidence.** Triton 3.9 SM90a PTX and SASS passed 242 signatures with zero spills and at most 82,944 B shared memory. Single-sequence CPU checks at both sizes and L=128/512 passed the benchmark gates. Worst relative gradient L2 was 0.01133, worst strict/fast Sim(N) errors were 1.24e-5/0.01895. EOD deltas and prefix gradients were exactly zero, including packed Triton interpreter checks at L=512/2048. On the same reduced 120-step CPU screen described above, final-20 mean fast minus strict loss was −0.00348 AdamW and −0.00162 Muon with finite norms. This is a rounding screen. CUDA Graph replay, H100 timing and memory, full-size training parity and real-corpus performance remain unverified.

## Preference coverage and grading review (2026-12-25, offline)

- The historical SimPO telemetry reconciled with 64 updates. On 128 separate diagnostic prompts, checking the same saved answers more strictly changed the SFT04 and pref01 pass counts from 29 and 34 to 21 and 25. The paired 95% interval across 12 families includes zero (−2.4 to +11.6 percentage points).
- At the 1,024-token campaign cap on the revised dev panel, the same historical checkpoints scored 24 and 27 correct with valid stops out of 128. Seven gains and four losses give a paired 95% family interval of −2.4 to +9.3 points. Ranking fell from 92 to 91. Neither model trained on the new pairs.
- The v5 SFT parent ranked complete two-line copies over repetition on 11/11 prompts and stopped after the first line on all 11. The [version 2 recipe and audit](../../configs/posttrain/PREFERENCE_V2_AUDIT.md) cover missing contrasts, independent task checks and the prior SFT scan. The revised parent screen measured 93/128 rankings and 41/128 successful generations. These are diagnostic baselines. No v5 preference training, locked confirmation or scoreboard change.
- Independent checks confirmed all 1,920 targeted fixture labels. On 53 sampled v5 pairs, packed, standalone and scored-position rankings agreed. A tiny CPU model completed all 64 fixture updates and reproduced the final weights after a step 32 restart. Small multithreaded optimizer differences are documented in the audit.

## SFT v5 corpus review (2026-12-25, offline)

- [Audit and rebuild checks](../../configs/posttrain/SFT_V5_CORPUS_AUDIT.md) cover all 773,628 packed records. Thirty complete B01 Hermes call-only records appear inside scheduled SFT conversations. Exclude these from claims of independent post-SFT evaluation.
- Replay of the new build policy blocked those 30 targets. Preserve v5 and its preference parent. Verify a separately versioned release before claiming a data improvement. This review ran no training and made no change to the scaling scoreboard.

## SFT v6–v8 corpus checks (2026-12-25 to 2026-12-26)

- V6 had zero complete held-out matches across 788,044 demonstrations and 57,960 held-out examples. Blind review still found 59 failures in 280 examples and two more in the diagnostic sample. The interrupted run is outside the selected lineage.
- V7 exposed nondeterministic admission from randomness and unordered inputs. Matching totals also hid substitutions. Compare ordered tokens, masks and schedules across independent builds. Policy v10 reproduced 100,676,324 scored positions over 4,093 scheduled updates. Its independent property checks passed on 503,119 rows.
- Published V7 stopped before calibration. A random sample found 41 failures and one uncertain case in 250 demonstrations, plus six targeted failures. Policy v11 excluded all 47 known failures and retained the 220 passes in replay. No training gain was established. The original audits and replay commands are in Git at `ca19f9e`.

## CD2 SFT v9 inventory and admissions (2026-12-27)

- The [source inventory and first preview](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md) cap the proposed larger comparison at 23,068,672 scored tokens. Natural dialogue supply is binding. Keep the shorter 16,777,216-token recipe and hold both for review.
- Two independent uncached passes on 107,667 transformed Python candidates agreed on all 107,362 resolved outcomes. Exclude 305 resource or unstable cases, including three differing outcomes. Preserve the v5 parent. No training, evaluation or scaling result follows from this check.
- **Reject v9 preview 1.** Among 1,300 blind draws, 201 failed and 20 remain uncertain. The weighted estimates of 12.98–13.70% of rows and 14.63–16.01% of scored tokens exceed both limits. Python failed 31 of 100 despite executable checks. Replace ungrounded local updates, remove overlapping greetings, and require individual admission for Python and natural chat before a fresh sample. The [audit](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md) records the separate 44 targeted cases and sampling uncertainty.
- Replaying the historical v8 manifest through the new loss attribution code counted 100,700,867 shifted targets across 131,872 complete windows and four simulated ranks. The 21 trailing windows stay outside the schedule. This is an offline accounting control.

- The [natural dialogue census](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md#natural-dialogue-after-individual-review) covered 12,041 conversations including the remaining WildChat rows in the pinned Tülu split. After exclusion, 7,708 supplied 1,703,851 scored tokens, including 150,163 in multi-turn exchanges. Keep only the 16,777,216-token arm in contention. Check actual packed exposure and blind sample quality before approval.

- [Input reconciliation](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md#reconciliation-before-selection) reproduced 169,622 rendered review candidates and 105,196 records shared with preview 1. Preserve distinct source identifiers for judging 523 requests shared across rewrites and summaries, then deduplicate before training. The 10,366 future records and negative controls leave 1,701,791 dialogue tokens pending final exclusions. This is a feasibility check only.

## CD2 SFT v9 readout qualification (2026-12-27, CPU)

- The [frozen probe](../../configs/posttrain/SFT_V9_QUALIFICATION.md) failed the strict five-transform gate on the unmodified CD2 parent at 1.680e-4. Removing the analytically common squared norm before gap subtraction brought the maximum to 7.033e-6 in FP32. QR widening alone did not fix it.
- On 192 positions, maximum probability error against FP64 fell from 2.099e-4 to 3.481e-6 on CD2 and from 2.001e-4 to 3.211e-6 on v5. Keep readout version 2 in matched campaign controls and preserve historical checkpoints. The pre-existing large final displacement warning remains. No training or GPU qualification follows from this result.

- [Retention accounting](../../configs/posttrain/SFT_V9_QUALIFICATION.md#matched-retention-inputs) reproduced exact target counts and bytes on the B01 raw, long, LAMBADA and WikiText-103 panels. The per-document receipt replay used artificial losses only. No locked predictions or SFT updates were made.

## 3. Structural Dead Ends vs. Single-Scale Negative Screens

### Structural Dead Ends (Do Not Re-Run Without Fixing the Root Mechanism)
1. **Single-channel embeddings (`C=1`, even with `N=512` and body-matched `W-Gram`)** *(Phase 2)*: Trailed `C=64, N=8` by `+1.26` NLL (`C=1, N=64, K=64 qr` also trailed `C=8, N=64, K=64 qr` by `+0.1305` NLL at 18M); ARO requires `C >= 4–8` channels for equivariant channel mixing.
2. **Naive unscaled joint LM + synthetic training (`30×` gradient norm mismatch)** *(Phase 3 Step 4)*: Produced `8,100/8,100` (`100%`) clipped steps and chance accuracy across all `27/27` runs.
3. **Raw `1e-6` prob / `1e-5` log-prob FP32 CUDA static-vs-eager parity on trained sharp models** *(Stage B)*: Tighter than eager FP32's own `B=3` vs `B=1` cuBLAS jitter (`6.38e-6` prob / `3.43e-5` log-prob); permanently superseded by two-tier `trained_static_parity_v2` (FP64 `<= 1e-12` + FP32 `<= 2e-5` / `1e-4`).

### Single-Scale Negative Screens (`15.36M` Params / `36M` Tokens Only — Revisit Only at Larger Scale or With New Hypothesis)
1. **Lowering peak LR alone (`LR=0.002` at `WD=0.05`)** *(Stage B1 36M)*: `+0.00343` NLL worse than Baseline (though optimal peak LR will naturally drop at larger parameter/token scales!).
2. **Algebraic readout `p=256` on top of Separate Q/K** *(Stage B1 & B2A 36M)*: Alone gave `-0.00765` NLL; combined with Separate Q/K at 36M it interacted negatively (`+0.00166` worse than Separate Q/K alone).
3. **Single-mechanism DL overlays (`stage_b1` & `stage_b2b_wd0125` at `36M` only)** *(Stage B)*: Alone, `readout_softmax` (`+0.00359`) and `attn_softmax` (`+0.00464`) lost to pure geometry; on top of `Separate Q/K + Lower WD` at 36M, `readout_exp` (`-0.00324`, failed promotion), `scalar_silu` (`+0.00181`), and `attn_softmax` (`+0.00644`, severe warnings) all failed (`selected_dl_overlay = null`). *Note:* Tested only at `15.36M / 36M`, NOT yet at `180M+` or larger model widths where scaling slopes could diverge.

---

## 4. Running Scaling Frontier Scoreboard (`~15.3M` Params, FineWeb-Edu `V=4,096`, 3-Seed Means)

*(Compare models ONLY within the same evaluation panel! The `Fresh Locked 2M / Prose Fresh` block is the verified matched-panel comparison across all three models.)*

| Model | Panel | 36M NLL | 60M NLL | 60M PPL | 60M BPB | NLL / Doubling (`36→60M`) | `L=1,024` PPL (Wit ON / OFF) | Train tok/s |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `GPT-M` (`15.30M`) | **Fresh Locked 2M** *(matched)* | `3.6922` | `3.5438` | `34.60` | `1.4792` | `0.2014` | — *(historical prose `161.1`)* | `153,383` |
| `ARO-WF` Baseline (`ref`, `36×8`, `WD=0.05`) | **Fresh Locked 2M / Prose Fresh** | `3.8764` | `3.7458` | `42.34` | `1.5635` | `0.1772` | `32.36` / `72.57` | `~52,800` |
| **`ARO-WF` Separate Q/K + Lower WD (`b2_qk_wd0125`)** *(verified 60M baseline)* | **Fresh Locked 2M / Prose Fresh** | **`3.7391`** | **`3.6061`** | **`36.82`** | **`1.5052`** | **`0.1804`** | **`27.22` / `40.50`** | `~51,800` |
| `GPT-M` (`15.30M`) | Historical FINAL / prose | `3.6523` | `3.5021` | `33.18` | `1.4449` | `0.2038` | `161.1` (collapses) | `153,383` |
| `ARO-WF` Baseline (`36×8`, `WD=0.05`) | Historical FINAL | `3.8374` | `3.7045` | `40.63` | `1.5284` | `0.1803` | `37.1` / — | `53,529` |
| `ARO-WF` Baseline (`ref`, same model) | DEV 2M / Step 2 DEV | `3.8331` | `3.6978` | `40.36` | `1.5089` | `0.1837` | `35.51` / `81.71` | `~52,800` |
| `ARO-WF` Separate Q/K (`c5_sep_qk`) | DEV 2M / Step 2 DEV | `3.7214` | `3.6053` | `36.79` | `1.4712` | `0.1576` | `32.14` / `34.20` | `~51,600` |
| `ARO-WF` Separate Q/K + Lower WD (`b2_qk_wd0125`, `36×8`) | DEV 2M / Step 2 DEV | `3.6946` | `3.5579` | `35.09` | `1.4518` | `0.1855` | `29.62` / `44.94` | `~51,800` |
| `ARO-WF` P1 Control (`36×8` K=8 MGS) | DEV 2M / Step 2 DEV | `3.6936` | `3.5561` | `35.03` | `1.4511` | `0.1865` | `30.09` / `41.46` | `52,330` |
| `ARO-WF` P1 Efficiency Challenger (`12×32` K=32 QR) | DEV 2M / Step 2 DEV | `3.6406` | `3.5100` | `33.45` | `1.4323` | `0.1771` | `29.00` / `31.23` | **`59,679`** |
| **`ARO-WF` P1 Working Baseline (`8×64` K=64 QR)** | **DEV 2M / Step 2 DEV** | **`3.6185`** | **`3.4893`** | **`32.76`** | **`1.4239`** | `0.1753` | **`28.54` / `29.24`** *(s44 `27.71`)* | `51,549` |
| **ARO-WF R4-A (`8×64` QR, rational_subquad)** | DEV 2M / Step 2 DEV | 3.6165 | 3.4862 | 32.66 | 1.4226 | 0.1768 | 27.79 / 28.39 | ~48,925 (60M path) |
| **ARO-WF P3 Frozen (`Z15`, M `15.37M`)** | DEV 2M / Step 2 DEV | **3.6090** | **3.4814** | **32.51** | **1.4206** | 0.1731 | **27.58** / 29.00 *(disj `27.74`)* | `46,962` |
| **ARO-WF Stage 2b Opt-In (`stage2b_aro_m_z15`, M `15.37M`)** | DEV 2M / Step 2 DEV | 3.6126 | 3.4848 | 32.61 | 1.4220 | 0.1734 | **27.38** / 28.69 *(disj `27.84`)* | **`102,549`** *(amort `92,948`)* |
| **ARO-WF Stage 3B control (`ctrl_z15`, M `15.37M`)** | DEV 2M / Step 2 DEV | 3.6131 | 3.4852 | 32.63 | 1.4222 | 0.1735 | 27.76 / 29.93 *(disj `27.96`)* | `100,422` *(amort `91,636`)* |
| ARO-WF Stage 4a midpoint (retired) | DEV 2M / Step 2 DEV | 3.6998 | 3.5678 | 35.44 | 1.4559 | 0.1792 | 31.96 / 40.68 *(disj `31.20`)* | `89,954` |
| ARO-WF Stage 4b `12×32 QR` (retired) | DEV 2M / Step 2 DEV | 3.6347 | 3.5064 | 33.33 | 1.4308 | 0.1740 | 28.50 / 31.37 *(disj `28.62`)* | `111,797` *(equal-time trunk)* |
| OLMo 3 M (15.40M, 5C/D) | DEV 2M / disjoint_128 A / B | 3.6087 | 3.4704 | 32.15 | 1.4161 | 0.1877 | 35.89 / 30.47 (native / YaRN) | `148,194` |
| OLMo 3 L (46.22M, 5C/D) | DEV 2M / disjoint_128 A / B | 3.4911 | 3.3445 | 28.35 | 1.3647 | 0.1990 | 27.23 / 25.58 (native / YaRN) | `54,628` |
| ARO-WF M (5E Track C) | DEV 2M / disjoint_128 | — | 3.4908 | 32.81 | 1.4244 | — | 25.27 / 27.92 | `21,911` (4×1024 only) |
| OLMo 3 M (5E Track C) | DEV 2M / disjoint_128 | — | 3.4777 | 32.38 | 1.4191 | — | 28.05 (YaRN) | `78,036` (4×1024 only) |
| **ARO-WF Stage 6 Decoupled Z (M `15.37M`, context control)** | DEV 2M / disjoint_128 | **3.5837** | **3.4595** | **31.80** | **1.4117** | 0.1685 | **27.54** / **27.54** *(cache `27.63`)* | `102,624` |
| **ARO-WF Stage 6 Decoupled Z (L `46.23M`, context control)** | DEV 2M / disjoint_128 | **3.4952** | **3.3631** | **28.88** | **1.3723** | 0.1793 | **24.94** / **24.94** *(cache `24.57`)* | `53,043` |
| **ARO-WF Stage 6b Combined RF (M `15.37M`, working DEV parent)** | DEV 2M / disjoint_128 | **3.5710** | **3.4476** | **31.42** | **1.4068** | 0.1675 | **26.82** / **26.82** *(cache `27.01`)* | `91,673` |
| **ARO-WF Stage 6b Combined RF (L `46.23M`, working DEV parent)** | DEV 2M / disjoint_128 | **3.4769** | **3.3467** | **28.41** | **1.3656** | 0.1766 | **24.66** / **24.66** *(cache `24.20`)* | `47,479` |
| **ARO-WF Stage 7 Gate C `BF16-B` (L `46.23M`, `s42`, H100, FP32 reload)** | DEV 2M / disjoint_128 | **3.4754** | **3.3446** | **28.35** | **1.3648** | **0.1774** | **24.39** / **24.39** | H100 `BF16-B` |
| **ARO-WF Stage 7 `150.11M` (`18L/736d`, `s42`, `180M` cooled, FP32 reload)** | DEV 2M / disjoint_128 | `3.2266` *(120M uncooled)* | **`3.0156`** *(180M cooled)* | **`20.40`** | **`1.2306`** | — | **`17.83`** / **`17.83`** | `~70k` amort (`78.5k` steady) |
| **ARO-WF Stage 6 Decoupled Z (M Track C)** | DEV 2M / disjoint_128 | — | **3.4650** | **31.98** | **1.4139** | — | **24.99** / **24.99** *(cache `24.13`)* | `21,915` (4×1024 only) |
| `GPT-M` (`15.30M`, P3 3-seed) | DEV 2M / disjoint_128 | 3.6439 | 3.4924 | 32.87 | 1.4251 | 0.2055 | 145.40 *(disj, collapses)* | `148,856` |
| **ARO-WF P3 Small (`Z15`, S `5.92M`)** | DEV 2M / disjoint_128 | 3.6881 | 3.5757 | 35.72 | 1.4591 | 0.1524 | 30.71 / 32.70 | `69,792` |
| `GPT-S` (`5.93M`, P3 3-seed) | DEV 2M / disjoint_128 | 3.7333 | 3.6093 | 36.94 | 1.4728 | 0.1682 | 199.06 *(collapses)* | `308,527` |
| **ARO-WF P3 Large (`Z15`, L `46.23M`)** | DEV 2M / disjoint_128 | **3.5621** | **3.4219** | **30.63** | **1.3963** | **0.1902** | **26.36** / **27.60** *(cache `26.08`)* | `27,526` |
| `GPT-L` (`46.21M`, P3 fixed-LR `0.001`*) | DEV 2M / disjoint_128 | 3.7863 | 3.5007 | 33.14 | 1.4285 | 0.3875 | 85.16 *(collapses)* | `70,379` |
| **ARO-WF P3 M-Width 12L (`21.84M`)** | DEV 2M / Step 2 DEV | 3.5911 | 3.4601 | 31.82 | 1.4119 | 0.1776 | 27.44 / 28.40 | `34,551` |

## CD2 SFT v9 evaluation rehearsal (2026-12-27, CPU)

- The [transfer protocol](../../configs/posttrain/SFT_V9_TRANSFER.md) replayed the B01 prefixes and 1,952 target and foil paths on 1,856 draft prompts. A recorded-response fixture passed the entire generation and transcript round trip for 1,760 greedy comparison and intervention paths and 480 separate readiness paths in 85 batches. The fixture supplied its own test and likelihood verdicts. These counts measure protocol coverage only.
- Keep release review pending. The draft has no candidate outputs. The worker now records distinct attempt IDs, binds production resumes to settled attempts and rejects calibration checkpoints as ancestors. Targeted tests rejected substituted histories, invalid stops, mismatched sandbox votes, duplicate dispatches, modified settlements and changed training lineage.

## CD2 SFT v9 screening and recovery (2026-12-27 to 2026-12-28)

The [preview audits](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md) found that
71 of 74 random failures had survived the previous preview without a formal
decision. Both [reviewer calibration attempts](../../configs/posttrain/SFT_V9_DIAGNOSIS.md)
failed. The independent diagnosis covered 1,000 approvals and 63,738 generated
demonstrations. The 1,954 original wire exclusions and 350 diagnostic holds
remained in force. The [recovery snapshots](../../configs/posttrain/sft_v9/README.md)
preserve the reviewed inputs. Replay matched all 177,418 preview records.
The inventory of 20,264 single-turn candidates was unreviewed supply.

## CD2 SFT v9 private comparison, preview audit (2026-12-28 UTC)

- The [private decision](../../configs/posttrain/SFT_V9_TRIAL.md) permits one two-pass comparison with v5 using the original gross limits. The stricter release evidence remains insufficient. Keep both failed reviewer qualifications, all 2,304 prior holds and the future data reservations.
- In the 1,300-row stratified preview, 104 examples failed and 24 were uncertain. The weighted estimates ranged from 4.95% to 6.01% of rows and 5.47% to 7.59% of scored tokens, depending on how uncertainty is counted. A separate 32 targeted examples were reviewed. Two independent Sol medium votes per item and 77 Astra medium dispute checks preceded adjudication. Retire every adverse vote, even after a favorable ruling.
- The sample contained zero adverse decisions in 320 generated examples, two uncertain in 100 imported math examples and eight failures plus two uncertain in 100 imported Python examples. A further 100 Python examples had seven failures plus three uncertain. Both the original and combined Python readings are at the 10% ceiling. Keep the original sample denominator. Withdraw related examples involving unbounded integer roots, case comparison and recursion, and admit no new Python reserve examples.
- The revised preview excluded 1,525 rows and used 1,360 previously screened replacements with two additional independent passes each. All 63,738 generated examples passed template checks. Of 177,112 total examples, the first packing scheduled 16,784,704 scored positions in 790 complete updates. This stage measures the inputs only. No model comparison or promotion. Modal CPU spend stays at $1.384169.

## CD2 SFT v9 private comparison, packed audit (2026-12-28 UTC)

- The packed draw covered 1,300 scheduled records plus 28 separate diagnostics. Two Sol medium readers per record and an independent Astra medium check of all 90 disagreements preceded adjudication. The random sample had 118 failures and 26 uncertain decisions. The weighted ranges are 5.13–6.36% by row and 6.17–8.07% by scored position. The conservative 95% row interval extends to 11.45%. Only the private point-estimate test passed. Both 1,300-row samples reproduce from their specified seeds.
- Counting uncertainty, the sample had 0/320 generated, 8/100 imported Python, 6/100 imported math and 34/100 WildChat defects. The dialogue risk remains substantial. Retire all 196 wires with any adverse vote, including favorable adjudications. An independent double read of all 289 rows outside the first schedule held back 18 more. Three generated holds require 25 additional withdrawals to rebuild a strict subset of the tested templates.
- Also exclude 201 possible relatives of missed recursive depth and character-by-character lowercasing errors, including three already held. This leaves 25,778 scored positions of headroom above one pass using previously screened replacements. Recheck the packing, exact exposures and charged changes before admission. No training or promotion.

## CD2 SFT v9 private comparison, corrected inputs (2026-12-28 UTC)

- The first rebuild stopped before packing. With the broad Python filter the code share was below 29%. The filter also matched explicit size limits and calls on entire words. Two new blind Sol medium reviews of each of these 78 potential false positives agreed to pass 70, worth 7,620 tokens. Keep the other eight on hold, including a ballot later reported as a transcription error. Preserve all 196 packed and 18 tail holds. No new Python reserve rows.
- The builder also charged absent optional packing headroom as a required domain allocation. For scored requests, check the mandatory total, actual mixture and independent source budgets. The one-point tolerance, complete update requirement and scheduled mixture test are unchanged. Preserve the failed first build and both builder hashes. The final preview has 4,872,282 code tokens out of 16,798,972 (29.003%). Actual scheduled shares remain to be checked separately.
- All 177,100 token and mask identities matched the preview. The independent template census checked all 63,710 generated rows. All 1,715 replacements relative to the initial preview had two positive votes, no prior negative match or held-out identity and no property failure. Recovery coordinates cover all 113,390 imported rows from 13 sources. This remains a private experiment.

## CD2 SFT v9 private comparison, final schedule (2026-12-28 UTC)

- The [trial results](../../configs/posttrain/SFT_V9_TRIAL_RESULTS.md) record schedule `02e45223` and manifest `2eaee7c0`. Two builds matched on all substantive contents. Rebuilding the 17 inputs from a clean Git export with the original source files matched byte for byte. Preserve the source mirror and the [recovery instructions](../../configs/posttrain/sft_v9/README.md).
- One pass schedules 176,870 examples, 188,185 actions and 16,777,414 scored tokens. A global batch permutation repeats them once. The two passes cover 1,580 steps and 33,554,828 scored tokens. Code is 29.004% and natural dialogue is 9.790%, including 161,633 scored positions in 691 multi-user-turn conversations per pass. No scheduled wires matched the prior exclusion list or held-out examples. Shared spans include common code helpers and tool schemas.
- Against the original packed draw, 574 examples dropped out and 621 entered the prefix. Charging all entrants and giving no credit for drops yields 6.71% by row and 8.47% by scored token. Charging the cumulative preview changes yields 6.98% and 8.95%. Both pass only the private point-estimate rule. Keep the high WildChat error rate, failed reviewer challenge and interval uncertainty visible. Independent review and GPU measurements remain open. Campaign cost is still $1.384169.

## CD2 SFT v9 matched checkpoint controls (2026-12-28 UTC)

- The worker's lineage and release reader accepted cooled CD2, v4 and v5 against the final trial build on CPU. Each has 717,923,913 FP32 parameters and the same B01 corpus and tokenizer identities. The historical file named `sft04` failed the digest check before loading. The actual configured v4 control at step 2,791 was retrieved from `aro-runs` and matched `9232c813`.
- [Numerical controls](../../configs/posttrain/SFT_V9_QUALIFICATION.md) on v4 reproduced the improvement from canceling the common offset. Maximum probability error against FP64 fell from 1.354e-4 to 3.601e-6. Five-transform maximum and incremental errors were both 3.695e-6 with no incremental top-choice changes. This diagnostic adds no score to model selection. No new Modal worker charge.

## CD2 SFT v9 independent review (2026-12-28 UTC)

- A fresh context-free Sol medium reviewer used the shared SFT review skill at `c42662f` and approved one private comparison, conditional on measured calibration and budget and evaluation checks. Scope covers release `a7444ec0`, runtime `0fccaf96` and controller `02c7c805`. No publication authority.
- Independent checks reproduced both draws, all 2,600 sampled and 60 targeted decisions, replacement charges and all 177,100 wires. Four serving traces matched, including observations and final turns. The 154 local fixture passes were supplemented by the two distributed cases verified in the complete Bazel test record. No blockers remain on this revision. The next steps require real hardware qualification.

## CD2 SFT v9 private volume verification (2026-12-28 UTC)

- Approval `5accd8fe` passed host validation. The 27-file private build under `aro-runs/posttrain/data/pt_cd2_v9_trial_01` includes the review evidence and transfer protocol. [Trial publication](https://modal.com/apps/avatraxiom/main/ap-Km2p7yYqbtUljDgQ6ZINZ3) reproduced the release from the volume and verified CD2, v4, v5, B01 and both sets of public suites on CPU. Attempt `trial-publish01` returned in 55.36 seconds. Settlement verified an empty container list and charged $0.002610, bringing total campaign accounting to $1.386779. This step made no weight updates.

## CD2 SFT v9 first inference calibration (2026-12-28 UTC)

- [Trial inference calibration](https://modal.com/apps/avatraxiom/main/ap-2ahJZp9VQR8UORfC5Xknxy) passed on one 80 GB H100 in strict FP32. Maximum incremental error was 5.007e-6 with zero top-choice changes. Chain, short and sampled rates were 1,209, 1,141 and 1,117 positions/s at batch 32. Warm verifiers averaged 0.981 seconds. The worker exited, teardown returned an empty list, and the $0.224993 charge brought the campaign to $1.611772.
- The independent pricing replay stopped SFT before the optimizer trial. The full $18.596427 assessment forecast requires $26.231044 with reserves against a $15 phase limit. Generation takes 11,030 of almost 14,183 forecast H100 seconds. Prioritize exact inference speed and preserve all evaluation workloads. No v9 weights exist.

## CD2 decode diagnosis, replay (2026-12-28 UTC)

- The [fixed-input diagnostic](https://modal.com/apps/avatraxiom/main/ap-ULZ128Xhn8h60hB3fc1SGR) used the cooled parent, strict FP32, a development probe and two forced EOD resets. At 32 rows and capacities 1,358 and 846, the compiled layer path rose from 1,110 and 1,129 to 2,386 and 2,785 positions/s under CUDA graph replay. Direct and captured calls at each shape agreed on all tested probabilities and top choices. Eager layers under capture were slower. Across capacities rounding differences reached 3.81e-6, with zero changed top choices. Avoid changing capacity within a trajectory.
- Separate diagnostic receipts are ineligible for admission. No SFT performed. Empty container list and a $0.109513 charge bring campaign accounting to $1.721285. The first reviewed runtime is preserved at revision `3c8ec848ac0c`.

## CD2 decode diagnosis, batch size (2026-12-28 UTC)

- The [second fixed-input diagnostic](https://modal.com/apps/avatraxiom/main/ap-DqcxRupQNOZgMwhmIps0ns) compared 32, 64 and 96 rows at the same 334-token prefix. At capacity 1,358, captured rates were 2,420, 3,385 and 3,459 positions/s. The 96-row batch used 51.1 GiB for a 2.2% gain over 64 rows at 35.3 GiB. At 64 rows, capacity 846 reached 4,201 positions/s and 2,048 used 49.3 GiB. This is a fixed-prefix measurement, excluding prefill and sampling.
- Compiled and captured steps at the same shape matched exactly on all recorded probabilities and choices. Across batch shapes and capacities the largest sampled probability difference was 6.68e-6 with zero changed top choices. Select 64 rows for full calibration, subject to renewed review and verification. Empty container list and a $0.121028 charge bring campaign accounting to $1.842313. No training or model scoring.

## CD2 integrated decoder checks (2026-12-28 UTC)

- [Development probe](https://modal.com/apps/avatraxiom/main/ap-dMqKjnFCEGXEHMo14dXAX0) with the revised worker `01a92b4f` matched direct compiled actions, log probabilities and stops on full and partial 64- and 17-row batches, both greedy and seeded. Greedy path checks exercised four replays per shape. Maximum errors against eager and full prefix were 2.861e-6 and 1.252e-6, with zero changed top choices.
- At capacity 2,048, a 1,024-token prefix exercised six graph replays with forced inputs. A separate greedy comparison with a 2,032-token prefix matched exactly. It allocated 71.16 GiB and reserved 78.01 GiB on the 80 GB H100. That is a tight memory case. Both measurements used the cooled parent. Neither qualifies the paid evaluation. The container list was empty and $0.109658 brought campaign accounting to $1.951971.
- Repeated CPU controls on CD2, v4 and v5 reproduced the earlier numerical results with the current files. All 255 repository tests and 188 coverage targets passed. An independent Sol medium protocol review reconciled all 864 input judgments, 1,952 reference and foil paths, 1,760 transfer and intervention paths and 480 readiness paths. Approved digest `105ed6fe` is conditional on formal calibration and per-checkpoint verification. The task roster is unchanged.

## CD2 SFT v9 revised evaluation review (2026-12-28 UTC)

- A fresh context-free Sol medium reviewer used the shared SFT review skill at `e3ef938`. The reviewer reconstructed the sampled identities and raw decisions, all replacement approvals, 4,409 exclusions, the 41,244 imported Python program hashes, every scheduled wire, the two-pass order and transfer scoring controls. All 110 selected tests passed.
- Approval `bd416680` covers one private trial on unchanged release `a7444ec0`, revised runtime `01a92b4f` and controller `2e194cdb`. The source snapshot is at revision `597ec7ca89e9`. Preview Python remains at its limit. Preserve the risks in [the results](../../configs/posttrain/SFT_V9_TRIAL_RESULTS.md). The review requires fresh measured calibration before training and retains all evaluation and cost gates.

## CD2 second private volume verification (2026-12-28 UTC)

- The [CPU verification](https://modal.com/apps/avatraxiom/main/ap-eOtBQdiGvhrzrgTuOKftTA) checked all 27 files at the new approval-specific path and revalidated controls on the volume in 38.84 seconds. Attempt `trial-publish02` left no containers. The $0.001884 charge brings settled accounting to $1.953855. The first approval and its measurements remain separate.

## CD2 measured evaluation fits the private comparison (2026-12-28 UTC)

- [Trial evaluation calibration 2](https://modal.com/apps/avatraxiom/main/ap-PZcMoWIcmttXeTZzAiqRgL) passed at 64 rows on one 80 GB H100 in strict FP32. It exercised four exact replays, with maximum incremental error 6.884e-6 and zero changed top choices. Chain, single and sampled rates reached 3,094, 3,531 and 2,596 positions/s, including prefill, sampling and transfer. Warm sandbox calls averaged 1.145 seconds. The same development panel matched the earlier measurement.
- Pricing the complete workload yields $10.357152 before reserves and $14.988200 across all pending dispatches including reserves. This meets the $15 limit with $0.0118 to spare above the reserves. The optimizer calibration is eligible. Attempt `trial-evalcal02` charged $0.222271, bringing the total to $2.176126. No containers remained.

## CD2 four-rank SFT qualification (2026-12-28 UTC)

- [Optimizer trial](https://modal.com/apps/avatraxiom/main/ap-lGmeWF3lcO3l6ICh9hhXaY) passed on four H100s in strict FP32. All ranks matched direct and captured gradients on consecutive masks. Across ranks the maximum action probability and log probability errors were 1.1504e-5 and 3.9459e-5. Relative gradient error was 4.635e-5 and relative update error 0.001325. The monitored step and reload checks matched exactly. Peak allocation and reservation reached 25.70 and 42.88 GiB.
- Four disposable steps covered 83,987 scored tokens as predicted and 262,144 positions, with no clipping. Initial and final probe errors were 7.212e-6 and 6.676e-6. The inherited final displacement warning stayed near 7.16. Warm throughput was 4,273.49 positions/GPU/s. Attempt `trial-sftcal01` includes the allocation wait in a conservative $1.618024 charge, giving $3.794150 total. Teardown showed no containers.
- Calibration `846057da` qualifies the 1,580-step schedule. Production forecast $32.165762 and training reservation $38.945167 give $57.727517 including earlier charges and the entire $14.988200 evaluation reserve. No calibration weight is eligible for reuse.

## CD2 preemption and verified continuation (2026-12-28 UTC)

- [First production worker](https://modal.com/apps/avatraxiom/main/ap-ZaOWpxDHEOO5IG1v2icbMn) committed step 395 of 1,580, with 8,374,300 scored positions. Its first four steps matched qualification exactly on the measured optimizer and loss fields. All eight intervals reconciled. Sim(N) maximum error at 395 was 1.836e-5. No gradients clipped. The initial final-layer displacement warning persisted.
- Modal preempted the worker after update 464. The platform attempted to restart the same request despite application retries being disabled. The claim check refused the duplicate. Two independent streams of both saved files matched resume digest `98ac73d0` and inference digest `d1ae1139`. The 69 later updates, covering 1,459,911 scored tokens, are diagnostic only.
- Modal reported $9.66255542 for one failed call on two containers. A one-time reconciliation of the pending reservation charged $10.515584, including the entire app lifetime, the replacement interval again, rounding, dispatch and CPU margins. The durable receipt `d2d4b825` preserves the original $38.945167 fallback. No containers remained. Total charges are $14.309734.
- Separate context-free Sol medium reviews checked the SFT continuation and the accounting independently. Both approved conditional on durable recovery and spending checks. The signed controller accepted the verified step-395 pointer with a $29.473759 continuation and $14.988200 assessment reserve. This puts training at most at $39.989343 and the overall plan at $58.771693. Preserve the reviewed recipe and require a fresh replay check.

## CD2 preemption replay (2026-12-28 UTC)

- [Continuation](https://modal.com/apps/avatraxiom/main/ap-6OmeszIW9CqFTUrsZ8bKGw) restored step 395. All 69 replayed steps matched the discarded tail on every reported field except segment ID and timings. Their common digest is `e0e99c63`. Count these steps once in the trajectory. Both attempts consume budget.
- The reloaded model matched both context reports and cumulative geometry exactly. Sim(N) rotation and joint errors varied within tolerance. Local CPU settings can change the seeded rotation matrix while leaving the reflection and shift untouched. The worker did not save the transform bytes, so the specific cause remains open. See [the replay](../../configs/posttrain/SFT_V9_TRIAL_RESULTS.md#replay-of-the-interrupted-updates).

## CD2 first pass complete (2026-12-28 UTC)

- Verified step 790, inference digest `885d1ea6` and resume digest `eb3be106`. The ledger of committed updates reconciles to 51,773,440 positions and 16,777,414 scored tokens exactly once. First-pass training NLL was 0.559374 with zero clipped steps. The Sim(N) maximum was 9.358e-6. The displacement warning persisted. This checkpoint precedes cooldown and is diagnostic only.
- The first six reordered batches reproduced their expected scored counts by domain. Complete the fixed second pass before assessing transfer. No held-out scores have entered training.

## CD2 v9 production SFT completed (2026-12-28 UTC)

- The [continuation](https://modal.com/apps/avatraxiom/main/ap-6OmeszIW9CqFTUrsZ8bKGw) completed at step 1,580 with 33,554,828 scored tokens and 103,546,880 packed positions. Inference SHA-256 `2483b57da558a816e6e27fefb03db159d70379c3c51201ae23adb36fabf1bba8`. All four checkpoint metadata pairs, probes, 33 training intervals, 38 sampled diagnostics and individual step logs reconciled. No skipped or clipped steps. Peak pre-clip norm 0.79256. Final LR 3e-6.
- Per-token training NLL fell from 0.559374 to 0.429157. All 790 matched batches improved. The final Sim(N) error was 7.838e-6. The inherited final-layer displacement warning persisted at 7.800. These training measurements do not establish generalization.
- The continuation charged $25.105523, giving $35.621107 total SFT and $39.415257 across the campaign. The container list was empty. The measured reserve covers all remaining assessments. Only the last checkpoint is eligible to challenge v5 on development.

## CD2 SFT finished with v5 retained (2026-12-28 UTC)

- [Matched development evaluation](https://modal.com/apps/avatraxiom/main/ap-SAB125kez47ckVIhAxF5Z4) scored 1,152 cases per model. The final v9 core score was 58.16% versus 89.32% for v5, 9.03% for v4 and 0% for the cooled parent. The paired v9 minus v5 difference was −31.16 percentage points, with a 95% interval of −36.54 to −25.99. v9 lost 60 net tool cases, 26 answerable grounding cases and 25 math cases against v5. Both models completed 128 valid tool chains. v9 failed 62 final JSON checks.
- The sole formal development failure was 115/128 narrow chat passes below 95%. Among those passes, 102 repeated one bullet. The [results and diagnostic](../../configs/posttrain/SFT_V9_TRIAL_RESULTS.md#development-decision) preserve the original scores. No selection, transfer, locked panel, public confirmation, preference training or RL followed. Keep configured v5 `f448f966` as the research parent. Neither this comparison nor earlier v5 results qualify a public release.
- Four checkpoint probes each passed four exact decoder replays. The roster, 40 retention cells, 512 raw windows, long-context checks and promotion decision reproduced locally. Attempt `trial-dev01` settled at $1.664334. Total campaign charges are $41.079591 and teardown was empty. No further SFT work is pending.

## CD2 v10 full-scale SFT corpus frozen (2026-12-28 UTC)

- The [v10 plan and blind comparison](../../configs/posttrain/SFT_V10.md) reopen SFT at the requested full scale after the v9 result. Sixteen Sol readers flagged 36/256 v10 proposals and 85/256 v5 examples drawn by scored token. Uniform-row flags were 6/64 and 19/64. Controls recovered 31/32 observed defects and accepted 29/32 passes. These are pre-cut judgments. Python edge cases, reduced language coverage and the larger generated share remain risks.
- The final selection removes six independently identified rows from the first reviewed pack with no additions or changed examples. Manifest `459dd8b6` has 1,128,534 conversations, 109,730,015 scored tokens and 279,183,360 packed positions in 4,260 updates. All 136,320 windows reconciled to the selection, masks and schedule. The expanded holdout check found zero exclusions and recovered 30 historical controls.
- The first launch plan missed the 1,800-second segment rule. The revised controller uses restartable calls, 120-step checkpoints and a 540-second timer. Its budget covers 20% overhead on future work. The next gates are final independent review, private volume verification and four disposable numerical qualification updates. Only the final cooled v10 model challenges v5 on the frozen development panel.

## CD2 v10 private data verified (2026-12-28 UTC)

- Two independent Sol reviews checked the corrected plan `a8497456`, the six exclusions, training and evaluation runtime identities, restart checks and spending limits. Both cleared CPU publication and disposable qualification. All 29 local fixture tests passed. Revision `9457a7511abf` preserves the exact launch code, plan and aggregate evidence.
- [Private CPU verification](https://modal.com/apps/avatraxiom/main/ap-P5IQiyFtgAjQIhietKERTu) reconciled all eight files, parent, tokenizer and probe in `aro-runs`. Publication digest `a17fb382`. The first teardown check raced container shutdown. A second settlement found no containers and charged $0.032860 against the controller budget. No optimizer changes occurred in this step.

## CD2 v10 GPU qualification passed (2026-12-28 UTC)

- A clean export of the recovery branch and an independent download of the private release reproduced all eight input hashes and exact mask counts for every update.
- [Disposable calibration](https://modal.com/apps/avatraxiom/main/ap-OqVwUnT3YghY759WMgQGvT) consumed 262,144 positions and 96,478 targets over four updates. All four H100 ranks passed strict FP32 checks, graph replay, diagnostic equivalence and optimizer reload. The maximum Sim(N) error was 8.494e-6. No clipping or skipped updates. Peak reserved GPU memory was 41.59 GiB. The inherited final-layer displacement warning persisted.
- Qualification `8eccc447` measured 3.813–3.874 seconds per warm update, 109.58 seconds of startup, 32.03 seconds per checkpoint, 3.76 seconds for warm reload and 7.67 seconds for checkpoint readback. Teardown was empty. The controller charged $1.402553. The first production quote projects $107.857961 including prior charges and reserves $132.307357 with headroom. It prices 15 calls. The [first production dispatch](https://modal.com/apps/avatraxiom/main/ap-zbuTDECYoG6fCtpRghM6i4) starts fresh and must reproduce the qualifying updates.

## CD2 v10 production and first restore (2026-12-28 UTC)

- The [first segment](https://modal.com/apps/avatraxiom/main/ap-zbuTDECYoG6fCtpRghM6i4) reproduced the four qualification updates and committed steps 1–303. Its 7,745,318 scored tokens matched the pack. All updates ran, zero clips, maximum gradient norm 0.952 and maximum Sim(N) error 8.062e-6. The only probe warning was final displacement, present at step 0.
- The first teardown read again preceded shutdown. A fresh read found zero containers and verified the checkpoint pair, with no replay needed. The controller charged $7.172433 for the segment, $8.607846 cumulatively with publication and calibration. The [next segment](https://modal.com/apps/avatraxiom/main/ap-f7Yet7KzQa5gY2d7sk2QKa) resumes from optimizer state `05b7f70b`. The same controller reconciles each subsequent teardown before resuming.

### CD2 v10 production milestones

Each row uses the committed step and its fixed probe. Every restart through the first quarter preserved the global optimizer clock and exact supervision schedule. Evaluate only the cooled endpoint.

| Step | Scored tokens | Packed positions | LR | Sim(N) error | Modal segment |
|---:|---:|---:|---:|---:|---|
| 1,065 | 27,378,231 | 69,795,840 | 3e-5 | 8.762e-6 | [04](https://modal.com/apps/avatraxiom/main/ap-Wy1EByEIhhieH94NWBKEoF) |
| 2,130 | 54,921,760 | 139,591,680 | 3e-5 | 1.335e-5 | [08](https://modal.com/apps/avatraxiom/main/ap-kgphtif5GzLMi3GVVkgPtp) |

## CD2 v10 stopped by user for cost (2026-12-28 22:42 UTC)

**Stopped. Do not resume without a new user instruction.** The [last app](https://modal.com/apps/avatraxiom/main/ap-Ehz9yO8Olm1RFbpH0yweMX) is stopped and Modal reported zero live containers. The bill for all 13 v10 apps, including publication and calibration, showed $74.94 at 22:43 UTC. The conservative elapsed-time bound was $79.05. No development assessment ran. V5 remains the preference parent.

The last committed volume pointer identifies step 3,120 of 4,260 with 80,384,029 scored tokens and 204,472,320 packed positions. In `aro-runs/posttrain/aro717-cd2-v10/attempts/v10-train11` the inference digest starts `4ac731fc` and the optimizer digest starts `cee2efde`. This is a partial, uncooled checkpoint. The stopped attempt has a local reservation pending full checkpoint verification. No compute remains active. The last fully reconciled segment ended at step 2,934.

The original v5 calibration and ledger in `aro-runs/posttrain/aro717_v5_c8_cd2_pt_v5_sft` show 32,912 packed positions/s per H100 in calibration and $14.98 for SFT. Its four H100s averaged about 22,236 positions/s each over the run. At `e5fe593` the v5 worker enabled selective BF16 and fused Hopper kernels even with FP8 off. The v10 strict FP32 path also reduced microbatches from 16,384 to 2,048 positions. It measured 4,267 positions/s per H100 in calibration and 3,469 over ten full app lifetimes. This 6.4× overall difference includes checkpointing and restarts. Compare actual incumbent runtime and cost before spending on further trials.

## CD2 v10 authenticated continuation (2026-12-28 UTC)

The stopped app settled after streaming both checkpoint hashes. All 3,120 committed updates reconciled, with zero clips and no skips. The 14 further logs covering 353,440 targets were outside the saved state. Replay their inputs starting at step 3,121. The user subsequently authorized the optimized continuation only after a cheap throughput check. This supersedes the stop for that path alone.

The original input, order, masks, schedule and AdamW state are pinned. The shared worker now always selects the compiled Hopper path for CUDA SFT, with selective BF16, fused attention and geometry, FP32 masters, and readout only at supervised positions. Disabling FP8 leaves those optimizations active. The retired graph code is removed. Its telemetry validator remains for old checkpoints. Reference diagnostics and scoring still use strict FP32.

[CPU verification](https://modal.com/apps/avatraxiom/main/ap-TwdSxYUImMxL5R4D5BunkQ) under continuation plan `e67663eb` matched all eight files and the same 136,320 windows. Empty teardown, $0.020023 conservative charge. Budget $2 including the four-update pilot and CPU check, then at most $8 additional training. Require at least 25,000 warm packed positions per H100 per second, a verified reload, a match to the four discarded batch counts and a check against their FP32 losses and gradient norms. Production restarts from the original saved state.

### First Hopper pilot stopped on repeated gradients

[First four-rank attempt](https://modal.com/apps/avatraxiom/main/ap-yPhpT98VEgilDSOxqzdpgP) restored step 3,120 and passed its first reference probe. The difference between two compiled BF16 control gradients on the same batch was 0.012235 in relative L2 on all ranks, above the inherited 0.001 tolerance. This measurement compares cold versus repeated execution, before testing any FP32-to-BF16 difference. No production update. Empty teardown. Provider $0.70712847, conservative controller bound $1.033936. Preserve separately from the CPU verification and any further qualification. A local image setup error in a subsequent diagnostic allocated zero containers.

### V10 kernel correction and cheap checkpoint pilot (2026-12-28 UTC)

The [single-H100 replay](https://modal.com/apps/avatraxiom/main/ap-ujVFBzFab9YisdLV6t7o8B) found varying gradients even on warm BF16 repetitions with identical scores. [Tracing](https://modal.com/apps/avatraxiom/main/ap-Uzh37sov76Ej8WllL6xlRS) isolated the scalar query gradient in the fused attention backward pass. Its inputs, key gradient and value gradient were repeatable. A [packed integer test](https://modal.com/apps/avatraxiom/main/ap-0IPpTj6EEFWDyguy6CrSiD) gave incorrect answers for exactly representable products with multiple Triton pipeline stages. Limit this query gradient to one stage. The test covers 2,048 positions and head widths 96 and 128. We have no evidence here establishing what happened in earlier V5 environments.

The [fixed pilot](https://modal.com/apps/avatraxiom/main/ap-uYtF7v5ul1BFxx4ZkyGLO8) matched the exact integer reference 24 times. Five repetitions of the first local update from step 3,120, including one with telemetry, matched scores, gradients, parameters, AdamW states and RNG exactly. Three ordinary warm updates ran at 37,381–37,896 packed positions/s per H100. Four global batches processed serially on that GPU covered 94,968 targets. Maximum absolute loss difference from the earlier FP32 logs was 0.000135 and maximum relative gradient norm difference was 0.902%. Saving and reloading the disposable step 3,124 matched exactly. All pilot containers stopped.

The fixed runtime and replay digest are pinned by continuation plan `b14f5aa7`. The quote includes extra time for communication, probes and durable saves. Start production from the original 3,120 boundary, with no pilot state carried over. Before update 3,125 require the four actual distributed updates to match supervision, loss and gradient norm checks, with at least 25,000 warm positions/s per H100 including communication and logging.

### V10 distributed continuation (2026-12-28 23:27 UTC)

[CPU verification](https://modal.com/apps/avatraxiom/main/ap-Qa7GryzT9cadofYl9858Gb) matched eight release files, all 109,730,015 targets, the base checkpoint, tokenizer and probe. No remaining containers. The [four-H100 run](https://modal.com/apps/avatraxiom/main/ap-CxTGQ5KohAtYmeIeGsfSyi) resumed the original step 3,120. Three warm updates with the actual data loader, all-reduce, optimizer and telemetry took 1.419 seconds. Throughput reached 34,645 packed positions/s per H100, versus 4,267 for strict V10 and 32,912 for V5 in calibration. The first four counts matched exactly. Relative to the four FP32 logs, maximum absolute loss change was 0.000135 and maximum relative gradient norm change was 0.4001%. Training forecast $4.84, reservation $6.424960, timeout 1,223 seconds.

### V10 SFT complete (2026-12-28 23:38 UTC)

The continuation committed steps 3,121–4,260 in one 811-second app. All 14 updates beyond the stopped boundary used the same 353,440 targets and learning rates on restart. They count once in the trajectory. No skipped updates or clips. The final LR was 3e-6. All 4,260 steps, 109,730,015 scored tokens, 279,183,360 input positions, 112 intervals, 92 sampled diagnostics and 18 probes reconcile. Maximum Sim(N) error was 1.529e-5. The warning for large final displacement persisted. Training NLL was 0.363598 overall. This does not determine development performance.

End-to-end throughput was 23,031 packed positions and 9,046 scored tokens per H100 per second including startup, probes and saves. The original path averaged 3,457 positions/s per H100 over 11 apps, including the interrupted one. The continuation used selective BF16 and fused kernels on all four H100s. The post-stop pilot and verification apps metered $1.19. Remaining training metered $4.00 at the first follow-up, conservatively $4.33. No live training containers.

The private volume `aro-runs` holds the final inference and optimizer files under `posttrain/aro717-cd2-v10-hopper2/attempts/v10-fasttrain01/`. The SHA-256 digests begin `cf949f0c3df795fd` and `998b3c2c5a3ce045`. Use the [full record](../../configs/posttrain/SFT_V10.md) for the matched development decision. Scoring V10 once can reuse the verified archived controls from the earlier four-model job.

### V10 matched development decision (2026-12-28 23:46 UTC)

The [one-checkpoint development evaluation](https://modal.com/apps/avatraxiom/main/ap-jyn09JsrOJEgUbh6A40gyz) on the unchanged 1,152 cases verified the archived controls. **V10 improved the primary score from 89.32% to 93.23% and missed the required chat threshold.** The gain was 3.91 points with a paired 95% interval of +1.56 to +6.25. Math improved from 89 to 102 passes, tools from 126 to 128 and grounding stayed perfect. Broad chat improved from 107 to 117 and Python tool from 124 to 128. Broad code fell from 123 to 116. Retention qualified. See the [full comparison and checks](../../configs/posttrain/SFT_V10.md#development-decision).

All 128 status notes used the correct heading and one bullet where two were required. They are variants of a single template. Rescoring all 256 chat transcripts matched the formal verdicts. V10 passed 51/62 broader bullet tasks, compared with 53/62 for v5. Preserve the fixed result. V5 remains configured for preference training. No locked evaluation, release, preference training or RL followed.

The 23:49 UTC provider update included trailing costs and supersedes the initial training estimate. Before the stop $74.94, transition checks $1.19, remaining training $4.09, development $0.51 including 386 finished verifier sandboxes. Total $80.73, of which $5.79 followed the stop. Conservative bounds were $85.91 total and $6.86 after the stop. The final Modal container list was empty. Revision `4dffa26f6b3a` reproduced the 4,260-step audit, verified inference reload and training cost reconciliation. The matched scoring evidence is preserved separately on `24fbe850560b`.

### SFT evaluation audit (2026-12-29)

The [chat diagnosis](../../configs/posttrain/SFT_V10_CHAT_DIAGNOSIS.md) found the one-bullet failure on all 128 cases at step 3,120 before the precision change. On 64 post hoc wording variants V5 passed 39 and V10 passed 18. The original gate stands.

The [revised panel](../../configs/posttrain/SFT_CAPABILITY_EVAL.md) pairs chat, evidence and ranking cases and broadens math, Python and tool coverage. All 1,024 development reference answers passed and all 1,024 negative controls failed. The two SFT releases had zero exact user-turn matches. See the subsequent development and public comparisons below.

### Matched capabilities_v2 development comparison (2026-12-29 01:45 UTC)

The [development assessment](https://modal.com/apps/avatraxiom/main/ap-oBeZUJYycKcCuHBAYV2Amh) verified 1,152 cases per checkpoint. V10 scored 14.06% versus 8.85% for V5 on the primary metric. The paired gain was 5.21 points with a 95% interval from +2.60 to +7.81. The [full breakdown](../../configs/posttrain/SFT_CAPABILITY_RESULTS.md) shows gains in warehouse tools and broad Python, with lower ranking and Python tool results. Neither solved any of the 95 new math or 96 answerable grounding prompts. Both reproduced the earlier verdicts on all 33 unchanged math prompts. No promotion or locked evaluation followed.

The provider reported about $0.98 for this comparison. All 767 verifier sandboxes finished and the active container list was empty. The private attempt names are `cap2-v5-d01` and `cap2-v10-d01`. Replay scripts and aggregate receipts are under `tmp/sft10/dev2/`.

The [base comparison](../../configs/posttrain/SFT_CAPABILITY_RESULTS.md#comparison-with-the-pretrained-checkpoint) found 0/33 familiar math passes before SFT versus 22 and 25 afterward. The local CPU base ranked 65/128 correctly versus 74 and 67. V5's aggregate ranking advantage came from format switching. These controls show task-specific SFT effects and leave the pretraining ceiling unresolved. No additional Modal spend or model selection change.

## Public SFT evaluation automation

The [offline preflight](https://modal.com/apps/avatraxiom/main/ap-wEDWEHaBPZTRN7sdoBYlK1) verified 13 existing suites, 80 MT-Bench conversations, reference answers and two frozen chat controls. The [smoke test](https://modal.com/apps/avatraxiom/main/ap-qaunviWwhyFMuF5C92GCq5) ran two examples per suite on V10 in 34.01 seconds of H100 worker time and generated both turns for each control on L4. This validates wiring only. See the [public SFT runner](../../configs/posttrain/SFT_PUBLIC_EVAL.md) and completed comparison below.

## V5 and V10 full public comparison

The [14-suite results](../../configs/posttrain/SFT_PUBLIC_RESULTS.md) favor keeping V5 as the preference parent. V5 scored 38.45% versus 32.53% on strict IFEval and 2.36 versus 2.13 on Sol-rated MT-Bench. Neither checkpoint qualified for release. Both ARO archives verified. Two external controls required a result-upload retry. Modal charges totaled about $2.10. No training, promotion or locked evaluation followed.

## V5 targeted preference release (2026-12-29)

The first [CPU attempt](https://modal.com/apps/avatraxiom/main/ap-ue7NvZGky9Bjd1npXglH2M) failed closed on the builder's unavailable Linux sandbox. The [production build](https://modal.com/apps/avatraxiom/main/ap-Hdifh9c5irMUrrruzxh6bM) used isolated network-blocked verification with two seeds. It published `aro-runs:/posttrain/data/pt_cd2_v5_pref_v2`, manifest `a8d034c80b5cac3f24351598c4a0d1cbbfe9e395d6d8f7be2fc087141bbb529f`. No new SFT or downloaded source data. Estimated successful build cost $0.0078.

Local readback verified both masks, every packed pair, zero public hits across 4,096 branches, zero exact prompt matches across 823,088 parent user turns and zero exact or folded matches with the 128 preference development prompts. Case and spacing alerts concern formatting contrasts. All 64 batches retain the same rows and 83,334 chosen plus 82,543 rejected targets after dropping suffix padding. The [decision rule](../../configs/posttrain/PREFERENCE_V2_AUDIT.md) requires gains on generated answers across families. No promotion or locked scoring at this stage.

## V5 SimPO v2 (2026-12-29)

The [single H100 run](https://modal.com/apps/avatraxiom/main/ap-OirJSjgz7f7041IwCHGD84) started from V5 step 3,970 and covered all 2,048 pairs once in 64 updates with no skips. The 999,424 executed positions saved 76.2% of the padded work. Early warm throughput reached 38,731 positions/s, with peak allocation of 35.2 GiB. The worker took 143 s including probes and saves. Modal metered $0.2184 for training and $0.2475 through verification including both build attempts.

All seven numerical probes passed. The displacement warning was present on the parent. Gradient clipping affected 51 of 64 updates and none of the six cooldown steps. [Readback](https://modal.com/apps/avatraxiom/main/ap-h0bVp7hT73fA77RicWXDA4) verified the weight and resume file hashes at steps 32 and 64 in `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_pref_v2_90a16c43/pref/`. Counts and telemetry match the released batches and the parent. Use matched generation results for selection.

The [step 32 comparison](https://modal.com/apps/avatraxiom/main/ap-3AZmztjjSkeh83a9QfEMg4) failed. On 128 matched prompts V5 generated 41 correct answers and the midpoint generated 33 (18 gains, 26 losses). Ranking improved from 93 to 112. All 11 two-line requests recovered but single-line copying, word limits and Python regressed. All 288 training contrasts differing in the presence of an internal line break preferred the multiline response. On 44 prompts with single-line targets, V5 inserted a line break once and step 32 did so 38 times. This is evidence of a shortcut, with other changes still confounded. The offline grader agreed on all 256 saved outputs. Basic Python, broad Python and Python tool use also fell by 9, 11 and 14 passes, respectively.

The [step 64 comparison](https://modal.com/apps/avatraxiom/main/ap-b2kZ4p6ykciSV8VpwZvh51) reused V5 and confirmed the deterioration. Correct generations fell to 19/128 (12 gains, 34 losses) despite 117/128 ranking wins. Basic and broad Python fell to 81 and 66. On single-line targets 37/44 responses contained line breaks. The second grader agreed on all 384 unique answers. Both assessments passed numerical and retention verification. **Reject both v2 checkpoints and retain V5.** No locked or additional public comparison. Total metered spend through both dev assessments was about $2.13. See the [paired evidence and receipts](../../configs/posttrain/PREFERENCE_V2_AUDIT.md#v5-simpo-v2-results).

## V5 SimPO corrective trial (2026-12-29)

One retry from the original V5 parent with the same criteria and panel as v2. Peak LR 5 × 10⁻⁷ gives one sixth of the previous integrated learning rate. The builder changes only training negatives before filtering. The split depends on the full conversation, so the admitted set shares 1,868/2,048 prompts with v2. Do not isolate a causal effect for LR or data from this comparison. The local packed preview had 224 line-break contrasts in each direction, 165,759 targets and no overlap with the V5 SFT prompts or public cache. All 64 trimmed batches preserved the original targets. Reuse the verified parent assessment only on an exact panel and retention match. Stop after the two dev comparisons unless the existing rule selects a candidate for public scoring.

The [production build](https://modal.com/apps/avatraxiom/main/ap-TIQASsDFVgPp7hfb6wRx2L) published `aro-runs:/posttrain/data/pt_cd2_v5_pref_v3`, manifest SHA-256 `872a14b10be19fd2b1358cb68a8a992ffbc7162c61eedcacb0b2f9cd47c4304a`. Readback matched the preview on IDs, labels, masks, exclusions and counts. The builder verified 4,096 branches with zero public hits. No exact or folded prompt overlap with preference dev. The 224 case and spacing flags were deliberate. One sampled parent pair differed by at most 6.68 × 10⁻⁶ in log probability after cropping. The [CPU admission check](https://modal.com/apps/avatraxiom/main/ap-uBkdD4jUiN7Ul1TclNbbzU) accepted the single H100 job.

The [v3 H100 run](https://modal.com/apps/avatraxiom/main/ap-4CuUsvgZ6EnZMotzuf8qPH) at revision `9e84a89` completed all 64 updates with no skips in 189.34 s ($0.2778 metered). The first step took 83.45 s including compilation. Warm throughput was 33,557 positions/s. All seven numerical probes passed, with the same displacement warning as at step zero. All 64 updates clipped (maximum norm 2.31). The [weight verification](https://modal.com/apps/avatraxiom/main/ap-RdkbVrebWzsUp9W4eHHkQA) matched the checkpoint and optimizer receipts for both steps. The schedule and 2,048 unique pair IDs reconcile to 999,424 positions and 83,305 chosen plus 82,454 rejected targets. Checkpoints are under `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_pref_v3_806abe7b/pref/`.

The [midpoint](https://modal.com/apps/avatraxiom/main/ap-F53nzQQqKDBSWqSgKtkOJM) gained two correct generations (43/128, three gains and one loss) and lost six Python tool passes. The [final checkpoint](https://modal.com/apps/avatraxiom/main/ap-xPfOPZb1bDWezVHet7KmRR) reached 50/128 (13 gains and four losses) vs V5's 41, with ranking at 100 vs 93. The 7.03-point generation gain had paired 95% intervals of +0.78 to +13.28 by prompt and −2.42 to +20.93 by family. Eight net gains came from key-value formatting. Two-line copying remained at zero. Single-line requests elicited four internal line breaks out of 44 vs 37 for v2 at step 64.

**Retain V5.** At step 64, broad Python fell from 112 to 106 (six longest-streak failures) and Python tool use from 101 to 91 (seven invalid control sequences and three repeated call IDs). The training tool examples covered warehouse interactions only. Reusing the V5 baseline preserved byte-identical answers and reports. Numerical, retention and independent grading checks passed. The [decision replay](../../configs/posttrain/PREFERENCE_V2_AUDIT.md#v5-simpo-v3-results) selected neither candidate. Stop here without additional public or locked scoring or RL. Modal metered $1.50 for v3 and $3.63 overall, including $0.50 for both training jobs. No active containers remained.

## V5 frozen RL pilot (2026-12-29)

**Keep V5 SFT step 3,970 and Dr. GRPO. Revise the training mix before updating weights.** The [frozen pilot](https://modal.com/apps/avatraxiom/main/ap-9y5UvjajU4kYL1lVtDKRMd) found mixed outcomes on 53/128 prompts (41.41%, minimum 25%). On each of those prompts at least one of four sampled answers passed and at least one failed. Math and Python tools supplied 49 of the 53. All four answers passed on 66 prompts and all four failed on nine. No group varied solely on the math trace bonus.

| Training task | Correct draws | Mixed prompts | All correct | All failed |
| --- | ---: | ---: | ---: | ---: |
| Python tool | 79/128 | 23/32 | 8 | 1 |
| Word problems | 95/128 | 18/32 | 13 | 1 |
| Arithmetic | 44/64 | 8/16 | 7 | 1 |
| Easy answerable grounding | 93/96 | 3/24 | 21 | 0 |
| Compositional chat | 6/32 | 1/8 | 1 | 6 |
| Basic Python | 32/32 | 0/8 | 8 | 0 |
| Four-call warehouse | 32/32 | 0/8 | 8 | 0 |
| **Total** | **381/512** | **53/128** | **66** | **9** |

The [V5 development comparison](../../configs/posttrain/SFT_CAPABILITY_RESULTS.md#what-transferred) gives a different picture on unfamiliar requests. V5 passed 12/32 four-call warehouse tasks and 0/96 longer ones. It passed 0/96 answerable grounding cases and 0/32 missing-evidence cases. The pilot asks about easy price calculations with evidence present. The development panel changes the records, operations, instructions and routes. It also uses one greedy answer per request. The contrast identifies gaps in training coverage. It cannot show a change in capability or isolate which difference matters.

Keep the useful math and Python-tool practice. Within the same prompt budget, try broader Python instead of repeating easy functions, varied warehouse quotes with longer fallback paths, and paired answerable and missing-evidence records. Measure mixed outcomes on these new training families before scaling. In chat, 24 of 32 answers dropped required facts, often fitting the requested number of lines by omitting later fields. The only mixed prompt tested a required status word. Provide examples of combining facts into fewer lines before expecting much feedback from this task.

**Reproduction.** Revision `3a8aeae`, [campaign](../../configs/posttrain/campaign_rl.json), [instructions](POST_TRAINING.md#reproduce-the-frozen-v5-pilot). The worker verified V5 and the published preference release for its 15,107 exclusions. It used one H100, strict FP32, readout v2, CUDA graph decoding, seed 42, temperature 1 and full support. Eight batches produced 68,023 action tokens. Maximum replay ratio error on the first draw of each first-batch prompt was 7.21 × 10⁻⁵ (training guard 0.01). Worker time was 167.803 s. The RL ledger charged $0.2371 including sandbox time. The $0.2457 campaign total includes the existing $0.0086 build receipt. No containers remained. No training, locked evaluation or promotion ran.

The two private artifacts are under `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v6_f79d0592/rl_pilot/`. SHA-256 for `rl_pilot_report.json` is `1de3cda296950c6c865365d293dc79e921552bbc27702facabcd240de123bcc6` and for `rl_pilot_samples.json` is `034852654155481a1ffaed362d672d4561714b58e48395f0fdedd9fe4d0fba73`. Local replay matched all 128 distinct prompts and 512 masks, rescored all 352 non-Python draws and reproduced 128 warehouse calls. The Python results use the original isolated sandbox verdicts.

**Verifier checks.** Swapping the owner and zone in reference answers earned full credit on 28/30 applicable prompts before the fix and 0/30 after it. All 32 references still passed. The change affected none of the 32 sampled chat rewards. A separate reporting correction counted malformed controls even when the sampler emitted an end token. Replaying saved records corrected the invalid-stop rates from 7/128 to 30/128 on Python tools and from 0/64 to 3/64 on arithmetic. Count either a raw stop other than `im_end` or a `bad_stop:` failure once per draw. All rewards and the pilot decision stayed the same.

## V5 frozen RL pilot with broader tasks (2026-12-29)

**Keep the v7 Python and chat changes. Adjust grounding and warehouse practice before training.** At revision `00133c7`, the [second frozen pilot](https://modal.com/apps/avatraxiom/main/ap-jmWKk43teL6d8GEWZ2t4RO) produced 63 mixed outcomes among 128 prompts, up from [53 on v6](#v5-frozen-rl-pilot-2026-12-29). All 320 draws on the 80 math and Python-tool prompts matched exactly, including the sampled tokens, masks, rewards and stop reasons. The remaining 48 groups went from 4 to 14 mixed, 38 to 8 all correct and 6 to 26 all wrong. Those groups produced 4,512 action tokens in mixed groups versus 1,391 before. This is a change in training opportunities on a frozen policy. It does not measure a capability gain.

| Task | Correct draws | Mixed prompts | All correct | All failed |
| --- | ---: | ---: | ---: | ---: |
| Python tool | 79/128 | 23/32 | 8 | 1 |
| Word problems | 95/128 | 18/32 | 13 | 1 |
| Arithmetic | 44/64 | 8/16 | 7 | 1 |
| Broad Python | 18/32 | 5/8 | 2 | 1 |
| Chat including worked examples | 16/32 | 6/8 | 1 | 1 |
| Grounding with a matching price | 8/32 | 0/8 | 2 | 6 |
| Grounding with the price missing | 8/32 | 0/8 | 2 | 6 |
| Separate price changes and reordered records | 8/32 | 2/8 | 1 | 5 |
| Warehouse quotes, four to seven calls | 1/32 | 1/8 | 0 | 7 |
| **Total** | **277/512** | **63/128** | **36** | **29** |

In chat, missing facts fell from 24 draws to seven. The examples were part of the prompt. On the eight grounding pairs the model answered all 16 draws using the familiar request correctly, including all eight abstentions. It failed all 48 draws with the new instructions. Across grounding, 56 of 96 draws failed JSON validation. In the warehouse, 17 of 32 draws used the budget as the shipment quantity. All 24 draws on routes longer than four calls failed.

**Reproduction.** Use the [pilot walkthrough](POST_TRAINING.md#reproduce-the-frozen-v5-pilot) at `00133c7` with the same V5 checkpoint, release, sampling settings and one H100 as v6. Worker time was 212.997 s for 66,077 action tokens. Maximum first-batch replay ratio error was 5.50 × 10⁻⁵. The RL ledger charged $0.3028 including sandboxes, or $0.3114 with the existing build receipt. Total mixed groups per RL dollar fell from 224 to 208. No containers remained. No weight updates, promotion or held-out evaluation ran.

Private files under `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v7_08738f7a/rl_pilot/` have SHA-256 `066830fcf3cd9216cfdaf2a34aa3abda051295861921bd97f5315e271cefb307` for `rl_pilot_report.json` and `6d479ab448d2bd18eca7477d7c7515f769344f9484f2f2c5cd4acd7cc7ce4127` for `rl_pilot_samples.json`. Local verification matched the report and 512 masks, rescored 352 non-Python draws and reproduced 83 successful warehouse calls. Python verdicts came from the original isolated sandboxes.

## V5 focused RL checks (2026-12-29)

**Use RL recipe v8 for the next Dr. GRPO experiment.** The frozen CPU check found mixed outcomes on 8/24 grounding prompts. V5 returned 55/96 correct answers, with 0 failures classified as invalid JSON and 4 invalid stops. The v7 H100 pilot had 2/24 mixed groups and 56 invalid JSON failures. Across the 32 grounding and warehouse slots, mixed groups rose from 3 to 10. Those groups contained 5,486 action tokens, up from 1,498. The prompts and hardware changed, and three warehouse slots now supply history. These counts measure available training feedback. V5 stayed frozen.

| Training exercise | Correct draws | Mixed groups | All correct | All failed |
| --- | ---: | ---: | ---: | ---: |
| Matching price | 19/32 | 1/8 | 4 | 3 |
| Missing price | 10/32 | 3/8 | 1 | 4 |
| Separate price changes and reordered records | 26/32 | 4/8 | 4 | 0 |
| Complete four-call quote | 7/8 | 1/2 | 1 | 0 |
| Complete five- to seven-call quote | 0/12 | 0/3 | 0 | 3 |
| Resume at shipping | 4/4 | 0/1 | 1 | 0 |
| Next fallback only | 1/8 | 1/2 | 0 | 1 |
| Total | 67/128 | 10/32 | 11 | 11 |

The invoice problem illustrates the remaining gap. All four answers cited the right documents and reported the 8,880-credit subtotal. All omitted the 58-credit fee. The model completed a quote with the initial checks supplied. It failed every unassisted route longer than four calls. A separate check of the remaining six next-call exercises in the 512-prompt schedule gave 6/24 correct draws and two mixed groups. Across all eight next-call exercises V5 managed 7/32 correct and three mixed groups. The table excludes those six additional prompts.

**What changed.** In the v7 pilot, V5 often emitted fenced JSON or prose and confused quantities and budgets. Recipe v8 keeps a common JSON output contract while varying the grounding questions and evidence. It asks for units explicitly. It preserves full warehouse routes alongside separate practice finishing a quote or selecting one fallback from real simulator history. Only actions taken by the model count toward the loss. Neither the development panel nor the locked panel changed.

**Scope.** Revision `9741f3b` and [configuration](../../configs/posttrain/campaign_rl.json). The check used the same verified V5 checkpoint, tokenizer, release and 15,107 exclusions as the [v7 pilot](#v5-frozen-rl-pilot-with-broader-tasks-2026-12-29). The local diagnostic used CPU FP32 and readout v2 with ten PyTorch threads. It covered only grounding and warehouse tasks. It cannot substitute for a full H100 run or establish transfer. No additional Modal spend or weight updates.

**Reproduction.** For each batch index 0 through 7, construct all 16 tasks with `_make_rl_task_batch` and shard them on one rank as in `_collect_rl_batch`. Keep slots 4, 8, 9 and 12 in their sharded order. Pass the original group indices and minibatch seed offsets (0 and 31) to `posttrain_rollouts.collect` with seed `42 + 997 × batch_idx`, policy version zero, four draws per prompt, temperature 1, full support and 1,024 action tokens. Use the original prompts, world states, strata and `score_task_ids`. All 512 planned prompts were distinct and passed the exclusion check. The 192 reference responses in the four revised domains passed their verifiers. All 32 deliberately broken programs failed. The 96 prompts outside the CPU subset in the first eight batches matched v7 token for token.

Local replay checked all 152 sampled trajectories against their prompts, action masks, host replies and rewards. The first draw of each of 38 prompts covered 4,937 generated tokens. Maximum replay ratio error was 6.4e-05 against the 0.01 guard. Private records are in `tmp/rl-pilot-v8/cpu/` and `tmp/rl-pilot-v8/fallbacks/` with per-file hashes and replay errors in `tmp/rl-pilot-v8/replayed.json`.

## V5 developer exercises (2026-12-29)

**RL recipe v9 adds 64 software maintenance exercises to the 512-prompt schedule.** In local conversations, repeated patterns included rerunning tests after editing a fix, narrowing a request while preserving previous work, resuming after a failed check and revisiting performance claims after a correction. Only these patterns informed the [synthetic generator](data/posttrain_developer.py). It uses no transcript data at runtime. Slots 11 and 15 replace two word problems per batch. All 448 other prompts match v8, with unchanged one-rank sampling offsets and budgets for 411. The new recipe has its own run name and resume identity.

**Frozen V5 almost never solved these problems unaided.** V5 often wrote Python functions instead of supplying a failing input, or repeated an earlier plan. We used four draws on each of the same 48 problems in each condition. The review form supplied a separate worked example and two proposed answers. The third column of scores reverses only the final suggestions. The counts exclude the 16 open-ended Python repairs.

| Exercise | Unassisted correct | Review correct | Reversed correct | Mixed review groups |
| --- | ---: | ---: | ---: | ---: |
| Find a failing regression case | 0/64 | 26/64 | 26/64 | 7/16 |
| Correct the scope or order of an edit | 1/48 | 16/48 | 10/48 | 7/12 |
| Resume checks after a failure | 0/48 | 14/48 | 16/48 | 6/12 |
| Compare clean builds after a correction | 0/32 | 17/32 | 15/32 | 4/8 |
| **Total** | **1/192** | **73/192** | **67/192** | **24/48** |

One unassisted group contained both a correct and an incorrect answer. The scheduled order produced 24 such groups, the reversed order 22, with 10 in common. In the scheduled order 16 of those 24 groups sampled both proposals. Mixed groups contained 468 action tokens versus 21 unassisted.

**Check for position copying.** Across both orders V5 picked a suggestion on 270/384 draws, choosing correctly 140 times (51.9%). It followed the example's answer position 189 times (70%). The schedule balances the example and final positions independently. Selection was near chance. These exercises supply feedback, but the comparison cannot establish that training will improve independent problem solving. Keep them separate from held-out evaluation.

Removing suggestions from the worked example while preserving its solution and the final suggestions reduced correct draws to 32/192 and 30/192. Each order produced 17 mixed groups. Only 3 and 6 of those groups sampled both alternatives, compared with 16 and 9 in the chosen version. We kept suggestions in the worked example to give the learner more opportunities to compare answers. An earlier wording yielded 69 and 67 correct draws with the same position bias.

**Verifier checks.** The production scorer accepted all 64 references and rejected all 64 earlier drafts. The local sandbox ran only repository fixtures. All 16 patches hard-coding the visible result failed hidden checks. The review grader accepts valid alternatives, including different orders for independent steps. A wider seed sweep found that an unsuccessful proposal in a demonstration could sometimes solve the new request. The generator now rejects any demonstration whose draft or either proposal would earn credit. All 36,864 variants across the nine review families passed the copy and proposal checks after the fix.

**Replay.** Use the [v9 walkthrough](POST_TRAINING.md#developer-exercises) and campaign seed 42. For batch b from 0 to 31 and slot s in {11, 15}, the scheduled seed was `5200000 + 16*b + s`. Index `DEBUG_CYCLE` or `WORKFLOW_CYCLE` by `b % 8`. Use layout `(b // 8 + (b % 8) // 2) % 4`, flip its low bit to swap suggestions, or omit it for unassisted answers. The full 2K and 8K schedules each had 512 distinct prompts disjoint from 15,107 exclusions. No replacements were needed for the developer slots.

The local run followed the [v8 CPU protocol](#v5-focused-rl-checks-2026-12-29) using the 2K schedule, original group IDs and offsets after sharding all 16 tasks. Sample only the two new slots with domain `chat`, using ten PyTorch threads for unassisted answers, six for the final review and eight for the example without suggestions. The program repairs await isolated policy grading.

All 960 sampled answers in these five conditions matched their prefixes, action masks and rewards. First-draw replay for the three table conditions covered 1,740 generated tokens in 144 trajectories with maximum ratio error 3.10e-05 against the 0.01 guard. Local receipts are in `tmp/rl-pilot-v9/guided-replayed.json`. The offline campaign check admitted one frozen pilot. No Modal job, training, held-out evaluation or promotion ran.

## V5 frozen RL pilot with developer tasks (2026-12-29)

**Proceed with one v9 Dr. GRPO trial.** The [H100 pilot](https://modal.com/apps/avatraxiom/main/ap-Ktwh19ZBpZPs0cilTdCyTb) on revision `0a58617` found both successful and unsuccessful draws on 67/128 prompts, above the 32 required. Of these, 44 were outside Python tool use. The model remained frozen at V5 step 3,970. No development or locked cases were scored.

| Domain | Correct draws | Mixed prompts | Action tokens in mixed groups |
| --- | ---: | ---: | ---: |
| Word problems and arithmetic | 88/128 | 18/32 | 12,365 |
| Python tool use | 79/128 | 23/32 | 12,913 |
| Broad chat and Python | 35/64 | 9/16 | 2,013 |
| Developer exercises | 18/64 | 7/16 | 241 |
| Grounding | 55/96 | 8/24 | 4,786 |
| Warehouse | 10/32 | 2/8 | 2,636 |
| **Total** | **285/512** | **67/128** | **34,954** |

Developer exercises produced only 241 action tokens in mixed groups. The model solved one of 16 open-ended repairs and none of the 12 revision draws. Full warehouse routes accounted for 7/20 successes, resuming for 3/4 and choosing one fallback for 0/8. Check transfer on the separate development panel. In particular, compare unassisted broad chat, coding, grounding and tools with the parent.

The [pilot procedure](POST_TRAINING.md#reproduce-the-frozen-v5-pilot) used one H100, graph decode and readout v2. The worker took 177.135 seconds for 59,725 action tokens. Maximum first-batch replay ratio error was 4.09e-05 against the 0.01 guard. The campaign ledger charged $0.2525 including isolated execution, plus a previously incurred build receipt of $0.0086. The container list was empty afterward.

The report and samples under `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v9_afc2785e/rl_pilot/` have SHA-256 `f71e4a7bf7b722d00ea17e630e44b7a39728ee9b168d59ec3473ab48bafebe2c` and `a92a85279ac8fbc32e13ef03a8e853d9612c2bda6c58b0c1da948bfe7eae65bc`. Local checks reconciled all 512 prefixes, masks and group counts, reproduced 60 successful simulator calls and rescored the 336 non-Python draws. Python verdicts came from the original sandboxes.

## V5 Dr. GRPO training and developer transfer (2026-12-29)

The [v9 trial](https://modal.com/apps/avatraxiom/main/ap-DqTZ6wKr1ifKebY3VEiXri) started from V5 SFT step 3,970 on one H100. It completed 64 updates on 512 prompts with four draws each. The run used revision `745ad7f`, seed 42, centered rewards, a fixed 32,768-token denominator per minibatch and no KL penalty. The learning rate peaked at 3 × 10⁻⁶ and finished at 3 × 10⁻⁷. [Reproduction instructions](POST_TRAINING.md#reproduce-the-v9-training-trial) cover both training and the paired development comparison.

**The developer tasks produced little signal.** Their 64 prompts accounted for just 1,250 of 125,251 action tokens with nonzero advantage (1.00%). These counts describe the tokens carrying the reward signal. They do not measure gradient magnitude. Only 4 of 16 Python repairs had both passing and failing answers. Eleven repairs had no correct draws.

| Training task | Prompts | Mixed rewards | Sampled action tokens | Tokens with nonzero advantage |
| --- | ---: | ---: | ---: | ---: |
| Math and Python tool use | 256 | 131 | 147,250 | 85,149 |
| Grounding | 96 | 38 | 52,578 | 21,096 |
| Warehouse | 32 | 13 | 19,735 | 9,922 |
| Broad Python | 32 | 16 | 12,574 | 6,733 |
| Broad chat | 32 | 9 | 4,213 | 1,101 |
| Python repairs | 16 | 4 | 2,892 | 628 |
| Assisted developer reviews | 48 | 26 | 1,097 | 622 |
| **Total** | **512** | **237** | **240,339** | **125,251** |

For each single-prompt stratum in `rl/telemetry.jsonl`, round `4 × mean_tokens` to the nearest integer. These strata have binary rewards, so all four draws have nonzero advantage exactly when the group is mixed. The grouped math and Python tool row is the remainder after subtracting these counts from the logged totals. The math trace bonus can vary the reward without changing correctness.

**Python repairs improved on a small sample. Unaided corrections remained at zero.** The [developer checks](POST_TRAINING.md#developer-exercises) used new instances of the training templates and greedy FP32 decoding on CPU. These are training diagnostics. They play no role in promotion.

| Fresh exercise | V5 | RL step 64 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Python repair, visible and hidden tests | 4/16 | 8/16 | 4 | 0 |
| Review without hints | 0/48 | 0/48 | 0 | 0 |
| Review with example and suggestions | 24/48 | 25/48 | 1 | 0 |
| Same review with suggestions reversed | 20/48 | 20/48 | 0 | 0 |
| Correct in both orders | 8/48 | 8/48 | 0 | 0 |

The four repair gains addressed two interval boundaries, the default for a missing key and tracking the latest status. Both models missed all four string parsing repairs. We scored identical submissions once per problem in isolated Modal sandboxes. A truncated answer failed before execution. This cost less than $0.001 at the campaign's sandbox rate.

Both models gave identical unaided responses on 43 of 48 reviews. Neither produced a correct standalone line, even allowing extra lines around it. For example, both repeated already-passed checks when asked for the shortest remaining release sequence. The one assisted gain concerned check ordering and disappeared when the suggestions were reversed.

The four checkpoints at steps 16, 32, 48 and 64 matched the parent, tokenizer, input recipe, policy version, data position and token counts. All 240,339 sampled action tokens were scored. No updates were skipped or rolled back. The largest replay ratio error was 0.0001824 (limit 0.01), peak second-minibatch sampled KL was 0.00027 and peak memory was 47.58 GB. The pilot and training consumed $1.8576 in the campaign ledger before evaluation.

- The attempt root is `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v9_63103939/`. The final `rl/checkpoint_step_000064.pt` SHA-256 is `c9df8db7ce51a0333a930ad0026698d6b7451d72c55c17d489b81e7f71ae3aa3`. The shared V5 parent is pinned in [campaign_rl.json](../../configs/posttrain/campaign_rl.json).
- `rl/latest_boundary.json` names the matching resume state. The SHA-256 for `rl/telemetry.jsonl` is `9b853170a163a2e72883d5102cc031a21a5170af68b3cdba1fa9b5b79706104b`.
- The first evaluation stopped before scoring. The launcher had omitted the deterministic cuBLAS setting for standalone RL evaluation. Revision `97e90c7` applies it before torchrun for every evaluation. The failed telemetry remains under the original attempt. After checking that no container remained, we retained $0.15 for startup in the campaign ledger and released the unused reservation. The next launch scheduled only the pending evaluation.

## V5 vs RL v9 development decision (2026-12-29)

**Use RL v9 step 64 for development.** The [paired comparison](https://modal.com/apps/avatraxiom/main/ap-tqJWFxdJ8036R2a3gD84Qu) passed the [RL development criteria](train/posttrain_eval.py). Its primary score rose from 368/896 (41.07%) to 376/896 (41.96%). The gain was 0.89 percentage points with a 95% paired bootstrap interval of 0.00 to 1.79 points. The interval includes no change. Keep the claim exploratory. The locked panel remains untouched.

The first seven rows contribute equally to the primary score. Each row has 128 matched cases. Gains count new passes on the same case and losses count new failures. The final two rows are additional regression checks.

| Development task | V5 SFT | RL v9 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Python tool use | 101 | 109 | 9 | 1 |
| Basic Python | 121 | 119 | 0 | 2 |
| Broad Python | 112 | 112 | 1 | 1 |
| Math | 22 | 23 | 1 | 0 |
| Warehouse tools | 12 | 13 | 1 | 0 |
| Broad chat | 0 | 0 | 0 | 0 |
| Grounding | 0 | 0 | 0 | 0 |
| Narrow chat | 0 | 0 | 0 | 0 |
| Preference ranking | 74 | 72 | 0 | 2 |

**Python tool use accounts for the entire net gain.** Five gains came from table statistics, two from string transforms and one each from arithmetic and prime divisors. The regression was on a records task. Both basic Python losses were range-counting errors. Basic Python and preference ranking each dropped 1.56 points, inside the protected limit of two points. The separate [developer checks](#v5-dr-grpo-training-and-developer-transfer-2026-12-29) showed some transfer to Python repairs.

All 256 RL chat answers stopped normally. Replaying the verifiers on their saved text reproduced every result. Ignoring order, punctuation and formatting, 64/128 broad chat responses omitted at least one required item or owner, including all 32 roster corrections. This check uses case-insensitive word membership for every item and owner in the expected pairs. Grounding still had 47 invalid stops, including 29 responses that exhausted the generation budget.

Raw bits per byte went from 0.841529 to 0.841511 on 262,144 targets. Intact long-context NLL changed by less than 0.0001 at both 1,024 and 2,048 tokens over 32 documents. Across eight public tasks with 128 items each, mean accuracy fell from 56.93% to 56.74% (one fewer correct each on BoolQ and WinoGrande). WikiText-103 bits per byte went from 0.883302 to 0.883256 on 64 samples. These are retention checks. No full public or locked comparison ran.

- The worker evaluated both checkpoints afresh on revision `97e90c7`. Both passed the strict FP32 probes with exact CUDA Graph replay and zero changes in top choices. Both showed the existing large final-layer displacement warning. The local replay verified both sets of 1,152 case IDs, zero contamination hits, the retention receipts and the decision from 10,000 paired resamples over 768 primary groups.
- The campaign manifest selected `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v9_63103939/rl/checkpoint_step_000064.pt`. The [evaluation](POST_TRAINING.md#reproduce-the-v9-training-trial) is under `aro-runs:/posttrain/aro717_v5_c8_cd2_pt_v5_rl_v9_637d123e/eval_rl/`. Panel SHA-256 is `f081f9cbd63e08d1c0c7d1d65267db7037c00e8517e27b0dc23355e687f08de6` and `assessment.json` SHA-256 is `dbdc9c6be738800518ecb79ce7c8bcbd326f18274f35f42eb16ba789c090a2ed`.
- Modal reported about $2.99 across the four apps and the shared sandbox hours, including the failed start. The campaign ledger closed at $3.0390, including the $0.0086 build receipt and the conservative $0.15 startup allowance. The evaluation worker ran for 767.16 seconds. There were no outstanding reservations or active Modal containers.

## RL v9 reward diversity on developer reviews (2026-12-29)

With step 64 frozen, four samples per [review problem](POST_TRAINING.md#developer-exercises) yielded **0/192** correct unaided, **15/192** with one worked example and **75/192** with the example and two suggestions. Respectively 0, 5 and 23 of 48 problems had both passing and failing samples, which give Dr. GRPO a reward difference to learn from. The example alone helped on seven problems, with timing accounting for 12 of the 15 correct answers. All 75 passes with suggestions repeated an offered answer. These are checks of prompting and reward diversity. They establish no gain from training.

To replay on CPU at `245d2c2`, use the review recipe above with the original unaided and first assisted layout for each problem. For the example alone, prepend the first four assisted turns to the unaided turns, cutting the third turn before `\n\nConsider these two suggestions.`. No example answer passes its target verifier. Sort each condition separately by prompt length, keeping ties stable. Sample in batches of eight with temperature 1, `top_k=0`, four draws and seeds `420000 + 4*i + j` for zero-based problem and draw indices in original order. Regrading all 576 draws reproduced the scores.

Before scaling, reserve fresh diagnostic problems. Replaying the seed 42 training generator through 2,048 prompts would reuse one of the 64 developer diagnostic group IDs, compared with zero in the actual 512 prompts. No training or promotion panel ran in this check.

## Maintenance SFT preflight (2026-12-29)

**Question.** Can focused supervised practice teach V5 to revise work without hints, while preserving the strengths of RL v9 after the same RL schedule? The branch starts at V5 step 3,970. The original 264,866 code records in the 3,970-update prefix each have one user turn. Some other domains include Python follow-ups. The [builder](../../tools/build_developer_sft.py) uses synthetic fixtures only. It includes a case where a different suite or an old revision passes after a failure.

Two local builds reproduced identical files for `pt_cd2_maintenance_01`, manifest `3ddd4c75cde2ea5d6166b1678cd5e9cd5e3c05f581fc2016cda2d58cf6f50111`. The [live dry run](https://modal.com/apps/avatraxiom/main/ap-pTUwdop1FCWxfT9nBxbgcz) verified the release and resolved 51 steps on one H100. Use the [campaign](../../configs/posttrain/campaign_maintenance.json) with 16,384 positions per update, peak LR 0.00001 and the compiled Hopper path. Check warm throughput against the 25,000 positions/s floor after the cold step. The production reader schedules 6,767 records with 114,183 labels, leaving one partial batch of 17 records unused. Valid earlier replies stay supervised. The repair and regression-test sources contain intentionally wrong drafts, so only the final answer carries loss. All 800 Python reference functions and their negative controls went through isolated fixture checks.

**Decision before training.** Use [152 unaided problems](data/posttrain_developer.py) with prompt digest `75ea63d99bd67c506bc9945c3a7c768092b0c0d1a92673c2b911b05d827c20ee`. Keep the 48 original reviews and 16 original repairs separate from the 32 new pairs and 24 new repairs. Both V5 and RL v9 scored 0/48 on greedy review generation, 0/192 on four samples each and 1/32 on both sides of the new pairs. Continue to a frozen RL pilot if the SFT has unaided greedy passes and mixed samples across at least two review types. Check the pilot and general development results before training. Repeat the v9 schedule to isolate the effect of supervised practice. Evaluate the SFT and RL checkpoints separately on the existing RL development panel and use the same protection and retention criteria against the incumbent. Report transfer on unfamiliar problems separately even if it is zero. Do not open the locked panel.

## Maintenance SFT and frozen pilot (2026-12-29)

[Step 51](https://modal.com/apps/avatraxiom/main/ap-SwDaC6MtTyoCBN5ZqKaJ0K) learned to answer some developer requests without hints. It failed the broader comparison below. Keep RL v9 for development.

Scanned assistant headers and closed spans against the packed masks in each scheduled prefix. V5 scored all 104,093 earlier assistant replies in its 44,429 multi-turn records (10,959,492 of 100,675,063 labels). Maintenance SFT scored 4,580 earlier replies (35,846 of 114,183 labels) and masked 1,807 deliberately broken drafts. Every final reply was supervised.

| Diagnostic | V5 | RL v9 | Maintenance SFT |
| --- | ---: | ---: | ---: |
| Original reviews, greedy | 0/48 | 0/48 | 19/48 |
| Original reviews, four samples per prompt | 0/192 | 0/192 | 59/192 |
| Prompts with both passing and failing samples | 0/48 | 0/48 | 25/48 |
| New reviews, greedy | 3/64 | 3/64 | 15/64 |
| Both sides of a changed requirement | 1/32 | 1/32 | 3/32 |
| Original Python repairs | 4/16 | 8/16 | 10/16 |
| New Python repairs | 0/24 | 0/24 | 7/24 |

All four original review types had successes and mixed samples. The new passes were narrow. All three solved pairs involved ordering checks. All seven new repair successes involved boundary counts. Neither of the other two new Python families had a pass. The [CPU replay](../../tools/eval_developer_sft.py) reproduced all 344 sequences and grades for the SFT. Python answers ran only in isolated Modal sandboxes.

- At `b98870a`, one H100 ran 51/51 updates, 835,584 packed positions and 114,183 scored tokens. The compiled selective BF16 path used FP32 masters and 8 × 2,048 positions per step. Warm throughput averaged 47,311 positions/s excluding compilation, checks and saves. Loss went from 1.658 to 0.188 on different batches and 47 updates clipped. The worker took 237.4 s and the ledger recorded $0.3304.
- Replayed the learning rates, counts, losses and commit receipts at steps 13, 26, 39 and 51. Verified the bytes at `aro-runs:/posttrain/aro717_c8_v5_maintenance_sft01_9bb45f4e/sft/checkpoint_step_000051.pt` against SHA-256 `82a0de0d8918c5bd6e009a7f33eeccb47c9230e0844bc0c8e9ae65a5324113d3`.
- The [frozen pilot](https://modal.com/apps/avatraxiom/main/ap-lBqXnzS4xE4jUAZfsoPdCV) matched all 512 prefixes against V5's v9 pilot and had the same 67/128 mixed groups. Successful samples fell from 285 to 255. Math fell from 88 to 63 and grounding from 55 to 19. Python tool use rose from 79 to 107. The largest first-batch replay ratio error was 0.000114. Verified the saved prompts, masks, counts and 336 deterministic scores. The pilot ran for 186.7 s, ledger $0.2699. The files are in `aro-runs:/posttrain/aro717_c8_v5_maintenance_rl01_ce467205/rl_pilot/` with samples SHA-256 `a54dac21447854be68f421fd2b79313f41609c582f9585a51c8da02ed3e4e85d`.

## Maintenance SFT development decision (2026-12-29)

**Stop the step 51 branch before RL.** On the [same RL development panel](https://modal.com/apps/avatraxiom/main/ap-URcrzq0O2INZjwokL2ngrI), V5 won 368/896 to 328/896. The SFT gained 11 passes and lost 51, a paired change of −4.46 points (95% interval −6.14 to −2.90). Broad Python fell by 21 net passes, warehouse tools by 11, basic Python by nine and math by three. Python tool use gained four. Both chat sections and grounding stayed at zero. Preference ranking was flat at 74/128. Every Python response stopped normally, but 14 broad Python answers lacked the expected function. Only 96/128 warehouse answers stopped normally, down from 128. Public macro stayed at 56.93%. Raw bits per byte rose from 0.841529 to 0.842271.

The candidate passed the strict FP32 probe with exact graph replay. V5 came from the verified cache. Replayed the 1,152 IDs per model, domain scores, 10,000 paired resamples over 768 primary groups and retention receipts. No contamination hits. No locked or public release evaluation. The worker took 456.9 s, ledger $0.6226. See `aro-runs:/posttrain/aro717_c8_v5_maintenance_sft01_review_c6bebb36/eval/assessment.json`, SHA-256 `2454ede4ae8ed52e9e02944fabada614848cea70107dbcf281d8e3103edebc1a`.

## Earlier maintenance checkpoints and recovery plan (2026-12-29)

The [step 26 comparison](https://modal.com/apps/avatraxiom/main/ap-79FqRTIG2DFIMIzbrNomg3) also failed. On the same 896 primary cases, V5 had 368 passes and the halfway model 340 (10 gains and 38 losses). The paired change was −3.13 points (95% interval −4.58 to −1.67). Broad Python lost 19 net passes and warehouse tools lost eight. The verified cache, panel, probes and retention receipts reconciled. See `aro-runs:/posttrain/aro717_c8_v5_maintenance_sft01_mid_5f828576/eval/assessment.json`, SHA-256 `91a6e60e190c8829471229a1c213bfc8f3af1cf1c6d94952e51f78561cc142a9`. The worker took 386.9 s, ledger $0.5208.

The developer diagnostics at steps 13 and 26 scored 1 and 9 of 48 original reviews, 3 and 9 of 64 new reviews, 0 and 1 complete pairs, 5 and 7 original repairs and no new repairs. Keep these results exploratory. The complete diagnostic prompts are distinct from practice. Some short follow-up instructions repeat with different histories. Five original review problems shared both the final instruction and reference answer with at least one practice example. Two of the 19 step 51 passes had this overlap. None of the new tasks shared both.

**One recovery attempt.** At `8dd8b00` the first recipe included Python tool calls but omitted warehouse conversations, grounding and basic Python. Rebuild from V5 with all 6,784 original examples plus 1,824 fresh general training examples and a lower peak LR of 0.0000045. The two changes together test a practical remedy. They cannot identify a single cause. The [live preflight](https://modal.com/apps/avatraxiom/main/ap-ZRNrJkZbUDxo3SinZRiECH) resolved 88 updates, 8,525 scheduled records and 391,144 labels over 1,441,792 positions. The two local builds matched byte for byte at `pt_cd2_maintenance_02`, manifest SHA-256 `8304f2f060527944455f66e7543d8a100c1b80c4c7ee90501c43a3e34c5b909d`. Checked 1,568 Python references and negative controls, the text references against their verifiers, every serving prefix, and the full development panel and retention input digests. Four RL repair prompts reuse the wording of a follow-up with different initial requests. All 1,152 development cases remain unchanged with zero contamination hits.

Use the same unaided diagnostics and existing development protections. Skip RL on a clear broad regression, even with mixed rewards. If there is a viable parent, test the unchanged v9 RL recipe against the incumbent. Stop here for this recipe if it fails. No locked evaluation.

## Archived 150M pretraining comparison (reanalyzed 2026-12-29)

**A candidate difference in how the two systems use context.** The v4 ARO and OLMo 3 checkpoints have 150.63M and 151.04M parameters. Both reached step 45,800 after 3,001,548,800 training tokens. The tokenizer, corpus identifier `3f7a2896f6098877`, public task hashes and scored targets match. The [archived comparator](https://github.com/mkanat/ai/blob/c5657b21abd04f8991cfd769f6ac99bafaf56f32/tools/modal_train_olmo3.py) specifies the common 512 then 2,048 token schedule. OLMo 3 had lower development NLL (3.04577 vs 3.09103). The archived extension receipts report 203,104 tokens/s for OLMo and 77,005 for ARO on H100. Those rates cover only the last 4,600 steps of these historical implementations. This pair predates the current 717M model.

| Metric | ARO | OLMo 3 |
| --- | ---: | ---: |
| Seven-task mean accuracy, normalized where available | 45.60% | 44.99% |
| Seven-task mean accuracy, raw | 45.91% | 45.88% |
| WikiText-103 perplexity, 128 tokens of context | 44.03 | 43.60 |
| 256 tokens | 36.29 | 36.29 |
| 512 tokens | 31.91 | 32.66 |
| 1,024 tokens | 25.39 | 27.43 |

Across 58 distinct endings of 32 tokens each, ARO's mean NLL fell by 0.087 nats/token more than OLMo's from 128 to 1,024 tokens (paired 95% bootstrap interval 0.043 to 0.135). OLMo used a 512-token sliding window in 12 of 16 layers. A full-attention control would help separate the effect of that choice from the geometry. Both models trained at lengths above 1,024. The normalized accuracy gap was +0.61 points (interval −0.13 to +1.36). The intervals describe variation across these examples at one seed. They leave open how these results would change with another training run, architecture version or scale.

To replay from `results/public_evals/{aro,olmo3}_sota_150m_3b_v4_3b_cooled/`, verify the two `predictions.jsonl.gz` hashes below and join on `(task,index)`. Check prompt, choices, answer or target for 22,848 accuracy items and context preview, tail text and sizes for 58 documents. In report task order, use NumPy `default_rng(42)` with 50,000 paired resamples. For each accuracy task draw multinomial counts of the three possible correctness differences (−1, 0, +1), first raw then normalized, using the single LAMBADA score for both. Average task deltas equally. At WikiText draw 58 indices with replacement, keeping all four lengths for both systems together per document. Average the per-document NLL differences before computing percentile intervals.

- ARO checkpoint SHA-256 `a402b95cc4482cb3a4a5a819cbb3bcd2419c883199093f8c1cb69470d2adeb37`, predictions `69c9072f05c9c7d289595749eb966a0a95c387eb11322342ec70ece0848ef0bf`.
- OLMo 3 checkpoint SHA-256 `ee2162edc1bc7818f2377617c54c8f6315f515e11a292b385f88765b01d6a85c`, predictions `ffdbb9c2e1e22f12005daf61f5a0b5add4b02fabeab68ee17dfb25573b880ede`.

## Maintenance SFT with general practice (2026-12-29)

**Keep RL v9 for development.** Stop this branch at the frozen pilot. Relative to RL v9, basic Python, math and preference ranking each lost three net cases out of 128. Python tool use lost five. All four exceeded the two-point protection limit. Success on both sides of a changed requirement stayed at 1/32. No further RL updates or locked evaluation.

[Step 88](https://modal.com/apps/avatraxiom/main/ap-tVFhVkOejQqFcDnBjYwDTF) at `0146642` completed the planned pass on one H100. The worker took 175.4 seconds ($0.2452). The pilot reached 46,069 positions/s and warm training averaged 47,819 positions/s on the compiled path. All 88 steps executed and 17 clipped. Reconciled the 1,441,792 positions, 391,144 labels, learning rates, domain losses, probe and milestone receipts through steps 22, 44, 66 and 88. Verified the downloaded `aro-runs:/posttrain/aro717_c8_v5_maintenance_sft02_06592180/sft/checkpoint_step_000088.pt`, SHA-256 `3e1ecbc8e7414925826a6cee4faacf7f2fc7d68974e968f44462e9809662bcb4`. The 6,737 scheduled multi-turn records included 6,131 earlier supervised replies (84,650 labels) and 1,741 masked drafts.

On [the same diagnostics](POST_TRAINING.md#reproduce-maintenance-sft), the model solved 10/48 original reviews and 8/64 new ones, with 1/32 complete pairs. It solved five of the 21 original reviews whose final instruction never appeared in practice. It produced 27/192 correct sampled answers, with mixed outcomes on 18/48 prompts across all four types. Python repairs reached 9/16 original and 1/24 new, one more in each set than RL v9. The correction gains were smaller than those of the first maintenance run.

The [development comparison](https://modal.com/apps/avatraxiom/main/ap-YB9SaJAeHJO9g4blGw4jiW) recovered 44 net passes over the first run and finished at **372/896**. Against V5 (368), 28 gains and 24 losses gave +0.45 points (95% interval −1.12 to +2.01). Against RL v9 (376), 26 gains and 30 losses gave −0.45 points (−2.01 to +1.12). Basic Python and preference ranking both lost five net cases versus V5, exceeding the two-point protection limit. Warehouse tools reached 21/128, up from 12 for V5 and one for the first maintenance run. Grounding reached 128 normal stops but zero correct answers. Both chat domains stayed at zero. The raw bits per byte went from 0.841529 to 0.841629, public macro from 56.93% to 56.64%.

Reproduced the decision with 10,000 paired resamples and verified the strict FP32 probe, V5 cache, retention evidence and roster for each comparison. The independent roster build also checked 14,884 SFT user turns. The worker took 466.5 s ($0.6350). The assessment is `aro-runs:/posttrain/aro717_c8_v5_maintenance_sft02_review_dcdafad2/eval/assessment.json`, SHA-256 `1da6bbfd4ef0f470d694f984f11b4e802eb543468e10c3ef3bf6e1256d2366e5`.

The [frozen v9 pilot](https://modal.com/apps/avatraxiom/main/ap-bJAIk1E5B7zu7ksKOtvnZG) passed the reward diversity check. V5 and both maintenance candidates each produced 67/128 groups with at least one pass and one failure. They had 285, 255 and 301 successes out of 512 respectively. Relative to V5, step 88 gained 29 successes in Python tool use and lost 16 in math. Every successful assisted review across the three pilots (17, 18 and 16 of 48) matched one of the suggested answers verbatim after trimming whitespace. The pilot therefore gives limited evidence of unaided transfer.

Verified all 512 prefixes and masks, 336 deterministic scores and 69 tool calls. The largest first-batch replay ratio error was 0.000070. The worker took 185.5 s (ledger $0.2663). The files are in `aro-runs:/posttrain/aro717_c8_v5_maintenance_rl02_ff40b1cb/rl_pilot/`, report SHA-256 `ebd38072edad21e4cccfaf174822743bfe40631360d998cd369947b9d92614e3` and samples SHA-256 `37ebec14b8679fda5ab36a2668ef53d1a9448fc2e9a06cf0d3294b84d65eea61`. Modal reported $2.94 across the nine maintenance apps and $0.06 for the shared verifier sandbox in the two billing hours. All seven run ledgers had zero outstanding reservations and the container list was empty.

## 717M base context feasibility (2026-12-29)

**Use the same targets and preceding text for every model.** The earlier WikiText-103 reports score 32 tokens after a tokenizer-specific prefix. At 1,024 tokens, neither Qwen report shares a single exact target with CD2 at the same index across 58 rows. Dividing by bytes alone cannot repair that comparison. Keep [LFM2-700M](https://huggingface.co/LiquidAI/LFM2-700M) separate because its model card identifies the checkpoint as post-trained.

The [panel builder](../../tools/build_context_panel.py) verifies all 50 pinned PG-19 validation books against the original B01 prefix IDs. The local excerpts end at 8,192 tokens. The full books support 50 matched targets through 8K, 45 through 16K and 29 through 32K. Of the 50 books, 41 have enough ARO tokens for the longest window. Qwen3's 32,768 input limit excludes 12 of these with the selected target positions. Keep the same 29 indices from `complete_indices` at each length when measuring the full curve. They contain 5,709 target bytes. This is an exploratory English book panel. The validation split is separate from the PG-19 training split. Cross-source duplication and public model training overlap remain unknown.

Each book has one fixed continuation. Use Python character offsets in NFC-normalized text. Slice each context from its start to `target.start` and score from there to `stop`, with no added tokens, chat template or truncation. The builder checks round trips, target boundaries and input budgets. Contexts start at spaces near each nominal ARO length. At the 2K reference the complete input including the preceding continuation tokens fits in 2,043–2,048 positions. Longer points measure extrapolation. Compute BPB as total target NLL in nats divided by the total target UTF-8 bytes times ln(2). Pair by book and resample books together across lengths and models. The models differ in training data and budgets.

### Reproduce the matching check

Obtain `validation.parquet` from [the pinned split](https://huggingface.co/datasets/emozilla/pg19/blob/d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4/data/validation-00000-of-00001-0f92e2337f79aeac.parquet), SHA-256 `81680529564d4ead1c0e3859509a62d86c7126c32afc95dce6bd98e729e491ef`. Use tokenizer.json from [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) and [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68). Set B01 to the local copy of `aro-data:/scaling_v5/sota_v5_21b/b01` and Q3 and Q35 to the two tokenizer directories. Run the conversion with PyArrow available, then use the project environment.

```bash
python - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq

texts = pq.read_table("validation.parquet", columns=["text"])["text"].to_pylist()
Path("books.json").write_bytes(json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode())
PY
PYTHONPATH=src .venv/bin/python tools/build_context_panel.py --books books.json \
    --excerpts "$B01/eval/pg19_eval.json" --aro "$B01/tokenizer.json" \
    --qwen3 "$Q3/tokenizer.json" --qwen35 "$Q35/tokenizer.json" --out panel.json
sha256sum panel.json
```

The expected digest is `cec8d11787809fae67a49b2611821e32d033fa21fdcbfedd85176425c06f0776` with tokenizers 0.23.3. Compared the 424 contexts with the initial selection. Only the 2K reference changed.

### Checkpoint and scoring checks

- Verified the 717M CD2 pretrain checkpoint SHA-256 `c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200`. Both training and configured length are 2,048. The strict FP32 [tail scoring path](inference.py#L497) uses [tiled causal attention](layers.py#L389) and can score longer inputs without changing the model. The separate generation API checks capacity.
- Verified both Qwen safetensors digests against the pinned repositories. Transformers 5.27.1 in FP32, SDPA, `use_kernels=False`, `use_cache=False`, text only. Use `Qwen3ForCausalLM` and `Qwen3_5ForConditionalGeneration`. Pass the joint IDs except the last token. Set `logits_to_keep` to the model's continuation length and sum negative log-softmax at the continuation IDs. For ARO use `score_long_context` with the same input length and target count, one sequence at a time.
- Book 3 at the native reference has 7,743 context bytes and a 200-byte target with SHA-256 `892d89e8ea388ba8f7229471c5a7d2c812344c891ee874e2a536949a49a3b146`. The three systems in manifest order had 2,048 / 2,046 / 2,099 input positions and 60 / 58 / 60 labels. FP32 target NLL sums were 192.291918 / 158.215770 / 167.865945. These are single-example replay checks. No model ranking or inference about architectural quality.
- The longest matched prefix on book 3 spans 132,011 bytes. The Qwen3 and Qwen3.5 CPU checks produced finite normalized distributions on 32,591 and 33,307 input positions respectively. The context before the first target accounts for 32,534 and 33,248 tokens. Both loaded without missing, extra or mismatched weights. The SHA-256 digests of the safetensors files are `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` and `c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c`.
- Separately tested ARO with one intact B01 development document. Read `eval/dev.bin` (SHA-256 `d636bf1e2429250497aff9c368563ead23929ecd770682fd9eccd1a6574768d1`) as little-endian uint16 and split at EOD 0. Keep the longest span (34,661 tokens). Fix its final 32 targets. For each L in 2,048, 4,096, 8,192, 16,384 and 32,768 use `StaticInferenceSession.forward_tail_log_probs` on `ids[:, -L-32:-1]` with `n_tail=32`. All distributions were finite, with maximum absolute log normalizer below 0.000004 on FP64 readback. Mean total variation across the 32 predictions was 0.00387 between 16K and 32K. The 32K probe took 1,519 s on 12 CPU threads and peak process RSS reached 11.1 GiB. These checks demonstrate execution and sensitivity on one document. They do not establish gains from long context, GPU throughput or long-form generation quality. No paid runs.

## Matched 717M pretrain comparison on PG-19 (2026-12-29)

Used the 29 books eligible at every length, one fixed continuation per book. All 783 scores cover the same 5,709 unique target bytes. Lower bits per byte (BPB) means better prediction. The length labels refer to ARO input budgets. Each model sees the same text with its own tokenizer.

| ARO positions (nominal) | ARO 717M CD2 | Qwen3 0.6B Base | Qwen3.5 0.8B Base |
| ---: | ---: | ---: | ---: |
| 128 | 1.25039 | 1.15311 | 1.16805 |
| 256 | 1.22876 | 1.12907 | 1.14486 |
| 512 | 1.19165 | 1.09899 | 1.10893 |
| 1,024 | 1.16651 | 1.07270 | 1.08136 |
| 2,048 | 1.16038 | 1.06258 | 1.07118 |
| 4,096 | 1.17461 | 1.05424 | 1.06208 |
| 8,192 | 1.18564 | 1.04590 | 1.05302 |
| 16,384 | 1.18695 | 1.04116 | 1.04699 |
| 32,768 | 1.18793 | 1.03608 | 1.04234 |

All three checkpoints gained similarly from 128 to 2,048 positions (0.0900, 0.0905 and 0.0969 BPB respectively). ARO had higher loss at every length. From 2K to 32K ARO worsened on 26 books and improved on three. Each Qwen improved on 25 books. Positive gains mean lower loss. Paired 95% percentile intervals from 50,000 whole-book bootstrap samples (seed 42) give

| Checkpoint | Gain from 2K to 32K | 95% interval |
| --- | ---: | ---: |
| ARO CD2 | −0.0276 | [−0.0391, −0.0173] |
| Qwen3 | +0.0265 | [+0.0152, +0.0397] |
| Qwen3.5 | +0.0288 | [+0.0156, +0.0438] |

The loss gap widened by 0.0541 [0.0366, 0.0750] and 0.0564 [0.0379, 0.0783] BPB respectively. Removing any single book preserved both directions. This is evidence about these checkpoints on this panel. CD2 extrapolates to 16 times its trained length while the Qwen checkpoints stay inside their configured limits. Training budgets, data and potential overlap also differ. A controlled follow-up would match training length, tokens and corpus between ARO and a Transformer before comparing extrapolation.

### Replay

The [loss archive](../../configs/context_cd2_pg19.json) stores summed target NLL in nats per book, in model, length and book order, plus byte counts and input and weight digests. Recompute the table and paired intervals locally without a GPU or remote calls.

```bash
PYTHONPATH=src:. .venv/bin/python - <<'PY'
import json
from pathlib import Path
from tools.modal_context_eval import paired_bpb

scores = json.loads(Path("configs/context_cd2_pg19.json").read_bytes())
print(json.dumps(paired_bpb(scores), indent=2))
PY
```

To remeasure on Modal, run `PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_context_eval --root tmp/pg19-new`. A fresh directory scores all models. Reusing a directory validates receipts and runs missing lengths with a 2K reference check. The [runner](../../tools/modal_context_eval.py) uses read-only volumes. CD2 comes from `aro-runs:/aro717_v5_c8_cd2_21b_ext/step_160000.pt`. The Qwen weight directories and `windows/{pinned.json,*.z}` live under `aro-data:/eval_cache/context_cd2_v1/`. To regenerate the windows, place the panel above as `pinned.json` alongside `books.json` and the two Qwen tokenizers in their model-named subdirectories, then call `prepare(root, aro_tokenizer_path)` with Path arguments. All three decompressed token arrays must match their pinned digests.

### Numerical checks and recovery

Used NVIDIA H100 80GB, PyTorch 2.16.0+cu132, FP32, batch one, causal right padding and no KV cache. Verified normalized distributions and exact eager versus graph replay on the first book of each bucket. The 2K GPU reference sums were 192.290034, 158.216618 and 167.868557 nats, within 0.003 nats of the CPU anchors above.

- ARO saved through 16K in [A1](https://modal.com/apps/avatraxiom/main/ap-BShGFzOtMHvANTOqvQt5yS). At 32K, CUDA graph capture ran out of memory with full, segmented ([A2](https://modal.com/apps/avatraxiom/main/ap-B844843g4QHJ3wmWilBsjU)) and single-layer ([A3](https://modal.com/apps/avatraxiom/main/ap-zIST26o7yqEm3Ed3roYnDC)) capture. [A4](https://modal.com/apps/avatraxiom/main/ap-4QS85NDBWgczSiH3pRloiA) reused one layer graph across all books with 128-query tiles, retaining the full prefix. Its first book matched eager log probabilities across the vocabulary.
- [Q1](https://modal.com/apps/avatraxiom/main/ap-wTJ6H7gtXrKdPZgLrp6niO) saved all nine Qwen3 receipts. Qwen3.5 failed replay there and again with deterministic algorithms in [Q2](https://modal.com/apps/avatraxiom/main/ap-ygnxzcYwmVhtXjJiWqjBeD) (maximum discrepancy 0.0000248). Explicit single-sequence attention and positions in [Q3](https://modal.com/apps/avatraxiom/main/ap-IrQfILmDzuBQdYD90k0vw2) passed, avoiding automatic mask selection during capture.
- Modal reported $1.90 across all seven apps including failed attempts. Confirmed zero active containers after completion.

## OLMo 3 matched pretraining cost pilot (2026-12-29)

**Scope.** Speed and cost only. Upstream Hugging Face Transformers 5.27.1 `Olmo3ForCausalLM`, 27 full-attention layers, width 1,280, 10 query and KV heads, SwiGLU width 4,608 and tied 49,152-token vocabulary. This gives 717,758,720 total and 654,844,160 body parameters vs 717,923,913 and 667,592,265 for CD2. The full 2,048-token window is available to every layer. No sliding-window restriction. The pilot used FP32 weights, BF16 autocast, compiled decoder layers and cross-entropy, PyTorch variable-length causal attention via the HF attention interface, NCCL DDP and fused AdamW at a fixed 0.0001 LR. The optimizer and LR measure cost only. A full quality comparison still needs Transformer LR selection, the warmup and cooldown schedule and durable resume.

**Exposure.** Main uses 144,000 updates of 131,072 tokens from `b01/main` at 512. The last 16,000 updates use `cd2_01/extension` at 2,048. The CD2 manifest root matches the ARO checkpoint and binds the B01 parent and main blocks. Its 30,462,376 replay positions explain the difference between 20,971,520,000 total and 20,941,057,624 distinct tokens. The [pilot](../../tools/modal_olmo_pilot.py) pins both roots and block-list digests, checks the accessed shard digests, uses the ARO strided reader and isolates EOD and document starts. The attention adapter checks outputs and Q/K/V gradients against an explicit mask at both lengths. Each pilot used six warmup and 48 timed updates per phase, beginning at that phase's first block. No weights retained.

| GPUs | Tokens per GPU | 512 tok/s | 2,048 tok/s | Train hours | Train USD | Total hours | Total USD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32,768 | 368,043 | 349,147 | 15.91 | 290.30 | 16.87 | 307.81 |
| 8 | 16,384 | 685,524 | 648,973 | 8.55 | 311.78 | 9.51 | 347.09 |

Prefer [four H100s](https://modal.com/apps/avatraxiom/main/ap-qcAqEFvxIslMfFEp1UWifo) for lower cost. [Eight H100s](https://modal.com/apps/avatraxiom/main/ap-FJUP3OTE2bvPxrmK05oJOP) delivered 1.86× throughput. Both runs used identical first input digests per phase, the same global batch and matched initial mean NLL within 0.000001. Timings include data reads from the opened shard, ranks synchronizing, clipping and optimizer steps. The final warmup step on four GPUs at 512 took 0.28 ms for input, 102.61 ms forward, 1.11 ms loss, 233.61 ms backward including synchronization, 3.04 ms clipping and 7.02 ms optimizer. This is one short run per topology, with no claim of maximum hardware utilization.

At [Modal list prices](https://modal.com/pricing) the hourly cost per H100 plus three cores and 16 GiB host RAM is $4.56. Total estimates assume a 524,288-token distributed forward timing proxy every 500 updates, one initial shard read and one synchronous save per 2,000 updates, plus one minute of startup per three hours. Each 8.61 GB local save took about 4.9 s. **Remote transfer was unmeasured.** At 30 s extra per upload, use the totals above. Varying upload time from 10 to 60 s yields $300–320 with four and $331–371 with eight. These scenarios exclude LR selection, failures, storage and final independent evaluation. Modal billed $4.36 for the six pilot and profiling workers together. Confirmed no active containers.

### Profiling and discarded measurements

The initial tests used the correct B01 main phase but the original B01 extension. Their 2K data are excluded from the CD2 forecast. Main throughput went from 342,558 tokens/s on [4 × 16,384 with two accumulation passes](https://modal.com/apps/avatraxiom/main/ap-VIIOjXcBN7zWLRv1oturO1) to 362,425 on [4 × 32,768](https://modal.com/apps/avatraxiom/main/ap-v8VLlsaCmCszokmP0pP7P8). Each used three 16-step timing windows. Stopped the [queued eight-GPU version](https://modal.com/apps/avatraxiom/main/ap-5mBR4HOmucq9B29OqaasWA) before allocation.

A [four-H100 diagnostic](https://modal.com/apps/avatraxiom/main/ap-CroLlki3p5fEUcVNe9NIpS) recorded a rank-zero PyTorch Profiler trace at both lengths, with 16,384 tokens per GPU per forward pass. GPU activity occupied 366.9 of 386.5 ms at 512 and 435.2 of 446.9 ms at 2K. NCCL alone occupied 2.22 and 2.10 ms after excluding overlaps. One cuDNN ragged backward dot-product kernel grew from 11.3 to 43.5 ms. CUDA graph replay gained only 0.8% and 1.8% over compiled execution in this short trial. Keep the simpler compiled path. A [smaller document offset table](https://modal.com/apps/avatraxiom/main/ap-KCM4rwoqmD3307KWAzXuGq) changed shape during training, with one slow 8.43 s window vs 5.63 and 5.67 s. The corrected pilot sizes its table before compilation. For a sustained run, compute the worst-case capacity for each length ahead of time across all shards.

### Reproduction

Recalculate from the [small receipts](../../configs/olmo_cd2_pilot.json) offline.

```bash
PYTHONPATH=src:. .venv/bin/python - <<'PY'
import json
from pathlib import Path
from tools.modal_olmo_pilot import forecast

for receipt in json.loads(Path("configs/olmo_cd2_pilot.json").read_bytes()):
    for upload in (10, 30, 60):
        print(receipt["world"], upload, forecast(receipt, upload))
PY
```

To repeat the bounded measurements on Modal, use fresh output filenames.

```bash
PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_olmo_pilot --world 4 --micro 32768 --output four.json
PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_olmo_pilot --world 8 --micro 16384 --output eight.json
```

## OLMo 3 at ARO 717M main checkpoints (2026-12-29)

The [bounded trainer](../../tools/modal_olmo_train.py) uses the pilot architecture and B01 main batches. [Scanned](https://modal.com/apps/avatraxiom/main/ap-I2crSCOyC3mPB7FFnvpCEl) all 24 input shards, verifying SHA-256 and vocabulary range. For each batch slice, count row starts, EODs, and tokens immediately after EODs once each. Across 192,000 microbatches the maximum was 220. Use a 224-entry table for the continuation. The initial sweep used 512 slots. Both preserve every document boundary. Four H100s each process 64 rows of length 512 per step. The first 48,000 steps consume 6,291,456,000 positions. Stop at the shared branch point with no cooldown.

[Learning-rate selection](https://modal.com/apps/avatraxiom/main/ap-2MTSQVNbymEym0IQmKxA5O) used the same initial weights (seed 717), exact same first 750 updates and fresh optimizer state per candidate. Fused AdamW with betas 0.9 and 0.95, clip 1, weight decay 0.1 for non-embedding matrices and zero for tied embeddings and norms. Linear warmup through step 500 then constant. BF16 autocast under FP32 master weights. Minimize dev NLL at step 750, choosing 0.0012. No clipping in steps 501–750 for any candidate.

| Peak LR | BPB | PPL | NLL |
| ---: | ---: | ---: | ---: |
| 0.0003 | 1.39686 | 85.738 | 4.45130 |
| 0.0006 | 1.32287 | 67.730 | 4.21552 |
| 0.0012 | 1.30211 | 63.394 | 4.14937 |

The selected step 750 checkpoint reproduced the scores exactly after reload. Its SHA-256 is `0f0742dcf880c74471683d3a42354780e681bf1f26ddf55e2a743434ac8bedcc`. Use `PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_olmo_train --goal 48000` to continue the same run from its last committed receipt. Checkpoints include optimizer state and live under `aro-runs:/olmo3_718m_b01_main_48k_v1/`. Evaluation uses 1,024 contiguous rows of 512 shifted target tokens, full FP32 SDPA with an explicit causal document mask and a checked CUDA graph, FP64 accumulation and identical byte accounting to CD2. Excluding EOD and zero-byte targets leaves 523,769 predictions covering 2,407,955 bytes. BPB, PPL and NLL summarize the same losses. This is a development comparison, with LR selected on the development panel.

### Matched B01 7B branch

Preserve step 48,000. Run `PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_olmo_train --goal 53400` for the separate `aro-runs:/olmo3_718m_b01_7b_ext_v1/` branch. The reference is ARO's `aro717_v5_c8_7b_ext_segment_result_step_053400.json`. Use B01's own extension with cursor zero, retaining the optimizer and global step. CD2's later extension belongs to the 21B run. The [shard audit](https://modal.com/apps/avatraxiom/main/ap-1Xgo2si0mZmE3eneyRb1rG) verified SHA-256 and vocabulary range on all three required shards, with at most 98 segments per microbatch. The [reader check](https://modal.com/apps/avatraxiom/main/ap-0aJYLOkdYW9vrT8TyeOFUb) exercised shard boundaries and both ends of the range and confirmed identical flattened inputs, targets and byte weights across evaluation lengths.

Use 64 rows of 2,048 tokens globally and 5,400 steps of linear decay to 10% of each model's peak LR. This adds 707,788,800 positions for a total of 6,999,244,800. ARO reports 6,999,232,092 distinct tokens. Score both lengths for OLMo at both endpoints, comparing against ARO at 512 for the main branch and 2,048 after cooldown. Keep diagnostic probes fixed at 512.

### OLMo 3 vs ARO 717M at matched exposure (2026-12-30)

[Main training](https://modal.com/apps/avatraxiom/main/ap-8s0rM0wPLonrPtZizgEYXz) lost the Modal connection near 29,000. [Recovery](https://modal.com/apps/avatraxiom/main/ap-k1nfvKPMWXkvgHiWN6wJyV) restored the last committed step 28,000 with identical dev loss sum. [Cooldown](https://modal.com/apps/avatraxiom/main/ap-NTI2lwqgw2BTbFYPK19rA7) reproduced step 48,000 exactly. The matched ARO 7B receipt contains both phases. The last column is 100 × (1 − OLMo BPB / ARO BPB). Context is 512 through step 48,000 and 2,048 thereafter.

| Step | OLMo BPB | PPL | NLL | ARO BPB | PPL | NLL | OLMo BPB reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 1.08909 | 32.154 | 3.47053 | 1.09894 | 33.180 | 3.50194 | 0.90% |
| 8,000 | 1.03543 | 27.100 | 3.29954 | 1.06617 | 29.890 | 3.39752 | 2.88% |
| 12,000 | 1.00748 | 24.791 | 3.21049 | 1.04819 | 28.225 | 3.34021 | 3.88% |
| 16,000 | 0.99687 | 23.967 | 3.17669 | 1.04390 | 27.842 | 3.32653 | 4.50% |
| 20,000 | 0.98972 | 23.427 | 3.15388 | 1.04014 | 27.510 | 3.31457 | 4.85% |
| 24,000 | 0.97992 | 22.706 | 3.12264 | 1.03318 | 26.907 | 3.29239 | 5.16% |
| 28,000 | 0.97283 | 22.199 | 3.10006 | 1.02828 | 26.490 | 3.27676 | 5.39% |
| 32,000 | 0.97114 | 22.080 | 3.09468 | 1.02902 | 26.552 | 3.27912 | 5.62% |
| 36,000 | 0.96532 | 21.674 | 3.07612 | 1.02432 | 26.158 | 3.26414 | 5.76% |
| 40,000 | 0.96309 | 21.521 | 3.06903 | 1.02365 | 26.102 | 3.26201 | 5.92% |
| 44,000 | 0.96134 | 21.401 | 3.06344 | 1.02288 | 26.038 | 3.25955 | 6.02% |
| 48,000 | 0.96220 | 21.460 | 3.06619 | 1.02628 | 26.322 | 3.27039 | 6.24% |
| 52,000 | 0.88361 | 16.706 | 2.81575 | 0.93459 | 19.652 | 2.97819 | 5.45% |
| 53,400 | 0.86502 | 15.745 | 2.75650 | 0.90395 | 17.824 | 2.88056 | 4.31% |

At fixed 512 context OLMo improved from 0.96220 to 0.90156 BPB across the extension. At fixed 2,048 context the same endpoints scored 1.42281 and 0.86502. The 512-trained model initially struggled beyond position 512. An [independent CPU check](https://modal.com/apps/avatraxiom/main/ap-y3gZGGW17OIaUT41yDJAnF) used upstream SDPA on the first eight complete 2,048-token dev rows without EOD or excluded targets. Mean NLL by successive 512-token quarters was 3.79, 6.15, 7.44, 7.55 with full context and 3.79, 3.64, 3.80, 3.77 with resets. Explicit causal masking reproduced default logits on the first row. After 500 extension steps, full-panel 2,048 BPB had recovered to 0.93265.

ARO gained 0.12233 BPB during the phase change and OLMo gained 0.09719, narrowing the absolute gap from 0.06408 to 0.03893. These are single-run development results for two training recipes. The phase change bundles LR decay, new data and longer sequences. Model-specific rates, optimizer choices and tuning histories limit architectural conclusions. ARO reached 0.85279 BPB after 21 billion training tokens. OLMo training ended at 7 billion tokens.

The OLMo model plus optimizer checkpoint SHA-256 values are `b5662e562848053c802bf50cdc926e8af8f97bcadf4ebefc80cbe19ee4805d5b` for `step_048000.pt` and `60fe82bf7bb71f7d77c93ea76d2419e1491d5cc1149532e8380928c042773c4a` for `step_053400.pt`. Their sibling JSON receipts contain the complete history.

Modal reported $108.54 across these eight apps, including $92.34 for main training and recovery, $11.20 for cooldown, $4.97 for LR selection and $0.03 for CPU checks. This excludes earlier throughput pilots and ongoing storage. No active containers remained.

## ARO and OLMo 3 on public base-model benchmarks after 7B tokens (2026-12-30)

![Paired zero-shot accuracy differences and PG-19 loss curves](aro_olmo_7b.svg)

**OLMo leads by 1.52 percentage points on the eight-task mean** (paired 95% interval +0.86 to +2.17). The largest differences are on ARC-Easy and HellaSwag. Both models trained on the same token stream through 53,400 updates. This compares the two selected recipes at one seed each. The last column shows the final ARO model at three times the exposure.

| Zero-shot accuracy (%) | ARO 7B tokens | OLMo 7B tokens | ARO 21B tokens |
| --- | ---: | ---: | ---: |
| ARC-Challenge | 27.13 | 28.92 | 27.82 |
| ARC-Easy | 47.94 | 52.19 | 51.98 |
| BoolQ | 61.74 | 61.68 | 61.41 |
| HellaSwag | 37.43 | 41.49 | 42.49 |
| LAMBADA OpenAI | 42.93 | 41.98 | 43.64 |
| PIQA | 65.40 | 67.68 | 67.79 |
| SciQ | 77.70 | 76.40 | 83.60 |
| WinoGrande | 50.91 | 52.96 | 52.96 |
| Equal-weight mean | 51.40 | 52.91 | 53.96 |
| Equal-weight mean with raw likelihood | 51.63 | 52.78 | 53.66 |

Used the repository's zero-shot v2 prompts and byte-normalized choice likelihood (including the delimiter), with greedy exact final-word accuracy on LAMBADA. Raw likelihood gives an OLMo lead of 1.14 points [+0.47, +1.82]. BoolQ is weak evidence here. With normalization both 7B models chose yes 3,188 times in 3,270 cases. Always answering yes scores 62.17%. The predictions agree on input and scoring exposure across 26,118 accuracy items and 58 WikiText-103 documents. The [paired results](../../configs/public_b01_7b.json) include model, dataset and prediction hashes, discordant counts and percentile intervals from 50,000 within-task paired bootstrap draws (NumPy seed 42). Intervals reflect example variation conditional on these tasks and checkpoints.

| WikiText-103 prefix | ARO, 7B training tokens (PPL) | OLMo, 7B training tokens (PPL) |
| ---: | ---: | ---: |
| 128 | 28.61 | 25.62 |
| 256 | 23.27 | 21.22 |
| 512 | 19.88 | 18.46 |
| 1,024 | 15.66 | 15.24 |

WikiText measures the same 32-token ending per document at all lengths, 1,856 targets over 8,022 bytes. The 1,024-token difference of −0.027 nats/token for OLMo has a paired 95% interval of [−0.077, +0.021]. These are fixed endings rather than whole-corpus perplexities.

From 128 to 1,024 prefix tokens, ARO improved by 0.08287 nats/token more than OLMo [0.05045, 0.11588]. This resembles the archived 150M difference of 0.087 on the same benchmark. The present OLMo uses full attention throughout. The 150M run used a different tokenizer and a different architecture. The larger gain here starts from worse short-context scores.

The [OLMo evaluation](https://modal.com/apps/avatraxiom/main/ap-pAGQEWpIdFyruEZGAPxVTf) took 301 seconds including loading on one H100. Verified the saved ARO checkpoint hashes locally and reused both full ARO prediction files. For fresh measurements, run the following from the repo root with the existing Modal volumes. Omit the first command when the ARO files are already present.

```bash
export PYTHONPATH=src:.
.venv/bin/modal run -m aro.train.public_eval \
    --checkpoint aro717_v5_c8_7b_ext/step_053400.pt \
    --checkpoint-sha256 14a8232b2daae3f66df9c1d7b6b0d894ebc40d8290b60956468a16f301d87dcb \
    --tokenizer scaling_v5/sota_v5_21b/b01/tokenizer.json \
    --tasks lambada_openai,hellaswag,piqa,arc_easy,arc_challenge,sciq,winogrande,wikitext103,boolq \
    --run-id aro717_v5_c8_7b_cooled --save-predictions
.venv/bin/modal run -m tools.modal_olmo_public
.venv/bin/python tools/compare_base_evals.py \
    results/public_evals/aro717_v5_c8_7b_cooled results/public_evals/olmo3_718m_b01_7b_cooled
```

### Archived ARO run at 21 billion training tokens

Both ARO runs started their final 16,000 updates from the same checkpoint at step 144,000 and finished at 20,971,520,000 training positions. The data mixture and learning-rate schedule changed together, so the comparison cannot isolate either effect.

| ARO run | Learning rate in the last 16,000 steps | Dev BPB | Dev PPL | Dev NLL | Eight-task mean | Raw mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Archived | Linear decay from 0.01 to 0.001 | 0.88445 | 16.751 | 2.81843 | 52.59% | 52.60% |
| Used for post-training | Square-root decay from 0.01 to 0.00001 | 0.85279 | 15.143 | 2.71755 | 53.96% | 53.66% |

The archived model scored 27.13% on ARC-Challenge, 47.60% on ARC-Easy, 62.17% on BoolQ, 39.24% on HellaSwag, 46.65% on LAMBADA, 66.43% on PIQA, 78.60% on SciQ and 52.88% on WinoGrande. WikiText-103 perplexity was 26.92, 21.71, 18.54 and 14.68 at prefixes of 128, 256, 512 and 1,024 tokens respectively.

The public evaluation command above takes the following checkpoint paths, SHA-256 digests and run IDs.

- Archived — `aro717_v5_c8_7b_rewind_048000_ext/step_160000.pt`, `eb4eb9ff22602e0c862846abc7c6580cf8213a506d3bad93131ab00473165a9f`, `aro717_v5_c8_21b_cooled`.
- Used for post-training — `aro717_v5_c8_cd2_21b_ext/step_160000.pt`, `c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200`, `aro717_v5_c8_cd2_21b_cooled`.

### Matched PG-19 comparison through 32K

**ARO has lower BPB on all 29 books at every tested length above 2K.** It also loses predictive accuracy relative to its own rolling 2K baseline. In these runs the practical advantage is a much smaller penalty from excess context. OLMo has lower aggregate loss throughout the training range. The 128-to-2K gain is 0.07531 for ARO and 0.06839 for OLMo. Their difference of +0.00692 BPB has a paired 95% interval of [−0.00556, +0.01831].

The [two checkpoints](../../configs/context_b01_7b_pg19.json) use 717,923,913 and 717,758,720 parameters respectively, with 512-token main training and a 2,048-token extension. The earlier pinned PG-19 panel supplies the same 29 validation books, 1,454 scored tokens and 5,709 target bytes. Both models see identical B01 IDs and predict the same continuation within each book. Lengths are nominal, as in the CD2 comparison. The 2K row fits the entire scored forward pass inside 2,048 positions. Other labels refer to approximate prefix lengths before the continuation. Longer rows test the original weights and positional settings without adaptation.

| Nominal length | ARO BPB ↓ | OLMo BPB ↓ | Books with lower ARO loss |
| ---: | ---: | ---: | ---: |
| 128 | 1.16268 | 1.12589 | 6 |
| 256 | 1.14381 | 1.10810 | 5 |
| 512 | 1.11658 | 1.08088 | 7 |
| 1,024 | 1.09623 | 1.06681 | 8 |
| 2,048 | 1.08738 | 1.05750 | 9 |
| 4,096 | 1.09534 | 1.27219 | 29 |
| 8,192 | 1.10970 | 1.28086 | 29 |
| 16,384 | 1.11111 | 1.50619 | 29 |
| 32,768 | 1.11160 | 1.90238 | 29 |

**Rolling baseline.** Predict every target using exactly the previous 2,048 tokens. ARO scored 1.08734 BPB, OLMo 1.05751. Extending to 32K raises ARO loss by 0.02426 [0.01582, 0.03319] and OLMo loss by 0.84487 [0.73784, 0.99579]. ARO improves on two books and OLMo on zero. Dropping any single book leaves both losses higher. The 32K difference between the systems is 0.79078 [0.68288, 0.94534] BPB. Intervals use 50,000 paired book resamples, recomputing total NLL over total bytes each time.

**Older-text control.** Keep the target and most recent half of each prefix fixed. Replace the oldest half, rounded down, with the same number of tokens from the start of the next book's window, wrapping at the end. Report replacement loss minus intact loss in BPB. Positive values mean the correct older text helped at that length. Intervals are conditional on this donor assignment.

| Prefix | ARO benefit [95% interval] | OLMo benefit [95% interval] |
| ---: | ---: | ---: |
| 2K | +0.01253 [0.00518, 0.02124] | +0.01554 [0.00580, 0.02674] |
| 4K | +0.00339 [0.00152, 0.00546] | +0.01652 [−0.01947, 0.05606] |
| 8K | −0.00006 [−0.00053, 0.00039] | +0.01617 [0.00690, 0.02566] |

At 8K OLMo benefits from real distant text compared with unrelated text, yet discarding that text and limiting the input to 2K works much better. ARO is nearly insensitive to that swap. This experiment measures continuation prediction. It leaves explicit retrieval, generation quality, other position encodings and independent seeds open. ARO 7B also beats the earlier 21B CD2 checkpoint on this particular panel at every length, despite CD2's stronger general development scores. Data mixtures and cooldowns differ between those two ARO runs.

### Verification and replay

The [intact comparison](https://modal.com/apps/avatraxiom/main/ap-rfhWsFDDRDNi0lwwWR8reb) and [controls](https://modal.com/apps/avatraxiom/main/ap-fUHi7yOU0NJDLBneFEX0zo) reproduced the same 2K scores for every book. On the first book, the FP32 CPU target loss sums were 159.133098 and 160.358746 nats at 2K, versus 159.1334 and 160.3599 on GPU. The [OLMo CPU check](https://modal.com/apps/avatraxiom/main/ap-zu4NYIWt9YPL2YLhIVX0Ef) also reproduced the unpadded 32K loss (284.37509 vs 284.37525 nats). Each CUDA graph passed its eager replay check. The ARO 32K path reused a graph per layer across books with 128-query tiles. The full prefix remained visible.

Use the existing cached windows and checkpoints for a fresh measurement. For local analysis the second command reads only the committed loss archive.

```bash
export PYTHONPATH=src:.
.venv/bin/modal run -m tools.modal_context_eval --matched --root tmp/pg19-b01-7b
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from tools.modal_context_eval import paired_bpb

data = json.loads(Path("configs/context_b01_7b_pg19.json").read_bytes())
print(json.dumps(paired_bpb(data), indent=2))
PY
```

Modal reported $2.49 for the four evaluation apps, including CPU verification and controls. No active containers remained.

### Retrieving a specific answer beyond 2,048 tokens (2026-12-30)

**Result.** The frozen ARO 717M checkpoint can copy a highlighted number from beyond its longest training window. It sometimes does so in ordinary book text. Both models struggle to retrieve a person's latest location. These results complement the PG-19 language modeling comparison above. Shortening ordinary book contexts to 2,048 tokens still improves average BPB on that panel.

Use the same two 7B-token checkpoints at step 53,400 and the same B01 tokenizer. No adaptation, positional changes or sampling. In each pair, change the correct answer in the old text while preserving prompt length and all of the last 2,048 tokens. Count a **paired success** only when the model produces the exact answer on *both* versions. A deterministic model using just those last 2,048 tokens cannot succeed on both. The [score archive](../../configs/retrieval_b01_7b.json) contains the original, edited and paired scores for every split, including short controls, plus the input and prediction digests.

| Cases with the answer entirely beyond 2,048 tokens | ARO original | OLMo original | ARO both | OLMo both | Difference on both, percentage points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Landmark Attention passkey | 47/118 | 6/118 | 46/118 | 2/118 | +37.3 [28.8, 45.8] |
| Same passkey task with PG-19 filler | 26/73 | 11/73 | 21/73 | 9/73 | +16.4 [2.8, 29.7] |
| BABILong QA1 | 2/81 | 0/81 | 1/81 | 0/81 | +1.2 [0.0, 3.9] |

**Passkeys.** Use the [Landmark Attention generator](https://github.com/epfml/landmark-attention/blob/d963e504fa2424687c6cbd412b54f1626e832292/llama/run_test.py#L96-L117) wording and placement scheme with 50 random numbers per selected character budget, from 1 to 50,000. The prompt gives the number twice in a single passage. Measure distance to the *last digit of the second copy*, counting the immediately preceding token as distance one. The edited number has the same length and a different first digit. Replace both copies. Measure strict greedy completion of the entire number followed by a non-digit, a stricter criterion than extracting the first number anywhere in a response. This is a paired diagnostic using public tasks, with no leaderboard comparisons.

| Input tokens | Distance in distant subset | Distant pairs | ARO both | OLMo both | ARO both with books | OLMo both with books |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,728–2,732 | 2,068–2,681 | 14 | 14 | 2 | 6 | 7 |
| 3,795–3,800 | 2,180–3,605 | 29 | 29 | 0 | 15 | 2 |
| 5,395–5,399 | 2,086–5,334 | 30 | 3 | 0 | 0 | 0 |
| 10,194–10,199 | 2,192–9,907 | 45 | 0 | 0 | — | — |

Both models got 50/50 pairs at about 1,400 input tokens. At greater lengths, the farthest observed unaided ARO pair was 4,207 tokens back with repetitive filler and 3,589 with books. Individual successes do not define a reliable context window. The total input length and the distance to the answer vary together.

The book variant is a follow-up control. Replace only the two filler spans using distinct portions of the same 29 PG-19 validation windows as above. Keep all 50 draws at each of the selected budgets, preserving each key, its position, the query and the input length. Each number occurs exactly twice. In a successful example verified separately with incremental CPU decoding (`book-14000`, zero-based index 3), the last digit was 3,039 tokens back. ARO generated `48312`, then `35314` after the edit. Truncation gave a generic phrase.

**Answer format matters.** After inspecting the errors, we also restricted just the first generated token to a digit from 1 to 9. The model chooses the digit and is given neither the correct prefix nor the answer length. Every subsequent step uses the entire vocabulary. On the 30 distant passkeys at about 5,400 tokens this raised ARO from 3 to 29 paired successes and OLMo from 0 to 2. Both scored 1/30 with book text under that constraint. At about 10,200 tokens even this diagnostic yielded just 1/45 for ARO and 0/45 for OLMo. The archive calls this score `both_formatted`.

**Locations.** Use all 100 [BABILong QA1](https://huggingface.co/datasets/RMT-team/babilong/tree/ee0d588794c7ac098062ee0d247c733d62e94fe2/data/qa1) examples at each of 0k, 1k, 2k, 4k and 8k. Align the original movement sentences in order and verify the latest update for the named person against the supplied answer. Append a base-model answer stem ending in the person's name and “is in the”. Grade the next token. All six possible rooms are one token. At 0k, ARO got 54/100 and OLMo 32/100. Always selecting the room from the last movement sentence gets 53/100. Only 23 of 100 questions at 4k and 58 at 8k have a distant answer. Among those 81, restricting the output to the six rooms gave 14 and 16 correct originals, close to the 13.5 expected from random guessing. The edits swap rooms with another person's distant fact in 61 cases, preserving word counts, and change the single room in the other 20. Reliable person-specific recall remains unproven.

**First-token evidence.** Average the correct answer's first-token log probability over both versions of each pair. Subtract the mean under the common rolling 2,048-token context or under the opposite edit, in nats. Positive values indicate a benefit. These measurements capture probability changes even if greedy decoding fails.

| Distant subset | ARO vs rolling | ARO vs opposite edit | OLMo vs rolling | OLMo vs opposite edit |
| --- | ---: | ---: | ---: | ---: |
| Passkey | +4.124 | +2.278 | +3.713 | +0.933 |
| Passkey with books | +5.343 | +2.182 | +3.785 | +1.132 |
| BABILong QA1 | −0.033 | +0.071 | −0.480 | +0.028 |

The archive reports means and 95% percentile intervals from 50,000 paired resamples by random key draw, book, or common opening pair of bAbI sentences across splits. QA1 with frequency-preserving swaps alone gives ARO +0.028 [−0.019, +0.081] nats against the opposite edit. Intervals describe variation across these examples, conditional on one training run per model, the prompt, and the chosen lengths. The passkey and book variants share keys, so keep their totals separate.

**Verification and replay.** Each model scored 1,050 originals, 1,050 edits and 272 rolling controls with strict FP32 on H100. Use one causal pass per sequence to check every greedy token against the target until the first mismatch, with CUDA graph replay checked against eager. Incremental CPU decoding reproduced the book example above, a free passkey 2,481 tokens back, failures at 4,613 and 6,590 tokens, and a digit-constrained success at 4,637. A clean source reconstruction reproduced all 32 panel/model results from cached predictions. Modal billed $1.91 for [the public tasks](https://modal.com/apps/avatraxiom/main/ap-4eBPnuQ9IWjyCLNehsTOOr) and [the book control](https://modal.com/apps/avatraxiom/main/ap-0B628Yluek5w710Y7kDJrR). Both apps terminated and the container list was empty.

Open the interactive comparison by rendering the checked-in archive locally. This requires no network or GPU. The controls switch between prompt length and distance to the answer, and between unrestricted and first-token-restricted scoring.

```bash
PYTHONPATH=src:. .venv/bin/python -m tools.compare_retrieval \
    --archive configs/retrieval_b01_7b.json --root tmp/retrieval
# Open tmp/retrieval/recall.html in a browser.
```

Use a fresh directory for a new measurement. Reusing it validates existing splits and runs only missing work. The first invocation caches digest-checked public sources and PG-19 windows locally. The analysis step uses those files and saved predictions without requesting a GPU.

```bash
export PYTHONPATH=src:.
root=tmp/retrieval-b01-7b
mkdir -p "$root"
test -f "$root/tokenizer.json" || .venv/bin/modal volume get aro-data scaling_v5/sota_v5_21b/b01/tokenizer.json "$root/tokenizer.json"
.venv/bin/modal run -m tools.modal_retrieval_eval --root "$root" --tokenizer "$root/tokenizer.json"
.venv/bin/python -m tools.compare_retrieval --root "$root" --tokenizer "$root/tokenizer.json"
```

### ARO needle scores at fixed distances through 32,768 tokens (2026-12-30)

The frozen 717M ARO base model at step 53,400 (6,999,244,800 training positions) retrieved a five-digit number stated once in book text **2/58** times at 4,480 tokens. Both hits were on the same passage with different numbers. With the number stated twice amid repetitive filler, ARO got **30/58** at 5,120 tokens, including both versions of 12/29 pairs. These were the farthest exact hits with unrestricted greedy decoding in this sweep.

**Scores out of 58.** Each cell gives exact answers with unrestricted decoding, followed in parentheses by exact answers when the first output token must be a digit from 1 to 9. In both cases the model chooses the digits and must immediately produce the entire number followed by a non-digit. A dash marks an untested condition.

| Tokens back | Repeated filler, twice | Book, twice | Book, once |
| ---: | ---: | ---: | ---: |
| 512 | 58 (58) | 51 (51) | 33 (33) |
| 1,024 | 58 (58) | 43 (43) | 31 (31) |
| 2,048 | 58 (58) | 55 (55) | 49 (49) |
| 2,560 | 58 (58) | 58 (58) | 56 (56) |
| 3,072 | 58 (58) | 54 (58) | 53 (57) |
| 3,584 | 58 (58) | 19 (53) | 19 (53) |
| 3,840 | 58 (58) | 10 (43) | 10 (43) |
| 4,096 | 58 (58) | 5 (22) | 4 (22) |
| 4,352 | 58 (58) | 2 (10) | 2 (10) |
| 4,480 | 58 (58) | 2 (6) | 2 (6) |
| 4,608 | 57 (57) | 0 (5) | 0 (5) |
| 4,864 | 51 (56) | 0 (2) | 0 (2) |
| 5,120 | 30 (56) | 0 (0) | 0 (0) |
| 5,376 | 0 (51) | 0 (0) | 0 (0) |
| 5,632 | 0 (37) | 0 (0) | 0 (0) |
| 5,888 | 0 (15) | 0 (0) | 0 (0) |
| 6,144 | 0 (4) | 0 (0) | 0 (0) |
| 8,192 | 0 (0) | 0 (0) | 0 (0) |
| 16,384 | 0 (0) | — | 0 (0) |
| 32,768 | 0 (0) | — | 0 (0) |

**Design.** Adapt the [Landmark Attention passkey prompt](https://github.com/epfml/landmark-attention/blob/d963e504fa2424687c6cbd412b54f1626e832292/llama/run_test.py#L96-L117) to fixed distances. Reuse 29 pairs of five-digit numbers across conditions (seed 7172026). Each edit changes the first digit and preserves the length and all surrounding text. Count the two answers separately. Use either the repeated sentences or the same 29 PG-19 validation windows as above between the number and query. The two-mention conditions place both copies in the same statement. The single-mention condition keeps only its first sentence. We added 4,480, 5,376, 5,632 and 5,888 after inspecting the initial results.

Distance counts back from the first output position to the last digit of the last mention. The immediately preceding token is one token back. The last digit is at input position 96 with two copies or 87 with one, counting from one. Vary the distance by removing text following the statement, preserving the end of the passage and the query. Beyond 2,048 tokens both versions have the same last 2,048 tokens. The [score archive](../../configs/retrieval_b01_7b_depths.json) also records paired hits and the first-token log probability contrasts with the opposite edit and the rolling 2,048-token window, using the same 50,000 paired resamples as above.

**Placement control.** At a fixed distance of 3,072, inserting 2,048 tokens *before* the statement changed the three scores to 24 (58), 0 (7) and 0 (7) out of 58, in table order. Absolute position and total length changed together. The farthest observed hit depends on the prompt.

**Verification.** Strict FP32 H100 inference with CUDA graph replay checked against eager produced 3,538 answers across 61 conditions. A separate count from predictions matched every score. Reconstructing all inputs from the pinned sources reproduced the archive byte for byte using the saved predictions. Incremental CPU decoding reproduced both book answers at 4,480 (`49486`, `38980`) and one pair at 5,120 with repetitive filler (`13046`, `40096`). With just the last 2,048 tokens, both prompts produced a generic phrase. Modal billed $7.16 across the [main sweep](https://modal.com/apps/avatraxiom/main/ap-LQDzmLX7VkGW30BLsUTScw), [long distances](https://modal.com/apps/avatraxiom/main/ap-ELy2BSEM6mRiR3h1r2om18), [placement control](https://modal.com/apps/avatraxiom/main/ap-CGLBbAH2O1J0KXBDdxtRQb) and [additional distances](https://modal.com/apps/avatraxiom/main/ap-0QxGUYR5ijzDmKU87wZtsT). All containers stopped.

**Replay.** The Modal command validates and skips saved splits. The local command writes `depths.json` using the cached inputs and predictions.

```bash
export PYTHONPATH=src:.
root=tmp/needle-b01-7b
mkdir -p "$root"
test -f "$root/tokenizer.json" || .venv/bin/modal volume get aro-data scaling_v5/sota_v5_21b/b01/tokenizer.json "$root/tokenizer.json"
.venv/bin/modal run -m tools.modal_retrieval_eval --root "$root" --tokenizer "$root/tokenizer.json" --depth-max 32768
.venv/bin/python -m tools.compare_retrieval --root "$root" --tokenizer "$root/tokenizer.json" --depth-max 32768
```
