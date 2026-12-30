# ARO Phase 3 Full Observability & Eval-Failure Root-Cause Report

- **Scope:** Unified cross-model observability synthesis and Codex-audited root-cause analysis for every evaluation failure across all four Phase 3 tracks (`Steps 1–4`): all six LM architectures (`wf_s_canon`, `wf_s_chall`, `gpt_s`, `wf_m_canon`, `wf_m_chall`, `gpt_m`), `18` Step 2 checkpoints × `3` panels (`54` evaluations), all `24` Step 3A recursive J4 runs (`23` recovered + `1` permanent failure + isolated `diag_repro_1`), and all `27` Step 4 overwrite LR-screen trials.
- **Primary Evidence Sources:** `step1_pilots_results.json` (`18` `6M` pilots), `step1_60m_b1..b4.json` (`18` trunks + `54` `18M/36M/60M` cooled forks), `step1_60m_final_analysis.json` (`1,891` paired FINAL docs), `step2_test_analysis.json` + all `8` raw Step 2 TEST waves, `step3a_recovery_results.json`, `step4_dev_lr_screen.json`, `phase3_observables_lock.json`, `qualify_gate0b_l40s_final.json`, [aro_scaling_phase3_report.md](aro_scaling_phase3_report.md), [POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md), and the independent adversarial Codex audit (`tmp/scripts/codex_obs_root_cause_reply.md`).
- **Epistemic Discipline:** Every track separates directly verified telemetry signatures from unresolved causal hypotheses requiring isolated follow-up controls.

---

## 1. Audited Cross-Track Conclusions

- **Step 1 (`M/60M` Challenger Reversal & Pure-ARO vs `GPT` Gap — `promote_to_180m = False`):**
  - The Step 1 reversal coincides with progressive challenger attention diffusion and displacement growth, disappearance of the rare-token advantage (`~76%` of the `36M -> 60M` reversal), and differing optimization trajectories. Their individual causal contributions remain unresolved.
  - Both pure-ARO `M` recipes trail matched `gpt_m` (`wf_m_canon − gpt_m = +0.202386 [+0.200301, +0.204509]` nats; `+0.16578` frequent / `+0.24646` rare; `+0.204506` equal-time BPB at `390.04s`). Leading hypotheses (`LR × WD` decay, symmetric shared-metric scalar attention, algebraic readout tail `p=32`) require Stage A/B isolated controls ([POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md)).
- **Step 2 (`L=1024` Causal Copy Ablation — Residual & Beyond-Cache Gates Failed; Witness Attribution & Removal Sensitivity Passed):**
  - Step 2 reveals recipe-dependent long-context interference. Witness ablation implicates the witness pathway in canonical recent-only losses (`Δ_wit = −0.1917` on `wf_m_canon`, `−0.2947` on `wf_s_canon`), while substantial challenger degradation persists with that pathway disabled (`G_recent_off = −0.2539` on `wf_m_chall`, `−0.6891` on `wf_s_chall`, where the witness actually *mitigates* backbone damage by `+0.1241`).
  - Witness-mediated distant-transition sensitivity is confirmed (`Wit on−off = +0.0562`, `rm − sham = +0.5007`), without proving exact bigram copying is the sole mechanism. PG-19 removal feasibility (`76.28%`) precludes a confirmatory removal claim there.
- **Step 3A (`0/4` Qualifying Arms; Step 3B Blocked):**
  - Step 3A shows simultaneous, **independent** failures of recursive endpoint transfer (`endpoint_acc` is computed from the unblended hop endpoint) and effective gate calibration (`eff_gate`), with strong initialization-by-parent interactions (`a3042` vs `a3043` and `p43` non-rescue). Historical interrogative syntax vs balanced declarative `"Then {x} met"` syntax is a candidate contributor requiring matched-template frozen-checkpoint interventions.
  - Run `24/24` (`p3_3a_on_on_p44_a3043`) remains permanently disqualified on FP32 `Sim(N) = 2.755e-04 > 1e-4`; `diag_repro_1` shows transform-dependent FP32 sensitivity under random `100 * randn` translation (`2.75463e-04` -> `1.09746e-13` matched FP64).
- **Step 4 (`0/9` Arms Qualified at L101 Screen; Readiness & Overwrite Blocked):**
  - Step 4 establishes universal clipping (`8,100/8,100` steps — sufficient alone to disqualify all 27 LR candidates), initial objective magnitude imbalance (`24.1–43.5×` backbone; `52.6–64.2×` witness in `delta_rule`/`unordered`), strong initial **backbone gradient conflict** in replacement modes (`cos = −0.34` affine, `−0.45` delta vs `−0.07` unordered), and step-0 memory-replacement LM shocks (`+0.090` affine, `+0.183` delta vs `≈0` unordered).
  - The screen provides no conclusion about chronological overwrite capability; any remediation requires a separately registered protocol.

---

## 2. Step 1 Full Observability Analysis (All 6 Models, `6M -> 60M`)

### 2.1 ARO-WF 13-Observable & Frame/Embedding Geometry Trajectories (`36` WF Endpoints: `6M` Seed `41` -> `18M/36M/60M` 3-Seed Means)

*(Notes: Observables 11–13 are inapplicable to pure-LM Step 1 models; the `18` `GPT` endpoints have no geometric workspace and appear in §§2.3–2.5. Canonical models use MGS orthogonalization despite the shared `qr_frame_*` JSON keys. Across all `36` WF endpoints, `d_eff` spans `7.9376–7.9900` (`N=8`) and `61.0494–61.9048` (`N=64`). `rad_frac` in `geometry.py:313–326` measures cumulative squared displacement energy aligned with initial embedding radial directions, not instantaneous signed update or weight-decay fraction.)*

| Model & Scale | `v_rms` | `v_cv` | `d_eff / N` | Eig Cond | `nn_sep` | `d2_gap` | Mean Ent | Mean WDist | Time-Ruler Med | `disp_L-1` | `sigma_min` (Min) | `ortho_err` | `Sim(N)` Max | `cent_ratio` | `rel_step_rho` | `rad_frac` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` `6M` | `7.969` | `0.0815` | `7.97/8` | `1.26` | `0.8146` | `−0.1896` | `0.354` | `5.20` | `0.1421` | `0.216` | `0.0553` (`0.0553`) | `3.73e-7` | `6.85e-6` | `0.0436` | `0.707` | `0.431` |
| `wf_s_canon` `18M` | `6.665` | `0.0836` | `7.97/8` | `1.22` | `0.7943` | `−0.1803` | `0.349` | `4.84` | `0.1146` | `0.212` | `0.0866` (`0.0404`) | `1.79e-7` | `2.80e-5` | `0.0653` | `1.019` | `0.644` |
| `wf_s_canon` `36M` | `6.069` | `0.0821` | `7.96/8` | `1.30` | `0.7904` | `−0.1810` | `0.363` | `5.00` | `0.1015` | `0.208` | `0.3808` (`0.0270`) | `4.41e-7` | `4.07e-5` | `0.0707` | `1.101` | `0.726` |
| `wf_s_canon` `60M` | `5.805` | `0.0805` | `7.98/8` | `1.21` | `0.7896` | `−0.1749` | `0.393` | `6.14` | `0.0970` | `0.256` | `0.2045` (`0.0436`) | `3.11e-7` | `2.35e-5` | `0.0694` | `1.117` | `0.754` |
| `wf_s_chall` `6M` | `12.441` | `0.0686` | `62.95/64` | `1.74` | `0.8204` | `−0.1864` | `0.494` | `7.49` | `0.1310` | `0.854` | `0.0559` (`0.0559`) | `3.86e-7` | `9.45e-6` | `0.0324` | `0.663` | `0.422` |
| `wf_s_chall` `18M` | `10.719` | `0.0672` | `61.81/64` | `2.13` | `0.8302` | `−0.1829` | `0.542` | `8.54` | `0.1313` | `0.961` | `0.0674` (`0.0344`) | `6.56e-7` | `1.49e-5` | `0.0607` | `1.030` | `0.618` |
| `wf_s_chall` `36M` | `10.011` | `0.0672` | `61.67/64` | `2.31` | `0.8345` | `−0.2063` | `0.572` | `9.30` | `0.1017` | `1.197` | `0.0687` (`0.0379`) | `5.96e-7` | `2.23e-5` | `0.0728` | `1.122` | `0.695` |
| `wf_s_chall` `60M` | `9.490` | `0.0658` | `61.40/64` | `2.48` | `0.8352` | `−0.2098` | `0.595` | `9.98` | `0.0882` | `1.408` | `0.0470` (`0.0210`) | `5.96e-7` | `4.57e-5` | `0.0792` | `1.132` | `0.728` |
| `wf_m_canon` `6M` | `10.303` | `0.0663` | `8.00/8` | `1.08` | `0.8253` | `−0.1726` | `0.401` | `6.31` | `0.1445` | `0.191` | `0.0305` (`0.0305`) | `8.27e-7` | `1.40e-5` | `0.0285` | `0.430` | `0.376` |
| `wf_m_canon` `18M` | `7.674` | `0.0791` | `7.99/8` | `1.14` | `0.8172` | `−0.1427` | `0.399` | `5.94` | `0.1265` | `0.280` | `0.0792` (`0.0566`) | `1.93e-7` | `2.03e-5` | `0.0480` | `0.744` | `0.642` |
| `wf_m_canon` `36M` | `6.071` | `0.0748` | `7.99/8` | `1.13` | `0.8098` | `−0.1441` | `0.404` | `6.01` | `0.1177` | `0.290` | `0.0590` (`0.0077`) | `1.54e-6` | `2.10e-5` | `0.0616` | `0.920` | `0.777` |
| `wf_m_canon` `60M` | `5.416` | `0.0731` | `7.99/8` | `1.14` | `0.8047` | `−0.1360` | `0.415` | `6.33` | `0.1001` | `0.333` | `0.0570` (`0.0323`) | `2.01e-7` | `3.55e-5` | `0.0644` | `0.996` | `0.829` |
| `wf_m_chall` `6M` | `12.138` | `0.0661` | `62.84/64` | `1.94` | `0.8225` | `−0.1916` | `0.370` | `6.52` | `0.1221` | `0.501` | `0.0356` (`0.0356`) | `5.96e-7` | `9.83e-6` | `0.0313` | `0.649` | `0.448` |
| `wf_m_chall` `18M` | `10.543` | `0.0670` | `61.51/64` | `2.29` | `0.8324` | `−0.1921` | `0.474` | `8.07` | `0.1057` | `0.844` | `0.1168` (`0.0915`) | `5.96e-7` | `2.78e-5` | `0.0639` | `1.020` | `0.625` |
| `wf_m_chall` `36M` | `9.938` | `0.0651` | `61.41/64` | `2.41` | `0.8346` | `−0.2094` | `0.530` | `9.23` | `0.0863` | `1.129` | `0.0765` (`0.0277`) | `7.15e-7` | `2.04e-5` | `0.0761` | `1.118` | `0.697` |
| `wf_m_chall` `60M` | `9.420` | `0.0615` | `61.40/64` | `2.51` | `0.8366` | `−0.2079` | `0.584` | `10.67` | `0.0590` | `1.359` | `0.0952` (`0.0660`) | `5.96e-7` | `1.80e-5` | `0.0787` | `1.129` | `0.730` |

### 2.2 Per-Layer Profiles at `60M` (3-Seed Means)

| Model (`60M`) | Metric | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | Attention Entropy | `0.522` | `0.237` | `0.438` | `0.297` | `0.379` | `0.482` | — | — |
| `wf_s_canon` | Weighted Distance | `6.14` | `2.85` | `8.46` | `4.16` | `5.83` | `9.41` | — | — |
| `wf_s_canon` | Rel. Displacement | `0.171` | `0.257` | `0.192` | `0.151` | `0.167` | `0.256` | — | — |
| `wf_s_chall` | Attention Entropy | `0.613` | `0.613` | `0.554` | `0.646` | `0.585` | `0.558` | — | — |
| `wf_s_chall` | Weighted Distance | `15.23` | `10.99` | `7.65` | `9.87` | `8.69` | `7.46` | — | — |
| `wf_s_chall` | Rel. Displacement | `0.311` | `0.400` | `0.421` | `0.574` | `0.901` | `1.408` | — | — |
| `wf_m_canon` | Attention Entropy | `0.583` | `0.265` | `0.280` | `0.424` | `0.484` | `0.409` | `0.517` | `0.356` |
| `wf_m_canon` | Weighted Distance | `7.13` | `4.00` | `4.47` | `5.85` | `7.13` | `6.25` | `7.77` | `8.01` |
| `wf_m_canon` | Rel. Displacement | `0.101` | `0.217` | `0.240` | `0.212` | `0.120` | `0.130` | `0.158` | `0.333` |
| `wf_m_chall` | Attention Entropy | `0.530` | `0.653` | `0.727` | `0.599` | `0.542` | `0.542` | `0.472` | `0.608` |
| `wf_m_chall` | Weighted Distance | `9.45` | `12.56` | `13.05` | `10.58` | `10.30` | `10.55` | `7.94` | `10.90` |
| `wf_m_chall` | Rel. Displacement | `0.234` | `0.256` | `0.298` | `0.265` | `0.412` | `0.537` | `0.730` | `1.359` |

### 2.3 Pilot `6M` LR Sensitivity Across All 18 Runs (Seed `41`)

| Model | Peak LR | DEV NLL | DEV BPB | Clips | `v_rms` | `d2_gap` | Mean Ent | Mean WDist | `disp_L-1` | `sigma_min` | `rel_step_rho` | `rad_frac` | `Sim(N)` Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | `0.004` | `4.5601` | `1.8608` | `0` | `8.427` | `−0.1699` | `0.442` | `6.67` | `0.261` | `0.0402` | `0.457` | `0.365` | `8.26e-6` |
| `wf_s_canon` | `0.006` | `4.5999` | `1.8770` | `0` | `8.091` | `−0.1821` | `0.393` | `5.62` | `0.259` | `0.0206` | `0.596` | `0.406` | `1.16e-5` |
| `wf_s_canon` | `0.008` | `4.5283` | `1.8478` | `0` | `7.969` | `−0.1896` | `0.354` | `5.20` | `0.216` | `0.0553` | `0.707` | `0.431` | `6.85e-6` |
| `wf_s_chall` | `0.004` | `4.4542` | `1.8176` | `0` | `13.363` | `−0.1657` | `0.554` | `8.09` | `0.765` | `0.1257` | `0.391` | `0.375` | `5.71e-6` |
| `wf_s_chall` | `0.006` | `4.3931` | `1.7927` | `0` | `12.698` | `−0.1758` | `0.518` | `7.68` | `0.958` | `0.0913` | `0.538` | `0.405` | `1.56e-5` |
| `wf_s_chall` | `0.008` | `4.3643` | `1.7809` | `0` | `12.441` | `−0.1864` | `0.494` | `7.49` | `0.854` | `0.0559` | `0.663` | `0.422` | `9.45e-6` |
| `wf_m_canon` | `0.004` | `4.4595` | `1.8197` | `0` | `10.303` | `−0.1726` | `0.401` | `6.31` | `0.191` | `0.0305` | `0.430` | `0.376` | `1.40e-5` |
| `wf_m_canon` | `0.006` | `4.4842` | `1.8298` | `0` | `9.827` | `−0.1805` | `0.331` | `4.80` | `0.226` | `0.0518` | `0.569` | `0.417` | `1.00e-5` |
| `wf_m_canon` | `0.008` | `4.4846` | `1.8300` | `0` | `9.661` | `−0.1804` | `0.250` | `3.59` | `0.228` | `0.0211` | `0.687` | `0.439` | `8.23e-6` |
| `wf_m_chall` | `0.004` | `4.4262` | `1.8061` | `1` | `13.240` | `−0.1642` | `0.512` | `8.08` | `0.862` | `0.1202` | `0.374` | `0.405` | `5.53e-6` |
| `wf_m_chall` | `0.006` | `4.3851` | `1.7894` | `0` | `12.509` | `−0.1769` | `0.441` | `7.75` | `0.940` | `0.1539` | `0.517` | `0.432` | `2.43e-5` |
| `wf_m_chall` | `0.008` | `4.3693` | `1.7829` | `0` | `12.138` | `−0.1916` | `0.370` | `6.52` | `0.501` | `0.0356` | `0.649` | `0.448` | `9.83e-6` |
| `gpt_s` | `0.001 / 0.002 / 0.003` | `4.5021 / 4.6451 / 4.7581` | `1.8371 / 1.8955 / 1.9416` | `18 / 9 / 9` | — | — | — | — | — | — | — | — | — |
| `gpt_m` | `0.001 / 0.002 / 0.003` | `4.4761 / 4.6754 / 4.8236` | `1.8265 / 1.9079 / 1.9683` | `29 / 20 / 18` | — | — | — | — | — | — | — | — | — |

### 2.4 All 6 Models: `60M` Trunk Clipping, Peak Gradients & Cooldown Drops

*(Note: `clipped_steps_total` is cumulative across resumed segments; late-trunk percentages are over the `5,274` steps in `7,911..13,185`. Peak interval gradient norms are exact maxima across all logged intervals on seed 42; overall `wf_s_canon` peak is `5.023` on seed 43.)*

| Model | Peak LR | Unpushed WD Survival (`60M`) | Cum. Clips Through Step `7,911` (`s42/43/44`) | Late Trunk Clips (`5,274` steps, `s42/43/44`) | Final Trunk Clips (`s42/43/44`) | `60M` Cooldown Clips (`s42/43/44`) | `s42` Peak Interval Grad Norm | `60M` Cooldown `DEV 131k` Drop (`s42 / s43 / s44`) |
|---|---:|---:|---|---|---|---|---:|---|
| `wf_s_canon` | `0.008` | `0.378%` | `138 / 202 / 291` | `1,473 / 1,896 / 1,697` (`27.9–36.0%`) | `1,611 / 2,098 / 1,988` | `248 / 332 / 317` | `3.952` | `−0.3266 / −0.3285 / −0.3244` |
| `wf_s_chall` | `0.008` | `0.378%` | `0 / 0 / 0` | `0 / 0 / 0` (`0.0%`) | `0 / 0 / 0` | `0 / 0 / 0` | `0.627` | `−0.2910 / −0.2933 / −0.2935` |
| `gpt_s` | `0.001` | `49.80%` | `16 / 18 / 18` | `0 / 0 / 0` (`0.0%`) | `16 / 18 / 18` | `0 / 0 / 0` | `1.166` | `−0.1713 / −0.1737 / −0.1741` |
| `wf_m_canon` | `0.004` | `6.15%` | `3 / 6 / 2` | `213 / 275 / 230` (`4.04–5.21%`) | `216 / 281 / 232` | `45 / 55 / 40` | `1.702` | `−0.2777 / −0.2789 / −0.2731` |
| `wf_m_chall` | `0.008` | `0.378%` | `0 / 0 / 0` | `0 / 0 / 0` (`0.0%`) | `0 / 0 / 0` | `0 / 0 / 0` | `0.873` | `−0.2914 / −0.3080 / −0.3032` |
| `gpt_m` | `0.001` | `49.80%` | `29 / 26 / 27` | `0 / 0 / 0` (`0.0%`) | `29 / 26 / 27` | `0 / 0 / 0` | `1.483` | `−0.1831 / −0.1846 / −0.1867` |

### 2.5 Disappearing Rare-Token Advantage & Pre-Cooldown Reversal (`wf_m_chall − wf_m_canon`)

| Horizon | `DEV 131k` (Cooled) | `DEV 2M` (Cooled) | `FINAL 2M` (Cooled) | `FINAL` Frequent (`54.63%`) | `FINAL` Rare (`45.37%`) |
|---|---:|---:|---:|---:|---:|
| `18M` | `−0.06425` | `−0.06557` | `−0.06436` | `−0.00937` | `−0.13056` |
| `36M` | `−0.01252` | `−0.01603` | `−0.01641` | `+0.01221` | `−0.05087` |
| `60M` | `+0.01723` | `+0.01677` | `+0.01736` | `+0.02726` | `+0.00545` |

- **Audited Step 1 Observability Synthesis:**
  - **Disappearing rare-token edge:** `wf_m_chall` initially buys a large rare-token advantage (`−0.13056` nats at `18M`), which evaporates by `60M` (`+0.00545`), accounting for **`~76%`** of the `36M -> 60M` reversal while its frequent-token deficit is already present at `36M` (`+0.01221`). Before cooldown on `DEV 131k`, `wf_m_chall` already trails canonical by `+0.00754` at step `7,911` and `+0.04155` at step `13,185` (cooldown temporarily restores the `36M` lead because ARO cooldown drops span `−0.2731` to `−0.3285`).
  - **Real challenger diffusion & raw displacement growth (with caveats):** Across `18M -> 36M -> 60M`, `wf_m_chall` entropy rises on all three seeds, and its *raw* final-layer displacement numerator (`disp × v_rms`) also grows (`~8.90 -> 11.22 -> 12.80`), proving displacement growth is not an artifact of `v_rms` decline (`6M -> 60M` `v_rms` declines are `27.15%`, `23.72%`, `47.43%`, `22.39%` for `S canon`, `S chall`, `M canon`, `M chall`). However, `wf_m_chall` `d2_gap` improves slightly from `36M -> 60M` (`−0.209436 -> −0.207879`), seed 43 achieves its best FINAL NLL despite its worst `60M` `d2_gap`, `wf_s_chall` shows similar diffusion while leading `wf_s_canon` by `−0.14665` already at `18M` (when `wf_s_canon` has only `0–2` clips), and `wf_m_chall` `60M` time-ruler coefficients still span `0.0022–0.3950` (pooled mean `0.1212 -> 0.1043`), indicating head specialization masked by the median.
  - **Pilot LR monotonicity & probe caveats:** Increasing pilot LR from `0.004 -> 0.008` shrinks `v_rms` and raises cumulative `rad_frac`/`rel_step_rho` on all four WF models, while `d2_gap` is non-monotonic on `wf_m_canon` (`−0.180489` at `0.006` -> `−0.180382` at `0.008`). Because `v_cv` and `nn_sep` probe only `256` strided vocab points and entropy averages `8` short DEV windows, Stage A/B controls ([POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md)) are needed to separate `LR × WD`, readout calibration, and attention mechanisms. Note also one missed Step 1 warning-band trunk event: `wf_m_canon` seed 43 hit `Sim(N) = 5.64754e-05` at step `9,000` (within hard `1e-4` ceiling, above `5e-5` warning band).

---

## 3. Step 2 Cross-Model Observability & Witness-Off Decomposition (`prose_test`, `unfiltered_test`, `pg19_p3`)

### 3.1 Cross-Model Overview (`prose_test` & `pg19_p3`; `wf_m_chall` Draw-0 `G_perm = −0.03689` vs 8-Draw `−0.03747`)

*(Note: Disjoint strata are `distant_only`, `recent_only`, `both`, and `neither`; `G_unm` pools `recent_only + neither`; `G_ab` and `G_rm` are interventions, not strata. On `pg19_p3`, `G_both` is `+0.01767` for `wf_m_canon` and `+0.00671` for `wf_s_canon`, both crossing zero; on `unfiltered_test`, `wf_s_chall` `G_recent` reaches `−0.61706`.)*

| Model | `60M` Mean Ent | `60M` `disp_L-1` | Prose `G_intact` | Prose `G_dist` | Prose `G_recent` | Prose `G_both` | Prose `G_unm` | Prose `G_perm` | Prose `Wit on−off` | Prose `Int−Cache` | PG-19 `G_intact` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | `0.393` | `0.256` | `+0.0663` | `+0.8280` | `−0.3036` | `−0.1310` | `−0.0273` | `−0.0441` | `+0.0686` | `−0.0054` | `+0.1123` |
| `wf_m_canon` | `0.415` | `0.333` | `+0.0506` | `+0.6930` | `−0.1960` | `−0.1702` | `−0.0227` | `−0.0273` | `+0.0587` | `−0.0042` | `+0.0917` |
| `wf_m_chall` | `0.584` | `1.359` | `+0.0395` | `+0.6263` | `−0.2942` | `−0.1542` | `−0.0282` | `−0.0375` | `+0.0562` | `−0.0156` | `+0.0429` |
| `wf_s_chall` | `0.595` | `1.408` | `−0.0227` | `+0.3593` | `−0.5650` | `−0.4436` | `−0.0364` | `−0.0872` | `+0.0438` | `−0.0778` | `−0.0259` |
| `gpt_m` | — | — | `−1.6146` | `−1.2862` | `−3.5179` | `−2.6336` | `−1.5587` | `−1.5904` | — | `−1.6600` | `−1.4820` |
| `gpt_s` | — | — | `−1.7681` | `−1.4636` | `−3.7348` | `−2.7713` | `−1.7102` | `−1.7417` | — | `−1.8209` | `−1.5530` |

### 3.2 Opposing Witness-Off Decomposition (`prose_test`, Diagnostic — `218` `recent_only` Targets `< 256` Primary Threshold)

Define $G_{\text{off}} = L_{128,\text{off}} - L_{1024,\text{off}}$ and $\Delta_{\text{wit}} = G_{\text{on}} - G_{\text{off}}$:

| Recipe | `recent_only` On | `recent_only` Off | Witness Contrib (`Δ_wit`) | `both` On | `both` Off | Witness Contrib (`Δ_wit`) |
|---|---:|---:|---:|---:|---:|---:|
| `wf_s_canon` | `−0.3036` | `−0.0089` | `−0.2947` | `−0.1310` | `+0.0139` | `−0.1449` |
| `wf_m_canon` | `−0.1960` | `−0.0043` | `−0.1917` | `−0.1702` | `−0.1682` | `−0.0019` |
| `wf_m_chall` | `−0.2942` | `−0.2539` | `−0.0403` | `−0.1542` | `−0.1805` | `+0.0264` |
| `wf_s_chall` | `−0.5650` | `−0.6891` | **`+0.1241`** | `−0.4436` | `−0.5525` | **`+0.1089`** |

### 3.3 Distant Alternative-Successor Competition (`prose_test` `recent_only` Split, Diagnostic)

| Recipe | No Eligible Distant Successor (`103` Targets) | Eligible Distant Successors (`115` Targets) |
|---|---:|---:|
| `wf_m_canon` | `−0.0330` | `−0.3420` |
| `wf_m_chall` | `−0.1555` | `−0.4184` |

- **Audited Step 2 Diagnosis:**
  - **Two distinct long-context interference mechanisms:** Exploratory 10,000-draw document bootstrap gives `recent_only` $\Delta_{\text{wit}}$ CIs of **`[−0.2438, −0.1421]`** on `wf_m_canon` (witness-driven degradation), `[−0.0858, +0.0020]` on `wf_m_chall`, and **`[+0.0704, +0.1695]`** on `wf_s_chall` (backbone-driven collapse that the witness *mitigates*).
  - **Why naive cross-recipe correlation fails:** Across the 4 confounded recipes (`C, N, LR, heads, frame`), entropy and displacement correlate negatively with `G_intact` (`r = −0.778 / −0.769`), but within-recipe correlation for entropy drops to `+0.019` (while `disp_L-1` retains `−0.624` within-recipe), and `wf_m_chall` actually beats `wf_m_canon` on seed 42 (`+0.01601`) while losing on seeds 43–44 (`−0.02118`, `−0.02802`).
  - **Primary `wf_m_chall` intact & cache decomposition:** Net `+0.03954` `G_intact` decomposes into `+0.07478` (`distant_only`), `−0.01566` (`recent_only`), `−0.01269` (`both`), and `−0.00689` (`neither`). Against the fitted bigram cache (`Intact − Cache = −0.01565 [−0.03622, +0.00395]`, crossing zero), intact trails cache by `−0.3305` nats on `distant_only` while *beating* cache by **`+0.0806`** nats on `neither`.

---

## 4. Step 3A Observability Analysis: Independent Endpoint/Gate Failures, Interactions & FP32 Sensitivity

### 4.1 Grouped Telemetry by `(Parent, Aux Seed)` Across All `23` Recovered Runs (`+ diag_repro_1`)

*(Note: `hist P2` min endpoint accuracy on recovered `p44 a3043` is `90.23%`; `89.5%` belongs to `hist P3`. `prose_gate` averages all positions over 128 windows, `unans_gate` averages 8 final positions at default depth, and answerable suite `eff_gate` uses oracle depth — distinct estimands.)*

| Group (`n`) | `prose_gate` (`<=0.03`) | `unans_gate` | `hist P2` (%) | `hist P2 ep` (%) | `hist P2 eff_gate` | `bal P2_eq` (%) | `bal P2 ep` (%) | `bal P2 eff_gate` | `bal P3_eq` (%) | `bal P3 eff_gate` | `bal atomic` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p42 a3042` (`4`) | `0.0455–0.0736` | `0.242–0.268` | `49.6–50.4` | `50.0–50.4` | `0.163–0.217` | `63.7–65.6` | `47.7–52.0` | `0.0092–0.0156` | `50.8–51.6` | `0.0140–0.0231` | `74.6–76.6` |
| `p42 a3043` (`4`) | `0.0203–0.0236` | `0.198–0.344` | `83.6–96.5` | `98.4–99.6` | `0.388–0.551` | `62.1–63.7` | `50.8–53.5` | `0.0023–0.0043` | `49.2–52.3` | `0.0025–0.0053` | `69.1–73.4` |
| `p43 a3042` (`4`) | `0.0411–0.0720` | `0.216–0.279` | `48.0–50.8` | `49.6–50.4` | `0.157–0.203` | `66.0–67.6` | `45.7–51.2` | `0.0120–0.0220` | `49.2–51.2` | `0.0149–0.0263` | `83.2–84.4` |
| `p43 a3043` (`4`) | `0.0393–0.0474` | `0.244–0.256` | `49.2–50.4` | `48.8–50.0` | `0.219–0.257` | `65.2–66.8` | `49.6–55.1` | `0.0074–0.0132` | `48.0–48.8` | `0.0077–0.0141` | `83.2–84.8` |
| `p44 a3042` (`4`) | `0.0399–0.0599` | `0.241–0.263` | `49.6–50.0` | `49.6–53.1` | `0.189–0.224` | `53.1–53.9` | `46.9–50.8` | `0.0118–0.0266` | `50.4–52.3` | `0.0141–0.0312` | `69.9–70.7` |
| `p44 a3043` (`3`+`diag`) | `0.0169–0.0318` | `0.185–0.342` | `71.9–85.9` | `90.2–100.0` | `0.283–0.417` | `50.0–53.1` | `46.1–50.4` | `0.0012–0.0088` | `50.0–52.0` | `0.0017–0.0117` | `66.0–70.7` |

### 4.2 Paired Historical-to-Balanced `eff_gate` Ratios (`7` Recovered `p42/p44 a3043` Runs)

| Historical -> Balanced Suite | Ratio Range (7 Recovered Runs) | Balanced `eff_gate` Range | `diag_repro_1` Ratio |
|---|---:|---:|---:|
| `A_lex` -> `atomic` | `44.6–455.1×` | `0.00119–0.01007` | `92.9×` |
| `C_p1_lex` -> `P1_eq` | `46.3–325.7×` | `0.00111–0.00648` | `454.8×` (`0.000909`) |
| `C_p2_lex` -> `P2_eq` | `35.4–297.6×` | `0.00140–0.00883` | `310.4×` |
| `C_p3_lex` -> `P3_eq` | `29.9–207.2×` | `0.00182–0.01171` | `190.8×` |

- **Audited Step 3A Diagnosis:**
  - **Endpoint failure and gate closure are mechanically distinct:** Because `run_step3a_recovery_l40s.py:589–631` computes `endpoint_acc` from the **unblended** hop endpoint, low `eff_gate` cannot cause low `endpoint_acc`. Three dissociations prove both mechanisms fail independently:
    1. `p44 a3043 rms_only`: **balanced atomic endpoint reaches `85.16%`**, yet **`eff_gate = 0.001194`** suppresses final accuracy to `66.02%`.
    2. `p42 a3043`: historical `A_lex` endpoint is `89.8–90.6%` and historical `P2`/`P3` endpoints are `98.4–100%`, yet historical `P1` endpoint is only `50.0–54.3%` (historical `P1` is possession, while `P2`/`P3` terminate in color).
    3. `p43 a3043`: historical `A_lex`/`P1`/`P2` endpoints stay at `48.8–55.9%` despite `83.2–84.8%` balanced atomic final accuracy from the flat backbone.
  - Across the `7` strong historical runs, balanced `P3_eq` **all-four consistency is only `0–3.125%`**, and historical `P2` exhibits a **`+3.5938` pp** 5-block normalization interaction (`+6.5104` pp 6-block sensitivity) even though balanced main effects stay `<= 0.7031` pp (`0.7487` pp 6-block).
  - **Syntax hypothesis requires matched-template control:** Historical vs balanced suites simultaneously change relation structure, vocabulary, graph topology, clause count, candidate set, length, background, and query representation (`"Where was..."` vs `"Then {x} met"`), and `eff_gate` also depends on match distance, dispersion, trigger penalty, null cost, temperature, and global blend.
  - **FP32 `on_on` failure & clipping:** The random `100 * randn` translation vector triggered `2.755e-04` (`diag_repro_1`: `2.75463e-04` at seed `7443`, `3.5822e-05` at seed `7442`; matched FP64 `1.09746e-13`; native FP64 `5.62883e-14`), establishing transform-dependent FP32 sensitivity without isolating input rounding from downstream FP32 arithmetic. `diag_repro_1` also logged `394/400` (`98.5%`) frozen clips and `800/800` (`100.0%`) joint clips; `frozen_clips`/`joint_clips` were lost on the `23` recovered runs due to worker abort.

---

## 5. Step 4 Observability Analysis: Gradient Conflict, Universal Clipping & Directional Asymmetry

### 5.1 Per-Arm Gradients, Reconstructed Step-0 Cosine Conflict, Sampled Updates & Marginals (`parent 42`, `LR=1.00`; All `27` Trials Clipped `300/300`)

*(Note: `upd_bb/wit` averages **7 sampled steps** (`0, 50, 100, 150, 200, 250, 299`); `mean_gn_*` averages all `300` steps. Step-0 cosine similarity is reconstructed exactly from logged separate and combined norms via $\cos(g_L, g_S) = (\|g_L+g_S\|^2 - \|g_L\|^2 - \|g_S\|^2)/(2\|g_L\|\|g_S\|)$.)*

| Memory Mode | Window | Step-0 `ΔNLL` | `anc` New Mass | Init `syn_bb / lm_bb` | Init `syn_wit / lm_wit` | Step-0 `cos(bb)` | Step-0 `cos(wit)` | Mean `gn_bb / wit` (`1.0`) | Max `gn` | 7-Snap `upd_bb / wit` (`1.0`) | `fwd` (%) | `rev` (%) | `o3–4` (%) | `o5–6` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `unordered` | `w4` | `+0.0000` | `0.0000` | `8.11 / 0.33` (`24.45×`) | `4.20 / 0.066` (`63.52×`) | `−0.0261` | `+0.3021` | `3.32 / 1.90` | `10.07` | `0.142 / 0.025` | `49.02` | `53.61` | `52.44` | `50.20` |
| `unordered` | `w8` | `−0.0000` | `0.0027` | `8.06 / 0.33` (`24.12×`) | `4.22 / 0.066` (`64.23×`) | `−0.0682` | `+0.2731` | `3.31 / 1.89` | `10.06` | `0.143 / 0.026` | `49.12` | `53.71` | `52.44` | `50.39` |
| `unordered` | `w8_anc` | `−0.0000` | `0.0027` | `8.08 / 0.33` (`24.30×`) | `4.21 / 0.066` (`63.99×`) | `−0.0314` | `+0.2984` | `3.32 / 1.90` | `10.07` | `0.142 / 0.025` | `48.93` | `53.71` | `52.44` | `50.20` |
| `affine_overwrite` | `w4` | `+0.0909` | `0.0000` | `10.26 / 0.24` (`43.49×`) | `1.37 / 0.208` (`6.60×`) | `−0.3034` | `+0.1294` | `3.77 / 2.48` | `10.28` | `0.145 / 0.025` | `48.63` | `58.40` | `55.66` | `51.37` |
| `affine_overwrite` | `w8` | `+0.0902` | `0.0027` | `10.21 / 0.25` (`41.47×`) | `1.35 / 0.208` (`6.46×`) | `−0.3446` | `+0.1151` | `3.75 / 2.53` | `10.22` | `0.146 / 0.028` | `48.24` | `58.40` | `55.57` | `51.07` |
| `affine_overwrite` | `w8_anc` | `+0.0908` | `0.0027` | `10.25 / 0.24` (`43.27×`) | `1.37 / 0.208` (`6.57×`) | `−0.3075` | `+0.1276` | `3.76 / 2.51` | `10.27` | `0.144 / 0.027` | `48.73` | `58.40` | `55.57` | `51.56` |
| `delta_rule` | `w4` | `+0.1826` | `0.0000` | `10.01 / 0.32` (`31.10×`) | `10.55 / 0.199` (`52.98×`) | `−0.4334` | `+0.1860` | `3.20 / 5.72` | `15.71` | `0.131 / 0.019` | `56.45` | `56.84` | `56.05` | `57.23` |
| `delta_rule` | `w8` | `+0.1828` | `0.0027` | `9.95 / 0.34` (`29.51×`) | `10.56 / 0.201` (`52.62×`) | `−0.4539` | `+0.1864` | `3.20 / 5.73` | `15.71` | `0.130 / 0.019` | `56.64` | `56.74` | `56.15` | `57.23` |
| `delta_rule` | `w8_anc` | `+0.1827` | `0.0027` | `9.99 / 0.32` (`30.94×`) | `10.55 / 0.199` (`52.96×`) | `−0.4356` | `+0.1863` | `3.20 / 5.72` | `15.71` | `0.131 / 0.019` | `56.54` | `57.03` | `56.54` | `57.03` |

- **Audited Step 4 Diagnosis:**
  - **Backbone gradient conflict & clipping mechanics:** On step 0, replacement modes exhibit direct negative cosine alignment between synthetic and LM backbone gradients (`−0.303 to −0.345` affine; `−0.433 to −0.454` delta vs `−0.026 to −0.068` unordered), while witness gradients are positively aligned (`+0.115 to +0.302`). Global concatenation clipping at `1.0` applied step-0 gradient multipliers of `0.1095` (`unordered`), `0.0972` (`affine`), and `0.0691` (`delta`) on `w4` (note: AdamW's second-moment normalization prevents equating these multipliers directly to parameter-update shrinkage). Clipping alone (`300/300` vs `<15/300` ceiling) disqualified all `27/27` LR candidates (`90%` one-write applies to subsequent readiness, not LR eligibility); `unordered` passed LM retention (`9/9`, `−0.0121 to −0.0037`) while `affine` (`0/9`, `+0.0217 to +0.0486`) and `delta` (`0/9`, `+0.1042 to +0.1432`) failed retention.
  - **Memory parameters & slot mass:** `delta_effective_beta` moved from `0.947214` to `0.942906–0.946573` (raw `2.0 -> ~1.9089–1.9858`, damped partly by the algebraic sigmoid), and `affine_write_tau` moved from `0.600000` to `0.615546–0.620282` (endpoints only; no logged trajectories). `delta_rule`'s larger `syn_wit` (`10.55` vs `1.37` affine) reflects distinct parameter sets and recurrent error-correction paths. Initial head-averaged new-slot masses in `w8` were `0.002701` (`anc`), `0.002930` (`rel`), `0.002531` (`q_ent`), `0.002780` (`q_rel`) (`0.002701 / 0 / 0 / 0` in `w8_anc`), with no post-training masses recorded.
  - **Directional asymmetry & cell differences:** `affine_overwrite`'s `rev` advantage grows with LR (`0.9–1.1` pp at `0.25`, `7.9–8.7` pp at `0.5`, `9.67–10.16` pp at `1.0`). Architecturally, `rev` sentences place the queried object before the person, exposing it directly to the backward-looking prior-position anchor bank at the person's token, whereas `fwd` requires inverse retrieval (confounded with verb/syntax differences). While pooled `o5–6` window differences stay `<= 0.4` pp, individual cells differ by up to `1.9531` pp (`rev_o5`, affine `w8` vs `w4`, LR `0.5`).

---

## 6. Required Future Observability and Remaining Implementation Work

[src/aro/SCALING.md](../src/aro/SCALING.md) §5 and [src/aro/AGENTS.md](../src/aro/AGENTS.md) now define the mandatory observability specification for all future runs, **but code-level enforcement is NOT yet implemented in `src/aro/`**. Specifically, Codex's code audit identified five existing implementation gaps that must be closed before Stage A/B or any new GPU runs:

1. **Inconsistent frequency buckets (`eval_scaling.py:224–236`):** Uses dynamic top-10%/bottom-50% buckets instead of frozen corpus-specific DEV top-256 vs complement.
2. **Split-wide BPB & capped PPL (`eval_scaling.py:289–305,427–434`, `modal_eval.py:484–504`, `scaling_runner.py:892–907`, `run_step3a_recovery_l40s.py:691,743`, `run_step4_overwrite_l40s.py:399–410,796–797`):** Several evaluation paths retain split-wide byte ratios for subsets (making Step 3A/4 TinyStories DEV BPB values estimates rather than exact target-byte BPB) or cap PPL instead of reporting exact `math.exp(nll)`.
3. **Legacy single-transform `Sim(N)` in `eval_scaling.py:836` (`train_lm.py:265–278`):** Does not match the qualified 5-transform probability-space measurement in `qualify.py`.
4. **Prose-only recursive diagnostics (`eval_scaling.py:782–804`):** Computes `recursive_endpoint_dispersion` and `recursive_dir_fwd/inv` on a small prose batch rather than on each evaluated reasoning suite.
5. **Passing-trial FP64 diagnostic rejection (`run_step4_overwrite_l40s.py:1109–1114,1425–1428`):** Rejects matched FP64 diagnostics on passing trials, conflicting with the `sim_max_err > 5e-5` warning-band diagnostic rule.

### Recommended Implementation Order Before Additional GPU Spending

1. Build shared versioned telemetry schema, atomic temp-file + durable volume persistence, failure-recovery validation, and counter/applicability reconciliation in `src/aro/`.
2. Unify exact-target byte/BPB accounting, frozen frequency buckets, and qualified probability-space `Sim(N)` (plus optional FP32-rounded-input-in-FP64 diagnostic) across `src/aro/train/`.
3. Add Stage A frozen-checkpoint instrumentation (witness-off decomposition, readout calibration sweep, matched-template Step 3A syntax/punctuation probe on DEV).
4. Add Stage B optimizer instrumentation (signed/interval radial drift, decay vs Adam decomposition, per-loss gradient cosines, post-RoPE GPT diagnostic attention with parity check) and execute the paired controls in [POST_PHASE3_DIAGNOSTICS.md](../src/aro/POST_PHASE3_DIAGNOSTICS.md).
5. Launch separately registered recursive and overwrite remediation experiments only after Steps 1–4 are verified at `100.00%` coverage.
