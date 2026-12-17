# ARO Stage 6 decisions · 2026-12-17

Read with [the experiment ledger](EXPERIMENT_LEDGER.md) and [scaling protocol](SCALING.md). The objective is lower exact DEV 2M BPB at 60M and stronger M→L→XL scaling. Report NLL and exp(mean NLL) alongside BPB. Keep the 36→60M token slope separate. All Stage 6 choices below are prospective. No training has been launched by this review.

## Stage 5 audit

Use the `stage5_olmo3_wave5*` artifacts in `tmp/scripts/p1_p2_results/` at revision `8b3e15d`, plus the Stage 3B control and P3 L states. Preserve the earlier comparator ruling and qualification attempts.

- 5A v3 passed 9/9 eager and 9/9 SDPA steps. Across both paths the maxima for gradient relative L2, relative loss and absolute probability error were 3.024e−6, 1.490e−7 and 5.409e−8 (rounded up). The instantiated Z15 M/L totals are 15,370,402 and 46,230,022. Replace the hard-coded ARO references in the next audit. OLMo 3 totals 15,397,248 and 46,218,816 differ by +0.175% and −0.024%. XL 73,769,600 is the OLMo target only.
- The OLMo comparator used unfused AdamW. Stage 2b ARO uses StrictFusedAdamW. P3 L and Stage 3B M are historical controls with different runtimes. Their pure throughputs of 27.5k and 100.4k tok/s compare with OLMo L/M 54.6k and 148.2k. The Stage 2b L 54.5k figure is a profile. Measure entire runs before claiming parity.
- The M/L gaps at 18M, 36M and 60M were −0.04428/+0.03863, +0.00434/+0.07095 and +0.01479/+0.07747. **The size gap was already wider at 18M.** The 36→60M NLL gains per token doubling were M 0.17352 vs 0.18770 and L 0.19015 vs 0.19898. ARO's late deficit actually shrank with size. A late-only intervention cannot explain the early gap.
- Outside the top 256 accounts for 45.4719% of DEV targets. Its gap grew from +0.00346 to +0.09245, contributing +0.04046 of the +0.06267 widening. The top 256 contributed +0.02221. Both ARO strata improved in absolute NLL. The near-zero M denominator makes the 27× ratio unhelpful. These are descriptive bucket means. Collect per-document bucket sums and counts for intervals.
- Track C is a matched-family comparison. All 12 eval checkpoint hashes match the six forks. The stream check covers first and last batch hashes with a shared deterministic reader and a no-overlap bound. The 4-stream continuation selects different final data from the 32-stream short controls. Attribute changes versus all-128 to the continuation recipe. OLMo also uses global YaRN. The 4×1024 segment measured 21.91k vs 78.04k tok/s, 9,046 vs 2,600 MiB. No matched-time test was run.
- **Post hoc paired checks** on `disjoint_128`, averaging seeds before 10,000 whole-document resamples using the 5E estimator. The change in the family gap from B to C was −0.01827 [−0.04734,+0.00723] (bootstrap seed 617). Superior incremental benefit remains unresolved. C OFF−ON was +0.09960 [+0.08802,+0.11151] (618), with seed effects +0.12503/+0.00005/+0.17372. Keep the s43 near-zero effect visible. Of ARO's +0.13524 gain, 861/4,096 × 0.61669 = 0.12963 came from distant matches. Unmatched +0.00710 [−0.00579,+0.02095] leaves broader retrieval open. Beating the frozen cache supports a claim against that specific baseline. Edit sensitivity and better absolute competing NLL leave interference unresolved.
- Preserve the operator's later reconciliation separately from raw worker estimates and the earlier 5E shutdown failure. No live billing query was made during this review.

## Wave 1 · establish controls and isolate Rank 5

Run the two branches concurrently after executed-path preflight. Use pinned data, tokenizer, masks, strict FP32 Stage 2b, 4,096 targets/update, original WSD warmup 100, floor 0.1×peak, independently cooled 18/36/60M, and Z15 with recursion off. Pin revision, shared initialization hashes, optimizer groups, graph and compiler settings, stream offsets and evaluation order. Apply the ledger's conditioning latches, qualification and recovery rules. A changed arithmetic path requires a matched control.

1. **L optimizer screen.** Seed 41 at body peaks {0.001, 0.002, 0.004}, WD = 0.00005/peak, token LR = 1.5×body, zero decay on embeddings and τ only. Verify integrated body survival 0.498049. Select the lowest healthy cooled 60M DEV131K NLL, preferring the lower LR within 0.002. For a boundary choice run one outward factor-two trial and reselect. If still on the edge, report a bounded winner and review before claiming an optimum. Record clipping, angular motion and update ratios. Freeze before s42–44. This tests the joint Z15 LR policy. If the peak changes, add an embedding-peak 0.006 bridge at the chosen body LR to isolate embedding rate effects.
2. **M Rank 5.** Nine s42–44 trunks at Z15 peak 0.004, comprising fresh control, B1 and B2. Keep the original seeds, data and all unchanged parameters paired. No combined arm.
   - **B1** uses centered normalized vocabulary vectors u = (e−μ)/D with the existing centroid and scale. Subtract λ‖u_v‖² from normalized squared distance **before** the row minimum. Clamp only the resulting gap, retain algebraic power 32, γ and gradients. Probe frozen λ = 0, 0.5, 1 on the control. Verify λ = 0 parity. Train λ = 0.5 regardless of probe ranking. Check fused training, static, prefill and incremental paths.
   - **B2** retains the original readout. Through stable step 3,955 keep token LR at 1.5×body. Then multiply it by clip(R50(previous)/R50(3955), 1, 1.35). Use the detached median centered token radius, measured after the previous update. Preserve proportional cooldown and checkpoint the reference and lagged values on each fork. Log actual tangential movement and radial drift. Only investigate separate radial/tangential optimizer moments if angular movement and late quality both improve.
3. **L confirmation after freeze.** Run s42–44 at 0.004 and the selected peak on the same runtime, deduplicating if equal. Report archived→refreshed at 0.004, refreshed→selected, and selected→OLMo separately. Retain the selected control even if confirmation disappoints. A separate M seed-41 screen with the same rule is required before a claim of symmetric M/L tuning. If it changes M, refresh the selected M control and corresponding finalist comparisons.

Use ephemeral L40S workers, ≤50 GPUs account-wide including evaluations. Start with 12 training jobs, then admit dependent work separately. At the observed M rate and profiled L rate these 12 trunks imply about 2.4 GPU-hours of pure training before forks and overhead. Re-estimate each wave with measured compile, evaluation, CPU/RAM and recovery costs, apply 120% admission headroom and reconcile containers and bills. The old $18 estimate does not price this expanded matrix.

## Wave 2 · allocate the L parameter budget

Test whether sharing a fixed 512-coordinate codebook constrains prediction as the body grows. Hold the selected L schedule, 12 layers, scalar width 490, metric widths, 4 heads, N = K = 64 QR, time ruler, witness settings and algebraic readout fixed. Run s42–44 to 60M. Run B1 and B2 separately at L even if M is flat, subject to health. Never stack them onto these arms.

| Arm | Vocabulary | Scalar FFN hidden width | Unique total | Interpretation |
|---|---|---:|---:|---|
| Z | tied 8×64 | 1960 | 46,230,022 | Selected control |
| U | two independent 8×64 tables | 1840 | 46,210,374 | Primary matched-budget reallocation |
| U-body | two independent 8×64 tables | 1960 | 48,327,174 | Untying with original body, diagnostic only |
| Z-small | tied 8×64 | 1840 | 44,113,222 | FFN cost and same-body control for U |
| W | tied 16×64 | 1792 | 46,269,718 | Wider tied geometry at U's vocabulary budget |

Initialize the output table by copying the input exactly into independent trainable storage. Give each table 1.5×body LR and zero WD. Keep frame, scale, input lookup and witness on the input table. Only final distances use the output table in the same coordinates. Transform both tables jointly in Sim(N) checks. Require initial tied/untied parity at equal body width, independent gradients, and correct output-table caching. U and W each spend 4,194,304 parameters on vocabulary. W also changes channel mixing and projections. Only U−Z-small and U-body−Z isolate adding an independent output table at fixed body. Only U and W compete with Z at matched total.

For M replication use 8 layers, scalar width 326, Z/U/W FFN widths 1304/1036/972 (15,370,402/15,370,722/15,389,522 total). Recount instantiated parameters at admission. Keep ±0.5% vs OLMo for primary cells. Report unique vocabulary, body, measured operations, peak memory, tokens/s and end-to-end cost separately.

## Wave 3 · diagnostics and decisions

Run these **diagnostics only** at L against the same selected Z, one change per arm, s42–44 to 60M. Replicate informative results at M before discussing size effects. These are empirical probes, with no guarantee of an upper bound.

| Arm | Only change |
|---|---|
| Readout link | Softmax over −γd² with the same tied energies and positive γ parameterization, initialization and WD. Avoid changing the default temperature with the mode switch. |
| Scalar FFN | Replace the algebraic gated activation with SiLU(a) × b, keeping matrices, widths and geometric gates. |
| QK normalization | Parameter-free per-head RMS normalization of projected scalar Q and K only, ε = 1e−6. Keep squared distances and algebraic weights. |
| Scalar dot product | Replace ‖q−k‖² with −2qᵀk in the scalar term only. Keep its coefficient, spatial and time energies, mask and algebraic gap weighting. Allow signed energies before gap formation. This tests the key norm penalty. Complexity remains quadratic. |
| Attention link | Apply softmax to −β times the unchanged total distance with the same causal mask and β. |

Do not combine QK normalization with the dot test. Constant key norms would largely remove the distinction. Keep hybrid results off the pure frontier.

### Decision rules

- Evaluate 18/36/60M with exact bytes, per-seed NLL/PPL/BPB and frozen top-256/complement losses. Log marginal calibration, hubness, radius, effective rank, angular steps, witness activity, clipping and conditioning. At 60M score disjoint, cache and competing panels ON/OFF at 128/256/512/1024. Repeat matched M Track C for the finalist and its parent before carrying forward the long-context claim.
- Compute token gain (NLL36−NLL60)/log₂(60/36) and size gain (NLL_M−NLL_L)/log₂(P_L/P_M) using actual unique totals and a body-only sensitivity. Pair the same documents across arms, milestones and sizes for every difference and interaction. Report all seed effects and leave-one-seed-out estimates. Use 10,000 document resamples conditional on seeds, Holm correction across B1/B2/U/W for each primary family of tests. An untested arm earns no claim.
- **Scaling candidate** requires 60M ΔNLL ≤−0.005 vs same-size Z, all seeds favorable, adjusted upper bound <0, M token gain ≥0.180 and L replication. Require L token gain at least its refreshed control for a late-slope claim and a positive paired lower bound on the gain difference to claim improvement. A larger M→L gain requires a positive adjusted lower bound on its interaction and no M regression. Retain an L-only win as a size-specific lead. Never create a steeper slope by weakening M.
- **General promotion** retains ΔNLL ≤−0.010, all seeds favorable, adjusted upper bound <0, token gain no more than 0.005 below control and ≥0.17027 at M, direct cooled equal-time ΔBPB ≤−0.002, no >+0.005 NLL regression on rare, disjoint ON or competing ON, and no material hubness or backbone deterioration. Require strict v2 and Sim(N) clearance, no unresolved conditioning escalation and no replicated >1% clipping in 1,000 late steps. Rank eligible pure candidates by L BPB, then size gain, then measured time. Retain Z if none qualify. A diagnostic win motivates a separate pure intervention.

## Release order

1. Finish exploratory Stage 6. Engineering may overlap. **Before default promotion or XL**, close Stage 2b with actual fused-shadow dispatch and independent optimizer oracles, adversarial distance backward vs direct reduction and FP64, the full synchronized three-step cold/resumed eager/compiled/graph matrix including generated-code inspection and L static/decode failures, and independent paired s45/46 reference/runtime quality equivalence within ±0.005 DEV NLL with seed-aware uncertainty, slope and stability preserved. Add pairs if inconclusive. Rebaseline affected cells after arithmetic changes.
2. Rebuild any changed parent ladder. Freeze architecture, code, parameter counts, data, LR transfer, runtime, estimator and hashed predictions for both families before **any XL training loss**, including seed 41. Use a curvature-aware fit with token interaction and a body-only sensitivity. Fix a bounded transfer rule per family, η_XL = η_L × clip((η_L/η_M)^[log(P_XL/P_L)/log(P_L/P_M)], 0.5, 1). Run matched ~73.77M s42–44. Require maximum absolute mean NLL prediction error <0.030 across cooled 18/36/60M for each family used in extrapolation. Preserve the original result if later tuning is needed. Fresh verification and 180M stay gated. Require the 90M check and solve exact duration-matched survival for each schedule (≈0.00417 WD at 180M only for the original 0.004 peak).
3. Separately benchmark OLMo 3 + Muon on hidden matrices and AdamW elsewhere in FP32, then BF16, then canonical nanochat. Audit actual precision and use direct equal-time forks. Next run unmodified upstream Qwen3MoeForCausalLM or OlmoeForCausalLM at M with separate active- and total-matched dense controls. Report routing balance, drops, utilization, cost and memory. Expand to L only for ≥0.010 active-matched NLL gain favorable on all seeds. Defer DeepSeek.
4. Rank 6 resumes with all six J4 v2 runs, original gates and separate valid-prefix, first-break, drift and leakage diagnostics. Require replicated readiness and head qualification before J5 autonomous depth, then official bAbI QA1–3. Keep locked TEST and joint adaptation withheld until their gates pass.
