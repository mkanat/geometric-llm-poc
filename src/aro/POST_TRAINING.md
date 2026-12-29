# Post-training ARO 717M c8

**[Current post-training decision and evidence](../../configs/posttrain/README.md)** · [Review walkthroughs](#9-aro-review-walkthroughs)

The [RL v9 development comparison](EXPERIMENT_LEDGER.md#v5-vs-rl-v9-development-decision-2026-12-29) selected step 64 after a gain in Python tool use. The result is exploratory. The training parent was V5 SFT step 3,970. The [public comparison](../../configs/posttrain/SFT_PUBLIC_RESULTS.md) favored V5 over V10. Neither SFT model qualified for public release. Both SimPO trials are complete. The [corrective trial](../../configs/posttrain/PREFERENCE_V2_AUDIT.md#v5-simpo-v3-results) improved formatting but regressed on Python. No preference checkpoint advanced.

## Historical preference and RL design

The following design notes retain the original section numbers for reference.
Use the [review walkthroughs](#9-aro-review-walkthroughs) to trace the implementation.

## 2. Checkpoint, geometry and loss contract

1. Validate the v5 release, tokenizer, control IDs, checkpoint SHA, corpus lineage, c8 config and 717,923,913 parameters. [`717m_21b`](train/sota_717m.py) defaults to **c6**, so always resolve `arch="c8"`. Primary training ends at 20,971,520,000 targets. For `run`, use `make_717m_phase_spec(phase="long_extension", ...)` directly with the completed **extension resume** file, preserved optimizer, effective batch, precision, LR and cooldown, resetting only the phase data cursor. Verify both block hashes and `COMPLETE.json`. At 131,072 global tokens this is step 160,000 → 164,000, 8,000 reader updates, 2 × 262,144,000 targets, LR held at 0.1 × parent peak. Use the existing segment runner. Avoid re-running extension via `--skip-main`, which only skips main. Compare base and extended models on identical short and long probes. Mark extrapolation separately.
2. Start each post-training stage from its accepted parent's inference weights using [`load_strict_fp32_master`](train/public_eval.py). Reset optimizer at stage changes. Within-stage resume restores it. Keep the validated maximum length. Budget the full transcript, next host messages and final answer. Never use rolling generation for a grounded trace.
3. [`chat_format.py`](data/chat_format.py) maps EOD to **ID 0, `<|endoftext|>`**. Render through `ChatConversation`, `ChatTurn` and `render_conversation`. Record assistant spans while rendering. Start immediately after the exact `render_generation_prefix` header and include generated think/call delimiters, text, JSON and **`<|im_end|>` (2)**. The current `assistant_payload_mask` omits all controls. Keep it and the global control mask unchanged for evaluation. Mask all headers, separators, system/user content, tools, host responses, packer EOD and padding. Retain an erroneously sampled EOD as a failed RL action. SFT scores all assistant spans, preferences the full candidate assistant response, RL only sampled actions.
4. For SFT and preferences, pack complete records into `[0, body₁, 0, body₂, 0, …, PAD]` of length L+1. Feed `x=ids[:-1]`, `y=ids[1:]`, `m=action_mask[1:]`. [`document_starts`](geometry.py) resets on EOD and its successor. Keep each multi-document problem inside **one** user message with ordinary source labels. EOD between evidence documents would erase the evidence. Route overlength records to larger buckets or reject whole examples. Never split a pair, response or think block across rows.
5. [`lm_log_probs`](models/aro_lm.py) is decorated with `@torch.no_grad()`. There is no `forward_log_probs` method. Use `ℓ = -model.forward_token_nll(x,y)` for differentiable target scores and `lm_log_probs(model,x).gather(-1,y[...,None])` as the frozen oracle. Compare gradients to gathered `model.forward(x)`. `forward_loss` already averages, so cannot apply these masks. For memory efficiency select predictor points **after** the full document-aware backbone, chunk selected rows, and checkpoint the readout chunks in backward. Preserve all 49,152 vocabulary rows in every normalization. On a tiny two-layer FP64 c8 CPU check, chunked target scores agreed with the oracle within 3.6e−15 and gradients within 1.7e−15 of gathered forward. Reuse `alg_gap_log_probs`. No vocabulary softmax, log of underflowed weights or wrapper dispatch through the generic logits fallback.
6. Use `CoalescedGradAllReducer.allreduce_sum_`. Backpropagate each local numerator divided by the **global** denominator across ranks and accumulation microbatches. Sum gradients once, then clip and step. Never average local masked means. Include zero contributions on empty ranks. Skip the update collectively when it has no signal.

## 3. Preferences

**Preferences.** Start with [SimPO](https://arxiv.org/abs/2405.14734) and a small chosen-response anchor. This saves reference inference and memory. Run [DPO](https://arxiv.org/abs/2305.18290) on identical pairs if SimPO harms calibration or verified accuracy. Cache two reference scalars per pair, keyed by SFT SHA, token IDs, masks, tokenizer and reduction, so DPO also needs no resident second model during updates.

- Use 50% [UltraFeedback binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) with score gap ≥2, 25% [Orca DPO](https://huggingface.co/datasets/HuggingFaceH4/orca_dpo_pairs), both `train_prefs`, and 25% locally verified correct vs plausible wrong completions from distinct math, code, tool and grounding problems. Require exactly matching rendered prompt IDs, nonempty distinct continuations, matching think mode and a 1:2 to 2:1 length ratio. Balance winner length. Reject unsupported histories and ambiguous negatives.
- Let `s=Σmℓ`, `u=s/Σm` per response and `Δf=f(chosen)−f(rejected)`. Minimize pair mean `softplus(−z) − λ u(chosen)`, λ=0.1, switchable to zero. SimPO uses `z=2Δu−0.5`. Standard DPO uses `z=0.1(Δsθ−Δsref)`. The explicit length-normalized variant `dpo-mean` uses `z=2(Δuθ−Δuref)`. Log chosen and rejected NLL separately, margin, win rate and length bias. Skip this stage if the SFT parent wins.
- Fresh AdamW per stage, starting peak LRs 2e−5 / 3e−6 / 1e−6 for SFT / preference / RL, betas (0.9, 0.95), 3% warmup, 10% final WSD cooldown to 0.1×, clip norm 1. Use 0.01 decay on large scalar matrices, zero on embedding, norms and geometry. Test 0.25× LR on tied embedding and head scalars against 1× on a matched SFT slice. Compare Muon only on [eligible 2D scalar matrices](nn_utils.py) at matched relative update norm. Keep AdamW elsewhere. No pretrain momentum transfer into SFT.

## 4. Online RL with four executable verifiers

Collect **16 prompts per frozen policy** with four independent samples each. Start with four prompts per domain, all samples for a prompt on one rank. Use solvable tasks first, varying depth, distractors and schemas as pass rates rise. Stratify both eight-group minibatches and take one optimizer step per minibatch, each trajectory once. The second step sees a changed policy so clipping can matter. Discard data after the two steps. No critic or learned judge.

For each generated action use detached behavior log-probability `ℓold`, current `ℓθ`, `r=exp(ℓθ−ℓold)`, `C=min(rA, clamp(r,0.8,1.2)A)`. Let B count global trajectories in that minibatch. Default to [Dr. GRPO](https://arxiv.org/abs/2503.20783), using **one fixed** action budget H for the run.

```text
Aᵢ = Rᵢ − mean_group(R)
L  = −Σᵢₜ mᵢₜ (Cᵢₜ − κ Kᵢₜ) / (B H)
K  = Σᵥ πθ(v|history) [log πθ(v|history) − log πref(v|history)]
```

Use κ=0 initially. Optional κ=0.01 computes exact reverse KL on visited action states, chunked over selected positions with a frozen stage-entry reference. Reprice its extra pass. For [GRPO](https://arxiv.org/abs/2402.03300) divide A by group population SD + 1e−6 and average each trajectory by its own action count before the batch mean. Constant groups contribute zero policy signal. Count them in the denominator. Skip all-zero, unregularized minibatches without stepping AdamW.

**Action policy.** Train at T=1, full support, top_k=0, no grammar. Use `probs_from_points` to sample and save the actual selected behavior log-probability at draw time. Compare a frozen replay sample across domains and length buckets with the algebraic teacher-forced scores before updating. Forward the exact prompt, sampled IDs and inserted host tokens with a one-token target shift. Replay one trajectory per row with right padding, no synthetic terminal action. Include stop actions and failed attempts, exclude forced host tokens and repeated stop padding. A premature EOD terminates with zero reward. Do not replace sampled outputs with cleaned JSON or canonical re-tokenizations.

**Length.** H=1,024 / 1,536 / 3,072 cumulative assistant tokens. Curriculum from 256-token answers to a reserved quarter of prompts with the full cap, including check-and-correct tasks. Fit prompts plus host budget before sampling. No length bonus or per-token penalty. Track accuracy by length, early stops, think open/close, correction success and truncation. Rebalance difficulty or restore verified SFT examples if correct answers collapse. Avoid equating longer with better.

| Domain | Deterministic reward |
|---|---|
| Math | Parse a single terminal boxed answer or declared final field outside think. Support integers, exact decimal/rational arithmetic, finite sets and bounded polynomial identities by canonical coefficient comparison. Use a bounded grammar, integer magnitude, exponent and degree caps, no evaluation of input code. Only use tolerances specified by the problem. Use `correct × (0.95 + 0.05 × valid_requested_think)` when a trace is requested and `correct` otherwise. Wrong, ambiguous or malformed gives 0. Unsupported gold forms are excluded before training. |
| Python | Sample pure functions with generated, independently checked hidden input/output cases or vetted OpenCodeInstruct cases. Pretest the golden solution and wrong mutations. Require one valid answer, normal exit and all tests passing for 1. Parse upstream assertions into allowlisted data or discard them. Never execute downloaded tests on the trainer. |
| Tools | Call `parse_assistant_turn_ids` on the exact segment ending at first ID 2. Check `stop_reason=="im_end"`, nonempty turn, strict UTF-8, unique JSON keys, exact envelope, declared function, schema, required/extra fields, argument types and ground-truth values recursively (booleans differ from integers). Require fresh IDs, correct call count and dependencies. Bind responses to actual IDs in order. Score 1 on the exact terminal result with all required transitions. Score single-call and no-call tasks independently. |
| Python tool | Require a successful, untruncated `run_python` call that prints the expected integer alone on the last nonempty line, followed by a correct boxed answer. A later call can recover from an earlier error. The model sees the sandbox output without the verifier's grade. |
| Grounding | Generate seeded worlds with 2–4 facts, explicit document IDs, same-name distractors and unique answers. Compose joins, date/price comparisons, or resolve a symbol from imports through definition to call site. Use exact answer plus minimal supporting document/span IDs, or explicit insufficient-evidence output. Vary start/middle/end placement, swap one decisive value, remove evidence and reorder documents. Score 1 only when all required fields match an enumerated answer key. |

**Sandbox boundary.** Launch a fresh [Modal Sandbox](https://modal.com/docs/sdk/py/latest/Sandbox) per candidate via a bounded asynchronous CPU broker. Use a pinned minimal image, `block_network=True`, no secrets, mounts, OIDC, ports or GPU. Limit CPU to one core and memory to 512 MiB. Run an unprivileged `python -I -S` subprocess without a shell. Apply [resource limits](https://docs.python.org/3/library/resource.html) of 2 CPU seconds, 256 MiB address space, one process, 32 descriptors and bounded file writes. Cap streamed output at 64 KiB, kill the process group at 3 seconds wall and terminate the sandbox in `finally` with a 10-second outer TTL. The trusted broker compares bounded, typed JSON results against private expectations outside the sandbox. For HumanEval, run pinned checks in a separate isolated harness with a bounded JSON proxy to the candidate. Profile separate compiler resource caps for other languages. Ignore self-reported success. Candidate timeout, output overflow and OOM fail. Infrastructure errors invalidate the batch for retry from its saved state.

**Tool environment.** Generate 4–8 assistant decisions, e.g. inventory → alternative warehouse after an error → shipment quote → combine with original quantity and user limit. Keep original schemas and all prior JSON in context, inject distractors, test parallel results and amended requests. Execute only typed local functions. Append the exact separator, rendered tool response and next assistant header, then resume sampling. Use both short subproblems and full transcripts. For extended RL allocate 50/25/25% of tool and grounding groups to 2K/4K/8K windows. Use the same task families at ≤2K otherwise. Log the first failing transition.

**Guards.** Check finite losses, ratios and gradients on every rank before stepping. Reject stale policy versions. At collection, require near-unit replay ratios. Monitor sampled KL to behavior, entropy, clip fraction, unique completions, success and mixed-reward groups per domain. Initial stop rules are clip fraction >25% or mean old-to-new sampled KL >0.02 nats/action on three successive second minibatches. Restore the last good checkpoint and halve LR in a recorded fork. If fewer than 10% of groups carry signal over 128 groups, shift difficulty or return to SFT before buying more rollouts.

## 5. ARO-specific rollout path

[StaticInferenceSession](inference.py) already has batched cache prefill and step decoding. It rejects fast Hopper mode, snapshots parameter-derived tensors and has one scalar cursor for the whole batch. The existing `generate` repeats stop tokens and synchronizes on `finished.all()`. Implement a separate rollout API while preserving those public semantics.

1. **Prefill once per prompt.** Bucket by total capacity and similar length. Left-fill shorter prefixes with EOD so the first real token resets all anchors. No unmasked PAD. For long prompts replace dense prefill distance, causal and same-document matrices with 256-query tiles over keys through the tile end, following [the reference layer](layers.py). Populate U/V, scalar K/V, squared norms, role projections, document anchors and prefix/centroid sums once. Duplicate live prefix state into independent group rows. Never expand mutable caches as zero-stride views.
2. **Bound memory.** Per position per layer c8 stores 768 U + 768 V + 768 scalar K + 1,536 scalar V + 12 auxiliary floats. At 8K × 22 this is **2.59 GiB per row** in FP32 before temporary storage. Start with batches 16/8/4 at 2K/4K/8K, one active capacity per rank. Measure peak including optimizer state, free rollout workspaces before large training replays if needed. No 8K dense fallback.
3. **Capture a real decode step.** Wrap `_decode_step_core` with fixed-address input ID, position, live mask, output buffers and readout. Benchmark eager vs `torch.compile(dynamic=False)` on the tensor-only step, warm and capture the faster qualified path per (batch, capacity, dtype) under strict FP32 with TF32 off. Keep parameter checks outside replay. Use on-device sampling, first-stop lengths and per-trajectory seeded draws, check completion every 8 steps or at a host barrier. Slice outputs and old scores to first stop. Re-bucket and re-prefill exact histories at tool barriers first. Later reuse synchronized prefixes by appending host tokens to states saved at first stop. Never continue from a row advanced through repeated stops.
4. **Rebind safely.** After updates construct a fresh session. Refresh all derived tables and concatenated projections in stable graph buffers, reset state and verify weight generation before replay. Recapture on storage or shape changes. Test that updated weights affect outputs. Preserve strict prefill/decode as the release path. Evaluate selective BF16 scalar GEMMs separately only after parity, timing and on-policy replay checks. Keep distances, sums, minimum gaps, normalization and policy scoring FP32. Do not bypass the session guard or sample from a different policy than the one optimized.
5. **Exploit the actual metric.** In [geometry.py](geometry.py) and [layers.py](layers.py), normalized temporal cost is `(γₜ d)²/(1+d/τ)`. Full causal visibility still has a distance penalty. On local `tmp/aro_717m_7b_cooled.pt`, only 4/132 heads at lag 2,048 and 1/132 at 8,192 exceed 0.1 on the time-only proxy `(1+β cost/16)^−16` (best at 8K is zero-based layer 3, head 1). This excludes content, minimum subtraction and normalization. Measure **actual** supporting-token mass, foil mass and answer changes after swaps. Recompute on 21B. Test slower updates to `beta_raw`, `log_gamma_time` and `time_ruler_tau_raw` if long retention falls. Avoid global β edits.
6. **Protect the tied readout.** `token_emb` also sets the QR frame and `vocab_scale²=2 mean‖e−μ‖²`. Track frame conditioning, scaled embedding drift, control-token target/foil gaps and rare-token BPB. The readout weight is `(1+alg_positive(log_gamma) × (d²hat−min d²hat)/(128 T))^−128`. The 7B sharpness is 4.56. Calibrate T on held-out NLL and stop reliability, then test sampled accuracy. Dividing log probabilities by T changes this family. For serving, mask inactive controls and grammar-invalid tokens **after** full-vocabulary minimum and weights, then renormalize. Report raw and constrained tool success separately. Rescaling the whole embedding cannot provide an independent temperature knob.

## 6. Evaluation and promotion

Freeze prompts, scoring code, tool worlds, case seeds, decoding budgets and split hashes before training. Run the same dev panel on the cooled base, optional extension, SFT, preference and RL checkpoints. Use strict FP32, `highest_precision_scope`, eval mode, no gradients, greedy unconstrained generation, one attempt, no retries for invalid answers. Accumulate NLL in FP64. Score every panel case on each checkpoint.

| Panel | Measures |
|---|---|
| Math | Exact pass@1 by arithmetic, word problem and symbolic subtype. Compare direct vs requested verification on matched prompts. Report think validity and output lengths separately. |
| Code | Python hidden-test pass@1, compile errors, crashes, timeouts. Run equivalent isolated executable tasks in JS/TS, C++, Java, Rust, Go and SQL with pinned runners. Report per-language results and macro mean. FIM middle NLL and exact infill. |
| Tools | Strict valid-stop, valid-schema, exact-call, correct no-call, error recovery, exact final result and full-loop success by turn count and transcript length. |
| Grounding | Joint answer/evidence accuracy by task, depth and position, changed-fact consistency, abstention and drop under evidence corruption. Compare 2K/4K/8K total windows with answer space reserved. The original [needle](../../tools/generate_compare.py) measures 638 tokens with the matching local v5 tokenizer. Keep it as a smoke test. |
| Chat / preference | Strict all-constraints and per-constraint pass on format, count, exclusion and multi-turn edits. Report pair accuracy by length bin. Add blinded, randomized parent vs candidate human comparisons for correctness, relevance and clarity before claiming general chat superiority. |
| Regression | Reuse [public_eval](train/public_eval.py) for capability payload/control/FIM NLL, raw WikiText/PG-19 BPB, LAMBADA and the pinned choice panel including ARC, PIQA, HellaSwag and BoolQ. Track intact vs oldest-half corruption. Use 2,017/4,065/8,161 preceding tokens with 32 scored tail tokens for maximum input lengths 2,048/4,096/8,192. |

- Tier A every step, diagnostic Tier B at entry, midpoint and exit. At each exit run a fixed quick dev sample of 32/64/128 cases per generative domain by tier, 128 per public task, plus matched raw and capability samples. Cache baseline scores and pretokenized prompts. Use held-out training-source problems for dev. Preserve the [pinned](data/benchmark_registry.py) GSM8K test and HumanEval for final testing. They already have firewall entries but no generation scorer. Report the quick screen as exploratory.
- Tier C compares only the selected candidate and parent on locked full public suites, GSM8K, HumanEval, ≥131,072 raw targets, ≥128 long windows and ≥128 independent worlds per primary synthetic cell. Use 10,000 paired bootstrap resamples by problem/world, keeping twins together. Estimate full timing before admission. The table includes dev screens and a fixed eval allowance. At 400 end-to-end generated tokens/s/GPU, each additional million costs 0.69 GPU-hours or $3.20, plus scoring and sandbox charges. Price excess locked evaluation separately and withhold release until it passes.
- Pre-register the primary gain for each stage. Use strict instruction adherence for SFT, correct stopped answers on held-out prompts for SimPO and macro verified pass@1 for RL. Require long extension to improve long grounding without short regression. Require a positive paired 95% lower bound on the primary gain for a confirmed claim. Protect against >1 percentage point public macro loss, >2 points loss on any protected domain or >2% raw BPB rise versus parent and track cumulative loss versus base. Inconclusive screens do not justify a quality claim. Compare to size-matched external models on identical problems, native templates and matched output budgets before claiming rank.

## 9. ARO review walkthroughs

The [post-training skills](https://github.com/mkanat/post-training-skills) provide general checks. Install them once per user from any directory with the following command.

```sh
npx skills add mkanat/post-training-skills --global --agent codex --skill sft-review preference-review rlvr-review
```

Use the walkthrough for the stage under review alongside the corresponding skill. Paths start at the repository root. Check the actual worker payload and artifacts before applying a historical default or interpreting an older result.

### Supervised fine-tuning (`$sft-review`)

Begin with the [decision guide](../../configs/posttrain/README.md). Identify the checkpoint and panel under review before tracing the pipeline. The [v5 audit](../../configs/posttrain/SFT_V5_CORPUS_AUDIT.md) explains which B01 capability results overlap with historical training data.

Paths below are relative to the repository root. They are starting points for the ARO pipeline. Verify against the revision under review. The historical reports illustrate diagnostic methods and do not establish current defects.

1. **Resolve the experiment.** Read applicable instructions, including `src/aro/AGENTS.md` for ARO work. Compare `configs/posttrain/` with `src/aro/train/posttrain_config.py`, the launch payload and `_run_sft_stage` in `src/aro/train/posttrain_worker.py`. Trace parent, manifest, tokenizer, world size, step plan, long-bucket share, fixture wrapping, segment limits and resume state.
2. **Follow one action.** Inspect `tools/modal_build_posttrain.py`, `src/aro/data/posttrain_sources.py`, `posttrain_tasks.py` and `chat_format.py`. Compare `render_training_record` and `render_generation_prefix` with context added by the caller. Include a tool observation and final answer. Verify exactly which control tokens are generated.
3. **Reconcile counts.** In `src/aro/data/posttrain_data.py`, follow `build_shards`, serialized storage, `read_batch`, `plan_bucket_schedule` and `scheduled_prefix_stats`. A length L window stores L+1 IDs. The target mask follows the one-token shift. Trace EOD isolation into the model. Distinguish all packed targets, scheduled prefix, consumed positions and successfully stepped scored targets.
4. **Check the update.** Follow `run_stage` in `src/aro/train/posttrain_runner.py` into `forward_action_log_probs`, `masked_nll` in `posttrain_losses.py` and `step_update`. The SFT path expects selected log probabilities. The reducer sums gradients and divides by the global count before clipping. Applying another world-size correction here would change the update. Verify the active implementation.
5. **Check outcomes.** Compare development tasks in `src/aro/train/posttrain_eval.py` with `posttrain_public_eval.py`, the parser and `posttrain_sandbox.py`. Check prediction IDs, scorer version, visible output, stop and release gate. Inspect relevant `tests/test_posttrain_*.py` and their Bazel targets, including worker and public evaluation tests.
6. **Select regression checks.** For example, for a scoring-only change start with `bazelisk test //tests:test_posttrain_public_eval`. For target accounting include data, losses, runner and worker targets. Check current target names and follow applicable repository validation instructions. A local fixture cannot certify a production GPU path.

#### Reproduce maintenance SFT

The model reads the whole conversation. For ordinary SFT examples the loss covers
every assistant response, including tool calls and turn endings. User messages,
system instructions and tool outputs are context. When the user changes a
requirement, the first reply can still be a good answer to the original request.
The maintenance release uses `sft_final_only_sources` for two exceptions.
`local_repair` and `local_reproduce` deliberately show faulty code, so that draft
is context and only the correction or regression test gets a label. RL separately
scores actions sampled by the current policy.

Use [the campaign](../../configs/posttrain/campaign_maintenance.json) and the
[experiment ledger](EXPERIMENT_LEDGER.md#earlier-maintenance-checkpoints-and-recovery-plan-2026-12-29).
Revision `8dd8b00` retains the first release and diagnostics. The second release
adds multi-call warehouse demonstrations and general code, math and grounding practice.
The pinned build is in `aro-runs:/posttrain/data/<build_id>/`. To rebuild locally,
use the tokenizer and `firewall_bin` from `aro-data:/scaling_v5/sota_v5_21b/b01/`
and `aro-runs:/posttrain/data/pt_cd2_v5_pref_v3/eval_exclusions.json`. The builder
checks the three inputs and prints the manifest hash. No transcripts are needed.

```bash
export PYTHONPATH=src:.
config=configs/posttrain/campaign_maintenance.json
build=$(jq -r .build_id "$config")
mkdir -p tmp/maintenance
.venv/bin/python tools/build_developer_sft.py --tokenizer "$B01/tokenizer.json" \
    --firewall "$B01/firewall_bin" --exclusions "$EXCLUSIONS" --out "tmp/maintenance/$build"
.venv/bin/modal run -m tools.modal_posttrain --config "$config" --stage sft \
    --run-name "${RUN_NAME:?choose a fresh name}" --ledger-path "tmp/maintenance/$RUN_NAME.json" --dry-run
```

Compare the printed hash with `release_manifest_sha256`. Use the live dry run to
resolve steps from the packed manifest. The local dry run estimates density.
Remove `--dry-run` for authorized training. Set `CHECKPOINT` to
`stage_outputs.sft.checkpoint` without the leading `/runs/` and `SHA` to
`stage_outputs.sft.checkpoint_sha256`. Download the inference checkpoint from
`aro-runs` for the CPU diagnostics. The last flag pays for isolated Python
checks on Modal. Omit it to run only text diagnostics offline.

```bash
.venv/bin/python tools/eval_developer_sft.py --tokenizer "$B01/tokenizer.json" \
    --checkpoint "$LOCAL_CHECKPOINT" --sha256 "$SHA" \
    --output "tmp/maintenance/$RUN_NAME-scores.json" --with-repairs
```

For the separate development comparison with V5, keep the same roster as RL v9.
Here `CHECKPOINT` is the volume path. Use a fresh name for each checkpoint.

```bash
jq '(.data_config, .sft_config, .pref_config, .rl_config, .eval_config) |= "../../configs/posttrain/" + .
    | .stage="eval" | .budget_ceiling_usd=4.25 | .phase_budgets={eval:4.25}' \
    "$config" > tmp/maintenance/eval.json
.venv/bin/modal run -m tools.modal_posttrain --config tmp/maintenance/eval.json \
    --run-name "${RUN_NAME}_review" --stage eval --eval-stage rl \
    --parent "$CHECKPOINT" --parent-sha256 "$SHA" \
    --baseline "$(jq -r .parent_path "$config")" --baseline-sha256 "$(jq -r .parent_sha256 "$config")" \
    --ledger-path "tmp/maintenance/$RUN_NAME-review.json"
```

The RL panel checks the RL roster. Separately rebuild that panel with
`index_sft_users(build, manifest, tok)` as `sft_users` in
`build_eval_panel_and_tasks` and check zero hits. Preserve the original
1,152 case IDs and retention digest for these comparisons.

The [frozen pilot](#reproduce-the-frozen-v5-pilot) uses this same release
and the new inference checkpoint. Its budget is separate from SFT and
evaluation. Use the same variables as above for the pilot alone.

```bash
jq '(.data_config, .sft_config, .pref_config, .rl_config, .eval_config) |= "../../configs/posttrain/" + .
    | .stage="rl_pilot" | .extra_cpu_sandbox_usd=0.35 | .phase_budgets={rl:1.5}' \
    "$config" > tmp/maintenance/pilot.json
.venv/bin/modal run -m tools.modal_posttrain --config tmp/maintenance/pilot.json \
    --run-name "${RUN_NAME}_rl" --stage rl_pilot --parent "$CHECKPOINT" --parent-sha256 "$SHA" \
    --ledger-path "tmp/maintenance/$RUN_NAME-rl.json"
```

#### Historical accounting example

- [v5 failure analysis](../../configs/posttrain/SFT_V5_FAILURE_REPORT.md) reports 100,663,296 requested, 100,675,063 scheduled and 100,701,602 packed scored tokens. It also records a loose IFEval comparison of 235 versus 224 passes that became 215 versus 224 under common scoring. Inspect both exposure and scorer identity before attributing a delta to model quality.

### Preference training (`$preference-review`)

The default `campaign_v8.json` selects SFT with zero preference pairs. To reproduce the completed V5 SimPO v3 trial, use [campaign_pref.json](../../configs/posttrain/campaign_pref.json). [Replay the saved decision](../../tools/preference_audit/README.md#replay-the-v5-checkpoint-decision) to check the outcome without GPU work. Preview the run locally with

```sh
PYTHONPATH=src:. .venv/bin/python tools/modal_posttrain.py --config configs/posttrain/campaign_pref.json --dry-run
```

The production CPU builder takes `--config configs/posttrain/data_pref.json --build-id pt_cd2_v5_pref_v3`. It skips SFT ingestion. It needs the v5 firewall, public evaluation cache and the unmodified `posttrain/data/pt_cd2_v5` SFT release under the output root. The config pins that manifest separately from the parent checkpoint. The builder scans complete user turns, including those inside multi-turn chats. It blocks matching panel prompts, skips overlapping training candidates and checks replacements while preserving all quotas. Check `preference_parent` in the build receipt. Publish a fresh version 3 release. The dev and locked panels retain their v2 identities.

Every 32-pair update includes ten ending, eight instruction, six structured chat, six Python and two retention pairs. The builder balances line-break contrasts on the training rows only, with 224 in each direction, while retaining early endings and repetitions. Python contrasts include incorrect function names and argument lists as well as incorrect computations under the correct signature. The builder checks positive and negative controls, exercises both Python branches in isolation and freezes the evaluation splits. See the [v2 audit and checks](../../configs/posttrain/PREFERENCE_V2_AUDIT.md).

Use [pref_targeted.json](../../configs/posttrain/pref_targeted.json) with a peak learning rate of 5 × 10⁻⁷. Use one H100 for 64 AdamW updates with the same selective BF16 Hopper kernels, FP32 masters and readout v2 as SFT. Each update accumulates 30 × 384 and 2 × 2,048 positions before dividing once by 32. Shortening a row fails if it would drop a scored label or a nonpadding target. The first update includes compilation. Updates 2–4 must process at least 8,000 positions/s together. The worker keeps these updates and saves steps 32 and 64. The preference phase cap is $10. Reconcile the two weight pairs, optimizer cursors, per-step telemetry, probe digests and `pref-1` milestones before accepting the result.

The [v2 audit](../../configs/posttrain/PREFERENCE_V2_AUDIT.md) defines the selection rule, which is unchanged for the v3 correction. For each ranking in `preference`, `preference_generation` grades a fresh answer to the identical prompt without showing alternatives. Success requires a content pass and a valid stop. Review paired changes by family and `ranking_wins_without_generation_pass`. The worker checks exclusions before training and scores the parent once during the paired evaluation. A ranking ceiling does not prevent generation gains.

Use the following commands from the repository root to train once and keep the development decision separate. Each comparison uses a distinct run name, the checkpoint and its SHA-256, and the original V5 path and SHA-256 as baseline. The default campaign also supports automatic development scoring at the final step. Do not combine that with a second evaluation of the same checkpoint.

```sh
export PYTHONPATH=src:.
.venv/bin/modal run -m tools.modal_build_posttrain --config configs/posttrain/data_pref.json --build-id pt_cd2_v5_pref_v3
.venv/bin/modal run -m tools.modal_posttrain --config configs/posttrain/campaign_pref.json --eval-after off
# Run once per candidate with the saved paths and digests.
.venv/bin/modal run -m tools.modal_posttrain --config configs/posttrain/campaign_pref.json \
  --stage eval --eval-stage pref --eval-panel dev --run-name "$EVAL_RUN" \
  --parent "$CANDIDATE" --parent-sha256 "$CANDIDATE_SHA" --baseline "$V5" --baseline-sha256 "$V5_SHA"
```

For dev runs, `dev_preference/` in the attempt contains `roster.jsonl`, `parent.jsonl` and, for comparisons, `candidate.jsonl`. These private exports include visible answers, content grades, stopping and both branch scores, including on baseline cache hits. For a single model the export uses the parent slot. For a matched audit, use the [local export and regrading tools](../../tools/preference_audit/README.md) with the installed `$preference-review` skill. Earlier Python-only scores and v1 replays remain separate historical measurements. For DPO, regenerate the reference cache from the frozen SFT parent. The resume boundary binds the ordered scores and counts, so a boundary written with the previous header-only identity requires restarting that preference stage.

| Start at repository root | What to reconcile |
|---|---|
| `src/aro/AGENTS.md`, `src/aro/POST_TRAINING.md`, `src/aro/SCALING.md` | Local precision, run controls, data firewall, objective, observability and promotion criteria. Check the current campaign and evidence before treating a design option as implemented |
| `configs/posttrain/{campaign,data,pref,eval}.json`, `src/aro/train/posttrain_config.py`, `tools/modal_posttrain.py` | Stage selection, `pref_method` to `pref_mode`, step count, batch pairs, slot width, budget, parent and overrides. Check build capacity separately from scheduled pairs. At the inspected revision, campaign stage is SFT, data requests zero pref pairs and pref.json specifies 2,048. Reading pref.json alone misidentifies the job |
| `tools/modal_build_posttrain.py`, `src/aro/data/posttrain_sources.py` and `posttrain_data.py` | Follow `adapt_pair`, local generation, `build_validated_preference_pair`, split exclusions, `pack_preference_pair` and `read_pref_batch`. Check actual scheduled mixture, final assistant masks, EOD boundaries and wrapped indices. `_read_pref_rows_checked` already shifts both masks with the labels |
| `src/aro/train/posttrain_worker.py` and `posttrain_runner.py` | Follow `_run_pref_stage` and `preference_log_probs`. SimPO training and calibration compute vocabulary scores only on marked tokens with full context. Check scores and gradients against dense readout. Start a new SimPO stage and recalibrate when switching readouts. DPO keeps dense chunks aligned with `_build_or_load_dpo_ref_cache`. Confirm reference identity at stage entry and resume, per-rank slicing and global denominator |
| `src/aro/train/posttrain_losses.py` | Inspect `PairLossConfig`, `PairScores`, `ReferencePairScores`, `pair_loss` and `LossTerms`. Defaults here use absolute SimPO γ=0.5, β=2 for SimPO and dpo-mean, 0.1 for dpo, and chosen anchor λ=0.1. Trace whether a requested override actually reaches construction |
| `src/aro/train/posttrain_eval.py` and `build_eval_panel_and_tasks` in the worker | `score_preference_case` compares mean log probabilities including the stop under a shared prompt. Ties fail. SimPO training uses that direction with γ in the margin. DPO training wins are reference-relative. Preference evaluation uses the stopping, formatting and contract cases in `posttrain_preferences.py`. SFT uses [paired ranking and capability tests](../../configs/posttrain/SFT_CAPABILITY_EVAL.md). Check the complete roster and grouping before interpreting deltas |
| `src/aro/train/posttrain_state.py` | Inspect `save_boundary`, `resume_boundary`, RNG, lineage, recovery forks and the distinction between inference and resume artifacts |
| `src/aro/train/posttrain_{rollouts,rewards}.py` and worker paths when relevant | Separate downstream RL from pref. Verify selected parent, private keys, behavior snapshot, group rewards, action mask, step budget and independent verifier |
| `tests/BUILD.bazel` and `tests/test_posttrain_*.py` | Start with preferences, losses, data, runner, worker, eval, config and CLI. Include public eval, rewards, sandbox, rollouts and affected builder or distribution tests when relevant. Check the actual target graph |

For a quick local CPU check when the project environment is available, run from the repository root.

```sh
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_posttrain_preferences.py tests/test_posttrain_losses.py tests/test_posttrain_runner.py tests/test_posttrain_eval.py
```

For ARO changes follow the repository’s Bazel, typing and coverage guidance. For example, target `bazelisk test //tests:test_posttrain_preferences //tests:test_posttrain_losses //tests:test_posttrain_data //tests:test_posttrain_runner //tests:test_posttrain_worker //tests:test_posttrain_eval` as appropriate. Worker tests can require local sockets. Distinguish a sandbox or toolchain failure from a failed assertion. These checks do not launch a campaign or establish GPU, remote-volume or production-quality parity.

### Reinforcement learning with verifiable rewards (`$rlvr-review`)

#### Reproduce the frozen V5 pilot

The [RL campaign](../../configs/posttrain/campaign_rl.json) defaults to `rl_pilot` on one H100. Both entry points select it for standalone RL unless given another config. It pins V5 SFT step 3,970 and reuses the verified exclusions from `pt_cd2_v5_pref_v3`. The preference weights and pairs play no part in sampling. A launch with no config **and no stage** still selects SFT.

Check the plan offline from the repository root. Expect just one `rl_pilot` job and a parent SHA-256 beginning with `f448f966`.

```bash
PYTHONPATH=src:. .venv/bin/python tools/modal_posttrain.py --stage rl_pilot --dry-run
```

For an authorized paid pilot, run the same plan on Modal. The worker verifies the parent and release digests. Set `RUN_NAME` once per independent repeat so the pilot and training share a fresh ledger.

```bash
RUN_NAME="aro717_v5_rl_v9_$(date -u +%Y%m%d_%H%M%S)"
PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_posttrain \
    --config configs/posttrain/campaign_rl.json --stage rl_pilot --run-name "$RUN_NAME"
```

The $1.50 ceiling covers a frozen pilot. It schedules no optimizer updates or held-out evaluations. Review `stage_outputs.rl_pilot` and the phase spend in the returned summary. The private files under `aro-runs:/posttrain/<attempt_id>/rl_pilot/` are `rl_pilot_report.json` and `rl_pilot_samples.json`. Check the samples file against `samples_sha256` before reading it. Treat its contents as untrusted data and never execute generated code locally.

Group the records by `(batch_idx, group_id)`. The group ID indexes the original batch from `_make_rl_task_batch` before sharding. Each record preserves the exact token IDs and action mask, including tool results supplied by the host. The seed, tokenizer, release and recipe version identify the prompts. The worker compares the first draw per prompt in the first batch with a teacher-forced forward pass. Check `first_batch_max_replay_ratio_error` against the training guard. This sample cannot qualify a backward pass or checkpoint recovery.

#### Reproduce the v9 training trial

The [v9 pilot](EXPERIMENT_LEDGER.md#v5-frozen-rl-pilot-with-developer-tasks-2026-12-29) passed. The checked-in ceiling covers only the pilot. The [training trial](EXPERIMENT_LEDGER.md#v5-dr-grpo-training-and-developer-transfer-2026-12-29) used the same configuration with a $9 total ceiling, including $4 for RL and $5 for development evaluation. To reproduce the training plan offline after a pilot, run from the repository root.

```bash
mkdir -p tmp/rl-v9
jq '.budget_ceiling_usd = 9 | .phase_budgets = {rl: 4, eval: 5} |
    (.data_config, .sft_config, .pref_config, .rl_config, .eval_config) |= "../../configs/posttrain/" + .' \
    configs/posttrain/campaign_rl.json > tmp/rl-v9/campaign.json
PYTHONPATH=src:. .venv/bin/python tools/modal_posttrain.py \
    --config tmp/rl-v9/campaign.json --stage rl --dry-run
```

Expect one `rl` job and one `eval` job with `eval_stage=rl` on the development panel. The live launcher also reads prior spend and resume state from the runs volume. For an authorized run use the same configuration with the Modal entry point.

```bash
PYTHONPATH=src:. .venv/bin/modal run -m tools.modal_posttrain \
    --config tmp/rl-v9/campaign.json --stage rl --run-name "${RUN_NAME:?use the pilot run name}" \
    --ledger-path "tmp/rl-v9/$RUN_NAME-ledger.json"
```

If training finished and evaluation was interrupted, keep the same name and configuration. Check `pending_eval` in `aro-runs:/posttrain/<run_name>/campaign_manifest.json` against the final checkpoint and baseline hashes. Reconcile any outstanding reservation with the app status and billing. Add `--dry-run` to the Modal command above to read the live state. In this situation expect only one development evaluation. The local offline command cannot see the saved stage.

Compare the final candidate against the exact V5 parent. CUDA evaluation uses the same probe qualification, strict FP32 masters, readout v2 and compiled CUDA Graph decoding as preference evaluation. The RL baseline cache has its own version. Check `rl/telemetry.jsonl` and the final boundary metadata against the counters and checkpoint hashes in the stage result. The paired reports, promotion decision and per-checkpoint numerical probes live under `eval_rl/`. The primary score averages math, basic Python, warehouse tools, Python tool use, grounding, broad chat and broad Python equally. A development gain still needs to pass the protected-domain and retention checks. This command leaves the locked panel untouched.

#### Interpret the evidence

For the [current recipe](../../configs/posttrain/rl.json), distinguish the pilot from a separately authorized training run.

| Quantity | Expected before interruption or skips |
|---|---|
| 512 prompts, 16 per collection, 4 draws per prompt | 32 collections, 64 trajectories per collection, 2,048 trajectories overall |
| Two global minibatches per collection | 64 update opportunities during training. Each minibatch has 8 groups on one rank. |
| 1,024 action budget and 32 global responses per minibatch | Fixed Dr. GRPO denominator 32,768 per full update, even if generation ends early |
| 8 pilot batches and minimum mixed fraction .25 | 128 pilot groups and 512 draws. At least 32 groups must contain both a correct and an incorrect answer. Collection must finish. |
| `kl_coeff = 0` | No reference penalty. The old-to-current diagnostic can still trigger a guard. |

Compare `mixed_outcomes` with `mixed` in each stratum. The former counts variation in task success. The latter includes differences solely from a requested math trace bonus. The gate uses the unrounded aggregate fraction of mixed outcomes. Python tools alone occupy 32 of the 128 groups, so passing cannot establish useful signal elsewhere. Inspect successes, invalid stops, truncations and representative failures in each domain.

The pilot and training call the same [task builder](train/posttrain_worker.py). RL recipe v9 generates training tasks inside the worker from deterministic seeds. No public benchmark questions or private developer transcripts enter the prompts. Each batch of 16 has the following composition.

| Prompts | Task | What to check |
|---:|---|---|
| 2 + 2 | Word problems and arithmetic | Use correctness for the pilot gate. A trace bonus alone can change the training advantage. |
| 4 | Python tool use | Both a verified tool result and a correct final answer are required. |
| 1 | Python programming | The first eight batches cover eight categories. The first 18 cover all 18 families. Require one Python block and passing hidden cases. |
| 1 | Chat | Short rewrites can include an earlier worked example with a different subject and owner. Only the new answer is scored. Report this as assisted practice. |
| 1 | Debugging | Slot 11 alternates an open-ended Python repair with a proposed regression test. The test must give the right result for a valid input on which the old code fails. |
| 1 | Revisions and planning | Slot 15 revises a prior change, resumes a failed sequence or compares passing builds after a correction. |
| 2 + 1 | Grounding | Slots 4 and 8 (zero-based) share a question. The second changes only the price record, often leaving either the project or the hub correct. Reject both if either is excluded. Slot 12 has its own price change or document order. The task wording varies while the JSON contract stays fixed. |
| 1 | Warehouse | At 2K, each eight-batch cycle contains five full quotes covering four through seven calls, one resumed quote and two next-call exercises. Check the first failing transition before attributing errors to arithmetic. |

Keep the warehouse results separate. `warehouse` requires the entire route. `warehouse_resume` supplies four calls and their results, then requires the model to obtain shipping and report the correct quote. `warehouse_next` scores one call after an offline warehouse observation. Check the exact action against the simulator state and reject reused call IDs. In both exercises, all supplied history must be outside the action mask. Only full quotes measure end-to-end success.

Against [v8](EXPERIMENT_LEDGER.md#v5-focused-rl-checks-2026-12-29), 112 of 128 pilot prompts are unchanged. Of those, 103 retain their one-rank sampling seed offsets and budgets. Check the offsets after sharding before comparing draws. Count the four draws for each prompt as one group, even when two prompts share a grounding scenario. More mixed outcomes indicate more opportunities for learning. Only evaluation of updated weights on independent tasks can establish transfer.

#### Developer exercises

The [generator](data/posttrain_developer.py) uses synthetic code, names and records. A local review of software conversations informed the kinds of problems to generate. Reproduction needs no conversation archive. Use only `task.prompt_turns` as model input. The draft, any worked example and the user's follow-up are all context. The RL worker scores only the final action. See [maintenance SFT](#reproduce-maintenance-sft) for the supervised labels.

* `developer_repair` requires a complete Python function. The existing isolated grader checks a visible failure and hidden cases that cover working behavior and boundaries.
* `review_reproduce`, `review_revision`, `review_checks` and `review_timing` include a worked example and two suggestions. The verifier checks the submitted result, including valid alternatives outside the suggestions. A successful test case must expose the defect. A release plan must respect dependencies, omit already-passed checks and finish the release. Independent checks may run in either order.
* The four layouts cross both suggestion orders for the worked example and the actual request. The 32-batch schedule uses all four for each review slot. Omit `layout` when inspecting the same problem without hints. Treat these as training diagnostics. Keep the held-out panels independent.

Try a plan with two valid orders locally. Compilation already passed and unit tests need to run again. Lint is independent.

```sh
PYTHONPATH=src .venv/bin/python - <<'PY'
from aro.data.posttrain_developer import make_developer_task, verify_developer_answer

task = make_developer_task(340, family="checks")
for turn in task.prompt_turns:
    print(turn.role, turn.content)
for plan in ["lint unit release", "unit lint release", "unit release lint"]:
    print(plan, verify_developer_answer(task, plan))
PY
```

Run `bazelisk test //tests:test_posttrain_developer //tests:test_posttrain_worker` for the executable checks. The local Python tests use repository fixtures. Model-written programs go through the production sandbox.

<details>
<summary>Replay the v9 developer checks on fresh examples</summary>

Use local copies of the campaign tokenizer and one checkpoint. Set `TOKENIZER`, `CHECKPOINT` and `SHA256` to their paths and the expected checkpoint digest. Run from the repo root for each model. These CPU diagnostics use new examples from the training generator and play no role in promotion.

* `reviews` runs locally. For each of 48 follow-ups it tests the model unaided, then with a worked example in both orders of the final suggestions. The request and draft pairs, including demonstrations, are distinct from training.
* For 16 Python repairs, replace the literal `reviews` argument with `repairs`. **This mode uses paid, network-isolated Modal CPU sandboxes** to check answers. Each request, draft and failing assertion together form a fresh problem. Some requests and drafts recur with a different assertion.

The seed offsets reproduce the replacements made before scoring. The digests pin all 144 review prompts and 16 repair prompts.

```bash
PYTHONPATH=src:. .venv/bin/python - "$TOKENIZER" "$CHECKPOINT" "$SHA256" reviews <<'PY'
import hashlib, json, sys
from dataclasses import replace
from pathlib import Path
import torch
from aro.data.chat_format import EOD_ID, IM_END_ID, render_generation_prefix
from aro.data.posttrain_developer import DEBUG_CYCLE, WORKFLOW_CYCLE, make_developer_task
from aro.data.scaling_corpus import load_verified_tokenizer, token_id_byte_table
from aro.train.posttrain_sandbox import ModalSandboxBackend, qualify_sandbox_backend
from aro.train.posttrain_worker import _rl_sampling_session, score_task_ids
from aro.train.public_eval import load_strict_fp32_master

torch.set_num_threads(10)
torch.set_num_interop_threads(1)
tokenizer, checkpoint, expected, mode = sys.argv[1:]
assert mode in {"reviews", "repairs"}
repairs = mode == "repairs"
budget = 256 if repairs else 64
tok = load_verified_tokenizer(Path(tokenizer),
    expected_sha256="0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849")
table = token_id_byte_table(tok)
offsets = {(7, 15): 1000, (9, 15): 2000, (11, 11): 1000, (22, 11): 1000}
tasks, prompts = [], []
for b in range(32):
    for slot, cycle in ((11, DEBUG_CYCLE), (15, WORKFLOW_CYCLE)):
        if (slot == 11 and b % 2 == 0) != repairs:
            continue
        seed = 6_200_000 + 16*b + slot + offsets.get((b, slot), 0)
        order = (b//8 + b%8//2) % 4
        for layout in ((None,) if repairs else (None, order, order ^ 1)):
            t = make_developer_task(seed, family=cycle[b%8], layout=layout)
            assert t.domain == ("code" if repairs else "chat") and t.max_new_tokens == budget
            tasks.append(t)
            prompts.append((EOD_ID, *render_generation_prefix(tok, t.prompt_turns)))

def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

assert digest(prompts) == {
    "reviews": "6b4bbec56280b92ce19a326bbcd3999a424d15096095ecec591e4c2e3bcf7ba3",
    "repairs": "af46733892ac70799708df6481a450005695b2c8726585149282473ac3724cbe",
}[mode]
assert len(expected) == 64
model, _ = load_strict_fp32_master(Path(checkpoint), expected, torch.device("cpu"))
model.cfg = replace(model.cfg, readout_gap_version=2)
indices = sorted(range(len(tasks)), key=lambda i: len(prompts[i]))
answers = [None] * len(tasks)
with torch.inference_mode(), _rl_sampling_session(model, None) as session:
    for start in range(0, len(tasks), 8):
        batch = indices[start:start+8]
        draws = session.sample_actions([prompts[i] for i in batch], max_new_tokens=budget,
            temperature=0., top_k=0, im_end_token_id=IM_END_ID, check_every=2)
        for i, ids in zip(batch, draws.action_ids, strict=True):
            answers[i] = ids
backend = ModalSandboxBackend() if repairs else None
if repairs:
    qualify_sandbox_backend(backend)
scores = [int(score_task_ids(t, ids, None, byte_table=table, sandbox_backend=backend)[0])
          for t, ids in zip(tasks, answers, strict=True)]
if repairs:
    print("Repairs out of 16", sum(scores))
else:
    solo, guided, reversed_order = (scores[i::3] for i in range(3))
    print("Solo, guided, reversed, both orders out of 48", sum(solo), sum(guided),
          sum(reversed_order), sum(a*b for a, b in zip(guided, reversed_order, strict=True)))
print("Action IDs SHA-256", digest(answers))
PY
```

</details>

#### Follow a trajectory

Trace verification through `src/aro/train/posttrain_rewards.py`, `posttrain_sandbox.py` and `posttrain_child.py`. Inspect `src/aro/train/distributed.py` for reduction semantics. At the inspected revision Dr. GRPO uses centered rewards and a denominator of response count times action budget. GRPO uses population standardization and per-response action means. The sum reducer divides by the global count including constant groups. Check full-group advantages before slicing microbatches. Distinguish the logged sampled old-to-current divergence from the optional exact current-to-reference KL.

1. Under `src/aro/train/`, start in `posttrain_worker.py` at `_make_rl_task_batch`, `_collect_rl_batch` and `_collect_rl_pair`. Check the global task index, exclusions, group uniqueness within a collection and the assignment from `posttrain_rollouts.shard_global_minibatches`. Include the batch index when aggregating pilot group IDs across collections.
2. Follow `src/aro/inference.py` sampling through `posttrain_rollouts.collect`. For a tool trajectory, verify each model span and host append. Confirm that verification futures rejoin the original task and sample. Check deadline cancellation before calling the result complete.
3. In `score_task_ids`, vary the stop reason while holding content fixed. This path requires `im_end`. Exercise math format and think requirements, grounding evidence, Python tool completion, warehouse transitions, code fence ambiguity and sandbox infrastructure errors. Compare the corresponding evaluation wrapper independently. Public protocols may legitimately differ.
4. Inspect `RolloutTrajectory` then `_pack_trajectories`. Assert that original IDs, flags and behavior scores have equal length before any broadcasting. Verify that targets, flags and scores all use the same one-token offset. Compare selected scores from `src/aro/models/aro_lm.py` with a full forward and a direct gather.
5. Follow `posttrain_runner.train_online`. Test corrupting **only the second** minibatch's version or old scores. The pair validation should catch incompatible data before the first update. Separately test the divergence guard on the second minibatch after the first step. The two checks answer different questions.
6. In `posttrain_losses.py` check the actual `PolicyLossConfig` built by the worker. A supported loss mode in a helper need not be selectable through the launcher. Probe fixed-budget versus per-response weighting, a zero-signal rank and positive reference KL. Inspect `step_update` and the custom sum reducer before applying any framework-specific scaling advice.
7. Follow boundary publication and restoration in `posttrain_state.py`. Compare rollback, skipped-step counters, guard history, learning-rate scale, pointer resolution across attempts and the stage-entry reference when resuming from a later actor. Reconcile charged time across failed attempts.
8. Trace evaluation from `build_eval_panel_and_tasks` through `_merge_sharded_eval_reports`, `posttrain_eval.promotion_report` and the launcher. Compare the public path in `posttrain_public_eval.py` and `tools/modal_posttrain_public_eval.py`. Verify cache identity, expected panel membership, grouped pairing, baseline identity, transcripts and gate reasons.

#### Local verification

From the repo root with the project environment installed, these are useful starting points. Select the affected tests and inspect any external dependencies before extending the run.

```bash
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_posttrain_losses.py tests/test_posttrain_rollouts.py tests/test_posttrain_runner.py
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_posttrain_rewards.py tests/test_posttrain_sandbox.py tests/test_posttrain_data.py
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_posttrain_eval.py tests/test_posttrain_public_eval.py
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_posttrain_config.py tests/test_posttrain_cli.py tests/test_posttrain_worker.py
```

Worker tests include local socket-based distributed checks. A socket permission error before the first collective leaves this behavior untested. Check `tests/BUILD.bazel` for the corresponding Bazel targets and dependency declarations when changing tests. Local CPU results do not validate the production GPU image, real isolation backend, actual campaign artifacts or locked panel.
