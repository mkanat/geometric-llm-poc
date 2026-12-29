# Post-training ARO 717M c8

**Start with Standard at 2K.** Use the 7B checkpoint to qualify the infrastructure while pretraining runs. Restart SFT from the cooled 21B weights. If 8K is a release requirement, take the Max branch **before SFT**, retaining the unextended checkpoint as a control. Promote the best passing stage, even if that is SFT.

**CD2 v10 SFT is complete.** The [matched v10 development comparison](../../configs/posttrain/SFT_V10.md#development-decision) improved the primary score from 89.32% to 93.23%. V10 missed the chat gate by producing one bullet on every two-bullet status request. It also regressed on broad code. The [preference configuration](../../configs/posttrain/campaign_pref.json) still names v5. Neither checkpoint has public release approval.

The original implementation plan below was written against `92be322`. Its commands are proposed interfaces and its prices are estimates.

For the implemented pipeline, see the [v7 audit and v8 SFT candidate](../../configs/posttrain/SFT_V7_CORPUS_AUDIT.md) and [ARO review walkthroughs](#9-aro-review-walkthroughs).

## 1. Spend and expected return

| Preset | Lite | Standard | Max |
|---|---:|---:|---:|
| GPU request | H100! | H100:4 | H100:8 |
| Context, total tokens including answers | 2,048 | 2,048 | 8,192 |
| Extra pretraining tokens | 0 | 0 | 524,288,000 |
| SFT packed positions | 16,777,216 | 67,108,864 | 100,663,296 |
| SFT updates at 65,536 positions | 256 | 1,024 | 1,536 |
| SimPO pairs / updates at 32 pairs | 2,048 / 64 | 8,192 / 256 | 12,288 / 384 |
| Preference positions including both prompts | 4,194,304 | 16,777,216 | 25,165,824 |
| RL prompts × samples | 512 × 4 | 4,096 × 4 | 6,144 × 4 |
| Trajectories / rollout batches / planned updates | 2,048 / 32 / 64 | 16,384 / 256 / 512 | 24,576 / 384 / 768 |
| Mean generated tokens assumed / trajectory | 256 | 320 | 384 |
| Extension, wall hours / USD | — | — | 1.52 / $55.92 |
| SFT, wall hours / USD | 1.55 / $7.16 | 1.55 / $28.63 | 1.57 / $57.71 |
| SimPO, wall hours / USD | 0.49 / $2.24 | 0.49 / $8.95 | 0.36 / $13.42 |
| RL including verification wait and updates | 0.52 / $2.40 | 1.52 / $27.96 | 2.05 / $75.49 |
| Calibration, compilation, saves and eval allowance | 1.25 / $5.76 | 0.63 / $11.52 | 0.63 / $23.04 |
| CPU build hours / all extra CPU and sandbox USD | 0.50 / $1.50 | 1.00 / $4 | 1.50 / $7 |
| **Serial hours / expected compute** | **4.31 / $19.05** | **5.18 / $81.06** | **7.62 / $232.58** |
| **With 20% reserve / ceiling** | **$22.86 / $25** | **$97.27 / $100** | **$279.10 / $300** |

**How to read the table.** Lite targets reliable turn boundaries, basic answer formats and single calls. Its RL allocation tests whether groups have learning signal. Standard buys 4× the SFT and 8× the trajectories for broader instruction adherence, code, math and short tool chains. Max buys native long training, delayed tool dependencies and longer self-checks. The largest broad gain should come from SFT. SimPO should target preference accuracy and unnecessary verbosity. RL should improve verified pass@1 where some initial samples already succeed. Quantify deltas against each parent using §6. A forecast of benchmark points would require a measured pilot.

**Cost model.** [Modal rates](https://modal.com/pricing) give $4.2912/H100-hour, or $4.607712 with 4 physical cores and 16 GiB requested per GPU as in [the launcher](../../tools/modal_train_sota.py). Multiply GPU count by that rate and by wall hours. Allow separately for CPU building and per-candidate sandbox billing. Excludes queueing, ongoing storage, egress, optional sweeps and previous pretraining. Record actual hardware, runtime, CPU/memory use, storage and billing. [GPU requests](https://modal.com/docs/guide/gpu) can be pinned for comparisons.

- Local `tmp/aro717_v5_c8_7b_final_result.json` measured 328,964 tokens/s aggregate on eight H100s at 2K, fast Hopper, safe FP8, FP32 master. **All post-training rates below are assumptions**, effective per GPU after scaling losses. Use 12,000 positions/s for continuing the parent at 8K, 3,000 for strict short SFT, 800 for long SFT, 2,400 for preferences. Max allocates 1/8 of SFT positions above 2K. Divide positions in each bucket by its rate and GPU count. Each pair uses a 2,048-position slot with two complete EOD-separated branches and masked slack.
- RL uses **sampled action tokens/s across collection, verification and updates**, including prompts, failures, host turns, idle ranks and replay. Count all sampled actions up to first stop, even wrong ones. Assume 280 / 240 / 160 per GPU. Time = trajectories × mean generated length ÷ aggregate rate. At half the assumed RL rate Standard goes to $109 before reserve. At 6k instead of 12k, the extension alone costs $112. Never price decode at the pretrain token rate.
- First measure 20 warmed steps per occupied length, peak memory, prefill vs decode, at least eight complete rollout batches and a timed eval slice. Charge pilots to the allowance and count accepted training work once. Project with measured slow-bucket times and observed completion lengths. Reprice after each segment using [`check_cost_admission`](train/scaling_runner.py), `spent + running + 1.20 × remaining ≤ cap`. Reserve evaluation and checkpoint time first. Bound segment deadlines and in-flight sandboxes, stop at a committed boundary before exhaustion. Show an affordable smaller plan if admission fails. Never silently drop a domain or claim a completed tier.

The proposed CLI builds a manifest and previews the GPU plan using the frozen parent path and digest.

```bash
uv run modal run tools/modal_build_posttrain.py --tier standard --build-id pt01
uv run modal run tools/modal_posttrain.py --tier standard --build-id pt01 \
  --parent "$PARENT_STEP" --parent-sha256 "$PARENT_SHA256" --budget-usd 100 --dry-run
```

Use `--stage calibrate|sft|pref|rl|eval|all`, `--gpu`, `--long-extension off|run|reuse`, `--extension-resume`, `--sft-tokens`, `--sft-steps`, `--pref simpo|dpo|dpo-mean|off`, `--pref-pairs`, `--pref-steps`, `--rl-prompts`, `--rl-steps`, `--group-size`, `--rollouts`, `--max-new-tokens`, `--kl`, `--seed`, `--resume`, `--eval-panel dev|locked`. Overrides replace preset values. Resolve exact counts, reject inconsistent totals or indivisible batches, print the resolved plan, costs and hashes before allocating GPUs. Dry runs stay local. One RL step denotes one optimizer minibatch, two per rollout batch. For example, 2,048 prompts at G=4 give 8,192 rollouts and 256 scheduled steps. At the Standard rate that saves about $14. The budget includes any build receipt. `reuse` requires a verified 8K parent and removes the extension charge.

## 2. Checkpoint, geometry and loss contract

1. Validate the v5 release, tokenizer, control IDs, checkpoint SHA, corpus lineage, c8 config and 717,923,913 parameters. [`717m_21b`](train/sota_717m.py) defaults to **c6**, so always resolve `arch="c8"`. Primary training ends at 20,971,520,000 targets. For `run`, use `make_717m_phase_spec(phase="long_extension", ...)` directly with the completed **extension resume** file, preserved optimizer, effective batch, precision, LR and cooldown, resetting only the phase data cursor. Verify both block hashes and `COMPLETE.json`. At 131,072 global tokens this is step 160,000 → 164,000, 8,000 reader updates, 2 × 262,144,000 targets, LR held at 0.1 × parent peak. Use the existing segment runner. Avoid re-running extension via `--skip-main`, which only skips main. Compare base and extended models on identical short and long probes. Mark extrapolation separately.
2. Start each post-training stage from its accepted parent's inference weights using [`load_strict_fp32_master`](train/public_eval.py). Reset optimizer at stage changes. Within-stage resume restores it. Keep the validated maximum length. Budget the full transcript, next host messages and final answer. Never use rolling generation for a grounded trace.
3. [`chat_format.py`](data/chat_format.py) maps EOD to **ID 0, `<|endoftext|>`**. Render through `ChatConversation`, `ChatTurn` and `render_conversation`. Record assistant spans while rendering. Start immediately after the exact `render_generation_prefix` header and include generated think/call delimiters, text, JSON and **`<|im_end|>` (2)**. The current `assistant_payload_mask` omits all controls. Keep it and the global control mask unchanged for evaluation. Mask all headers, separators, system/user content, tools, host responses, packer EOD and padding. Retain an erroneously sampled EOD as a failed RL action. SFT scores all assistant spans, preferences the full candidate assistant response, RL only sampled actions.
4. For SFT and preferences, pack complete records into `[0, body₁, 0, body₂, 0, …, PAD]` of length L+1. Feed `x=ids[:-1]`, `y=ids[1:]`, `m=action_mask[1:]`. [`document_starts`](geometry.py) resets on EOD and its successor. Keep each multi-document problem inside **one** user message with ordinary source labels. EOD between evidence documents would erase the evidence. Route overlength records to larger buckets or reject whole examples. Never split a pair, response or think block across rows.
5. [`lm_log_probs`](models/aro_lm.py) is decorated with `@torch.no_grad()`. There is no `forward_log_probs` method. Use `ℓ = -model.forward_token_nll(x,y)` for differentiable target scores and `lm_log_probs(model,x).gather(-1,y[...,None])` as the frozen oracle. Compare gradients to gathered `model.forward(x)`. `forward_loss` already averages, so cannot apply these masks. For memory efficiency select predictor points **after** the full document-aware backbone, chunk selected rows, and checkpoint the readout chunks in backward. Preserve all 49,152 vocabulary rows in every normalization. On a tiny two-layer FP64 c8 CPU check, chunked target scores agreed with the oracle within 3.6e−15 and gradients within 1.7e−15 of gathered forward. Reuse `alg_gap_log_probs`. No vocabulary softmax, log of underflowed weights or wrapper dispatch through the generic logits fallback.
6. Use `CoalescedGradAllReducer.allreduce_sum_`. Backpropagate each local numerator divided by the **global** denominator across ranks and accumulation microbatches. Sum gradients once, then clip and step. Never average local masked means. Include zero contributions on empty ranks. Skip the update collectively when it has no signal.

## 3. SFT and preferences

**SFT.** The [v5 mix](data/v5_recipe.py) already exposes the wire protocol, but main assigns just 4,800 ppm to Magpie and 100 ppm to local loops. Shift training toward answering, choosing when to reason and closing the loop. Minimize `−Σ mℓ / Σ m`. Budget by packed positions, plan the following proportions by **scored assistant tokens**, report both plus padding, unique parents and achieved shares. Keep packing utilization ≥90% and shares within two percentage points or rebuild.

| Share | Source and acceptance rule |
|---:|---|
| 25% general chat | [SmolTalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) Magpie, everyday, persona IF through `adapt_smoltalk2_row(forbid_think=True)`. Include short answers, clarification and later user corrections. |
| 15% explicit reasoning | Same pinned system and multiturn think splits plus Mid OpenThoughts3 via `adapt_openthoughts_row`. Require complete traces and answers. Pair direct and check-your-work instructions on disjoint problems. |
| 15% math | [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2), `train_1M` problem → generated_solution. Verify extracted final against original ground truth. Quarantine majority-vote-only augmented labels from RL. Add generated exact arithmetic and algebra with independent answer keys. |
| 20% code | [Magicoder OSS](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) problem → solution, bucket by verified output language. [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) input → output, validated Python subset. Cap Python at 40% of code, cover JS/TS, Java, C++, Go, Rust and SQL via checked local templates where needed. Include repair, explanation and infill-as-chat. Track native FIM separately. |
| 15% tools | ≥75% closed loops using SmolTalk2 Hermes/Smolagents, [local fixtures](data/local_tool_fixtures.py) and new simulators. Balance the remainder across no-call, clarification and [Synth-APIGen](https://huggingface.co/datasets/argilla/Synth-APIGen-v0.1) via `adapt_synth_apigen_row` with `call_only=True`. |
| 10% grounded | Use the §4 generator with verified evidence IDs, changed-fact twins and missing evidence. In Max, spread long slots across this domain, tools, code and checked reasoning. |

Build once on CPU. Use pinned v5 revisions and split routing. Lock new HF repositories to reviewed 40-hex revisions, configs, columns, shard hashes, terms and attribution before fetching. Check upstream subset conditions, especially synthetic and code sources. Stream Parquet without remote code. Reconstruct conversations from rows because packed pretraining binaries lack role masks. Reuse `BenchmarkFirewall`, full-parent, group and rendered digests, plus normalized prompt/code near-duplicate checks across all stages and both pair sides. Block v5 held-out routes including overflow, frozen eval prompts, solutions and tests. Split by problem, repository, template family and simulator world **before** rendering variants. Record known pretraining overlap and unknown provenance separately. Staging may be removed after v5 certification.

Use deterministic length buckets 512/1,024/2,048 and optionally 4,096/8,192. Store little-endian uint16 IDs, bit masks, offsets, domain, pair/branch ID and hashes. Mount `aro-data` read-only at `/data` and `aro-runs` read-write at `/runs`. Publish immutable builds under `/runs/posttrain/data/<build-id>`, separate from attempt directories. Commit, reload in a fresh reader, verify counts, bytes, splits, masks and digests, then publish `COMPLETE.json` last. Keep private reward keys out of prompts. Follow [Modal volume semantics](https://modal.com/docs/guide/volumes).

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
- Pre-register the primary gain for each stage. Use strict instruction adherence for SFT, held-out pair accuracy for SimPO and macro verified pass@1 for RL. Require long extension to improve long grounding without short regression. Require a positive paired 95% lower bound on the primary gain for a confirmed claim. Protect against >1 percentage point public macro loss, >2 points loss on any protected domain or >2% raw BPB rise versus parent and track cumulative loss versus base. Inconclusive screens do not justify a quality claim. Compare to size-matched external models on identical problems, native templates and matched output budgets before claiming rank.

## 7. Implementation map

Paths are relative to this file except `tools/` and `tests/`, which are repo-root paths. **Edit** marks existing files. All other rows describe additions. Use typed dataclasses for artifacts and functions for losses and deterministic environments.

| File | Responsibility and principal API |
|---|---|
| **Edit** `data/chat_format.py` | Share the existing rendering loop with `render_training_record(tok, conv) -> TrainingRecord` containing the original record and assistant spans. Add `render_tool_continuation(tok, turn) -> tuple[int,...]`. Strict generated-call parsing rejects duplicate keys, extra envelope fields and trailing IDs without changing existing callers' default behavior. |
| `data/posttrain_sources.py` | `SourceSpec`, `adapt_math(row)`, `adapt_code(row)`, `adapt_pair(row) -> PreferencePair \| None`, revision lock and quarantine counts. Reuse v5 adapters. |
| `data/posttrain_tasks.py` | `Task`, `make_grounded(seed, tok, budget)`, `make_math(seed, level)`, `make_code(seed, language)`, `make_tool_world(seed, turns)`, `advance(world, calls)`. Expose public prompt and private keys separately. |
| `data/posttrain_data.py` | `build_shards(rows, recipe, tok)`, `verify_build(path)`, `read_batch(plan, step, rank)`. Dedup, quotas, atomic records, branch offsets, bit masks, stable sharding and resumable cursor. |
| **Edit** `models/aro_lm.py` | `forward_action_log_probs(ids, targets, positions, *, chunk_size) -> Tensor`. Selected rows of the same gap readout with bounded backward memory. Keep `forward_token_nll` as the initial implementation and oracle. |
| **Edit** `inference.py` | `prefill_points` tiled path, `fork_state(state, repeats)`, `DecodeWorkspace.bind(session)`, `sample_actions(prompt_ids, *, limits, seeds) -> ActionBatch` with IDs, log-probs, lengths and stop reasons. Keep generic inference independent of chat. |
| `train/posttrain_config.py` | `PostTrainSpec`, `resolve_plan(tier, overrides)`, `estimate(plan, rates)`, `admit(plan, ledger)`. Resolve extension via `sota_717m`, reuse `scaling_runner.check_cost_admission`. |
| `train/posttrain_losses.py` | `masked_nll(lp, mask)`, `pair_loss(scores, ref, cfg)`, `advantages(reward, group_ids)`, `policy_loss(lp, old, adv, mask, kl, cfg)`. Return numerator and count for global normalization. |
| `train/posttrain_rewards.py` | `verify_math`, `verify_tool_turn`, `verify_grounded`, `compare_cases` return typed outcome and failure reason. Bounded exact grammar and type-preserving JSON comparisons. |
| `train/posttrain_rollouts.py` | `collect(session, groups, env, verifier) -> RolloutBatch`. Manage prompt bins, barriers, raw transcript, action masks, policy version and immutable group/reward records. |
| `train/posttrain_eval.py` | `evaluate_stage(model, panel, verifier)`, `paired_delta(parent, child)`, `promotion_report(...)`. Reuse public scoring and shared environment. |
| `train/posttrain_state.py` | `save_boundary`, `resume_boundary`, `record_interval`, `measure_probes`. Reuse atomic writers, `save_model_checkpoint`, `measure_embedding_geometry` and `measure_sim_invariance_breakdown`. |
| `train/posttrain_runner.py` | `run_stage(spec, ctx, verifier)`, `step_update(...)`, `train_online(...)`. Share optimizer, WSD, gradient reduction, guards and checkpoint hooks. Separate from the pretraining reader and unmasked graph. |
| **Edit** `train/modal_train.py`, `train/distributed_worker.py` | Factor the existing torchrun launcher and process-group lifecycle into reusable functions. Select only fixed internal worker modules. Preserve the pretrain command. Include new compiled sources, precision and bucket in post-training cache identity. |
| `train/posttrain_worker.py` | `main()` for torchrun, typed plan load, rank initialization, sandbox broker client and rank-zero result. |
| `tools/modal_build_posttrain.py` | CPU-only pinned data image, streaming HF loader, manifest publication and independent readback. |
| `tools/posttrain_sandbox.py`, `tools/posttrain_child.py` | `verify_batch(jobs)` on a bounded broker with fresh sandboxes. Standalone child implements limits and per-language invocation. Only this small runner enters the sandbox image. |
| `tools/modal_posttrain.py` | Local CLI, dry run, protected extension branch, calibration, stage chaining, budget ledger, evaluation, broker lifecycle and durable volume commits. |

**CUDA SFT runtime.** Use the shared Hopper scope for calibration and training. With FP8 disabled, the compiled backbone still uses selective BF16, fused algebraic attention and fused geometry. Keep master weights, AdamW state and gradient reduction in FP32 with TF32 disabled. Score the assistant mask using `forward_action_log_probs` and readout v2. The regular local budget is 16,384 positions for lengths through 2,048 and 8,192 for longer rows. A 32-row, 2,048-token update on four H100s uses eight rows per rank in one pass. Run strict reference diagnostics outside the mixed arithmetic scope. Budget from measured per-device rates and end-to-end cost, including checkpoint work. See the [v10 continuation](../../configs/posttrain/SFT_V10.md).

**Rollout runtime.** Use single-node torchrun with NCCL on 4/8 GPUs and Gloo in CPU tests. Replicate FP32 weights, broadcast parameters and buffers, shard whole groups by estimated work, seed by run/iteration/prompt/sample and coordinate verification via a bounded local socket to the Modal parent. No user code in worker processes. Each rank collects, waits for rewards, then replays both minibatches in lockstep with global gradient sums. Start at 1,024–2,048 positions per short training microbatch, one sequence on long buckets with activation checkpointing. Use strict eager tiled attention for long gradients until parity and memory are proven. Cache qualified compiled kernels on `/runs`.

**Persistence.** Follow [SCALING §5](SCALING.md). Rank zero atomically commits an immutable attempt with telemetry, checkpoint, input hashes, reference identity, policy version, optimizer, schedule, per-rank RNG, sampler cursor, consumed vs scored counts and spend. Commit at least every 10 minutes at update boundaries, for RL after complete rollout batches. Replay incomplete work from the last boundary, never mix policy versions. Record interval and cumulative counters, pre/post clip norms, relative updates, loss-gradient cosines, geometry, calibration, exact scored bytes and probe applicability. Preserve failed receipts. Verify resumed vs uninterrupted, probes on vs off. Use ephemeral `modal run`, retries 0, minimum 0, scaledown 2s, one GPU container per job with bounded segments. Reconcile billing and verify job containers exited without disturbing pretraining.

**Bazel edits.** Add matching targets to `data/BUILD.bazel`, `train/BUILD.bazel`, `tools/BUILD.bazel` and `tests/BUILD.bazel`. One alphabetized rule per file, direct deps only, `imports = ["../.."]` under data/train, narrow visibility to train, tools and tests where imported. Expose only the required launcher, config, builder, worker and worker-bootstrap targets. Use `py_library` for importable launchers and the child source as sandbox image data. Include dynamic worker modules with marked runtime deps. Keep HF-only dependencies in the pinned CPU image behind typed loaders. Stage public task rows there too. Use `# keep` for runtime-only deps and update existing test deps for new imports. Existing `BUILD.bazel` and `models/BUILD.bazel` need no new deps for the inference and model edits using their current imports. Include every target in its package's `pyright_test`, use `size = "small"` on `py_test` and end each BUILD file with `check_build_file()`.

## 8. Build and verify in order

| Phase | Test files under `tests/` and acceptance |
|---|---|
| 1. Freeze contracts, budgets and eval before 21B | New `test_posttrain_config.py` covers preset arithmetic, invalid combinations, parent phase, cost rejection and override invariance. New `test_posttrain_eval.py` covers exact denominators, matched subsets, bootstrap pairing, contamination and promotion decisions. |
| 2. Build a tiny release and implement masked SFT | New `test_posttrain_data.py` covers all adapters, prefix bytes, forced headers, controls, literal injection, overlength, holdouts, corrupt masks, partial publications and deterministic rebuild. New `test_posttrain_losses.py` compares FP64 losses and gradients against gathered full forwards, including tiny chunks, ties, zeros and uneven masks. Extend `test_packed_eod.py` with perturbed-prefix suffix loss and gradient parity. |
| 3. Train, resume and compare preferences | New `test_posttrain_runner.py` covers tiny overfit, optimizer groups, restart identity, telemetry failure and stale reference cache. Extend loss tests with pair swap, identical pair, anchor, normalized vs summed DPO. Extend `test_distributed.py` and `test_modal_train.py` with two-rank Gloo vs single-rank updates, empty ranks, worker dispatch and cleanup. |
| 4. Validate environments and rollout speed | New `test_posttrain_rewards.py` covers adversarial math, exact types, duplicate/trailing JSON, mismatched IDs, world swaps, missing evidence and delayed recovery. New `test_posttrain_sandbox.py` uses fake clients and benign child fixtures for limits, overflow, timeout, cleanup and bad receipts. Test actual network denial, runaway jobs and isolation only inside disposable sandboxes. Extend `test_inference_stage_b2.py` with tiles, EOD left-fill, branch independence, mixed stops and stale graph/session rejection. |
| 5. Integrate RL, then calibrate on 7B | New `test_posttrain_rollouts.py` checks raw tool append parity, stop slicing, stable sharding and replay ratios. Extend loss tests with both clipping signs, zero variance, exact KL and fixed-H length scaling. New `test_posttrain_cli.py` checks dry-run, volume roles, admission, fail/restart and stage handoff with fake calls. Run a tiny end-to-end CPU chain, then a separately budgeted H100 smoke and 4/8-rank parity check before scaling. |
| 6. Run the accepted plan on 21B | Verify the parent again. Measure extension if selected. Train and gate each stage, publish the best passing checkpoint, tokenizer, generation defaults, metrics, lineage and spend. Update [the experiment ledger](EXPERIMENT_LEDGER.md) after each completed experiment. |

At each merge check both aggregate and per-module branch-inclusive coverage ≥97% using the coverage JSON report. Keep the existing exclusions unchanged.

```bash
uv run ruff check src/aro tests tools/modal_build_posttrain.py tools/modal_posttrain.py tools/posttrain_{child,sandbox}.py
uv run basedpyright
uv run pytest --cov=aro --cov-branch --cov-report=term-missing --cov-report=json:tmp/posttrain-coverage.json --cov-fail-under=97
bazelisk test //src/aro/... //tests:all //tools:pyright_test
bazelisk coverage --combined_report=lcov //...
```

Require exact EOD isolation, FP64 parity ≤1e−12, strict FP32 probability/log-probability errors ≤2e−5/1e−4, five-transform Sim(N) error ≤1e−4 and unchanged training trajectories under telemetry. Confirm actual peak VRAM, graph stability, old-policy replay and cost on trained weights at each supported length. Keep failed optimizations off the release path.

## 9. ARO review walkthroughs

The [post-training skills](https://github.com/mkanat/post-training-skills) provide general checks. Install them once per user from any directory with the following command.

```sh
npx skills add mkanat/post-training-skills --global --agent codex --skill sft-review preference-review rlvr-review
```

Use the walkthrough for the stage under review alongside the corresponding skill. Paths start at the repository root. Check the actual worker payload and artifacts before applying a historical default or interpreting an older result.

### Supervised fine-tuning (`$sft-review`)

For the CD2 v9 candidate, follow the [SFT plan](../../configs/posttrain/SFT_PLAN.md)
and [coordinator procedure](../../configs/posttrain/SFT_V9_REVIEW.md).
Give blind readers only the [individual instructions](../../configs/posttrain/SFT_V9_REVIEWER.md),
the [evidence checks](../../configs/posttrain/SFT_V9_REVIEWER_CHECKS.md),
the assigned skill revision and their private forms. The [candidate history](../../configs/posttrain/SFT_V9_CORPUS_AUDIT.md)
and [bounded diagnostic](../../configs/posttrain/SFT_V9_DIAGNOSIS.md)
contain outcomes and stay with the coordinator. Both attempts at reviewer
qualification stopped. The [residual decision](../../configs/posttrain/SFT_V9_RESIDUAL.md)
continues to govern the strict review. The separate [private comparison](../../configs/posttrain/SFT_V9_TRIAL.md)
uses the original gross limits for one repaired candidate. See the
[realized schedule and results](../../configs/posttrain/SFT_V9_TRIAL_RESULTS.md).
This exception provides no publication authority.

Use the [v7 findings and v8 checks](../../configs/posttrain/SFT_V7_CORPUS_AUDIT.md) for the current recipe. The data builder and trainer default to [data_v8.json](../../configs/posttrain/data_v8.json) and [campaign_v8.json](../../configs/posttrain/campaign_v8.json). Preserve earlier releases. Review the final candidate before calibration. The [v5 audit](../../configs/posttrain/SFT_V5_CORPUS_AUDIT.md) explains which B01 capability results overlap with historical training data.

Paths below are relative to the repository root. They are starting points for the ARO pipeline. Verify against the revision under review. The historical reports illustrate diagnostic methods and do not establish current defects.

1. **Resolve the experiment.** Read applicable instructions, including `src/aro/AGENTS.md` for ARO work. Compare `configs/posttrain/` with `src/aro/train/posttrain_config.py`, the launch payload and `_run_sft_stage` in `src/aro/train/posttrain_worker.py`. Trace parent, manifest, tokenizer, world size, step plan, long-bucket share, fixture wrapping, segment limits and resume state.
2. **Follow one action.** Inspect `tools/modal_build_posttrain.py`, `src/aro/data/posttrain_sources.py`, `posttrain_tasks.py` and `chat_format.py`. Compare `render_training_record` and `render_generation_prefix` with context added by the caller. Include a tool observation and final answer. Verify exactly which control tokens are generated.
3. **Reconcile counts.** In `src/aro/data/posttrain_data.py`, follow `build_shards`, serialized storage, `read_batch`, `plan_bucket_schedule` and `scheduled_prefix_stats`. A length L window stores L+1 IDs. The target mask follows the one-token shift. Trace EOD isolation into the model. Distinguish all packed targets, scheduled prefix, consumed positions and successfully stepped scored targets.
4. **Check the update.** Follow `run_stage` in `src/aro/train/posttrain_runner.py` into `forward_action_log_probs`, `masked_nll` in `posttrain_losses.py` and `step_update`. The SFT path expects selected log probabilities. The reducer sums gradients and divides by the global count before clipping. Applying another world-size correction here would change the update. Verify the active implementation.
5. **Check outcomes.** Compare development tasks in `src/aro/train/posttrain_eval.py` with `posttrain_public_eval.py`, the parser and `posttrain_sandbox.py`. Check prediction IDs, scorer version, visible output, stop and release gate. Inspect relevant `tests/test_posttrain_*.py` and their Bazel targets, including worker and public evaluation tests.
6. **Select regression checks.** For example, for a scoring-only change start with `bazelisk test //tests:test_posttrain_public_eval`. For target accounting include data, losses, runner and worker targets. Check current target names and follow applicable repository validation instructions. A local fixture cannot certify a production GPU path.

#### Three historical examples worth replaying

- [SFT diagnosis](../../configs/posttrain/SFT_DIAGNOSIS.md) describes a missing EOD in development prompts. Compare parent and candidate under the corrected context. This defect alone could not explain a regression on a separate public path.
- [v4 failure analysis](../../configs/posttrain/SFT_V4_FAILURE_REPORT.md) reports 128 correct tool calls across 32 warehouse cases. Correct intermediate actions did not guarantee correct arithmetic in the final answer. Score the stages independently before changing tool supervision.
- [v5 failure analysis](../../configs/posttrain/SFT_V5_FAILURE_REPORT.md) reports 100,663,296 requested, 100,675,063 scheduled and 100,701,602 packed scored tokens. It also records a loose IFEval comparison of 235 versus 224 passes that became 215 versus 224 under common scoring. Inspect both exposure and scorer identity before attributing a delta to model quality.

### Preference training (`$preference-review`)

The default `campaign_v8.json` selects SFT with zero preference pairs. For the v5 SimPO follow-up, use [campaign_pref.json](../../configs/posttrain/campaign_pref.json). Preview it locally with

```sh
PYTHONPATH=src:. .venv/bin/python tools/modal_posttrain.py --config configs/posttrain/campaign_pref.json --dry-run
```

The production CPU builder takes `--config configs/posttrain/data_pref.json --build-id pt_cd2_v5_pref_v2`. It needs the pinned sources, v5 firewall, public evaluation cache and the unmodified `posttrain/data/pt_cd2_v5` SFT release under the output root. The config pins that manifest separately from the parent checkpoint. The builder scans complete user turns, including those inside multi-turn chats. It blocks matching panel prompts, skips overlapping training candidates and checks replacements while preserving all quotas. Check `preference_parent` in the build receipt. Publish a fresh version 2 release.

Every 32-pair update includes ten ending, eight instruction, six structured chat, six Python and two retention pairs. Ending contrasts include both omissions and repetitions. Python contrasts include incorrect function names and argument lists as well as incorrect computations under the correct signature. The builder checks positive and negative controls, exercises both Python branches in isolation and freezes the evaluation splits. See the [v2 audit and checks](../../configs/posttrain/PREFERENCE_V2_AUDIT.md).

The worker records the pinned v5 SFT parent's 128 dev comparisons in `preference_parent.json` before the first update. A perfect parent score blocks training. The four-GPU preset schedules 64 updates of 32 pairs with 2,048 positions per pair and a $10 preference phase cap. The automatic dev comparison covers the final checkpoint. Compare `checkpoint_step_000032.pt` separately under the same budget using `--stage eval --eval-stage pref`, a distinct run name, the candidate path and SHA as `--parent` and `--parent-sha256`, and the original SFT path and SHA as `--baseline` and `--baseline-sha256`. Keep the locked split for confirmation. A dev gain alone does not establish release quality.

Rescore both sides on the same frozen panel. For every ranking in `preference`, `preference_generation` grades a fresh answer to the identical prompt without showing the alternatives. It tests required facts and formatting, or executes public and private Python calls. Success requires a content pass and a valid stop. Promotion retains ranking as the primary measure and requires matched generations with no regression over two percentage points in the new protected domain. Check `ranking_wins_without_generation_pass` and failures by family. A ranking gain alone cannot establish a task-quality gain.

For dev runs, `dev_preference/` in the attempt contains `roster.jsonl`, `parent.jsonl` and, for comparisons, `candidate.jsonl`. These private exports include visible answers, content grades, stopping and both branch scores, including on baseline cache hits. For a single model the export uses the parent slot. Give `$preference-review` the attempt location for a matched review and independent regrade. Earlier Python-only scores and v1 replays remain separate historical measurements. For DPO, regenerate the reference cache from the frozen SFT parent. The resume boundary binds the ordered scores and counts, so a boundary written with the previous header-only identity requires restarting that preference stage.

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

This is a worked audit plan for the repository at `fddc3c0`. Verify paths and values at the revision under review. These are code observations and test ideas, not findings about a particular run.

#### Reconcile the job

The default `configs/posttrain/campaign_v8.json` selects SFT. A nonempty `rl.json` alone does not establish that RL ran. Inspect `tools/modal_posttrain.py`, the resolved plan in `src/aro/train/posttrain_config.py`, the worker payload and the attempt artifacts. Check the actual stage and parent after overrides. Distinguish a frozen `rl_pilot`, a calibration probe, an `rl` segment and a subsequent evaluation.

For the RL settings in that example, the following arithmetic applies **if** the whole RL stage is selected without changes.

| Quantity | Expected before interruption or skips |
|---|---|
| 512 prompts, 16 per collection, 4 draws per prompt | 32 collections, 64 trajectories per collection, 2,048 trajectories overall |
| Two global minibatches per collection | 64 update opportunities. At 4 ranks each minibatch has 2 groups per rank. |
| 1,024 action budget and 32 global responses per minibatch | Fixed Dr. GRPO denominator 32,768 per full update, even if generation ends early |
| 8 pilot batches and minimum mixed fraction .25 | 128 pilot groups. At least 32 mixed groups for the aggregate gate, with complete untruncated collection |
| `kl_coeff = 0` | No reference penalty. The old-to-current diagnostic can still trigger a guard. |

Use `--stage rl_pilot --dry-run` for an offline estimate. A live pilot reserves one segment against the RL and campaign budgets, records spend in the campaign ledger and leaves the accepted parent unchanged. Read `stage_outputs.rl_pilot` for its report.

Check that the groups actually exist. A pilot reports strata while its gate uses the overall unrounded mixed fraction. A passing pilot can conceal zero signal on a domain. Inspect `_run_rl_pilot_stage` and compare stop reasons, failure counts, truncation, seed, task strata and exclusions with `_run_rl_stage`. The pilot exercises sampling and scoring without proving the backward or restore path.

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
