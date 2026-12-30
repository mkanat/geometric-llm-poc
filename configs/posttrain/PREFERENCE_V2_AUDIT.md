# ARO preference training and grading audit

25–29 December 2026 · [First V5 trial](#v5-simpo-v2-results) · [Corrective trial](#v5-simpo-v3-results)

The v5 SFT parent preferred the full answer to a repeated last line in **11 of 11** two-line copy tasks. Given only the prompts, it stopped after the first line on all 11. Replacing the repeated line with a first-line-only alternative produced **0 of 11** ranking wins. The original targeted recipe had 320 two-line training pairs and zero early endings.

The v2 run started from V5 SFT step 3,970 (`f448f9663460…`). The original SimPO run used a different SFT parent.

## Evidence from the historical run

The archived SFT04 → pref01 run consumed 2,048 pairs over 64 steps. All 64 global scored-token counts matched the packed batches. Maximum absolute error in the reconstructed SimPO margin was below 2 × 10⁻⁷. The archived preference panel had no headroom at 32/32 correct for both checkpoints. Its verdicts and lengths cannot reconstruct missing answer text.

A separate replay retained answers to 128 diagnostic dev prompts. The following checks used those same answers with the same 192-token cap. Passing requires a valid stop.

| Measure | SFT04 | pref01 step 64 |
| --- | ---: | ---: |
| Valid stop | 74 | 92 |
| Original diagnostic content checks and valid stop | 29 | 34 |
| Rechecked content and valid stop | 21 | 25 |
| Python behavior and valid stop, out of 30 | 18 | 17 |

The recheck examined facts in word-limited notices and executed Python functions on visible and private cases. A correct signature can hide a count/sum error. Six answers gained a pass and two lost one. The net gain of 3.1 percentage points has a paired 95% bootstrap interval of −0.8 to +7.0 points by case and −2.4 to +11.6 by 12 task families (4,000 draws). These measurements support improved stopping. The task-quality change remains uncertain. The intervals describe this panel and exclude variation across training runs.

## What changed in v2

[The generator](../../src/aro/data/posttrain_preferences.py) uses independent training and evaluation topics and seeds. It selects the next failure type by **accepted** example count so filtering and replacement preserve quotas. Every 32-pair batch contains 30 targeted pairs and two retention pairs.

| Slice | Pairs | What the rejected answers exercise |
| --- | ---: | --- |
| Endings | 640 | Inline and two-line copying, each with 160 repetitions and 160 early endings |
| Instructions | 512 | Missing or wrong separators, extra prose, omitted prefixes, incorrect facts and length constraints |
| Structured chat | 384 | Joined fields, missing first or last fields, omitted headings and list markers, changed or repeated facts |
| Python | 384 | 192 name or arity violations, 96 count/sum swaps, 48 list/scalar comparisons and 48 computations over indices |
| Retention | 128 | 32 each for Python, math, tools and grounding |

The preference review compared the v5 parent's original outputs with both training fixtures. The old fixture had a matching rejection for **1 of 11** observed combinations of task family and error pattern. The v2 fixture covered **11 of 11**. The result held under both grading methods. The revised fixture also covered all nine observed combinations for the v5 parent on the revised panel. A text pattern is a screening heuristic. It cannot certify that a specific failure will disappear after training.

The same check on the original SFT04 and pref01 answers exposed another failure. On requests for two separated responses, SFT04 continued the first line with unrelated prose four times and pref01 did so once. The builder now includes 16 independent examples of this error, balanced between short and long notices. This brought the coverage counts to 5 of 5 for SFT04 and 6 of 6 for pref01 without changing the revised dev panel. These older checkpoints were trained on different data.

The local fixture used the actual v5 tokenizer and the pinned SFT manifest (`dba370e3540f…`). The builder scanned 823,088 complete user turns, including turns inside longer conversations. It rejected five math and two code candidates and replaced them. An independent scan found zero exact matches with the 2,048 packed prompts or the 128 revised dev prompts. The available public cache had zero hits across 4,096 branches. These checks cannot rule out paraphrases or earlier pretraining exposure. The production builder must also apply the full v5 firewall and pinned sources.

The fixture has 2,048 distinct prompts and 164,619 scored tokens. No exact or folded training prompt matched either diagnostic dev panel. Of 144 pairs whose difference disappears after Unicode, case and whitespace folding, 64 test identifier case, 48 test blank lines in fields and 32 test separator spacing. Preserve these differences in the reader. By scored tokens, 843 chosen answers are longer, 748 shorter and 457 tied. The better of always choosing shorter or longer scores 52.3% with half credit on ties, down from 60.6% on the original targeted fixture. Length remains predictive within individual length and arity tasks.

An independent check read the decoded training examples, derived the requirements from the user turn and graded both alternatives. All 1,536 targeted text pairs and 384 targeted Python pairs passed the direction check. The Python check used an isolated interpreter and additional calls. The 128 retention pairs were outside this check.

## Revised dev protocol

Every ranked prompt also gets an independent generation without access to the alternatives. Both sides use the same roster and decoder. The grader checks required text and facts, or runs three visible and six private Python calls in isolation. Hidden inputs include duplicate and boundary values, negative numbers and previously untested list sizes. A second implementation derives results from the public instruction and uses additional inputs. Keep the content verdict and termination separate.

The v5 SFT parent won **93/128** rankings, stopped correctly on **127/128** and generated **41/128** correct answers with valid stops. It failed to generate a passing answer on 54 ranking wins. For two-line copies it won 6/11 rankings and generated 0/11 complete copies. Both the current grader and the independent check agreed with the saved grades on all 128 dev answers. This was a greedy CPU replay at the campaign cap of 1,024 generated tokens. Changes to prompts, alternatives and budgets preclude a direct comparison with the older diagnostic.

### Historical checkpoints on the revised panel

Replaying the **same two historical checkpoints** at that cap gives a second diagnostic of the earlier run. The current and independent graders agreed with the recorded content grades on all 256 answers. No revised dev prompt matched any of the 96,515 user turns in the SFT04 release. The revised pairs cover 6/6 observed family and error combinations for SFT04 and 5/5 for pref01 on these prompts. Neither checkpoint trained on the revised pairs.

| Revised dev measure | SFT04 | pref01 | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Strict ranking wins | 92 | 91 | 0 | 1 |
| Valid stops | 114 | 120 | 9 | 3 |
| Correct with valid stop | 24 | 27 | 7 | 4 |
| Inline copies, out of 11 | 4 | 8 | 4 | 0 |
| Python behavior, out of 30 | 18 | 17 | 1 | 2 |

The net change in task correctness was +2.3 percentage points. The paired 95% interval is −2.3 to +7.0 points by case and −2.4 to +9.3 by family. Four inline copies account for the entire net gain and offset a one-case decline on Python. Two word-limited answers improved and two regressed. The panels share task templates, so they cannot be pooled as independent replications. The observation gives no basis to declare an overall quality gain or diagnose a broken SimPO loss.

## CPU fixture checks on 25 December

The earlier offline fixture has 164,619 scored tokens in 4,194,304 packed positions. SimPO now runs the full backbone and normalizes over the full vocabulary at each scored position, including answer stops. The training and calibration paths share the same implementation. DPO retains the dense readout used in its reference cache.

On the v5 SFT parent, sampling one pair from each of the 53 sources gave identical rankings with the fixed-width SimPO readout, the dense packed readout and separate forwards for each branch. The largest absolute difference against dense packed scores was below 0.00079 nats per token and 0.000058 in the mean gap. Changing only the preceding chosen response left the rejected token scores bitwise unchanged on all 53 pairs. This sample weights rare sources heavily.

On CPU, a tiny random model and the v5 tokenizer gave identical first-update losses, margins and counts with both readouts on the same 32 pairs. The global gradient norms differed by less than 10⁻⁸. A separate test compares parameter gradients on uneven, padded examples. The worker rejected a checkpoint from the earlier fixture when its input digest failed to match the revised data.

The small model completed the full 64-update schedule. Restarting at step 32 reproduced every subsequent loss, margin and token count. All 1,578,885 final model parameters matched exactly. On four CPU threads, gradient norms differed by less than 2.81 × 10⁻¹⁰ and Adam's moment estimates by less than 1.87 × 10⁻⁹. Two one-thread restarts produced byte-identical step 33 telemetry, inference and resume files.

## Reproduce and evaluate

Use [the preference review walkthrough](../../src/aro/POST_TRAINING.md#preference-training-preference-review) and the installed `$preference-review` skill. The [optional ARO exporter](../../tools/preference_audit/README.md) supports a local `preview` of the recipe with `--sft-build`, then `pairs` on the actual release, `dev` with a verified checkpoint and `regrade` for stored answers. Keep private exports, including `dev_preference/`, out of Git. Compare controls and input digests before joining data. Use `updates` to reconcile global denominators, score counts and the final boundary. Use the original code and skill revisions when reproducing historical results.

The portable review at `post-training-skills` revision `4552c29` can check revised pairs against earlier outputs. Use `--proposal` with each verified plan. This keeps the original training history, checkpoint results and dev split intact. Compare the same task labels and inspect failures by family under both grading methods. On a worker integration test the review read both checkpoints and their raw answers directly from `dev_preference/`. Reusing the baseline cache produced byte-identical exports.

## V5 decision rule fixed before training on 29 December

The earlier ranking gate could accept a change from 93 to 94 ranking wins while correct generations fell from 41 to 39. The blind review found that V5 failed to generate correct answers on 54 of its 93 ranking wins. It stopped at the first line of all 11 two-line copies. The v2 training mix already covers both repetition and omission, so retain the reviewed pairs and objective.

The primary metric is now **correct, validly stopped generation**. Compare V5 and steps 32 and 64 on the same 128 development prompts with the same strict scorer and decoding settings. Keep an exploratory candidate only if all the following hold.

- Require at least two percentage points of net improvement, or three additional correct answers out of 128. The gain must stay positive after removing the single family with the largest net gain.
- Preserve the existing protections against a loss above two points on any domain including ranking, above one point on public retention macro, or above 2% relative on raw BPB. Apply the two-point limit to valid stops on preference generations as well.
- Count gains and losses on the same prompts. Report 95% intervals from resampling matched prompts and from resampling entire task families. A development result is exploratory even with positive lower bounds.

Among qualifying checkpoints compare the one with more correct generations to V5 on the public benchmarks. Break a tie in favor of the earlier step. If neither qualifies, keep V5. An improvement concentrated in one template or ranking alone cannot justify replacement. Keep locked confirmation separate and require positive lower bounds by prompt and family before a confirmed claim.

## V5 SimPO v2 results

The production build on 29 December scanned all 823,088 user turns in the V5 parent, replaced seven matches and cleared all 4,096 branches against the public cache. The packing preview and production data matched. The older offline fixture above used different rows. Use the production manifest to reproduce the measurements below.

- Use revision `4603b5b` for training and `67c5528` for paired assessment. Follow the [training commands](../../src/aro/POST_TRAINING.md#9-aro-review-walkthroughs) at those revisions. The parent was V5 `f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643`.
- The [build](https://modal.com/apps/avatraxiom/main/ap-Hdifh9c5irMUrrruzxh6bM) published `posttrain/data/pt_cd2_v5_pref_v2` on `aro-runs`, manifest SHA-256 `a8d034c80b5cac3f24351598c4a0d1cbbfe9e395d6d8f7be2fc087141bbb529f`.
- The [training run](https://modal.com/apps/avatraxiom/main/ap-OirJSjgz7f7041IwCHGD84) used a single H100, peak LR 3 × 10⁻⁶, SimPO β = 2, γ = 0.5 and chosen anchor 0.1. It completed 64 of 64 updates with no skips, 2,048 unique pairs, 83,334 chosen and 82,543 rejected targets. Cropping padding reduced executed positions to 999,424. The worker used 143 seconds including startup, probes and saves. Gradients clipped on 51 updates, including all of the first 32 and none of the last six. All seven numerical probes passed.
- Under `posttrain/aro717_v5_c8_cd2_pt_v5_pref_v2_90a16c43/pref/`, the SHA-256 digests of `checkpoint_step_000032.pt` and `checkpoint_step_000064.pt` are `5171612184223dd1c8bc0cef5952ab07864cfaa141b03791ae9990cefc05eaa0` and `f4c7a8e4da15845c835607bb809559727685bd16a5224759a431325245ea95cc`. The corresponding resume file digests are `cedff703933baa8bfdfda00c0f917904d30026266039691a4c21d3df42191525` and `87d5ba4f29d682f167f2b9a299c49af05db1006421bcf5601c514cb0686b36a1`.

**Keep V5.** The [midpoint](https://modal.com/apps/avatraxiom/main/ap-3AZmztjjSkeh83a9QfEMg4) and [final](https://modal.com/apps/avatraxiom/main/ap-b2kZ4p6ykciSV8VpwZvh51) both lost correct generations, basic Python, broad Python and Python tool use. Neither qualified for a further public comparison. No locked data were scored. Modal metered about $2.13 including the build attempts, training, verification and both dev assessments.

Each domain has 128 cases. The first row determines the primary outcome. The three Python guardrails have separate prompts from the 30 Python cases in that first row.

| Development measure | V5 | Step 32 | Step 64 |
| --- | ---: | ---: | ---: |
| Correct generation with a valid stop | 41 | 33 | 19 |
| Valid stop | 127 | 127 | 128 |
| Correct ranking | 93 | 112 | 117 |
| Correct ranking with a failed generation | 54 | 79 | 98 |
| Basic Python | 121 | 112 | 81 |
| Broad Python | 112 | 101 | 66 |
| Python tool | 101 | 87 | 85 |
| Math | 22 | 21 | 20 |
| Warehouse tools | 12 | 15 | 14 |
| Grounding | 0 | 0 | 1 |
| Narrow chat | 0 | 1 | 1 |
| Broad chat | 0 | 0 | 0 |
| Eight-task public retention mean | 56.93% | 56.84% | 56.84% |
| Raw bits per byte | 0.841529 | 0.842309 | 0.843101 |

| Correct generations vs V5 | Gained | Lost | Change in points | 95% by prompt | 95% by family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 32 | 18 | 26 | −6.25 | −16.41 to +3.91 | −30.23 to +21.88 |
| Step 64 | 12 | 34 | −17.19 | −27.34 to −7.03 | −42.86 to +8.53 |

Every training pair with a line break in only one answer preferred that answer (288 of 288). On the 44 prompts with single-line targets, the number of answers containing an internal line break rose from **1 to 38 to 37**. Correct two-line copies went from 0 to 11 to 2 out of 11. Correct inline copies went from 11 to 5 to 5. Key-value formatting improved from 0 to 6 to 8 out of 11. A line break alone cannot account for the Python failures. The 30 contract prompts fell from 19 correct generations to 7 to 3, even though both candidates ranked all 30 correctly. Some generated code counted qualifying items instead of summing their values. Averaged over all 128 prompts, chosen NLL per token fell from 0.400 to 0.358 while rejected NLL rose from 0.570 to 1.058. Most of the ranking margin came from suppressing rejected responses.

The strict FP32, readout v2 development panel with seed 42 and a 1,024-token cap has SHA-256 `6a2167192f207228db1b3eba8592e0f2669b276b2c3760248ccae7b3a8fb528d`. All three numerical and graph decode checks passed. Each model was scored once. Both comparisons used identical V5 reports and answers, verified retention evidence, 262,144 raw targets, and 10,000 paired resamples by prompt and by family. The independent grader agreed on all 384 distinct answers.

[Replay the decision](../../tools/preference_audit/README.md#replay-the-v5-checkpoint-decision) at revision `5369e90` using the private training metadata above and these directories under `aro-runs:/posttrain/`. Check each `assessment.json` against its digest.

| Attempt | SHA-256 |
| --- | --- |
| `aro717_v5_c8_cd2_pt_v5_pref_v2_dev32a_5b6a0805/eval/` | `0c36b2774cc597f28458b31c8cea1b513676fffe362c0743f9e04b53182b301e` |
| `aro717_v5_c8_cd2_pt_v5_pref_v2_dev64a_3a98196e/eval/` | `55e4aa6e7ade7267acbc98eb6ac644d303f913b3188e349e21a254da9b17f5d5` |

## V5 SimPO v3 results

**Keep V5 SFT step 3,970.** The [midpoint](https://modal.com/apps/avatraxiom/main/ap-F53nzQQqKDBSWqSgKtkOJM) gained two correct generations and lost six Python tool passes. The [final checkpoint](https://modal.com/apps/avatraxiom/main/ap-xPfOPZb1bDWezVHet7KmRR) gained nine correct generations but lost six broad Python and ten Python tool passes. Both exceeded the two-point regression limit. The replay returned `public_comparison_step: null`. We stopped without a full public comparison, locked scoring or RL.

We made one corrective trial from the same V5 weights. The [selection rule](#v5-decision-rule-fixed-before-training-on-29-december), dev prompts, objective, batch sizes and schedule stayed fixed. We reduced peak learning rate sixfold to 5 × 10⁻⁷ and changed training negatives so that a line break was present only in the chosen response on 224 pairs and only in the rejected response on 224. Filtering uses both answers, so v2 and v3 share 1,868 of 2,048 training prompts. The effects of step size and data cannot be separated here. We used v2 development errors to design v3, so this comparison is exploratory.

### What changed on development prompts?

Each count is out of 128. Each model answered the same 1,280 cases, including both ranking and generation for the 128 preference prompts. The separate Python domains use different prompts.

| Development measure | V5 | Step 32 | Step 64 |
| --- | ---: | ---: | ---: |
| Correct generation with a valid stop | 41 | 43 | 50 |
| Valid stop | 127 | 128 | 128 |
| Correct ranking | 93 | 98 | 100 |
| Correct ranking with a failed generation | 54 | 55 | 50 |
| Basic Python | 121 | 121 | 120 |
| Broad Python | 112 | 110 | 106 |
| Python tool | 101 | 95 | 91 |
| Math | 22 | 22 | 22 |
| Warehouse tools | 12 | 13 | 14 |
| Grounding | 0 | 0 | 0 |
| Narrow chat | 0 | 1 | 1 |
| Broad chat | 0 | 0 | 0 |
| Eight-task public retention mean | 56.93% | 56.93% | 56.84% |
| Raw bits per byte | 0.841529 | 0.841604 | 0.841694 |

| Correct generations vs V5 | Gained | Lost | Change in points | 95% by prompt | 95% by family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 32 | 3 | 1 | +1.56 | −1.56 to +4.69 | 0.00 to +3.91 |
| Step 64 | 13 | 4 | +7.03 | +0.78 to +13.28 | −2.42 to +20.93 |

At step 64, key-value formatting gained eight correct answers and paragraph formatting gained three. Word limits and Python contracts each lost one net pass. Removing key-value formatting leaves just one net gain, consistent with the wide interval across 12 families. Two-line copying remained at 0/11. Inline copying held at 11/11. On the 44 single-line targets, internal line breaks rose from one on V5 to three at step 32 and four at step 64, far below the 37 at the end of v2.

The six lost broad Python passes were all longest-streak tasks with wrong answers on the first test. Of the ten lost Python tool passes, seven had invalid control sequences and three reused a call ID. These were protocol failures. The 32 tool retention examples in the training release were all warehouse tasks. None of the 2,048 preference prompts or answer pairs contained `run_python`. This is a coverage gap. The comparison cannot establish why the tool errors increased.

Per-token negative log likelihood averaged over the 128 prompts fell from 0.400 to 0.347 on chosen answers and rose from 0.570 to 0.587 on rejected answers. The improved ranking still overstates what the model can generate. It ranked all 18 sum tasks correctly at step 64 and generated only nine correct solutions.

### Training and replay

Use revision `e0b0d95` and the [preference training commands](../../src/aro/POST_TRAINING.md#preference-training-preference-review). For an existing run, [replay the decision](../../tools/preference_audit/README.md#replay-the-v5-checkpoint-decision) using the saved files on `aro-runs`.

- The [build](https://modal.com/apps/avatraxiom/main/ap-TIQASsDFVgPp7hfb6wRx2L) published `posttrain/data/pt_cd2_v5_pref_v3`, manifest SHA-256 `872a14b10be19fd2b1358cb68a8a992ffbc7162c61eedcacb0b2f9cd47c4304a`. All 4,096 branches cleared the public cache. The final packed masks and IDs matched the preview.
- The [H100 run](https://modal.com/apps/avatraxiom/main/ap-4CuUsvgZ6EnZMotzuf8qPH) completed 64 updates without skips in 189.34 seconds. All seven numerical probes passed. The displacement warning was already present on V5. The gradient norm exceeded the clipping threshold on all 64 updates, including cooldown. The 83,305 chosen and 82,454 rejected targets reconcile with the 2,048 pairs. Trimming padding saved 76.2% of the 4,194,304 positions in a full-length run.
- [Independent readback](https://modal.com/apps/avatraxiom/main/ap-RdkbVrebWzsUp9W4eHHkQA) verified these SHA-256 digests under `posttrain/aro717_v5_c8_cd2_pt_v5_pref_v3_806abe7b/pref/`.

| File | SHA-256 |
| --- | --- |
| `checkpoint_step_000032.pt` | `26b5d5a98fc9e97307efcc3efba7c863b9fb094494281bea3bd89a8f516fc938` |
| `resume_step_000032.pt` | `0fb67536c3200342db197f23f11f41d2bd36c612b5c0a0e4c4822e04bc3589ae` |
| `checkpoint_step_000064.pt` | `421ebc6651bb0b65718bfb2aafc19eec098dda998a57ec455cc85816e82bd551` |
| `resume_step_000064.pt` | `94235afcd83d2270ee2c73ef8cb3494a9b44c3b4e2181399d59d27b1a9c77c2b` |

Both evaluations passed the numerical and graph decode checks. The prompt roster, V5 report and V5 preference answers matched the v2 baseline byte for byte. The independent grader agreed on all 384 preference generations across V5 and both v3 checkpoints. We verified the retention receipts against the same inputs, including 262,144 raw targets. The decision replay used 10,000 paired resamples by prompt and by family. Revision `1134e43` also blocks preference development decisions with missing retention scores. Replaying with that check produced the identical decision receipt.

| Assessment under `aro-runs:/posttrain/` | SHA-256 of `assessment.json` |
| --- | --- |
| `aro717_v5_c8_cd2_pt_v5_pref_v3_dev32a_606be1a4/eval/` | `bf688f3bba16267086321e958a709336e7a53585ba929a6c8d9e3dc9bcff07da` |
| `aro717_v5_c8_cd2_pt_v5_pref_v3_dev64a_a4818eef/eval/` | `9e53b58c7720e46e004eaa49e194d5ab727d636a001d6a4f5ec8c5a653e4ace5` |

Modal metered about **$1.50 for v3 and $3.63 for both trials together**. The two training workers accounted for $0.50. The four evaluation jobs used $3.01, including the original V5 scoring. Data preparation, admission, checkpoint checks and isolated execution account for the remaining $0.12. No containers remained after evaluation.
