# ARO 717M SFT public evaluation

**Plan only, 2026-12-29.** The private v10 comparison stopped at development.
The [v10 decision](SFT_V10.md) and v5 preference parent stand. No locked
scoring, new public generations, release, or budget has been authorized
by this plan. All 13 locally cached suites passed their pinned row-count
and content-hash checks.

## What we measured

The 1,152 private development cases measured response generation and
ranking. The worker also measured retention on **nine public suites**.
I replayed the receipt hashes and recomputed the equal-weight mean of eight
accuracy scores. Each uses the first 128 items and normalized accuracy
where the task defines it. WikiText-103 reports bits per byte separately.

| Public retention task | Full pinned rows | Cooled CD2 dev | v5 dev | v10 dev |
|---|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 33 | 35 | 36 |
| ARC-Easy | 2,376 | 69 | 70 | 73 |
| BoolQ | 3,270 | 84 | 85 | 82 |
| HellaSwag | 10,042 | 57 | 57 | 55 |
| LAMBADA | 5,153 | 57 | 58 | 55 |
| PIQA | 1,838 | 88 | 90 | 88 |
| SciQ | 1,000 | 111 | 115 | 116 |
| WinoGrande | 1,267 | 72 | 73 | 75 |
| Accuracy mean | | 55.76% | 56.93% | 56.64% |
| WikiText-103, 1,024-token context | 64 | 0.870526 | 0.883302 | 0.887769 |

The eight-task difference between v10 and v5 is three fewer correct
answers in 1,024. The development inputs had digest `bc2e218831d3…`.
WikiText used the same 32 final targets in 58 eligible documents at each
of four context lengths. The separate raw and long-context controls used
262,144 raw predictions and 32 long documents. These measure retention.
We still lack a public comparison of instruction following, word problems
and Python generation for the two checkpoints.

## What remains

1. **Compare the frozen SFT checkpoints** on the four suites below if
   approved. Use the same protocol for both in separate fresh directories.
   Keep any comparison before model selection explicitly diagnostic. It
   cannot override a failed development gate. Avoid further tuning on
   public prompts.
2. **Reserve locked evaluation** for one selected candidate. Follow the
   [qualification plan](SFT_V9_QUALIFICATION.md#matched-retention-inputs)
   and use one version of the panel and scorer for candidate, parent and
   reference. Run all nine public retention suites without subsampling,
   the locked private tasks, 262,144 raw targets and 64 long documents.
   Verify the per-document evidence and paired limits. Use 10,000 grouped
   resamples with at least 128 independent problems in each primary cell.
   The development samples are included in the full public sets, so
   those sets are not independent repeats. Keep the locked private tasks
   separate from prompt design and diagnosis.
3. **Report the decisions separately.** Distinguish internal promotion,
   transfer to new tasks and public release. Use the already defined
   [held-out transfer and intervention checks](SFT_V9_TRANSFER.md) for
   broader claims, including free-form helpfulness and changed observations.
   No public-only win changes the configured training parent automatically.

### Four public generation suites

| Suite | Items per model | Existing release criteria |
|---|---:|---|
| IFEval | 541 | Strict prompt accuracy ≥39%, valid stops ≥80%, think rate ≤1% |
| GSM8K | 1,319 | Accuracy ≥3%, valid stops ≥88%, clean stopped boxed accuracy above matched v5 |
| HumanEval | 164 | At least 12 programs pass |
| MBPP | 500 | Pass@1 ≥6% |
| Combined code | 664 of the above | At most 24 generations reach the token cap |

Use the [public scorer and gate](../../src/aro/train/posttrain_public_eval.py)
for 2,524 responses per checkpoint, 5,048 total. Baseline checkpoint
`f448f9663460…` and candidate `cf949f0c3df7…` must both be verified against
their full digests. The model called v5 and the current scorer called v5
have independent version numbers. The
[archived baseline](../../results/public_evals/aro717_cd2_v5_sft_pt_public_v3/posttrain_report.json)
uses scorer v3 and lacks proof of the current decoding protocol and repeated
sandbox checks. The [historical gate](../../results/public_evals/aro717_cd2_v5_sft_pt_public_v3/release_gate.json)
failed strict IFEval, IFEval stops and HumanEval. A rescore alone cannot
supply the missing evidence.

Use the same [launcher](../../tools/modal_posttrain_public_eval.py),
runtime hash, batch size, pinned B01 tokenizer, ordered tasks, readout v2,
strict FP32 and greedy 512-token limit. Verify all task hashes, item IDs,
stops, archive digests and distinct checkpoint identities. Run each runnable
program twice in fresh isolated unprivileged sandboxes without network
access. Stop on infrastructure errors or conflicting verdicts. Supply the
verified baseline report and checkpoint digest to the candidate gate.
Report item-level paired gains, losses and uncertainty for each suite,
including instruction categories and answers that hit the cap.

The archived v5 run took 424 seconds. A preliminary estimate for the two
four-suite runs is $2–3 including repeat code checks. Before any dispatch,
reprice using actual runtime, sandbox and retry bounds and enforce an
approved cap. The proposed $6 limit covers only the four-suite comparison.
Locked, transfer and readiness work would require separate estimates.
