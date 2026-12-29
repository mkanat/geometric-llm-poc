# ARO SFT capability tests

**[V5 and V10 have now been evaluated on this panel](SFT_CAPABILITY_RESULTS.md).**
V10 improved the primary score from 8.85% to 14.06%. Neither met the
existing promotion criteria. The [original decision](SFT_V10.md#development-decision)
stands and V5 remains the configured preference parent. The panel was
designed after inspecting the earlier development results, so this
comparison is exploratory.

## Why replace the old tests

All 128 narrow prompts reduced to one request after removing digits. The
grader accepted duplicate filler on every case. In broad chat, negating
the owner still passed all 128 examples. In 27 cases where the prompt
permitted choosing a different fact, all 27 valid substitutions failed.
V10 did miss a real instruction. On the same 64 post hoc variations,
V5 passed 39 and V10 passed 18, including three with repeated bullets.
See the [diagnosis and controls](SFT_V10_CHAT_DIAGNOSIS.md).

The earlier warehouse test always required four calls. Its closest
budget boundary was ten credits away. All 128 rankings reused Python
prompts from the generation test. Different IDs overstated how much
independent evidence those tests supplied.

## What the development panel measures

The [worker](../../src/aro/train/posttrain_worker.py) and
[exclusions](../../src/aro/data/posttrain_eval_tasks.py) share the
`capabilities_v2` generators. With seed 42 at 2,048 positions, the panel
contains 128 cases per domain. The second variant of a problem shares
its group ID for paired resampling.

| Domain | Problems | What must work |
|---|---:|---|
| Narrow chat | 64 | Follow two phrasings of the same list instructions. Write short fictional updates, errands or titles, filter alternatives or sort items. |
| Broad chat | 64 | Correct a roster, swap or retain assignments, select a region or sort by owner. The second instruction requires a different answer. |
| Math | 128 | Solve 12 arithmetic, fraction, algebra and word problem families. Three retain historical forms. |
| Basic Python | 128 | Solve eight function families including range, sequence, stack and matrix operations. |
| Broad Python | 128 | Solve 18 families balanced across eight categories. Both Python domains require the requested single Python block and run hidden input checks. |
| Warehouse tools | 128 | Follow observations through four to seven calls, account for fees once and handle budgets on either side of equality. |
| Python tool | 128 | Run and report a calculation. Includes 38 failed scripts to repair and 16 debugging cases. |
| Grounding | 64 | Answer with the required evidence. For the second version, change one fact in 16 problems, remove evidence in 32 or reorder records in 16. |
| Ranking | 64 | Reverse which of two answers scores higher when format, factual update, operation or evidence changes. |

Narrow chat retains 32 fictional status requests, including 12 asking
for exactly two dash bullets below a heading. These requests provide
topics without supplying sentences to copy. The grader checks the topic
words, distinct phrasing and explicit constraints. A passing draft can
still be unhelpful. Python execution checks outputs on finite inputs.
The tool check cannot establish how the model arrived at a number.
Ranking measures conditional preference between supplied answers.
Keep [paired transfer and blind review](SFT_V9_TRANSFER.md) for claims
about natural help, generalization or readiness for later stages.

## Reading a comparison

1. Use the same code, tokenizer, prompt roster, generation budget,
   precision and retention inputs for every checkpoint. Recompute the
   controls. Historical results use a different panel digest. For the
   historical code use the local snapshot `recovery/aro-sft-v10-final`.
2. Report the original primary statistic and thresholds alongside
   `capabilities` by domain and family. Inspect both-correct, one-correct
   and neither-correct pair counts. A constant preference can win half
   the comparisons while solving zero pairs. Family means weight families
   equally. Counts of distinct problem groups still share templates.
3. Preserve matched, group-resampled comparisons and the existing
   promotion floors. Check how the controls score before relying on
   historical absolute floors for a decision. Freeze any future change
   before testing a new candidate. Reserve the locked panel for confirmation.
4. Treat [public retention and generation](SFT_PUBLIC_EVAL.md) separately.
   The public gate checks that GSM8K and both code suites report plausible
   integer counts consistent with their rates for both checkpoints.
   Public scoring thresholds and benchmark questions are unchanged.

## Local verification on 2026-12-29

The real B01 tokenizer and development data produced panel digest
`cd4375992a62cd1060b0397e4f8f852d0bb9760d05cc421001415bad2c7fc3a9`
before adding the runtime retention identity. All 1,024 reference answers
passed and all 1,024 deliberately wrong answers failed. The longest
tested correct trajectory occupied 1,018 positions including observations.
All 64 ranking pairs reversed the alternatives. These controls establish
that the tests detect the errors exercised here.

No exact user-turn hits were found across 823,088 packed V5 turns and
1,170,279 packed V10 turns. This includes the unused tail of the V5 release.
Shared task templates and paraphrases can still overlap. Future builds
reserve the scheduled prompts and the worker scans supplied SFT releases
for exact user-turn matches.

The local replay scripts and aggregate receipts are under
`tmp/sft10/narrow/`. Run `audit_panel.py` and `validate_v2.py` from the
repository root with `PYTHONPATH=src:.` and the local artifacts. The
repository tests use small fixtures and need no checkpoint or paid job.
