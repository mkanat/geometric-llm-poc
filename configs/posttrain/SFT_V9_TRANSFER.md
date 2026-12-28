# Testing transfer and readiness after CD2 SFT

The controls for the [SFT comparison](SFT_PLAN.md) have passed independent
input review. They have produced no model scores. A replacement prompt,
solution, grading rule or decoder requires a new digest and renewed checks
before evaluating either checkpoint.

## Review of the control prompts

The frozen inventory has SHA-256
`9989c892133a6b7a4d41a29ddf02cc67287d58b2b9e6693d169146db5ad7ecd1`.
Reviewers checked prompts, targets, grading criteria, variants, interventions
and incorrect alternatives together. The last complete review found one
ambiguous unit. A further check of unchanged controls also found an
inconsistent premise about packing remainders. The fixes affected 13
families. A fresh blind review passed all 13 and eight unchanged controls.
The other 851 families match the previously reviewed inputs exactly.

Each of two fresh isolated CPU passes checked 144 Python references and
162 negative controls. Both matched every expected verdict. The B01 replay
covered 1,952 expected answer and foil paths. Recorded responses exercised
1,760 comparison and intervention paths and 480 readiness paths. These were
tests of the evaluation protocol.

The initial overlap scan found no matches against 773,628 source candidates
and 57,960 held-out records. The training exclusion list keeps all 1,856
final prompts and 502 superseded records. Check again on the actual preview
and scheduled population before approving training.

## What each panel measures

| Panel | Cases per checkpoint | Role |
|---|---:|---|
| Paired transfer | 768 families, 2 variants each | Compare qualified SFT candidates with v5 |
| Changed observation | 96 tool histories and 128 evidence passages | Check whether answers track the supplied information |
| Readiness | 96 separate families, 1 greedy response and 4 samples each | Check free generation and within-group variation |
| Readiness ranking | 96 pairs of complete continuations | Measure likelihood on identical, supplied histories |

The paired test allocates 128 families each to everyday help, combined
constraints and revisions, Python, math, tools and grounding. Each skill
has 64 easier and 64 harder families. The two variants share the problem
and differ in wording or presentation. The changed-observation cases share
a family with the paired test and stay outside its estimate. Both the
original and changed correct answers must be produced to pass an intervention
pair. Report original success, changed success and joint success.

Readiness families have indices 128 through 143 in each skill, with eight
at each difficulty. Rank the two final assistant actions by mean conditional
log probability, including the stop, after identical histories. For tools,
this diagnostic supplies a successful history. Free generation always
starts before the first required call. Report ranking, ties, greedy success,
successful samples and counts of all-wrong, mixed and all-correct groups
by skill and difficulty. With four samples, seeing zero successes is a
reason to test easier prerequisites. It does not establish zero probability.

## Before viewing outputs

1. Hold all variants together. Verify the entire rendered prompt, action
   and observation roster against training, prior negatives and reserved
   future tasks. Include intervened and ranking cases. Keep the panel and
   transcripts private.
2. Require independent review of the prompt, target, rubric, tests,
   counterfactuals and foil. Verify reference Python answers twice in
   fresh, isolated environments. Include constant solutions, wrong foils,
   input mutation and return-type controls. A verifier outage or
   disagreement leaves the item unresolved.
3. Bind the source inventory, B01 wire records, hidden observations,
   generation settings, scorer and replay receipts in the release. Match
   the protocol digest for v5 and the completed production checkpoint.
   Test the shared inference implementation against full-prefix predictions.
4. Only a candidate promoted on development qualifies for the comparison.
   Reserve locked and four-suite public confirmation for a single selection.

## Generating and scoring

Use one H100, strict FP32, readout version 2, the B01 chat wire starting at
EOD and a context of 2,048. Generate greedily without a vocabulary filter.
The cap is 512 model tokens for ordinary responses and 1,024 across an
entire tool history, including model stops. Host tokens consume context.
Issue an observation only for one matching call with exactly typed arguments
and the emitted call ID. Reuse identical greedy prefixes and budgets so
a changed observation first affects the model after the shared call.

The four readiness samples use temperature 1 and the full distribution.
Use the high 63 bits of SHA-256 of the UTF-8 string
`42/{case_id}/{sample}/{turn}`, with samples 1 through 4 and turns
starting at zero. Keep the same streams across checkpoints. Save unfiltered
action IDs, host continuations, parsed turns, stops, failure reasons and
verification evidence. Reconstruct the paths independently from the saved
IDs and the frozen protocol on CPU before accepting judgments.

Every success requires a valid stop, a substantively correct response and
the requested form. Exact and JSON tasks use strict answer contracts.
A correct boxed number with working still needs independent grading of
the derivation and units. For Python, require the requested interface,
a single code block and the hidden checks in two fresh, network-disabled
unprivileged sandboxes. Hold conflicting or infrastructure verdicts. All
other open judgments use case-specific rubrics. Randomize presentation and
withhold checkpoint identity, training history, automatic outcomes and other
judgments. Preserve evidence for failures. Resolve disagreements before
scoring. Missing labels cannot enter the denominator as successes.

For each open judgment, bind the prompt, earned observations and visible
history, final answer and rubric. Present one copy of each distinct item
to each of two independent readers in different deterministic orders.
Preserve the private mapping for both checkpoints and every sample. A
shared answer receives the same verdict everywhere it occurs under
identical conditions, with its original weight. Send disagreements and
uncertain votes to a third independent reader. Require two matching
definitive votes and specific evidence. Any unresolved judgment holds
the comparison. Replay both archives and the complete vote mapping
before accepting a selection for locked evaluation.

## Decision

Take the mean of the two variants per family, then average the families
within skill. Weight the six skills equally. Resample 128 paired families
with replacement within each skill for 10,000 bootstrap draws using seed
429017. Report gains, losses and a central 95% interval. Require a positive
overall delta against v5 and no skill loss above two percentage points.
If the interval contains zero, retain v5 pending a fresh confirmation.
Keep locked confirmation, the four-suite public gate and readiness separate.

The implementation lives in [the grader](../../src/aro/train/posttrain_transfer.py),
[the evaluation runner](../../src/aro/train/posttrain_transfer_run.py),
[the blind grading protocol](../../src/aro/train/posttrain_judgments.py)
and [the assessment journal](../../src/aro/train/posttrain_assessment.py).
