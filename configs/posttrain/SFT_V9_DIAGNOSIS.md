# CD2 SFT v9 independent review of approvals

2026-12-28 UTC. **Stop the large review. Keep preview 3 withheld.** Both
qualification attempts failed the [predeclared rule](SFT_V9_RESIDUAL.md).
The fixed diagnostic also exhausted one dialogue source's reserve. Repairing
generated examples improves that part of the data. It cannot supply the
missing natural dialogue. No new mixed preview, packed release, accelerator
trial or SFT run was approved. The target is still 16,777,216 scored positions
with 10% natural dialogue. Keep future preference and RL reservations intact.

## What changed in the review

The [earlier audits](SFT_V9_CORPUS_AUDIT.md#why-errors-survived-screening)
showed how a large screen could miss errors. Most newly discovered failures
came from retained approvals. Sending only disagreements to stronger readers
could never reach a mistaken unanimous pass. Short, obvious calibration
examples also missed the costs of the new procedure.

We froze the [decision](SFT_V9_RESIDUAL.md), candidate, initial instructions
and control panels before scoring their respective attempts. The
[initial guide](SFT_V9_REVIEWER.md) asks two readers to check the entire
example independently. One starts by matching every requirement to the
target. The other tries to falsify it. Both check factual support in both
directions, a distinguishing edge case and the strongest valid alternative.
After the first panel, the [supplement](SFT_V9_REVIEWER_CHECKS.md) made the
materiality test explicit. A reader must identify the lost obligation, the
unsupported proposition or the changed consequence for the user. A pass
also needs specific evidence.

The operative shared skill was [6e3d331](https://github.com/mkanat/post-training-skills/commit/6e3d33187f309909aec13531eec2331d2d99b1c8).
The later [2184064](https://github.com/mkanat/post-training-skills/commit/21840646180ebab1773a70da06b45cda3570b088)
adds exact control exclusions, per-case results, independent reference
checks and guidance on validating rendered outputs. Replaying all four
qualification ballots with the new scorer produced identical original
counts, differences and file identities. No reader was rerun to improve a
score. The new instructions still require qualification.

## Calibration

Two Sol medium roles read each challenge in separate blind orders. Each
role used three fresh workers for batches of 26, 26 and 24. Astra medium
independently checked 16 cases on each panel, including every withheld
positive. Across both challenges the 96 defect controls were unchanged
earlier failures, 91 random and five targeted. The first panel used 25
from preview 2 and 23 from preview 3. The retest used 48 from preview 1.
Of 48 positive controls, six were unmodified examples where a prior objection
was disputed and 42 were repaired neighbors. All eight ambiguous controls
were unmodified. No exact control from either earlier practice set entered
these panels. No prompt was repeated between the two panels or reused in
the diagnostic. Similar *types* of error were deliberately tested again.

| Frozen outcome | Initial | One revised attempt | Required |
| --- | ---: | ---: | ---: |
| Defect controls failed by the match reader | 47/48 | 48/48 | Report |
| Defect controls failed by the challenge reader | 48/48 | 48/48 | Report |
| Defects passed by both | 0/48 | 0/48 | 0 |
| Ambiguous controls passed by both | 0/4 | 0/4 | 0 |
| Positive controls withheld by either | 4/24 | 3/24 | ≤2 |
| Positive controls failed by both | 3/24 | 1/24 | 0 |

Astra passed all seven withheld positives. Of nine cases keyed as defects
that Astra checked on the first panel, it passed five, failed three and
marked one uncertain. On the second panel it failed all seven such cases
and passed one of three keyed ambiguous. These opinions were selected for
investigation. Disagreement included what a shortened message still implies, when
a method must provide console I/O, and whether an offer implies a commitment.
These are real risks to the key as well as to the readers. Keep the frozen
score and investigate individual witnesses separately. Neither a stronger
reader nor the original key is an infallible oracle. The panel was enriched
for previous misses. Its results cannot establish prevalence, general recall
or the residual risk of a new corpus.

## Bounded re-review of retained approvals

First take 100 cases in each of five natural dialogue sources. Then take
100 in each of two edit sources. Separately include three more groups of
100 where two earlier audits or a small denominator left material risk.
The [frozen recovery files](sft_v9/README.md) reconstruct the source
membership, seeds, worker assignments and votes. All cases were previously
accepted and outside the direct historical exclusions. The new readers saw
complete messages without scores, old judgments, flags or source labels.

| Group | Cases | Both pass | Both fail | Both uncertain | Mixed | Without two passes | Scored positions withheld by this pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dialogue | 500 | 317 | 103 | 11 | 69 | 183 | 47,265 |
| Edits | 200 | 141 | 27 | 1 | 31 | 59 | 3,737 |
| Supplemental | 300 | 278 | 8 | 4 | 10 | 22 | 2,736 |
| Total | 1,000 | 736 | 138 | 16 | 110 | 264 | 53,738 |

These are **screening losses**. Withholding valid examples and withholding
faulty ones both reduce available supply. The counts cannot be interpreted
as an estimate of actual defects. For the 400 dialogue cases with one
prior screen, 164 lost a pass. Among 100 with paired approval, 19 did.
That comparison is confounded by source and selection. It also shows why
even previously paired examples need an independent check.

- Every initial disagreement received an independent Astra reading and a
  separate evidence ruling. Among 110 disagreements, rulings were 82 pass,
  22 uncertain and six fail. All 110 stayed out. Examples of material errors
  include converting a tentative statement into an unconditional field value,
  changing the expressed emotion while keeping the sentiment label, and losing
  who will make a booking after the other participant replies.
- A seeded 10% check of clean agreements, rounded up within each source, gave
  79 fresh readings and two objections. Rechecking a conservation rewrite
  supported its meaning. In the other case, recipe titles and addresses
  matched the simulated results yet the rendered Markdown destinations were
  relative to a nonexistent base URL. Two further disputes had the same
  failure. The [targeted check](../../src/aro/data/posttrain_quality.py)
  found nine rows with unusable links in the full Hermes tool source,
  seven in the diagnostic and two outside. Five of the seven had two passes.
  The check covers identified bare hostnames and absent image attachments.
  It does not establish reachability of an arbitrary URL.
- The 90 initial workers saw 270 interleaved controls. One defect passed,
  two positives became uncertain and one positive failed. Those four batches
  affected 88 distinct cases. Excluding them leaves 165 of 455 dialogue
  rows without two passes (36.3%, compared with 36.6% on all 500).
  Including follow-ups, 111 batches had 333 routine presentations of **78**
  distinct controls and 11 deviations. Seven separate investigations of
  control disagreements are outside those denominators. Rechecks of 99
  records and 31 additional blind dispute opinions were diagnostic. Further
  misses kept the batches on hold. No reader was retried until agreeing.
- Across qualification and diagnosis there were 113 Sol medium and 12 Astra
  medium workers. Their no-data handshakes, actual model and effort, returned
  material, complete ballots and coverage were checked. Two guide-path
  warnings were checked against the returned guide text. The receipts establish
  delivery and recording. They cannot prove that every reader reasoned correctly.
- Of the 1,000 sampled rows, 348 are held after later judgments, batch checks
  and link findings. The two additional link cases bring the new total to
  **350 rows and 65,181 positions**. Of those, 75 were held solely because
  a worker failed a control. Preserve individual marks and reasons even on
  favorable rulings. The other examples have no new release approval.

A separate source trace matched all 553 curated OpenHermes rows to the
two original pinned shards. All 1,106 turns were preserved. No upstream
row had a system message or custom instruction. An unexpectedly child-directed
or didactic response in this pool cannot be explained by system text removed
by this adapter. Earlier processing before those shards remains unknown.

## Is there enough supply?

Use the allocation for 16,777,216 plus the builder allowance of 36,045
scored positions. Subtract each source's quota and prior direct exclusions
from its entire verified supply. The resulting **spare** assumes that every
unused eligible position passes. It takes no additional packing, family,
control or replacement loss. The table reports 100 observations per source.
FF and UU are joint failure and joint uncertainty. Mixed includes every
disagreement. Observed loss, spare, projected loss, standard error (SE) and
net are in scored positions. Net equals spare minus projected loss.

| Source | Survivors | Lost / 100 | FF | UU | Mixed | Observed loss | Spare | Projected loss | SE | Optimistic net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| helpsteer2 | 1,022 | 39 | 23 | 2 | 14 | 10,647 | 15,020 | 108,812 | 14,675 | −93,792 |
| no_robots | 3,632 | 35 | 22 | 3 | 10 | 5,631 | 16,737 | 204,518 | 33,676 | −187,781 |
| smoltalk2_openhermes | 491 | 47 | 25 | 2 | 20 | 11,751 | 9,738 | 57,697 | 6,470 | −47,959 |
| tulu3_oasst1 | 344 | 19 | 7 | 2 | 10 | 4,814 | 12,470 | 16,560 | 3,562 | −4,090 |
| tulu3_wildchat | 1,983 | 43 | 26 | 2 | 15 | 14,422 | 31,213 | 285,988 | 40,756 | −254,775 |
| smoltalk2_rewrite | 10,820 | 24 | 11 | 0 | 13 | 2,869 | 124,077 | 310,426 | 65,100 | −186,349 |
| smoltalk2_summarize | 14,710 | 35 | 16 | 1 | 18 | 868 | 18,528 | 127,683 | 18,419 | −109,155 |
| opencodeinstruct | 42,693 | 12 | 4 | 4 | 4 | 1,605 | 120,905 | 685,223 | 203,662 | −564,318 |
| smoltalk2_hermes | 261 | 6 | 1 | 0 | 5 | 918 | 7,032 | 2,396 | 853 | 4,636 |
| squad_evidence | 15,162 | 4 | 3 | 0 | 1 | 213 | 9,164 | 32,295 | 16,381 | −23,131 |

Each sampled row contributes its scored length if the first two readers
withheld it and zero otherwise. In a source with `N` surviving rows and
`n` sampled, multiply the mean by `N`. The estimated variance of that total
is `N² (1 − n/N) s² / n` with sample variance `s²` including the zeros.
Sum the variances across sources for a rough sampling interval. This treats
row labels as fixed and sources as independently sampled. It omits reader
clustering, control failures and key uncertainty. Sparse results in small
cells are especially imprecise. The intervals describe the cost of this
screen, conditional on those assumptions.

| Population | Surviving rows | Spare | Projected loss ± 1.96 SE | Net | Net removing only FF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural dialogue | 7,472 | 85,178 | 673,576 ± 108,511 | −588,398 | −315,922 |
| Rewriting and summaries | 25,530 | 142,605 | 438,109 ± 132,605 | −295,504 | −84,268 |

OpenHermes already lost 11,751 positions on first votes alone. This is
2,013 more than the entire spare supply, **without extrapolation**. Including
the other diagnostic holds raises the loss to 13,300 and the deficit to
3,562. Even removing just joint failures in the projection leaves both
groups short. That sensitivity calculation confers no permission to admit
mixed or uncertain cases. No larger review of this pool can solve the
observed shortfall under the fixed source allocations.

## Generated examples

### What was present in the reviewed preview?

We restored the exact preview and its order, reconstructed the body IDs
and supervised positions from all 177,418 reader records and matched every
wire digest. We applied the new checks to the 64,014 generated records
with 6,355,799 scored positions in that preview. The [receipt](sft_v9/template_checks.json)
records the first failed check for each affected row, including its
source, exposure and the first example position for that check.

| First check triggered | Rows | Scored positions | Interpretation |
| --- | ---: | ---: | --- |
| Product and subtraction verification | 368 | 39,163 | The task requested a check. The response only calculated forward. |
| Fraction verification | 158 | 41,865 | The response omitted a check of the sum. |
| Savings label | 660 | 77,340 | The label described a weekly amount but the calculation covered several weeks. |
| Checksum positions | 207 | 20,543 | Counting before or after filtering gives different answers in every case. |
| Warehouse action | 1,745 | 504,503 | The request included ordering with read-only tools. Clarifying the request to a quote left 12 negative budgets. |
| Note dependencies | 2,350 | 104,861 | A report count or review appears before its introduction or without one. |
| Quoted keyword case | 1,103 | 112,834 | The quoted form conflicts with the requested capitalization. |
| Clock convention | 669 | 176,213 | The new rule makes the time convention explicit. Some old problems are already clear. |
| Legacy Python syntax | 1,565 | 174,362 | The new prompt parser cannot verify these earlier contracts. |

Do not total these as a defect estimate. The first five checks identify
specific missing verifications, misleading labels or conflicting readings.
The note, keyword and clock checks also protect prompt quality. Following
an awkward list exactly can still be correct. A parser exception alone
says nothing about a program's correctness. No historical program ran.
The checksum check compared the two sums independently. All 207 traces
fit the original-position interpretation after clarifying the prompt.

### What passed after changing the generators?

We checked the generators separately from the mixed corpus. The full-size
generated portion used identical input and builder digests on two runs,
with 9,801 frozen evaluation exclusions. The two ordered streams matched
exactly. The [receipt](sft_v9/template_checks.json) records hashes, coverage
per source and family, CPU outcomes and the controls. The final
[wire check](../../tests/sft_wires.py) matched all 63,738 generated
examples to the body IDs and masks of the repaired allocation. No program
execution is needed to run the static checks.

| Area | Rows | Scored positions | Independent check |
| --- | ---: | ---: | --- |
| Math | 24,842 | 3,026,391 | [27 visible families](../../tests/sft_math.py), units, stage labels, column work, exact fractions, substitutions, checks and boxed results |
| Chat | 22,344 | 1,345,067 | [16 formats](../../tests/sft_chat.py), factual relations, revisions, note dependencies, count, case, time and placement |
| Tools | 3,314 | 672,793 | [Action traces](../../tests/sft_actions.py) for 1,742 warehouse quotes and 1,572 Python tools, including arguments, references, observations, totals and budget boundaries |
| Grounded | 5,117 | 638,933 | [Active evidence](../../tests/sft_actions.py), 3,838 supported answers and 1,279 abstentions including document IDs and intermediate arithmetic |
| Python | 8,121 | 672,618 | [Prompt-derived probes](../../src/aro/data/posttrain_python_checks.py) for 1,863 basic, 3,341 broad and 2,917 contract functions |
| Total | 63,738 | 6,355,802 | All checked rows passed in the two final replays |

Changes to generation and problem grouping affect which rows fit the quota.
These draws cannot measure a before-and-after error rate.

- An earlier exploratory draw had 662 misleading savings labels. The exact
  preview above had 660. Training now names the time span, verifies both
  operations on request, uses an explicit clock, introduces the subject of
  dependent notes and spells each keyword in the required case.
- The warehouse prompt now asks for a quote with a nonnegative budget.
  The checksum prompt specifies original character positions. Preserve
  legacy evaluation wording and check the split before wording changes.
  Test long action paths independently. Only four-step warehouse paths
  occur in the selected short allocation.
- [Split checks](../../tests/test_posttrain_template_splits.py) exercise
  equivalent visible problems across generated variants. The generator
  now groups interchangeable factors, equivalent ratio tasks, paired
  quotient and remainder questions, and similar tasks that reveal the same
  work. Ensure the displayed denominator governs fraction difficulty.
  The program tests cover duplicate values, representation, zero and empty
  cases, ties, boundary operators and when to count positions or gaps.
- On two uncached, isolated CPU rounds at both seeds 42 and 43, all 1,572
  Python tool observations were accepted and their one-off alternatives
  rejected. All 8,121 reference functions passed and all 8,121 deliberate
  faults failed. Checks included 5,262 shown examples and 48,432 additional
  prompt-derived probes. The 2,917 contract negatives memorized all built-in
  examples, including any shown. The new probes distinguished them. Static
  inspection preceded execution. Replaying the two receipt sets found no
  unresolved outcomes or differences. Both teardown checks were empty.
  The two CPU stages added $0.248999, taking the campaign CPU ledger to
  $1.384169.
- No duplicate group or tracked held-out or negative match appeared against
  the earlier exclusion inventory. We also checked the generated output
  against the 350 new holds for full records, actions, code bodies, calls and
  long user and assistant text. No such exact match was found. Variants and
  semantic leakage still need review on the actual mixture.

This is evidence about a particular generated allocation. It leaves unseen
parameter combinations, the imported candidate, actual scheduled rows and
the model's behavior unmeasured. A fresh candidate requires the same checks
on its own rendered output and isolated replay for executable tasks.

## Decision and next eligible action

Do not launch the 32,302-row remainder, draw a confirmation sample on
preview 3, spend the reserved future data, shrink dialogue or approve a
training run. A new candidate requires additional verified supply or a
documented source change. Reconcile the known holds and test headroom
before requesting more reviews. Establish the key independently, test any
material change to the procedure on fresh cases, and record the new stopping
decision before expanding. The [coordinator procedure](SFT_V9_REVIEW.md)
and [residual limits](SFT_V9_RESIDUAL.md) apply at both preview and schedule.
No claim about the resulting model follows until training and held-out
evaluation are separately qualified and executed.
