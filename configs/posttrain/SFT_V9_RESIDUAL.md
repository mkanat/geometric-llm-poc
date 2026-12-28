# Residual quality decision for CD2 SFT

Frozen 2026-12-28 UTC before the revised blind screen. This decision applies
to the next repaired candidate. Preview 3 is already ineligible. Retain the
[earlier evidence](SFT_V9_CORPUS_AUDIT.md) and [review procedure](SFT_V9_REVIEW.md).
Keep this document away from blind readers.

## Risk budget

Count a demonstration once if any supervised turn, reasoning trace, action,
observation-dependent conclusion or required termination has a material error.
Charge all its scored positions. Include broken interfaces, missing required
results, unsupported additions and changes of actor, certainty or scope.
Allow harmless compression, valid alternatives and invited creative license.
Resolve disputes against the original task and a checkable witness. Count
unresolved uncertainty as defective for admission. Report failures separately.
Exclude any item with an adverse vote and demonstrably affected variants even
when the adjudication is favorable. Known errors, leakage and unresolved
recurring mechanisms block release.

Require **at most 1% of rows and 1% of scored exposure** globally and within
generated data. Require **at most 2% by each measure** separately in natural
dialogue, rewriting and summarization combined, and imported Python.
Retain the existing independent source checks and inspect every stratum.

This is an engineering loss budget. A point of the mixture is 167,772 scored
positions at the 16,777,216 target, comparable to the entire Python tool
allocation and to the planned domain tolerance. More exposure to defective
demonstrations than that could consume the equivalent of a complete skill
allocation. The row limit protects short turns. Two points inside a 10% cell
use a fifth of this global allowance. Subgroup limits prevent strong examples
elsewhere from hiding a weak import stream. Generated families have independent
oracles, so give them no extra tolerance. The former 10% and 12% global
limits were gross rejection checks. The new limits are stricter than the lower
estimates for the last two previews. They make no claim about an optimal
threshold for model loss.

## Evidence needed to pass

Run a fresh, fixed confirmation on each eligible preview and scheduled
population in addition to the stratified diagnosis. Freeze input hash,
sampler, seed and complete ordered frame before verdicts. For each of the
five groups above (all, generated, dialogue, edits, imported Python) sample
independently with replacement in two ways. Draw a uniform record and draw
a uniform scored position mapped to its containing record. Use 800 draws
**per measure** at the 1% limit and 400 at the 2% limit. Blindly review
each distinct record twice. Keep every draw with multiplicity in its own
calculation. Never replace a dropped observation or mix in targeted cases,
reviewer controls, screen votes or prior-audit outcomes.

Use the exact one-sided binomial upper bound with tail probability 0.025
per test. For two bad draws the lower-tail probability at the limit is
0.01343 for 800 and 0.01312 for 400. Three give 0.04167 and 0.04095.
Thus **stop on a third bad draw in any test**. There is no early pass.
Require every test to pass. For a fixed candidate with any true rate at or
above its limit, passing all requires passing that particular test, with
probability at most 0.025. No independence between tests is needed. Allowing
two phases gives a union bound of 0.05. These decision risks assume fixed,
correct classifications and a genuinely random draw. They do not provide
simultaneous confidence bands or protection against shared reviewer mistakes.
Do not reroll a candidate. A new intervention requires a new decision record.
Preserve all failed attempts.

For isolated changes divide the original upper bound times the original
population size plus full added exposure by the final size. Require that
result and the original bound to pass. Give no credit for removals. Verify
the difference by exact tokens and masks. Material changes require new
audits. Recheck all replacements and the final schedule before training.

## Stop rules for the present investigation

1. Independently check prior misses from both audits. Freeze 48 actual missed
   defects, 24 valid controls and four ambiguous cases for the first challenge.
   Use disjoint presentation orders and fresh Sol medium readers at realistic
   lengths. Joint acceptance of any defective or ambiguous control, any shared
   failure of a valid control or loss of more than two clean examples stops
   scaling. Inspect all misses and lost clean cases. If needed revise once
   and retest on a disjoint panel before considering expansion. Never claim
   prevalence or a guaranteed recall from this enriched challenge.
2. First run a bounded diagnosis on the five natural dialogue sources (100
   per source). Next run the two edit sources (100 each). Also inspect 100
   each of OpenCodeInstruct and SQuAD evidence, which each had at least three
   failures per 100 draws twice, and 100 Hermes tool demonstrations because
   one failure in only 20 leaves its risk unresolved. Preserve prespecified
   pilot membership, complete messages, votes and evidence. Keep only
   unanimous passes provisionally. Resolve differences with a blind Astra
   medium reader and a separate evidence check. Recheck a seeded 10% of
   clean agreements for shared mistakes. Mix hidden controls into each batch
   and investigate any error before relying on its decisions. Failed
   qualification limits the investigation to diagnosis and repair.
3. For each source subtract direct losses from verified available positions.
   Estimate further losses on the remaining preview using sampled **tokens
   lost per record** times the source population. Report sampling uncertainty
   and the optimistic case in which all unused eligible supply qualifies.
   Stop a source's expansion if even the optimistic projection falls short,
   any hard limit is reached, a shared failure persists, or a required audit
   cannot be completed. Keep other bounded diagnostic checks independent.
   Verify new supply and requalify any revised procedure before a larger pass.
   Never use future reservations, weaken the target or silently rebalance
   the 10% dialogue allocation. No GPU work follows from this investigation.
