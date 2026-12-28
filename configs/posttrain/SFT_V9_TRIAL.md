# CD2 private SFT comparison

Decision of 2026-12-28 UTC, before the new draw. Finish one comparison
against v5 with the available reviewed examples. The earlier [strict
decision](SFT_V9_RESIDUAL.md), both failed qualifications and the three held
previews stand. The user authorized the original quality limits for this
private comparison. This decision does not authorize publication.

## Exposure

Start at cooled CD2 step 160,000. Use one fixed set of 16,777,216 scored
assistant tokens, rounded up to a complete update. Plan two passes with a
different order on the second pass, one learning rate schedule and a
checkpoint at the pass boundary. Count the repeated exposures explicitly.
Use the last checkpoint as the sole challenger. Use the midpoint only for
diagnosis. Make no comparison between independently cooled 16M and 33M
models. Preserve v5 unless the new model improves held-out performance.

Retain the [five domain shares](SFT_PLAN.md#candidate-data-mix), including
10% natural dialogue, and prioritize follow-up turns. Shift 0.05 percentage
points from OpenHermes to WildChat and 0.05 from Hermes tools to Synth-APIGen
to accommodate exclusions. Preserve the 10,366 future reservations and the
held-out panels. Import only previously screened passes, including exact
approval identities and matching verification receipts. Apply all 2,304
historical holds and check linked units and controls. Use the repaired
generator and independently tested templates. Exclude related defects,
leakage, broken targets and unresolved rulings. No new sourcing campaign.

## Decision rule

The original gross rejection thresholds apply once to this trial. Use a
fresh stratified blind preview with seed 451275 and a separate audit on the
packed schedule with seed 451381. For each draw take 20 per source plus 80
for every imported source with at least one point of the mixture and for
local_if. Check at least 300 generated rows. Review targeted cases separately.
Two passes over the same examples give identical prevalence by row and by
scored position. Check the second pass is an exact permutation.

Require weighted point estimates including all uncertainty of at most
10% of rows and 12% of scored positions. Within the sample, at most 1% of
generated rows, 10% of imported Python rows and 12% of imported math rows
may fail or be uncertain. Give no credit for removals in these checks and
charge all replacements as adverse exposure as well. Report uncertainty.
These are screens for a private experiment. They cannot certify a 1% or
2% population error rate.

Use the [reader guide](SFT_V9_REVIEWER.md) and [evidence checks](SFT_V9_REVIEWER_CHECKS.md).
Use both independent Sol medium roles on every draw and diagnostic item.
Astra medium independently checks disagreements and adverse generated
agreements before adjudication. Keep all adverse examples out, including
favorable adjudications. On two earlier challenges no defective control was
jointly accepted, but both procedures rejected too many valid controls.
Accept that loss in these bounded samples. Do not use the earlier procedure
to certify individual rechecks of the entire import pool. Review each
addition twice. Stop on a failed limit or a systemic problem. Preserve the
original draws and check exact membership, wire, loss mask, independent
rebuild and realized exposures after any isolated replacement.

Require an independent context-free full SFT review, repair important
findings and repeat review after changes before training. Retain the
[training, retention, cost and evaluation controls](SFT_PLAN.md). Evaluate
v5 and the final candidate on the same development tasks. Require the
development gate, positive transfer delta and no transfer skill loss above
two percentage points for replacement. Treat an interval spanning zero as
inconclusive. Keep release and locked confirmation separate. No preference
or RL training in this comparison.
