# CD2 private SFT comparison

The [completed private trial](SFT_V9_TRIAL_RESULTS.md) used the following
one-time exposure and screening rules. Both earlier reviewer qualifications
failed. These thresholds applied only to this comparison.

## Exposure

Start at cooled CD2 step 160,000. Use one fixed set of 16,777,216 scored
assistant tokens, rounded up to a complete update. Plan two passes with a
different order on the second pass, one learning rate schedule and a
checkpoint at the pass boundary. Count the repeated exposures explicitly.
Use the last checkpoint as the sole challenger. Use the midpoint only for
diagnosis. Make no comparison between independently cooled 16M and 33M
models. Preserve v5 unless the new model improves held-out performance.

Retain the five domain shares, including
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

Two readers checked each draw. Disagreements and adverse generated
agreements received independent adjudication. All adverse examples were
excluded. Selection required a passing development gate, positive transfer
delta and no transfer skill loss above two percentage points.
