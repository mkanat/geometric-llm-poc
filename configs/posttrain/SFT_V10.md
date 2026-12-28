# CD2 v10 private SFT

**Train the 717M model for one pass on 109,730,015 scored tokens.** Start
from cooled CD2 at step 160,000. Challenge the configured v5 checkpoint
using only the final cooled v10 checkpoint on the same development panel.
Keep preference training, RL and public release separate.

## Why run v10

The [v9 comparison](SFT_V9_TRIAL_RESULTS.md#development-decision) dropped
from 89.32% to 58.16% on the primary development metric after two passes
over 16.78M scored tokens. That comparison changed scale and composition
together. It did not establish that cleaning the data caused the decline.
The largest shortfalls were final tool JSON, answerable grounding and math.
V10 restores full-scale exposure, keeps the v9 corrections, and adds
supervision for those tasks. Math has the most room to improve on v5.
V5 already solves all 96 answerable grounding cases and 126 of 128 tool
cases.

### Blind comparison before the last cuts

Sixteen independent Sol readers at medium effort each received 44 shuffled
examples with origin and control status hidden. Each queue contained 16 draws
per corpus sampled in proportion to scored tokens, four uniform rows per
corpus, and four older reference checks. Sampling used replacement and seed
6731071. The incumbent population was the 773,417 examples and 100,675,063
scored tokens v5 actually used. The v10 proposal at this point contained
1,149,144 examples and 112,413,621 scored tokens.

| Population | Draw | Flagged | Uncertain | Flagged share |
|---|---|---:|---:|---:|
| v5 | By scored token | 85/256 | 2 | 33.20% |
| v10 | By scored token | 36/256 | 0 | 14.06% |
| v5 | Uniform row | 19/64 | 1 | 29.69% |
| v10 | Uniform row | 6/64 | 0 | 9.38% |

The primary draw measures the chance that a scored token belongs to a
demonstration a reader judged materially defective. It gives every token
in that example the same verdict. Fourteen of 16 readers flagged fewer v10
demonstrations on that draw, one tied and one flagged more. They flagged
31 of 32 earlier failure controls and 3 of 32 pass controls. These are
fallible judgments. Some objections involve extreme inputs or a valid tool
call awaiting its result.

The biggest improvement was in chat, with 11 of 79 v10 examples flagged
versus 42 of 75 v5 examples. Code remained harder, with 19 of 56 versus
33 of 83. In math the counts were 5 of 88 versus 6 of 69. Small domain draws
are descriptive. The practical case for training comes from the overall
difference, the targeted repairs, and restored breadth of exposure. It
does not establish the final defect rate or predict a checkpoint win.

## What is in the packed pass

| Domain | Conversations | Scored tokens | Share |
|---|---:|---:|---:|
| Chat | 315,716 | 27,374,076 | 24.95% |
| Python | 273,617 | 26,681,415 | 24.32% |
| Math | 402,913 | 41,055,856 | 37.42% |
| Grounding | 91,320 | 6,983,061 | 6.36% |
| Tools | 44,968 | 7,635,607 | 6.96% |
| Total | 1,128,534 | 109,730,015 | 100% |

- The v9 schedule contributed 16,761,312 scored tokens, 99.90% of one
  original pass after exclusions. Screened v8 material supplied 51,590,279
  and additions or repairs supplied 41,378,424. The selector prioritizes
  v9 and excludes historical adverse examples, linked spans, repeats and
  held-out matches. V5 supplies the comparison population.
- Imported Python kept its prior isolated test evidence. Static checks
  removed risky interfaces, repeated bodies, problematic validation,
  large-input and nesting cases. Upstream tests do not establish correctness.
  The new dialogue includes grounded edits and follow-ups, revised list
  scenarios and screened natural conversations. Revised grounding examples
  disambiguate conflicting bookings. Tools include complete calls with
  observations and final structured results.
- The blind draw prompted removal of 55 flagged or shared examples and a
  final cut concentrated on imported Python. The packed reviews and a
  related-example scan prompted six further deletions totaling 609 scored
  tokens. The final build introduces no replacement rows.
- Locally generated sources account for 65,539,426 scored tokens. V10 has
  more math and less chat than v5 and gives up v5's non-Python code coverage.
  Counting each exact sequence of assistant targets once across prompts
  leaves 107,985,118 tokens. Shared patterns and paraphrases remain possible.
- A full replay compared every packed conversation, its tokens and its mask
  to the selection. The expanded scan found zero exclusions against 29
  pinned artifacts. It recovered 30 historical v5 positive controls. The
  scan includes 19 historical splits and 57,960 historical rows. It does not
  rule out paraphrases or every short raw overlap.

## Execution and assessment

The release contains 136,320 windows at length 2,048. Each global update
consumes 32 windows with a single loss denominator over assistant targets.
One pass takes 4,260 updates and 279,183,360 forward positions. Role headers,
tool observations, padding and separators are masked. Packing preserves
whole records. There is no repeated epoch or unscheduled tail.

Use four H100s, strict IEEE FP32 with TF32 disabled, compiled layers and
fixed-shape CUDA graph replay. AdamW uses weight decay 0.01, clip norm 1,
128 warmup steps, peak LR 3e-5, and a 426-step cooldown to 3e-6. The
qualification uses four disposable updates from the cooled base. Production
starts fresh and must reproduce the four step records before advancing.
Each call has a maximum duration of 1,800 seconds. Checkpoint every 120
updates with a 540-second timer, at quarter milestones and at segment ends.
Keep the global clock and optimizer state across segments. The controller
reserves the next call and prices all remaining work with measured timings
and 20% headroom. The guard is $150 through SFT with an additional $10 for
assessment.

Compare the final model to v5 on the frozen 1,152-case development panel.
The primary score averages the math, answerable grounding and tools pass
rates. Use 10,000 paired group resamples with seed 42. Report all other
cells, duplicated bullets, exact raw bits per byte and retention. A
development win requires a higher primary score than v5 and passing the
existing development checks. Review material regressions before changing
the preferred research checkpoint. Keep the locked panel untouched.

| Identity | SHA-256 |
|---|---|
| Cooled CD2 | `c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200` |
| v5 | `f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643` |
| B01 | `0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849` |
| Packed manifest | `459dd8b645ecaca7d5e8b0b3a2221c305f237021c3bcdf38d0431997407ad048` |
| Ordered token and mask digest | `44e28a13584fa851bbc81a022de0eb45afc1683a5416160a7f6118cd41b5d634` |
| Training plan | `a84974569a5aaa66812c42c329fed2b8a45953e79e7f9aeabdb43e460222a633` |
| Development panel | `5bd79cb2faf217884114c0a4ac8adc9a872afe9c80be285405d0c308cc2ddeac` |
| Development driver | `4c3115ac8f56284c01b12a285dc356624972c85f5fa074f9daefcf233f4a6796` |
