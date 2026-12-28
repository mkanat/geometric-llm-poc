# CD2 v10 private SFT

**SFT completed on 2026-12-28.** The final checkpoint contains 4,260
optimizer updates on 109,730,015 supervised tokens. The first 3,120
updates ran in strict FP32. The user stopped the run over cost, then
authorized finishing on the optimized Hopper path after a cheap pilot.
See the [training results](#training-results) and [run ledger](../../src/aro/EXPERIMENT_LEDGER.md#v10-sft-complete-2026-12-28-2338-utc).
V5 remains the configured preference parent.

The model started from cooled CD2 at pretraining step 160,000. Compare
only the final cooled v10 checkpoint with v5 on the same development
panel. Keep preference training, RL and public release separate.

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

AdamW uses weight decay 0.01, clip norm 1, 128 warmup steps, peak LR
3e-5 and a 426-step cooldown to 3e-6. All updates run on four H100s with
TF32 and FP8 disabled. The original strict FP32 run used eight one-row
microbatches per GPU and reached 4,267 packed positions/s per H100 in
calibration. The last durable step was 3,120 with 80,384,029 scored
tokens. The next 14 logged updates fell outside the checkpoint.

The continuation restores the original model, optimizer, RNG, schedule and
data cursor, then processes 1,140 updates with the V5 training path. This
uses a compiled backbone, fused attention and geometry, selective BF16,
FP32 master weights and one microbatch of eight 2,048-token rows per GPU.
The readout scores only assistant targets. Invariant diagnostics and the
development evaluation run in strict FP32. A Triton scalar query gradient
bug found during repeatability checks required one pipeline stage for that
contraction. See the [reproduction and
pilot](../../src/aro/EXPERIMENT_LEDGER.md#v10-kernel-correction-and-cheap-checkpoint-pilot-2026-12-28-utc).

The original optimizer digest begins `cee2efde`. A separate disposable
one-H100 replay verified exact repeatability and reload. Require four
distributed updates to agree with the earlier target counts and stay
within 0.01 absolute loss and 15% relative gradient norm change on each
batch, with at least 25,000 warm packed positions/s per GPU. Measure
distributed throughput after the cold update and before step 3,125.
Each call has an upper limit of 1,800 seconds. Checkpoint every 600
updates, on a 540-second timer, at quarter milestones and at segment ends.
The budget allows $2 for the transition checks and $8 for the remaining
training. Price the next call with 20% headroom and a checkpoint margin.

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
| Original training plan | `a84974569a5aaa66812c42c329fed2b8a45953e79e7f9aeabdb43e460222a633` |
| Continuation plan | `b14f5aa7ff53ce4566d4f46974537fbf03a3056302c62f2e5507f6ddae87ab12` |
| Development panel | `5bd79cb2faf217884114c0a4ac8adc9a872afe9c80be285405d0c308cc2ddeac` |
| Development driver | `b957dcf0ff75a50c7b3ccbda1d15d1edcfefed247dbc5bf1efb066e2c6cb8cfe` |

## Training results

The [continuation](https://modal.com/apps/avatraxiom/main/ap-CxTGQ5KohAtYmeIeGsfSyi)
processed 29,345,986 supervised tokens in 811 seconds on four 80 GB H100s,
including startup, numerical probes, saves and teardown. The 14 steps
past the stopped checkpoint were recomputed with the same target counts,
positions and learning rates. Their 353,440 targets count once. The largest
loss difference across those batches was 0.000135 and the largest relative
change in gradient norm was 1.13%.

| Segment | Supervised tokens | Warm positions/s per H100 | Overall positions/s per H100 | Overall targets/s per H100 | SFT cost per million targets |
|---|---:|---:|---:|---:|---:|
| v5 | 100,675,063 | 32,912 | ~22,236 | ~8,604 | $0.149 |
| v10 before stop | 80,384,029 | 4,267 | 3,457 | 1,359 | $0.918 |
| v10 continuation | 29,345,986 | 34,645 | 23,031 | 9,046 | $0.136 |

The v5 rates use its calibration and recorded spend at the campaign rate.
Overall v10 rates divide committed output by elapsed app time across all
four GPUs, including the interrupted app. Warm v10 continuation rates
include four-rank communication and logging on steps 3,122–3,124. Those
steps averaged 12,504 supervised targets/s per H100. The combined
execution changes improved end-to-end throughput by 6.66×. Precision,
kernel selection, microbatching, readout and restart overhead all changed.

The full audit covers 4,260 updates, 112 intervals, 92 sampled diagnostics
and 18 probes. The maximum pre-clip gradient norm was 0.95151. There were
zero skipped or clipped updates. Maximum Sim(N) error was 1.529e-5. All
probes qualified. The existing warning about final-layer displacement
persisted. On the 192-token probe the value was 7.163 on the cooled
parent, 8.078 before the transition and 8.064 at completion. The learning
rate ended at 3e-6. The mean of the last 50 batch losses was 0.299048.

| Training NLL | Per supervised token |
|---|---:|
| Chat | 0.752460 |
| Python | 0.328936 |
| Grounding | 0.071602 |
| Math | 0.235914 |
| Tools | 0.044210 |
| Overall | 0.363598 |

The final checkpoint pair is in private volume `aro-runs` under
`posttrain/aro717-cd2-v10-hopper2/attempts/v10-fasttrain01/`.
The worker hashed both files. A local CPU reload verified the inference
digest, model identity, data lineage and all 717,923,913 parameters.

| Artifact | SHA-256 |
|---|---|
| `checkpoint_step_004260.pt` | `cf949f0c3df795fd064477b299f016fc566b177463223434150b9b5626a854c0` |
| `resume_step_004260.pt` | `998b3c2c5a3ce04571ec315172d5e20c8dfb4515bc6dfb4b55c123861c2b70f7` |
| `completion.json` | `7d5a6e69a819afd0f891170aeb2c9802a499f713e45baac9ffedbe5212b15b8f` |
| Combined optimizer trace | `872caf096c7af744bd9938f7f4c904b8d192025c2d49df0fec3bd2ff1456c2d9` |

## Independent review and recovery

Two independent final reviews cleared the original data and training plan
for private qualification. The user waived a further independent review
for the Hopper continuation. Reviewers checked all six final exclusions, the unchanged
survivors, the global loss denominator, the restore path and the development
comparison. The first launcher had allowed a single multi-hour dispatch.
The corrected launcher limits every training call to 1,800 seconds and
prices every planned restart. The local tests covered the full segmented
schedule, deadline refusal, lost responses, altered receipts, repeated
interruptions and the evaluator.

The private Modal volume `aro-runs` holds the complete training inputs at
`posttrain/data/pt_cd2_v10`. The [CPU verifier](https://modal.com/apps/avatraxiom/main/ap-P5IQiyFtgAjQIhietKERTu)
checked all files, the base weights, tokenizer and probe. A separate
download into an empty directory reproduced all eight file hashes and the
per-update mask schedule. This restores the exact training inputs without
repeating the reviews. It depends on access to the private volume.

The local Git recovery branch `recovery/aro-sft-v10-plan` preserves the
reviewed runtime and plan at `9457a751`. A clean checkout of that commit
with the project environment and volume access can verify the data as
follows. Use a new working directory for the restored release.

```bash
set -eu
umask 077
export PYTHONPATH=src:.
dest=$(mktemp -d)/pt_cd2_v10
.venv/bin/modal volume get aro-runs posttrain/data/pt_cd2_v10 "$dest"
.venv/bin/python -B - "$dest" <<'PY'
import sys
from pathlib import Path
from tmp.sft10.train import contract

plan = contract.read_json(
    Path("tmp/sft10/prod04/plan.json"),
    expected_sha256="a84974569a5aaa66812c42c329fed2b8a45953e79e7f9aeabdb43e460222a633",
)
contract.verify_plan(plan)
contract.validate_build(Path(sys.argv[1]), plan, full=True)
print(plan["exposure"]["scored_tokens"])
PY
```
