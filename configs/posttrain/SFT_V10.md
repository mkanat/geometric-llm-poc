# CD2 v10 private SFT

**Historical record.** See the [current SFT decision](README.md) and [completed public comparison](SFT_PUBLIC_RESULTS.md).

**V10 finished on 2026-12-28 and improved the primary development
score from 89.32% to 93.23%. It missed the chat gate.** V5 remains the
[configured preference parent](campaign_pref.json). Keep the cooled v10
checkpoint for research. No preference training, RL, locked comparison
or public release evaluation ran as part of this trial.

See the [chat diagnosis](SFT_V10_CHAT_DIAGNOSIS.md), [revised capability tests](SFT_CAPABILITY_EVAL.md) and [public evaluation plan](SFT_PUBLIC_EVAL.md).

The model started from cooled CD2 at pretraining step 160,000. The first
3,120 updates used strict FP32. The user stopped training over cost, then
authorized finishing on the optimized Hopper path after a cheap pilot.
Only the final, cooled checkpoint was scored. See the [training
results](#training-results) and [run ledger](../../src/aro/EXPERIMENT_LEDGER.md#v10-sft-complete-2026-12-28-2338-utc).

## Development decision

The [matched evaluation](https://modal.com/apps/avatraxiom/main/ap-jyn09JsrOJEgUbh6A40gyz)
scored 1,152 cases on one H100 with the frozen v9 development scorer and
archived controls. Local replay verified the comparison and all 256 chat
transcripts. V10 gained **3.91 percentage points** over v5 on the equal
mean of math, answerable grounding and tools. The paired 95% interval was
+1.56 to +6.25 points across 352 cases in 320 groups, using 10,000 grouped
resamples with seed 42. V9 scored 58.16% on this measure.

| Development passes | Cases | v5 | v9 | v10 | v10 gains / losses vs v5 |
|---|---:|---:|---:|---:|---:|
| Chat, status note | 128 | 128 | 115 | 0 | 0 / 128 |
| Broad chat | 128 | 107 | 106 | 117 | 21 / 11 |
| Code | 128 | 128 | 128 | 128 | 0 / 0 |
| Broad code | 128 | 123 | 111 | 116 | 1 / 8 |
| Grounding, answerable | 96 | 96 | 70 | 96 | 0 / 0 |
| Grounding, missing | 32 | 32 | 32 | 32 | 0 / 0 |
| Math | 128 | 89 | 64 | 102 | 17 / 4 |
| Preference task | 128 | 128 | 128 | 128 | 0 / 0 |
| Python tool | 128 | 124 | 128 | 128 | 4 / 0 |
| Tools | 128 | 126 | 66 | 128 | 2 / 0 |

All 1,152 v10 answers had valid stops. All 128 tool chains were valid.
Math levels 1, 2 and 3 scored 41/43, 23/43 and 38/42. Eight math answers
were unreduced fractions. Of 12 broad code failures, eight tried to
compare integers and strings with `<=` and four were output mismatches.
Across the entire panel v10 passed 975 cases and v5 passed 1,081. The
primary score omits chat and code, so it cannot settle these tradeoffs.

| Retention | Cooled CD2 | v5 | v9 | v10 |
|---|---:|---:|---:|---:|
| Raw bits per byte | 0.832888 | 0.841529 | 0.842970 | 0.845023 |
| Development multiple-choice mean | 55.76% | 56.93% | 57.32% | 56.64% |

V10 raw bits per byte rose 1.46% against cooled CD2, within the 2% limit.
All four checkpoints used 262,144 raw targets and 32 long documents.
Four strict decoder graph replays were exact for v10. The maximum
probability error was 3.70e-6, with no top-choice changes. The comparison
digest is `2f9def505aa2f286805ca9bcbc478ad6dc698d9072203166b358c187d6691068`.

### Why chat failed

The sole formal failure was the 95% minimum on short status notes. The 128
prompts share one template with a varying identifier. V10 copied the
required header every time, wrote one dash bullet instead of two, and
ended normally. There were two distinct bodies. One appeared 127 times.
The recorded answers, raw stops and exact scorer agree. There were zero
formal passes on which to compute duplicate-bullet rates.

The broader chat panel tested several formats. On key-value responses
v10 passed 26/26 versus 14/26 for v5. Both passed 40/40 numbered lists.
On bullet requests v10 passed 51/62 versus 53/62. Seven responses had
one extra line, three were one line short and one had the wrong heading.

Two local checks help interpret this result.

- The final chat selection contains 357,325 assistant turns. Neither
  stock sentence was present verbatim. There were 4,326 answers with
  one leading line followed by two distinct dash bullets. This count
  establishes exposure to the format. It cannot identify the cause.
- A post hoc CPU diagnostic used eight new pairs of sentences. Each
  request asked for verbatim copying into two dash bullets, once with a
  heading and once without. Both checkpoints used the same 16 requests
  and greedy decoding, capped at 96 tokens. Without a heading v10 met
  the exact requirements on 7/8 and v5 on 5/8. With a heading v10
  passed 1/8 and v5 passed 0/8. This small check suggests a broader
  weakness with combined constraints. It carries no weight in the
  original score or gate.

### Cost

| Phase | Modal metered | Conservative bound |
|---|---:|---:|
| Before the stop | $74.94 | $79.05 |
| Pilot, diagnostics and CPU verification | $1.19 | $1.73 |
| Remaining training | $4.09 | $4.33 |
| Matched development evaluation | $0.51 | $0.80 |
| Total after the stop | $5.79 | $6.86 |
| Entire v10 run | $80.73 | $85.91 |

The 23:49 UTC billing read includes trailing training charges and the
separate verifier app. All 386 verifier sandboxes finished and the final
container list was empty. The evaluation took 397 seconds. The controller
reserved $6.42 for training and settled the run at a conservative $4.33.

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

The comparison uses the frozen 1,152-case development panel.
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
| v10 continuation | 29,345,986 | 34,645 | 23,031 | 9,046 | $0.139 |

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

Fetch the [replay tag](README.md#replay-a-historical-run) before using these revisions.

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

Revision `bf8cc85d121e` preserves the reviewed runtime and plan. A clean checkout of that commit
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

### Restoring the finished model

Revision `500c3ad16f72`
contains the optimized source, corrected kernel, pilot evidence, both
training plans, step logs, final milestone, probe reports and checkpoint
receipts. A clean export reproduced the full audit and CPU model reload.
The multi-gigabyte weights and corpus stay on the private volume. Access to
the original volume and the project Python environment is required to
repeat the download.

From that recovery checkout, run the following in a new directory for
the saved model. The audit and CPU reload launch no remote compute.

```bash
set -eu
umask 077
export PYTHONPATH=src:.
dest=$(mktemp -d)
attempt=v10-fasttrain01
prefix=posttrain/aro717-cd2-v10-hopper2/attempts/$attempt
file=checkpoint_step_004260.pt
.venv/bin/modal volume get aro-runs "$prefix/$file" "$dest/$file"
.venv/bin/python -B -m tmp.sft10.finish.audit
.venv/bin/python -B -m tmp.sft10.finish.verify_restore \
  --attempt "$attempt" --checkpoint "$dest/$file"
```

The scoring summary, scripts and billing receipts are at revision
`6e9ce82e6bb9`. The private volume holds the
complete development evidence in
`posttrain/aro717-cd2-v10-hopper2/evaluations/v10-dev01/`. See
`tmp/sft10/eval/README.md` at that revision for the frozen scorer and
offline replay procedure.

The working copy uses `tmp/sft_v10_data/checkpoint_step_004260.pt`.
For cost comparisons use the provider reports. The `spend_usd` field inside
the checkpoint reflects training time accounted for by the worker. The
provider also charges for time outside the optimizer loop.
