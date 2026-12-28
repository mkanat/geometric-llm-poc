# CD2 v9 private SFT comparison

**Finished on 2026-12-28 UTC. Keep v5 for preference training.** The
[private trial](SFT_V9_TRIAL.md) completed all 1,580 updates. The
[development comparison](#development-decision) favored v5 by 31.16
percentage points on the primary score.
The original strict decision and the two failed reviewer qualifications
remain in force for broader claims.

## Inputs and audits

Build `pt_cd2_v9_trial_01` has manifest
`2eaee7c0555bbf11d4fea7dc8b50cf0b787bda9be511086cbd671748f88d57e8`.
Use the [recovery records](sft_v9/README.md) and matching upstream data.
A clean export reproduced all 17 input files. Two packings matched on
all content except the elapsed time in the receipt and its completion marker.
The packed data contained 177,100 rows. All token and loss mask identities
were reconciled to the preview. The 33 unused windows hold 230 rows.

| Blind sample | Failures | Uncertain | Weighted rows | Weighted tokens | Rows after charging additions | Tokens after charging additions |
|---|---:|---:|---:|---:|---:|---:|
| Original preview, 1,300 | 104 | 24 | 6.01% | 7.59% | 6.98% | 8.95% |
| Original packed schedule, 1,300 | 118 | 26 | 6.36% | 8.07% | 6.71% | 8.47% |

Each estimate includes uncertain judgments. The 32 and 28 targeted
reviews are separate. Original conservative 95% row intervals extend
to 11.14% and 11.45%. The decision uses point estimates. Neither sample
establishes a 10% upper bound. On the packed draw, the generated,
imported Python, imported math and WildChat counts including uncertainty
were 0/320, 8/100, 6/100 and 34/100. Dialogue remains a clear weakness.

The highest rates and the largest contributions to risk come from
different sources. For example, the Python import has roughly a quarter
of the scored positions. The table uses the original packed draw and
includes uncertainty. The last column multiplies each source's share of
scored positions by the share of sampled positions on adverse rows in
that source. These are contributions to the 8.07% estimate before edits.

| Source | Failed or uncertain rows | Sampled positions on those rows | Contribution in percentage points |
|---|---:|---:|---:|
| OpenCodeInstruct | 8/100 | 9.8% | 2.47 |
| WildChat | 34/100 | 39.9% | 1.46 |
| SmolTalk rewriting | 17/100 | 16.3% | 1.36 |
| No Robots | 23/100 | 23.8% | 0.86 |
| OpenMathInstruct | 6/100 | 7.6% | 0.80 |
| SmolTalk summarization | 20/100 | 22.6% | 0.45 |
| HelpSteer | 24/100 | 24.6% | 0.38 |

Keep the original estimated loss of rows and tokens even for removed
examples. Add every new exposure to that loss and divide by the final
population. The preview charge includes all 1,715 additions (227,755
tokens) after both repairs. In the packed prefix 574 examples left and
621 entered (67,053 added tokens). This includes the previously unused
tail. All admitted additions had two independent passes. Every adverse
vote triggered exclusion. The final mechanical scan rechecked prior
exclusions, held-out identities and masks. It had no new sample.
The blind draws, changes and charges provide the semantic evidence.
Partial matches included common code helpers, numeric lists, schema
definitions and tool arguments. No exact task or complete supervised
answer match was identified. These checks cannot rule out paraphrases.

## Scheduled supervision

Each pass has 790 updates, 176,870 rows, 188,185 assistant actions and
16,777,414 scored positions. The second pass permutes whole global batches.
Both passes together have 103,546,880 packed positions and 33,554,828
scored positions. The schedule digest is
`02e4522367749b2b5dd8a0d6ba51caaafff9335944d2437eeea0854d50b8efd9`.

| Domain | Scored positions per pass | Share | Scored thinking including tags |
|---|---:|---:|---:|
| Chat and instructions | 5,394,895 | 32.156% | 0 |
| Python | 4,866,108 | 29.004% | 0 |
| Math | 4,837,646 | 28.834% | 118,820 |
| Tools | 839,310 | 5.003% | 285,459 |
| Grounding | 839,455 | 5.003% | 488,548 |

Natural dialogue contributed 1,642,458 positions across 7,440 examples,
9.790% of the total against a 10% target. Only 691 had multiple user turns
(161,633 positions). Local examples contributed 6,344,187 positions
(37.814%). All code meets the concise Python filter. Completed tool
interactions account for 696,707 tool positions (83.01%).

## Decision process

On 2026-12-28 UTC a fresh Sol medium reviewer using the shared SFT review
skill at `c42662f` approved the private comparison subject to
[measured qualification](SFT_V9_QUALIFICATION.md) and the existing gates.
The review covered release identity `a7444ec0`, runtime `0fccaf96` and
controller `02c7c805`. It independently reproduced the draws and charges,
replayed the packed wires and checked serving prefixes for dialogue,
warehouse tools, Python calls and grounding. No blocking finding remained.

After the first evaluation quote failed, a second context-free Sol medium
review using the skill at `e3ef938` checked the new runtime `01a92b4f`
and controller `2e194cdb`. The reviewer reproduced the same release,
audits, charges and serialized schedule and checked the revised decoder
and transfer controls. All 110 selected tests passed. Approval
`bd416680ba7f4600f481dfd7b256c1c0840f06b188c52500d6bca3c061b1c3dc`
requires new end-to-end measurements. The source is on local branch
`recovery/aro-sft-v9-evalcal02`.

Use strict FP32 and cooled CD2. Preserve checkpoints
at steps 395, 790, 1,185 and 1,580. Only step 1,580 can challenge v5.
The [development and transfer gates](SFT_PLAN.md#second-decision--does-more-exposure-buy-useful-behavior)
precede locked confirmation. This private experiment grants no release
authority.

## Modal attempts

Costs include settled reservations for earlier CPU work. Preserve the
campaign ledger under `posttrain/aro717-cd2-v9` on `aro-runs`. The first
bundle is in `posttrain/data/pt_cd2_v9_trial_01`, including the private
evidence and transfer panel. The approval digest is
`5accd8fed60d05fe7ec1d1475d790e20472272eefbe6890fb1ba07232bb642b3`.

| Attempt | Result | Charge | Cumulative |
|---|---|---:|---:|
| Earlier CPU work | 15 settled attempts | $1.384169 | $1.384169 |
| `trial-publish01` | Approved data and matched controls verified from the volume | $0.002610 | $1.386779 |
| `trial-evalcal01` | Numerical checks passed. Full evaluation exceeds the phase limit | $0.224993 | $1.611772 |
| `trial-decode-diag01` | Read-only comparison of direct and captured decoding | $0.109513 | $1.721285 |
| `trial-decode-diag02` | Read-only comparison at 32, 64 and 96 rows | $0.121028 | $1.842313 |
| `trial-decode-diag03` | Action parity and long prompts on the integrated decoder | $0.109658 | $1.951971 |
| `trial-publish02` | Verified revised bundle and controls in a separate private directory | $0.001884 | $1.953855 |
| `trial-evalcal02` | Revised evaluation passed strict parity and full budget checks | $0.222271 | $2.176126 |
| `trial-sftcal01` | Four-GPU optimizer, replay and reload checks passed | $1.618024 | $3.794150 |
| `trial-sft01` | Preempted after 464 updates. Verified checkpoint at step 395 | $10.515584 | $14.309734 |
| `trial-sft02` | Completed the 1,580-step schedule and reconciled both segments | $25.105523 | $39.415257 |
| `trial-dev01` | v9 failed development. Retain v5 | $1.664334 | $41.079591 |

### First measured cost

The 80 GB H100 ran strict FP32. Eager, compiled and full-prefix
comparisons had maximum error 5.007e-6 and zero top-choice changes.
At 32 rows, measured positions per second were 1,209 for greedy chains,
1,141 for short greedy answers and 1,117 for sampling. The mean warm
sandbox call took 0.981 seconds. All 18 calls succeeded.

The full generation caps total 13,053,952 positions. The projected cost
was $18.596427 before reserves and $26.231044 including all dispatch
liabilities and headroom, against the $15 evaluation cap. The controller
refused the optimizer trial. Keep these receipts. A faster decoder must
earn independent approval and new measured rates before use.

The original implementation is preserved on local branch
`recovery/aro-sft-v9-evalcal01`. Later uploads of this same corpus
use `posttrain/aro717-cd2-v9/releases/APPROVAL/pt_cd2_v9_trial_01` so
each reviewed implementation retains its original evidence and costs.

Two read-only diagnostics on the cooled parent tested replay of a
single compiled step with fixed cache addresses and variable token and
position inputs. At capacity 1,358 the second test reached 2,420, 3,385
and 3,459 positions/s for 32, 64 and 96 rows. At each shape the direct and
captured versions agreed exactly on the recorded probability vectors and
greedy choices. The 64-row setting saved 15.8 GiB over 96 rows. These
measurements exclude prefill and fixed costs and cannot qualify a run.

The integrated decoder reproduced all greedy and seeded actions, log
probabilities and stops on full and partial probe batches. At 64 rows and
a 2,032-token prefix, a separate greedy comparison matched exactly. The
80 GB H100 allocated 71.16 GiB and reserved 78.01 GiB. A 1,024-token
prefix test at the same capacity verified six graph replays with forced
tokens. That case did not compare returned actions.

The independently rechecked [transfer protocol](SFT_V9_TRANSFER.md)
has digest `105ed6fed0c3b0c97a473579c0f50a6c94f2af393a9de99049f87399765cc9aa`.
It binds the decoder, graph setting and 64-row limit. All prompt, target,
wire, scoring and exclusion files retain their original identities.

### Revised measured cost

The same development panel produced a batch of 64 with 7,771 prompt
tokens and the same 334-token maximum width. All four graph replays
matched direct compiled probabilities exactly. The maximum difference
against eager and full-prefix checks was 6.884e-6 with zero top-choice
changes. Long greedy, short greedy and sampled rates were 3,094, 3,531
and 2,596 positions/s including prefill and readback. Warm sandbox calls
averaged 1.145 seconds. The full evaluation quote fell to $10.357152,
or $14.988200 including dispatch limits and reserves. The spare $0.011800
is in addition to the reserved headroom. No case, model or generation
budget was removed. The new measurements qualified the optimizer trial.

### Training qualification

The four-H100 trial ran four disposable updates. All 83,987 scored tokens
matched independent counts from the packed rows, including the per-domain
totals. No gradient was clipped. The graph accumulated gradients correctly
across consecutive masks. Monitoring did not change the tested optimizer
trajectory. Reload reproduced parameters, AdamW state and RNG exactly.

| Maximum error | Measured | Limit |
|---|---:|---:|
| Action probability | 1.1504e-5 | 1e-4 |
| Log probability | 3.9459e-5 | 1e-3 |
| Relative gradient | 4.6347e-5 | 1e-3 |
| Relative update | 0.001325 | 0.02 |
| Sim(N) probability | 7.2122e-6 | 1e-4 |

The slowest rank in each of three warm updates took 3.823, 3.818 and
3.860 seconds, giving 4,273.49 packed positions per GPU per second.
Startup took 102.21 seconds and the checkpoint boundary took 27.22 seconds.
Peak allocated memory was 25.70 GiB and peak reserved memory was 42.88 GiB.
The reported charge conservatively includes the allocation wait.

The paired calibration digest is
`846057da14e862b627633146d9838629745ff9f8d8a6c1b3d758130573fe07cb`.
The training forecast was $32.165762, or $38.945167 with the full dispatch
liability. Including the evaluation reserve and all prior spending brings
the maximum planned campaign cost to $57.727517. This leaves the separate
preference and RL budgets intact.

### Interrupted production attempt

The [first production attempt](https://modal.com/apps/avatraxiom/main/ap-ZaOWpxDHEOO5IG1v2icbMn)
started from the cooled parent. All four initial updates matched the
disposable qualification on every recorded optimizer and loss field other
than timings. The first checkpoint contains 395 updates, 25,886,720 packed
positions and 8,374,300 scored tokens. Its eight intervals reproduced
from the individual updates. Modal preempted the worker after update 464.
The replacement tried to reuse the same request and the worker refused it.
The 69 updates beyond the durable checkpoint cost 4,521,984 positions,
including 1,459,911 scored tokens. They do not advance the saved cursor.

The recovery check streamed the complete optimizer and inference files
twice and matched their SHA-256 digests to the pointer, sidecar, milestone
and telemetry. The retained pair is in `attempts/trial-sft01`.

| File | SHA-256 |
|---|---|
| `resume_step_000395.pt` | `98ac73d0891ab8e188214469189fccdfb1ef2e73f0720a163bbcfd9c565763cd` |
| `checkpoint_step_000395.pt` | `d1ae1139fde03537086856d911505adba7e4e83fedf8971ab2f6b899a76e0566` |
| `preemption/archive.json` | `c863703e6163a636d398cd3cd035627ed1dac8fe5beb8a6c645d76bc0e5504df` |
| `settlement.json` | `d2d4b825615d75a8d77a5d9806b4b9fc150f376eac9d8b80dd4c8a296d0df294` |

The normal fallback for a missing worker result was the full $38.945167
reservation. A separate one-time reconciliation covered the still-pending
attempt. Two readings of Modal's itemized bill agreed at $9.66255542.
The app had one failed call, two terminated containers and no sandboxes.
The conservative charge covers all 2,000 seconds from app creation to
teardown, another 25 seconds for the replacement, two seconds for timestamp
rounding, the standard 25-second margin and $0.01 CPU allowance. That gives
$10.515584. The receipt preserves the original fallback and the provider
records. The private archive also holds the complete provider log and the
reconciliation code, with hashes for independent replay.

Two fresh context-free Sol medium reviews checked continuation and cost
separately. The unchanged controller rejected a one-microdollar overrun
in a rehearsal. The actual settled receipt allowed $29.473759 for the
remaining 1,185 updates. This keeps $14.988200 reserved for the full
evaluation, with $39.989343 maximum training cost and $58.771693 overall.

### Replay of the interrupted updates

The [continuation](https://modal.com/apps/avatraxiom/main/ap-6OmeszIW9CqFTUrsZ8bKGw)
restored step 395. For each attempt select steps 396 through 464 from
`telemetry.jsonl`, drop `segment_id` and metrics ending in `_seconds`,
then hash the ordered list with `stable_json_sha256`. Both give
`e0e99c638cb8c0291cfcec024d0a83ff797f2f6fe1e8d6adfcdf97bbd9340ebf`.
This covers the recorded losses, gradient norms, learning rates, token
counts and sampled updates. Only the continuation contributes these steps
to the final trajectory.

The saved and reloaded context reports and cumulative geometry agree
exactly. At the same checkpoint, the maximum Sim(N) error changed from
1.836e-5 to 1.472e-5. Both pass the 1e-4 limit. Only the rotation and
joint transformation errors differed. A local check using the probe's
seed 1234 and dimension 128 reproduced different rotation matrix bytes
with different CPU math settings while the reflection and shift stayed
identical. The worker logs lack the matrix digests needed to attribute
the difference to this cause. Record the actual transform bytes or their
hashes when comparing these diagnostics across hosts.

## Completed training

Step 1,580 finished on 2026-12-28 UTC. All 33,554,828 scored tokens
reconcile to the two planned passes. There were 103,546,880 packed
positions in the saved trajectory. The 33 intervals across the two
segments agree with the step logs, including all 38 sampled update
diagnostics. No update was skipped or clipped. The largest gradient norm
before clipping was 0.79256. The learning rate ended at 3e-6.

| Domain | First-pass training NLL | Second-pass training NLL |
|---|---:|---:|
| Chat and instructions | 0.996759 | 0.881907 |
| Python | 0.401868 | 0.275744 |
| Math | 0.371498 | 0.218156 |
| Tools | 0.112639 | 0.017492 |
| Grounding | 0.190820 | 0.036344 |
| All scored tokens | 0.559374 | 0.429157 |

All 790 second-pass batches had lower negative log likelihood than
their first-pass counterparts. Both passes used the same problems.
These losses measure fit to the training data. The held-out evaluations
determine whether the model learned useful behavior.

| Step | Cumulative scored tokens | Maximum Sim(N) error | Inference SHA-256 prefix |
|---:|---:|---:|---|
| 395 | 8,374,300 | 1.836e-5 | `d1ae1139fde03537` |
| 790 | 16,777,414 | 9.358e-6 | `885d1ea6ab0cb45b` |
| 1,185 | 25,161,553 | 7.451e-6 | `555244ac83ae3715` |
| 1,580 | 33,554,828 | 7.838e-6 | `2483b57da558a816` |

All scheduled probes qualified. The warning for high final-layer
relative displacement was already present on the cooled parent. That
measure increased from 7.163 to 7.800 on the 192-token diagnostic.
The final cumulative radial update fraction was 0.01432.

The private volume `aro-runs` holds both final files under
`posttrain/aro717-cd2-v9/attempts/trial-sft02/`.

| File | SHA-256 |
|---|---|
| `checkpoint_step_001580.pt` | `2483b57da558a816e6e27fefb03db159d70379c3c51201ae23adb36fabf1bba8` |
| `resume_step_001580.pt` | `be52beb6b8556af9e5d4632206dfeb2dc7f77d6873ff59bd4008fa05a1b5cf88` |

The two training attempts settled at $35.621107 against a $40 limit.
The itemized app reports at the first post-run check summed to
$34.52947018. The campaign retains the more conservative charges.

## Development decision

**Keep v5 as the preference parent. SFT is complete.** The
[matched development run](https://modal.com/apps/avatraxiom/main/ap-SAB125kez47ckVIhAxF5Z4)
used panel `5bd79cb2faf217884114c0a4ac8adc9a872afe9c80be285405d0c308cc2ddeac`.
Each model answered the same 1,152 cases. The primary score averages math,
answerable grounding and tools with equal weight. v9 scored 58.16% against
89.32% for v5, 9.03% for v4 and 0% for cooled CD2. The gap against v5
was −31.16 percentage points. The central 95% interval was −36.54 to
−25.99 using 10,000 paired group resamples within the three skills
(seed 42, 352 cases, 320 groups). This is a development comparison.

| Development passes | Cases | Cooled CD2 | v4 | v5 | v9 | v9 gains / losses vs v5 |
|---|---:|---:|---:|---:|---:|---:|
| Chat | 128 | 0 | 128 | 128 | 115 | 0 / 13 |
| Broad chat | 128 | 0 | 113 | 107 | 106 | 21 / 22 |
| Code | 128 | 27 | 128 | 128 | 128 | 0 / 0 |
| Broad code | 128 | 0 | 120 | 123 | 111 | 0 / 12 |
| Grounding, answerable | 96 | 0 | 14 | 96 | 70 | 0 / 26 |
| Grounding, missing | 32 | 0 | 32 | 32 | 32 | 0 / 0 |
| Math | 128 | 0 | 8 | 89 | 64 | 6 / 31 |
| Preference ranking | 128 | 114 | 128 | 128 | 128 | 0 / 0 |
| Python tool | 128 | 0 | 128 | 124 | 128 | 4 / 0 |
| Tools | 128 | 0 | 8 | 126 | 66 | 1 / 61 |

The largest loss was tool use. Both v5 and v9 produced 128 valid call
chains. All 62 v9 failures were final JSON mismatches. The v9 model also
missed 26 answerable grounding cases and returned 15 unreduced rational
answers in level-two math. The Python tool improved by four cases.

The sole formal development failure was 89.84% on narrow chat against
a 95% minimum. The separate comparison with v5 strongly supports keeping
the incumbent even without that cutoff. There was no transfer run, locked
evaluation, public confirmation, readiness run or training beyond SFT.
The [preference configuration](campaign_pref.json) still names v5
`f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643`.
Its previous public release limitations remain.

| Retention measure | Cooled CD2 | v4 | v5 | v9 |
|---|---:|---:|---:|---:|
| Raw bits per byte | 0.832888 | 0.837886 | 0.841529 | 0.842970 |
| Development multiple-choice mean | 55.76% | 56.74% | 56.93% | 57.32% |

Raw bits per byte rose 1.21% relative to the parent, below the 2% ceiling.
Each model used 262,144 raw targets across 128 windows and 32 long documents.
All four checkpoints passed four exact graph replays each, with no changed
top choices and maximum decoder error 3.875e-6 or less. Independent replay
verified the reports, all 40 retention cells and the promotion result.
The campaign ledger closed at $41.079591 with all attempts settled and
no containers left running.

### What the chat gate missed

The 128 short status requests differ in their header. Each requires two
bullet lines. A CPU replay of the scorer matched all 256 narrow and broad
chat verdicts in the saved v9 development transcripts. All narrow cases
had the requested header and a valid stop. Each of the 13 formal failures
had only one bullet. Of 115 formal passes, **102 repeated exactly the
same bullet twice**. Only 13 had two different lines. The formal check
requires two nonempty lines and does not test distinctness.

The broader chat test had 22 failures. On all 16 requests for exactly
two numbered lines, v9 gave three or four. Six longer bullet lists were
short. This is evidence of a specific counting problem. Neither test
measures natural multi-turn conversation adequately.

For a matched diagnostic we loaded both verified checkpoints locally
with `load_strict_fp32_master`. We ran the 128 `chat` cases in panel
order through `StaticInferenceSession.sample_actions` on CPU with
eight rows, strict FP32, greedy decoding, a 1,024-token limit and
completion checks every four steps. Compare the complete lines within
each answer. Prompts that differ only in the header can legitimately
share content across cases.

| Greedy CPU diagnostic | v5 | v9 |
|---|---:|---:|
| Formally passed | 128 | 115 |
| One bullet | 0 | 13 |
| Passed with identical bullets | 0 | 102 |
| Passed with two different lines | 128 | 13 |
| Distinct bodies after removing headers | 4 | 18 |

The CPU replay matched all 128 saved v9 texts. Both CPU runs matched the
corresponding GPU stops, output lengths and verdicts on all 128 cases.
The GPU evaluation saved full text only for the candidate, so the v5
duplicate count comes from the CPU diagnostic.
These checks supplement the frozen verdicts. Distinct wording alone
cannot certify useful advice. For reproduction, sort the pairs of
`case_id` and complete `action_ids` by case ID and apply
`stable_json_sha256`. The CPU results give

- v5 `b963f82dd8bd4dd79ab13fc2795d9767d9ca18ce201f9b91d2f39e551022f5a9`
- v9 `80b5fb438b594573125f178861a0ded1bb0d75456f6c1b831d04c56616331863`

We checked for direct copying in the scheduled training data. The repeated
line in the most common v9 answer occurred in 98 of the 128 outputs,
twice per output. It never appeared as an exact line in any of the 73,212
masked chat actions in the first pass. No answer in the 3,856 local
formatting examples repeated a dash bullet. All 3,856 used supplied notes.
The 14,634 corresponding v5 examples used the older format-only generator.
The development requests supply no notes. The training mix, total exposure
and other features changed together, so this comparison cannot isolate
a cause.

A focused future data check would pair fictional status requests with
follow-up edits. Vary the number of items, require distinct contributions
and verify that unchanged facts survive. Keep evaluation prompts,
answers and close variants out of the training pool. Include examples
where the user wants a real update and the model must ask for missing
information.
