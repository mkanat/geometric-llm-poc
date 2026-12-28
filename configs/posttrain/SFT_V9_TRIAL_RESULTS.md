# CD2 v9 private SFT comparison

The [trial decision](SFT_V9_TRIAL.md) permits one comparison with v5.
Keep v5 as incumbent while review, qualification or selection is open.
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

Use strict FP32 and cooled CD2. Preserve checkpoints
at steps 395, 790, 1,185 and 1,580. Only step 1,580 can challenge v5.
The [development and transfer gates](SFT_PLAN.md#second-decision--does-more-exposure-buy-useful-behavior)
precede locked confirmation. This private experiment grants no release
authority.

## Modal attempts

Costs include settled reservations for earlier CPU work. Preserve the
campaign ledger under `posttrain/aro717-cd2-v9` on `aro-runs`. The approved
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
