# V5 and V10 on the revised development panel

**V10 scored 14.06% versus 8.85% for V5** on the predefined primary
metric. The paired difference was **+5.21 percentage points** with a
95% interval of **+2.60 to +7.81**. Warehouse tools contributed 17 of
the 20 additional primary passes. V10 is the stronger candidate on this
measure. Neither model met the existing promotion criteria. Keep V5
configured pending a separate selection decision.

These are fresh scores on [capabilities_v2](SFT_CAPABILITY_EVAL.md).
The tasks changed substantially since the [original comparison](SFT_V10.md).
The same checkpoints were evaluated. Comparing the percentages across
panels would confound task difficulty with model performance.

## Paired results

Each domain has 128 cases. Gains and losses count cases where only one
model passed. The interval is for the change in percentage points,
resampling matched problem groups within the domain. The domain intervals
are exploratory and unadjusted for multiple comparisons.

| Domain | V5 passed | V10 passed | V10 gains | V10 losses | 95% interval for change |
|---|---:|---:|---:|---:|---:|
| Math | 22 | 25 | 3 | 0 | 0.00 to +5.47 |
| Warehouse tools | 12 | 29 | 21 | 4 | +6.25 to +21.09 |
| Grounding | 0 | 2 | 2 | 0 | 0.00 to +3.91 |
| Basic Python | 121 | 124 | 5 | 2 | −1.56 to +6.25 |
| Broad Python | 112 | 125 | 13 | 0 | +5.47 to +15.62 |
| Python tool | 101 | 96 | 4 | 9 | −9.38 to +1.56 |
| Narrow chat | 0 | 2 | 2 | 0 | 0.00 to +3.91 |
| Broad chat | 0 | 0 | 0 | 0 | No variation |
| Ranking | 74 | 67 | 13 | 20 | −12.50 to +1.56 |

The primary score averages math, warehouse tools and **answerable**
grounding with equal weight. This covers 352 cases in 320 groups.
Both models failed all 96 answerable cases. V10's two grounding passes
were correct abstentions among 32 cases with missing evidence. All 96
of V10's answerable failures were graded as wrong answers.

## What transferred

- **Math.** Both models scored zero on the 95 new problems. On the 33
  prompts carried over verbatim, V5 passed 22 and V10 passed 25. Each
  checkpoint reproduced all 33 of its historical verdicts and output
  lengths. V10's three extra passes were linear equations.
- **Warehouse tools.** From four through seven required calls, V5 passed
  12, 0, 0 and 0 cases. V10 passed 14, 13, 2 and 0. Each length had 32
  cases. The number of valid tool chains rose from 23 to 62, but V10
  gave the wrong final JSON on 33 of those 62.
- **Python.** Broad Python improved on 13 cases without losing any,
  including all eight first-match search cases. With the Python tool,
  V10 solved 74/74 fresh calculations versus V5's 71/74 but repaired
  only 6/38 supplied failed scripts versus 14/38. Both passed all 16
  debugging snippet cases.
- **Ranking.** V5 got both sides right on 15/64 paired instructions and
  V10 on 4/64. The biggest change was separator formatting, from 29/32
  to 17/32. These scores measure choices between provided responses.
- **Chat.** Both models stopped normally on all 256 requests. V10
  followed the requested heading, item count and markers on 51 narrow
  and 64 broad cases, versus 36 and 19 for V5. Neither solved both
  phrasings of a single narrow problem. Both V10 passes were three-item
  status notes. Neither passed any of the 12 headed two-dash status
  requests, which also required topic coverage and distinct wording.

A separate transcript check looked for exactly the required owner and
item on each line in the right order, ignoring punctuation and extra
words. Six V10 replies and no V5 replies qualified. Inspection confirmed
the six used sentences, possessives or parentheses instead of the required
colon pairs. The formal score stays zero for both. The low pass rates
limit the panel's ability to distinguish partial skills. These results
do not establish a general chat ability score.

## Verification and scope

The [Modal job](https://modal.com/apps/avatraxiom/main/ap-oBeZUJYycKcCuHBAYV2Amh)
ran on 2026-12-29 with one H100 at a time, strict FP32, greedy decoding,
seed 42, 1,024 generated tokens maximum and readout version 2. Both B01
numerical and graph replay probes passed. The panel including retention
had SHA-256 `9b88ec0a49f5c37966bf6c925b264f59af01a56c9b26034fac5ffb957bc540c2`.
The paired bootstrap used 10,000 draws with seed 42. Intervals describe
variation within this panel. Related problems still share templates.

Both complete 1,152-case reports, retention evidence and all 512 chat
verdicts were verified locally. The [packed user-turn audit](SFT_CAPABILITY_EVAL.md#local-verification-on-2026-12-29)
was performed separately before dispatch. The eight-task retention
mean matched the earlier run exactly at 56.93% for V5 and 56.64% for
V10. Raw bits per byte were 0.841529 and 0.845023. Raw and long-context
window losses reproduced exactly for each checkpoint.

The app stopped after 758 seconds. All 767 isolated verifier sandboxes
finished and the active container list was empty. The 01:45 UTC billing
report showed $0.9646 for the evaluation app and $0.0185 for verifiers,
about $0.98 total. The estimate using the full lifetime allowance of
every observed sandbox was $1.48.

The [replay tag](README.md#replay-a-historical-run) contains the code and receipts in `tmp/sft10/dev2/`. Private artifacts live
on `aro-runs` under `posttrain/aro717-cd2-v10-hopper2/evaluations/`,
attempts `cap2-v5-d01` and `cap2-v10-d01`. The [public comparison](SFT_PUBLIC_RESULTS.md) subsequently favored V5. The locked panel remains unrun.

## Comparison with the pretrained checkpoint

Both runs started from the same cooled 717M checkpoint trained on
20.97B tokens. We compared two subsets with that checkpoint.

| Measure | Base | V5 | V10 |
| --- | ---: | ---: | ---: |
| Unchanged math prompts passed | 0/33 | 22/33 | 25/33 |
| Preferred answer ranked higher, formatting | 17/32 | 29/32 | 17/32 |
| Preferred answer ranked higher, other families | 48/96 | 45/96 | 50/96 |
| Both instructions in a pair ranked correctly, all families | 2/64 | 15/64 | 4/64 |

The archived base math generations matched by prompt digest. Fifteen
lacked a final answer and twelve hit the token cap, so this comparison
cannot isolate arithmetic from answer presentation. V10 used 13.06M
assistant tokens from the generator covering those familiar math families.
Both SFT runs failed all 95 new math cases, which also change the tasks.

We scored the base ranking cases locally on CPU in FP32 with readout
version 2. The SFT scores came from the GPU evaluation. Ranking measures
recognition with answers supplied. We did not run the full revised panel
on the base. The scripts and results are in `tmp/sft10/dev2/` under
`base_rank.py`, `base_rank_v2.json`, `attribution.py` and `attribution.json`.
