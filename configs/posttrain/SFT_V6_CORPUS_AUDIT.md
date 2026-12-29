# SFT v6 audit and v7 rebuild

**Keep SFT paused.** Two [offline builds](#final-offline-verification-with-policy-v10)
reproduced the corrected v7 corpus. The next step is a fresh CPU build
on Modal when authorized. [Review the published data and calibrate](#rebuild-and-review-before-training)
before starting training. The local uncalibrated reservation exceeds
the SFT phase limit.

Keep the original `pt_cd2_v5` and `pt_cd2_v6` releases. The v5 preference
campaign still requires its exact parent. The interrupted v6 SFT attempt
does not qualify as a parent for v7. A new SFT must start from the cooled
21B checkpoint in [campaign_v7.json](campaign_v7.json).

## Evidence from v6

The v6 manifest SHA-256 was
`7627c164a9a9a6f938d3cc65607e0e69edeb3f76407ebc8ab5eabd5a93763f1d`.
The packed audit ID was
`d58658d5426a3942d1dc88723516e1f9d5306da0fe527d441ba2bae6b14e4d52`.
Replaying the packed audit reproduced the original output. The private
judgments were reused for this regression test.

- All 788,044 conversations contain 100,701,270 scored tokens in total.
  Across 57,960 examples in 19 evaluation splits, there were zero complete
  example or final-target matches. This includes the Hermes call-only
  leak found in [v5](SFT_V5_CORPUS_AUDIT.md).
- The original blind sample used seed `2026122506` and ten rows in each
  of 28 source and domain cells. It had 217 passes, 59 failures and four
  uncertain judgments. The row-weighted estimate ranged from 17.82% to
  18.60% depending on those judgments. The conservative 95% interval
  was 4.51% to 31.91%. Two additional failures and one uncertainty came
  from 13 targeted examples outside the estimate.
- The original report weighted each source's failure rate by its share
  of scored tokens and obtained 23.98% to 25.71%. The updated skill
  accounts for answer length within each cell. It divides scored tokens
  on failed sample rows by all scored sample tokens in that cell, then
  weights by the cell's actual share of total scored tokens. This gives
  25.82% to 27.85% for v6. The endpoints treat uncertain cases either
  way. A few long examples can dominate a small sample. These estimates
  refer to whole demonstrations and do not measure individual token
  errors or training impact.
- The automatic checks missed substantive errors. Examples include
  supervision on failed actions, copied answers inside instructions,
  false arithmetic, fabricated facts, and code that passed weak tests.

## What changed

The default [data recipe](data_v7.json) keeps 100,663,296 requested scored
tokens, length 2,048, the six domain shares, and the previous release gates.
The training and data entry points agree on `pt_cd2_v7`. Explicit
`campaign.json` and `data.json` still describe the historical v5 setup.

- The local generators now choose compatible seasons, correct wording and
  punctuation, and supply an actionable handoff. Code prompts specify how
  to handle repeated words, punctuation, case and interval boundaries.
  Private examples exercise malformed key-value pairs. Local Python tool
  training uses successful trajectories. Recovery tasks remain available
  for evaluation.
- A Python rewrite follows module references through nested scopes and
  closures. It removes unused demo assignments even when parameters
  shadow them or the examples use uppercase names. It preserves live
  globals and explicit exports, and skips rewrites for requests to
  supply constants.
  A broad scan found 44,376 v6 code answers ending in assignments.
  This is a diagnostic signal. Some assignments implement required
  functionality.
- The imported code share goes to Python from OpenCodeInstruct. The v7
  policy requires source ratings of 5 for instruction following and logic
  and at least 4 for edge cases. It requires two syntactically distinct
  direct assertion cases on one defined function, then executes the full
  supplied suite on the exact emitted code. This includes unchanged code.
  Require a pass under both seeds 42 and 43 for Python hashes and the
  standard pseudo-random generator. Screen common clock reads and fresh
  randomness from the operating system in both the code and its tests.
  Each suite has a budget of one million
  Python line events in addition to time and memory limits. A failed
  batch stops the build. A failed individual program disqualifies that
  answer.
  A failed rewrite cannot fall back to an untested answer. When a prompt
  gives deterministic examples with literal inputs and outputs, the
  builder also checks the examples it can extract. Arbitrary prompt
  expressions never become tests. Each identical emitted Python body can
  appear at most four times. Ratings and tests can still miss bugs.
- The recipe disables CodeFeedback, Magicoder and Table-GPT. The latter
  included open-world tasks with no support in the supplied table. Some
  chat weight moves to rewriting. Magpie supplies multi-turn writing and
  planning tasks. Source removal also discards usable examples and narrows
  coverage, particularly for non-Python code.
- Producer checks cover checkable system and formatting requirements,
  answer copying, merged roles, repeated long questions across dialogues,
  conflicting definitions, selected arithmetic and edge-case errors,
  unsupported extractions and invented tool inputs. Specific reviewed
  failures without a reliable general rule use exact content digests.
- The recipe pins both B01 capability panels by SHA-256. In addition to
  whole-example checks, screen individual user turns of at least 24
  normalized characters, answers or reasoning of at least 80, fenced
  Python blocks of at least 80 characters, and tool calls with nonempty
  arguments. Changing the history, surrounding prose, schema description
  or transport ID does not clear a matching program or action. Check
  both the source conversations and the decoded shards. Shared short
  text can remain.
- Policy `assistant-prefix-and-quality-v10` binds reuse to the recipe.
  The digest includes the order of active imported sources because a
  later source can absorb an earlier source's shortfall. Calibration
  and training require the published seed to match the campaign seed.
  The publisher records a receipt digest in the completion marker.
  The builder, launcher and worker check execution coverage against
  accepted rows and packed token totals. The independent audit checks
  both totals against each packed record. This accounting cannot attest
  to the semantic quality of a test.

## Regression test on v6

A full policy replay identified 126,540 old records containing 24,332,693
scored positions for exclusion. Regenerating the original seeds changed
36,656 local references. The new capability checks found matches in 2,514
v6 conversations, including 2,235 with shared requests, 205 with shared
assistant text, 588 with shared tool calls and 17 with shared programs.
Counts can overlap. Matches need no complete example in common.
They do not prove memorization.
Packed v6 lacks the complete upstream ratings and test suites. Only a
fresh ingestion can evaluate those checks.

| Disposition of the 61 confirmed v6 failures | Records |
| --- | ---: |
| General rule identified the problem | 24 |
| Source removed from the recipe | 20 |
| Reviewed content digest | 15 |
| Local reference regenerated | 2 |

Of the previously passing examples, the recipe also drops 12 from retired
sources, seven from other quality rules and four from panel matches.
Seven passing references changed. Of the five uncertain cases, three
triggered general checks, one regenerated and one ambiguous positional
tool call remains. These retrospective counts include conservative
exclusions and incidental changes. They cannot estimate the defect rate
of the new mixture.

## First full offline trial

The first full trial to meet volume packed 848,411 records into 130,030
windows with 100,700,862 scored positions and 99.63% utilization. Its
4,062-update schedule used 100,675,099 scored positions. The first
candidate had 261,544 tested imported Python answers worth 26,181,839
scored positions. All 2,909 failed executions were dropped. A same-domain
substitution moved 388,109 tokens of Hermes shortfall to Synth-APIGen.
Local sources supplied 37.30% of scored tokens and 38.73% of records.
Concise Python supplied 91.33% of Python tokens. The production readback
found zero public benchmark hits.

This trial used policy `assistant-prefix-and-quality-v2`. Its manifest
SHA-256 was `3230872e0cc1ce379404ae1ca0a0c4668f700bf00030ff093557e8ae939c7bff`.
The private audit ID was
`7f60961d412e6dc12eb8df7571b5604c4c0b2b0e2c2feca7e18e83c8e2de3c55`.
The blind review used seed `2026122507` and ten rows in each of 25 cells.
One reviewer marked 202 passes, 34 failures and 14 uncertainties. The
row-weighted estimate ranged from 16.46% to 22.26% with a conservative
95% interval of 1.22% to 37.50%. The length-weighted estimate ranged
from 20.31% to 25.81%. All 34 failures lacked an automated flag.
The separate diagnostic review found six failures and ten passes. Property
checks had zero failures on 516,578 records and no coverage on 331,833.

The current replay excludes 65,653 of those trial records containing
13,042,699 scored positions. It finds 1,965 records with shared B01 turns
or programs, including 34 with matching code, and changes 37,039 local
references. Of the 40 confirmed failures, general checks remove 36,
reviewed digests remove two and local generation changes
two. Ten uncertain cases remain unchanged. The first trial and v6 informed
the fixes. Both are regression sets.

The local experiment used the pinned source mirrors, seed 42, the B01
tokenizer and firewall, and the production scored-token, packing and
schedule checks. Code ran inside an additional read-only, network-isolated
namespace. These private trials share the intended build name in separate
scratch output directories. They were never published or used for training.

## Second full offline trial

Policy `assistant-prefix-and-quality-v6` packed 827,971 records into
130,847 windows. The manifest SHA-256 was
`c920de35d14998394f2e0f58f78fb0cb4266b14948d853ee920ba51f0e3fd21a`.
The private audit ID was
`16603994a848290f3bc7965e444173c493024c7fc49e97ab97effdfb53daf618`.
The 4,087-update schedule used 100,674,204 of 100,701,590 scored
positions. A reader change interrupted the initial audit. The completed
audit reproduced all 275 selected references and their decoded content.

- All 247,898 imported Python answers passed the execution checks.
  Together they accounted for 26,181,890 scored tokens. Prompt examples
  supplied 239,666 additional assertions for 152,399 answers. There were
  212,084 distinct bodies and at most four instances of any one body.
  All 49,254 regenerated local programs passed 201,949 private cases.
- Independent checks reported zero failures on 502,893 rows. They had
  no verdict on 325,078. No full example or final target matched the
  held-out splits. Comparing individual Python blocks revealed **ten
  training rows** with shared code, accounting for 638 scored positions.
  This led to the additional program check on input and readback.
- Four reviewers split a blind sample drawn with seed `2026122508`,
  ten rows in each of 25 cells. The lead checked all failures and
  disputed cases. The sample had 214 passes, 29 failures and seven
  uncertainties. The scanner missed 25 of those failures. The separate
  diagnostic set had 15 passes, six failures and four uncertainties.
- The weighted estimate for readable training rows was 7.47% to 8.92%
  with a conservative 95% interval of 0.00% to 23.89%. Rows marked as
  failures accounted for an estimated 14.18% to 15.80% of scored tokens,
  depending on uncertain judgments. The intervals overlap earlier
  estimates and the reviewers differed across trials. No model was
  trained to measure the effect.

Replaying policy v10 on this trial excludes 4,101 original records containing
598,049 scored positions and changes 9,715 local instruction-following
references. Of the 35 confirmed failures, general checks remove 11,
content digests remove 22 and regeneration changes two. Examples include
altered commitments in summaries, missed formatting instructions,
incorrect facts and code that fails on edge cases. Two passing examples
overlapped the panel and one changed on regeneration. A passing Fibonacci
answer kept the same function after removal of an unused `N = 10` sample.
Three uncertain examples changed and eight remain unresolved. These are
now regression cases. A digest removes one observed error without
addressing similar errors in unseen examples.

The scanner identified 87 imported Python answers ending in assignments.
Policy v7 kept orphaned uppercase assignments such as `N = 100` after a
function taking `n`. Policy v8 produces shorter candidate answers for 67
of the 87. Each rewrite must still pass its tests before admission.
Keeping live dependencies and exports matters even if the last statement
looks like a sample input. Three separate Python syntax warnings in chat
were caused by indentation inside Markdown lists. The scanner now removes
the fence's indentation before parsing the code.

## Checking for known failures in a rebuild

The three reviews identified 136 distinct failed conversations. The
[skill](https://github.com/mkanat/post-training-skills/blob/66a8fbf269c8dfd8f5e6eef02bfebab481cfef66/skills/sft-review/references/automatic-review.md#check-for-recurring-failures)
can compare these with the actual packed output during the scan. It
verifies the earlier decisions and examples, records the review hashes,
and keeps these matches separate from benchmark overlap and new verdicts.
In this example `V6`, `FIRST` and `SECOND` are the private audit directories
from the earlier reviews. Use a fresh `AUDIT` directory and choose `SEED`
before inspecting any new examples. These historical commands use the last
revision with the ARO packed reader. Keep the same shell for the replay check.

```sh
umask 077
LEGACY_SFT=$(mktemp -d)
git -C "$HOME/projects/post-training-skills" archive \
  66a8fbf269c8dfd8f5e6eef02bfebab481cfef66 skills/sft-review | tar -x -C "$LEGACY_SFT"
LEGACY_SFT="$LEGACY_SFT/skills/sft-review"
V6=tmp/sft_v6_repairs/reproduced
FIRST=tmp/sft_v6_repairs/audit2
SECOND=tmp/sft_v6_repairs/audit7
python3 -B -E "$LEGACY_SFT/scripts/audit_project.py" \
  "$BUNDLE" --project-reader "$PWD" --out "$AUDIT" --seed "$SEED" \
  --prior-review "$V6" --prior-review "$FIRST" --prior-review "$SECOND"
```

These paths are local to the review machine and excluded from git.
The reproduced v6 scan and both review ledgers match the original
byte for byte. Use one copy of each review.

As a positive control, the second trial reproduced its 35 known failures
as both `prior_example` and `prior_final_target` matches. Looking at
`prior_python_body` also found four copies of a solution from the first
trial under different prompts. Each lost empty dictionary keys. The fix
covers requests for flat and single-level dictionaries as well as the
verb “flatten.” Policy v9 identified 40 affected examples in the second
trial. Policy v10 identified 87.
Check shared calls and answers in context. The same search
can return different results. For example, four reviewed recipe answers
with insufficient evidence of [safe cooking](https://www.foodsafety.gov/food-safety-charts/safe-minimum-internal-temperatures)
were excluded by content. No recipe search was banned as a class.

## Reproducibility and isolation

Two small builds previously disagreed on which answers to keep. A
randomized shuffle could fail its supplied tests by chance. A set
intersection allowed any output order, yet the supplemental test
required one ordering. The builder now skips order-dependent prompt
comparisons where the prompt allows alternatives. Under the revised
policy, two independent CPU builds produced identical token, mask,
metadata and exclusion files across 13,367 records and 1,538,914 scored
positions. All 4,256 imported Python answers passed both test runs.
The two seeds do not exhaust all possible behaviors or control external
sources of nondeterminism.

Two full builds of the second trial had the same size but exchanged
two records each. Repeated runs of two time-dependent suites passed
48 and 51 times respectively in 96 attempts each. A separate long
test could hit the wall-clock limit under load. Policy v7 rejects both
clock-dependent examples and stops the long test at its work limit
in all 16 repetitions. These changes reduce sensitivity to timing.

The next two full builds (policy v7) still differed. An answer using
`secrets.choice` had probabilistic assertions about the characters in
newly generated strings. Under identical seeds its suite passed 78
of 128 times. Accepting that 178-token answer displaced a 153-token
answer at the explanatory quota and a 41-token answer at the overall
code quota. Both replacements passed all 64 repetitions each. The
observed difference was 25 more explanatory tokens and 41 fewer
concise tokens. Two policy-v8 builds again exchanged the same 178-
and 153-token examples. Their record counts were identical despite
the differing inputs. Policy v9 excludes unseedable inputs of this
kind. It leaves the operating system's randomness untouched.

In a Modal build, imported Python and its tests run in a separate
[restricted function](https://modal.com/docs/guide/restricted-access)
with no secrets or data volumes. The worker blocks network access, Modal
resource access and pickled arguments and results. Individual programs
still run in separate resource-limited processes. Local function calls
do not provide the remote boundary. For these offline trials only the
Python test interpreter ran in an empty, read-only Bubblewrap namespace
with no network, with the hash seed as its only supplied environment
variable. The remote path still needs validation on the first build.

The build receipt estimates compute using [Modal's CPU and memory
rates](https://modal.com/pricing). It adds the cache preflight and the
separate test worker to the builder's elapsed cost. The builder remains
allocated while the test worker runs. Local durations do not measure
actual Modal charges. A full policy-v7 rebuild with this accounting and
the source-order digest reproduced the first replica's manifest, token
IDs, masks, metadata, exclusions and schedule. Its receipt included
715.866 seconds of verification alongside 3,318.477 seconds of build
time. This used a local source mirror and required no remote preflight.

## Reproducible trial with policy v9

Two independent CPU builds at `86b6d87` used seed 42, the pinned local
mirrors and policy `assistant-prefix-and-quality-v9`. Their manifests,
token IDs, masks, record order, metadata and exclusions matched byte for
byte. The skill's build comparison also found no change in admissions,
tokenizer or schedule. Elapsed times and estimated costs differed.
The manifest SHA-256 was
`a5e3abe01772005349aabbf992ee5bd57107d688d5ee7ff84492ae8a2bee5e73`.

| Exposure | Windows of 2,048 | Demonstrations | Scored tokens |
| --- | ---: | ---: | ---: |
| Packed | 131,006 | 829,067 | 100,701,127 |
| Scheduled for 4,092 updates of 32 windows | 130,944 | 828,799 | 100,674,316 |
| Unused tail | 62 | 268 | 26,811 |

- Packing used 99.65% of available positions. Local sources supplied
  37.30% of scored tokens and 39.63% of rows. Concise answers supplied
  91.33% of Python tokens. Synth-APIGen covered a 504,479-token Hermes
  shortfall. System chats covered a 396,149-token summarization shortfall.
- All 248,086 accepted imported programs passed under both seeds. They
  accounted for 26,181,937 scored tokens. The builder rejected 14,130
  candidates for failing execution checks. It extracted 241,031 extra
  assertions from prompts for 151,840 accepted answers.
- None of the 57,960 held-out examples across 19 splits matched a complete
  training conversation or final target. The 52 shared first exchanges
  were short greetings. The public span search found a numeric list in
  one HumanEval example shared with 220 training rows. The production
  benchmark check found no hits.
- All 423 imported answers flagged for sharing an opening with the prompt
  differed from the prompt in their full code. Another 51 ended with
  commented examples. The 21 trailing assignments included live globals,
  exports and some sample inputs. These flags alone cannot determine
  correctness.

The mechanical audit used seed `2026122509`. It passed at least one
property on 503,110 rows with no failed properties. It had no verdict
on 325,957 rows. All 49,254 trusted generated Python programs passed
201,949 private cases. The full policy replay found no remaining
exclusions. None of the 136 failed conversations or final targets recurred.

The separate program comparison still found four copies of the same
faulty dictionary function. The old rule required the word “nested.”
For example, “values can be either integers or other dictionaries”
describes the same task. The solution loses the empty outer key in
`{"": {"x": 1}}`. Policy v10 also recognizes dictionary and JSON
flattening from the function or request without that wording. Replaying
it on this build excluded 57 rows with 7,851 scored positions. All four
copies were among them. None of the 834 earlier review outcomes changed.

The isolated verifier tested 35 of the 57 answers with a compatible
`flatten_dict` or `flatten_json` helper. With
`{"a": {"x": 1}, "b": {"x": 2}, "x": 3}`, all 35 preserved the three
values and the top-level assignment `x = 3`. Replacing `"b"` with `""`
broke this property in every case under both seeds. A list of key-value
pairs was converted to a mapping to check whether keys remained distinct.
This tests a specific behavior of the helper. Individual prompts may
restrict their input keys. The other 22 exclusions lack this check.

## Final offline verification with policy v10

Both independent local builds at `2d2728c` completed and passed readback.
The manifest SHA-256 was
`c11825b37886fcf67dd33a4b5f6122ebf714102c1f25666ed71b6978db1ab516`.
The manifests, token IDs, masks, metadata and exclusions matched byte
for byte. The skill verified identical recipe inputs and schedules.
Only timings and the resulting cost estimates differed in the receipts.
Local build times were 49.6 and 50.4 minutes.

| Exposure | Windows of 2,048 | Demonstrations | Scored tokens |
| --- | ---: | ---: | ---: |
| Packed | 131,010 | 829,076 | 100,701,107 |
| Scheduled for 4,093 updates of 32 windows | 130,976 | 828,864 | 100,676,324 |
| Unused tail | 34 | 212 | 24,783 |

The 248,095 accepted imported Python answers accounted for 26,181,917
scored tokens. Each passed execution checks under both seeds. Prompt
examples supplied 241,084 additional assertions for 151,862 answers.
The builder rejected 14,135 failed executions. The production benchmark
check covered all 829,076 rows with zero hits.

The independent readback counted 212,956 distinct imported Python bodies
with at most four copies per body. All counts agreed with the receipt.
Replaying the admission rules found no remaining exclusions or matches
against the pinned capability panels. The local generators reproduced
their references. All 49,254 generated Python solutions passed 201,949
private test cases.

Comparing every decoded row with policy v9 confirmed that all 57 flagged
examples left the population. The 829,010 retained rows had identical
content and scored-token counts. The 66 replacements contributed 7,831
scored positions and had 66 distinct Python bodies. Two repeated-line
flags came from returns in separate branches. The third flag concerned
a function signature shared with the request. The implementation was
absent from the prompt.

All 57,960 held-out records in 19 splits were unchanged. No complete
example or final target matched. The same short greetings and numeric
list recurred. Across all three prior reviews, general checks accounted
for 71 confirmed failures, content digests for 39, source removal for
20 and regeneration for six.

No complete failed conversation, final target or fenced Python program
from those 136 cases appeared in the new training data. Three recipe
searches used the same arguments and returned different instructions.
One reply shared a stock referral with an earlier failure to answer a
request for resources. Here the user asked about persistent loneliness
and the conversation included an eventual answer. The appropriateness
of that initial deflection remains uncertain.

The audit ID was
`d74367f73a2d641562dcf20bc9e573719d433e47a2039b2d9b5c4281db628eb6`.
Repeating the audit with skill revision `dcfc3a8` produced the same
47 files byte for byte, including the decoded views and findings.
Independent checks passed at least one property on 503,119 rows and
failed none. No independent property applied to 325,957 rows. Heuristics
flagged 16,885 rows, including repeated lines and shared prompt text.
Only a subset received individual inspection. This mechanical run used
seed `2026122510` and drew no new semantic sample. The resulting report
is marked incomplete. Use a fresh blind sample on the published release
to estimate the residual failure rate. These offline results do not
establish a training gain.

## Rebuild and review before training

1. Check for an existing completed release before choosing an ID. Use a
   fresh ID for any policy or recipe change. The intended CPU build command
   for the first publication, once authorized, is

   ```sh
   uv run --no-sync modal run tools/modal_build_posttrain.py \
     --config configs/posttrain/data_v7.json --build-id pt_cd2_v7
   ```

   The command checks the pinned OpenCodeInstruct mirror before starting
   the build. The old eight-shard mirror exhausted its supply at 21,109,879
   imported code tokens against a target of 26,181,829 in a preliminary
   trial. It failed before publication. The mirror now includes 32 shards
   to accommodate the stricter tests and repetition limit.
2. Keep the published artifacts, tokenizer and all authorized evaluation
   splits together in a private [audit bundle](https://github.com/mkanat/post-training-skills/blob/66a8fbf269c8dfd8f5e6eef02bfebab481cfef66/skills/sft-review/references/aro-v5-corpus.md).
   Use the pinned reader above on that bundle with the campaign and the
   [previous reviews](#checking-for-known-failures-in-a-rebuild).
   The reviewer chooses a fresh seed before inspection and checks
   decoded masks, scheduled exposures, complete held-out targets, tools,
   generated references and blind and diagnostic samples separately.
3. Use the [replay checker](https://github.com/mkanat/post-training-skills/blob/66a8fbf269c8dfd8f5e6eef02bfebab481cfef66/skills/sft-review/scripts/check_aro_repairs.py)
   on the fresh audit directory. It needs the packed views and project
   libraries. With `AUDIT` pointing to the private review directory, run

   ```sh
   PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -B \
     "$LEGACY_SFT/scripts/check_aro_repairs.py" \
     "$AUDIT/packed" --data-config configs/posttrain/data_v7.json --require-clean
   ```

   Reconcile `local.tested_python_rows` with the basic, broad and contract
   Python source counts. The checker runs only trusted regenerated code.
   Check any disagreements with upstream tests, missing splits, uncertain
   judgments, sampling limitations and exposure on the actual schedule.
   Keep raw messages and private ledgers out of git. A successful replay
   only establishes the properties it checks. Decide on training separately.
4. When a paid run is authorized, use the same build, campaign and run
   name for calibration and SFT. Start with the Modal `--dry-run` for
   `--stage calibrate`. After a successful calibration, repeat the Modal
   dry run for SFT. Require the correct release, resolved step count, fresh
   calibration, and budget admission before starting an update.

   ```sh
   uv run --no-sync modal run tools/modal_posttrain.py \
     --config configs/posttrain/campaign_v7.json --stage calibrate --dry-run
   # After an authorized calibration run using the same command without --dry-run
   uv run --no-sync modal run tools/modal_posttrain.py \
     --config configs/posttrain/campaign_v7.json --stage sft --dry-run
   ```

   A local preview without a volume probe uses nominal steps and fallback
   rates. Pointed at the completed offline build, the launcher resolved
   4,093 updates. It admitted calibration and rejected the uncalibrated
   SFT reservation of $137.33 against the $40 phase limit. Changing the
   seed or source order blocked calibration. Reordering the sources also
   prevented reuse of the completed build. The launcher also rejected
   the policy-v9 release for calibration and SFT. The v6 calibration
   applies only to its original release.
