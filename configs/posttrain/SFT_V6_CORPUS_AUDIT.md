# SFT v6 audit and v7 rebuild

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
  closures. It can remove unused demo assignments even when parameters
  shadow them. It preserves live globals and rejects ambiguous rewrites.
  A broad scan found 44,376 v6 code answers ending in assignments.
  This is a diagnostic signal. Some assignments implement required
  functionality.
- The imported code share goes to Python from OpenCodeInstruct. The v7
  policy requires source ratings of 5 for instruction following and logic
  and at least 4 for edge cases. It requires two syntactically distinct
  direct assertion cases on one defined function, then executes the full
  supplied suite on the exact emitted code. This includes unchanged code.
  Require a pass under both seeds 42 and 43 for Python hashes and the
  standard pseudo-random generator. A failed batch stops the build. A
  failed individual program disqualifies that answer.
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
  normalized characters, answers or reasoning of at least 80, and tool
  calls with nonempty arguments. Changing the history, schema description
  or transport ID does not clear a matching turn. Check both the source
  conversations and the decoded shards. Shared short text can remain.
- Policy `assistant-prefix-and-quality-v6` binds reuse to the recipe.
  The publisher records a receipt digest in the completion marker.
  The builder, launcher and worker check execution coverage against
  accepted rows and packed token totals. The independent audit checks
  both totals against each packed record. This accounting cannot attest
  to the semantic quality of a test.

## Regression test on v6

A full policy replay identified 124,717 old records containing 24,017,710
scored positions for exclusion. Regenerating the original seeds changed
36,656 local references. The new capability checks found matches in 2,497
v6 conversations, including 2,235 with shared requests, 205 with shared
assistant text and 588 with shared tool calls. Counts can overlap. These
matches need no complete example in common. They do not prove memorization.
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

The current replay excludes 61,396 of those trial records containing
12,451,221 scored positions. It finds 1,931 records with shared B01 turns
and changes 37,039 local references. Of the 40 confirmed failures, general
checks remove 36, reviewed digests remove two and local generation changes
two. Ten uncertain cases remain unchanged. The first trial and v6 informed
the fixes. Both are regression sets.

The local experiment used the pinned source mirrors, seed 42, the B01
tokenizer and firewall, and the production scored-token, packing and
schedule checks. Code ran inside an additional read-only, network-isolated
namespace. These private trials share the intended build name in separate
scratch output directories. They were never published or used for training.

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

In a Modal build, imported Python and its tests run in a separate
[restricted function](https://modal.com/docs/guide/restricted-access)
with no secrets or data volumes. The worker blocks network access, Modal
resource access and pickled arguments and results. Individual programs
still run in separate resource-limited processes. Local function calls
do not provide the remote boundary. For these offline trials only the
Python test interpreter ran in an empty, read-only Bubblewrap namespace
with no network, with the hash seed as its only supplied environment
variable. The remote path still needs validation on the first build.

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
   splits together in a private [audit bundle](https://github.com/mkanat/post-training-skills/blob/main/skills/sft-review/references/aro-v5-corpus.md).
   Run `$sft-review` on that bundle. Give the reviewer the campaign and
   bundle path. The reviewer chooses a fresh seed before inspection and
   checks decoded masks, scheduled exposures, complete held-out targets,
   tools, generated references and blind and diagnostic samples separately.
3. Use the [replay checker](https://github.com/mkanat/post-training-skills/blob/main/skills/sft-review/scripts/check_aro_repairs.py)
   on the fresh audit directory. It needs the packed views and project
   libraries. With `AUDIT` pointing to the private review directory, run

   ```sh
   PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -B \
     "$HOME/.agents/skills/sft-review/scripts/check_aro_repairs.py" \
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
   rates. The trial's uncalibrated SFT estimate exceeded the $40 phase
   limit. Calibration alone fit the existing limit. The v6 receipt is
   tied to its old build and cannot price this campaign.
