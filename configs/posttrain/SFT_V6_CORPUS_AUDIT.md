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
- The automatic checks missed substantive errors. Examples include
  supervision on failed actions, copied answers inside instructions,
  false arithmetic, fabricated facts, and code that passed weak tests.

## What changed

The default [data recipe](data_v7.json) keeps 100,663,296 requested scored
tokens, length 2,048, the six domain shares, and the previous release gates.
The training and data entry points agree on `pt_cd2_v7`. Explicit
`campaign.json` and `data.json` still describe the historical v5 setup.

- The local instruction generator now chooses compatible seasons, corrects
  template wording and punctuation, and supplies an actionable handoff.
  Local Python tool training uses successful trajectories. Recovery tasks
  remain available for evaluation.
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
  A failed rewrite cannot fall back to an untested answer. Ratings and
  upstream tests can both miss bugs.
- The recipe disables CodeFeedback, Magicoder and Table-GPT. The latter
  included open-world tasks with no support in the supplied table. Some
  chat weight moves to rewriting. Source removal also discards usable
  examples and narrows coverage, particularly for non-Python code.
- Producer checks cover checkable system and formatting requirements,
  answer copying, merged roles, repeated long questions across dialogues,
  conflicting definitions, selected arithmetic and edge-case errors,
  unsupported extractions and invented tool inputs. Specific reviewed
  failures without a reliable general rule use exact content digests.
- Policy `assistant-prefix-and-quality-v2` binds reuse to the recipe.
  The publisher records a receipt digest in the completion marker.
  The builder, launcher and worker check execution coverage against
  accepted rows and packed token totals. The independent audit checks
  both totals against each packed record. This accounting cannot attest
  to the semantic quality of a test.

## Regression test on v6

Before further candidate review, a full policy replay identified 80,471
old records containing 12,696,649 scored positions for removal or repair.
A further 20,665 instruction examples changed when regenerated from the
same seeds. These counts include substitutions, conservative exclusions
and incidental regeneration changes. They are unsuitable as counts of
bad examples. Packed v6 lacks the complete upstream ratings and test
suites. Only a fresh ingestion can evaluate those checks.

| Disposition of the 61 confirmed v6 failures | Records |
| --- | ---: |
| General rule identified the problem | 22 |
| Source removed from the recipe | 20 |
| Reviewed content digest | 17 |
| Local reference regenerated | 2 |

The three removed sources also accounted for 12 previously accepted
review examples. Of the five uncertain cases, one regenerated and two
triggered general checks. The two remaining ambiguous cases involved
roleplay context and positional interpretation of tool arguments.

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

The local experiment used the pinned source mirrors, seed 42, the B01
tokenizer and firewall, and the production scored-token, packing and
schedule checks. Code ran inside an additional read-only, network-isolated
namespace. These private trials share the intended build name in separate
scratch output directories. They were never published or used for training.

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
   trial. It failed before publication. The new limit is 20 shards.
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
