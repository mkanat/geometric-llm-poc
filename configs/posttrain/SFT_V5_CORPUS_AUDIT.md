# SFT v5 corpus audit and rebuild checks

Audit date 2026-12-25. The historical release is `pt_cd2_v5`, with manifest
SHA-256 `dba370e3540f6197db5d2f201b15b9491339d6a48a5ce51431c5e1660ca871df`.
Preserve the original files, checkpoint and measurements. The repair applies
when building a fresh release. It makes no claim about a change in model quality.

## What the review found

The offline audit verified all 127,086 packed windows against the reader,
raw IDs, masks, rendered conversations and generation boundaries. The
773,628 demonstrations contain 100,701,602 scored positions. The scheduled
prefix contains 773,417 demonstrations and 100,675,063 scored positions in
3,970 updates. Establish actual optimizer exposure from the run ledger.

Of 57,960 held-out records across 19 splits, **30 complete Hermes call-only
examples occur verbatim at the start of longer scheduled conversations**.
At context 2,048 this covers 19 of 23 dev and 11 of 18 final Hermes call-only
examples in the optional B01 capability panels. A complete-conversation
comparison alone misses them. No equivalent whole-target matches were found
in the supplied public suites. Shared instructions, fragments or greetings
alone do not establish that the answer leaked.

Do not use those 30 cases as independent post-SFT evidence. Identify any
selection or promotion that used these panels. If needed, compare the same
checkpoints on fresh, verified held-out data. Dropping matches leaves just
four dev and seven final calls at this length. Keep historical pretraining
measurements distinguishable from post-SFT comparisons.

The pilot sampled ten demonstrations in each of 28 source and domain cells
with seed `4569798312780916719`. One reviewer marked 206 pass, 52 fail and
22 uncertain. Of the failures, 45 had no generic scanner flag. The separate
26 diagnostic cases contributed 17 failures and three uncertain decisions.
These cells differ in size. The raw 52/280 fraction is unsuitable as a
population estimate. This review did not establish independent correctness
for every training answer.

## Changes and replay

The builder records `assistant-prefix-and-quality-v1` in `sft_build_policy`.
Its reuse check rejects a previous policy under the same build ID. It checks
every assistant endpoint with the v5 content split, including a call before
its host response. The [admission checks](../../src/aro/data/posttrain_quality.py)
also apply to the final converted answer, including concise code. They never
execute training data. Reasons prefixed `reviewed_` bind an individual
reviewed failure to the digest of the entire conversation, including roles,
reasoning, declarations, invocations and results. An edited example is
eligible for review again.

On the old imported rows, the following first-reason counts project the
effect of the rules before replenishment. For an overlap, this replay gives
holdout routing priority. These are conservative exclusions. A pattern
match can include a valid answer, particularly for pronouns, quoted material
and sentence boundaries.

| Reason | Records | Scored positions |
| --- | ---: | ---: |
| Additional held-out prefix routes | 1,157 | 710,173 |
| Summary sentence or pronoun constraints | 6,836 | 998,745 |
| Table GPT bare aggregate or unquoted `FROM table` | 937 | 26,669 |
| Tool type, enum or required-field conflict | 337 | 26,516 |
| System formatting, length or punctuation constraints | 8 | 3,285 |
| Invalid standalone Python fence | 1 | 223 |
| Additional reviewed content digests | 39 | 15,470 |
| **Total** | **9,315** | **1,781,081** |

The 1,157 are split-policy exclusions. Only 30 were demonstrated whole
held-out target matches. The SQL rule quarantines the entire observed
template. SQLite rejects the bare table name in a minimal control query.
If the task uses a special placeholder dialect, define that dialect and
validate the resulting queries before readmission. A schema check cannot
prove that the user supplied a tool argument. Check grounding separately.

[Local generators](../../src/aro/data/posttrain_tasks.py) now combine facts
to fit short rewrites, give concrete focus-specific actions, derive word
requests from standalone words and skip malformed integer values in key/value
parsers. Replaying the original seeds checked 49,660 compositional examples,
including all facts in all 41,224 full rewrites. The 31,627 verified instruction
examples included 1,024 frequency checks, 4,356 inclusion checks, 4,759
exclusion checks and 2,408 letter checks. The new canonical contracts route
219 of the 1,254 old parser seeds to different tasks. The remaining 1,035
include an error handler and a nonnumeric case. Tests exercise the trusted
generator on mixed inputs, including `a=word;b=9` with the condition `value > 2`.

All 30 overlap witnesses were blocked. Among the 69 reviewed failures,
58 imported examples would be excluded and 11 local examples regenerate
differently. Check the new answers and neighboring valid cases before
promotion. A changed answer alone is insufficient evidence of correctness.

## Next release

1. Keep the historical campaign and preference parent intact. Select a fresh
   build ID, such as `pt_cd2_v6`, with `configs/posttrain/data.json`. Use
   the same `--build-id` and a fresh `--run-name` when planning an SFT job.
   A review does not launch training or authorize spend.
2. Require the new policy in the receipt. Check source revisions, quarantine
   counts, shortfalls, substitutions, domain quotas, packed utilization and
   scheduled scored-token shares. Keep existing release gates in force.
3. Use `$sft-review` with the new local bundle and authorized held-out suites.
   The [packed audit procedure](https://github.com/mkanat/post-training-skills/blob/main/skills/sft-review/references/aro-v5-corpus.md)
   covers replay of a historical scan and independent inspection of a new
   one. Freeze a new sample before checking answers. Double-review disputed
   or high-impact cases. Check old witnesses plus clean controls. Verify
   split independence again after final packing.
4. Keep raw examples, judgments and detailed reports private. Record the
   resulting audit ID, code revision and any remaining limitations with
   the campaign.
