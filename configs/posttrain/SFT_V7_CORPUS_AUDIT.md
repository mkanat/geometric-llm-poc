# Published v7 and the v8 candidate

**Hold `pt_cd2_v7` before calibration.** The dry run admitted 4,093 updates.
These are corpus results. No SFT update or model comparison took place.

## What changed after the offline check

| Policy v10 build | Manifest SHA-256 |
| --- | --- |
| [Final offline candidate](SFT_V6_CORPUS_AUDIT.md#final-offline-verification-with-policy-v10) | `c11825b37886fcf67dd33a4b5f6122ebf714102c1f25666ed71b6978db1ab516` |
| Published v7 | `2ae17998230eae771f02261cca3ba6144bf6a4c009b5e6bec11a8e761e7bd633` |

Both contained 829,076 records. Matching by ID and decoded content without
the window and index found 829,026 shared records. Each build had 50 unique
OpenCodeInstruct records. Only 89 records kept their ordinal position and
400 shared records crossed the schedule cutoff. The published schedule
selected 828,878 rows with 100,676,295 scored positions. The cause of the
drift remains open.

The final offline scan drew no fresh sample. Every row in the subsequent
review was already in that candidate. The published audit
`70347dd1e2f47394161000706c40a2d7bae7a7385b6f77002c69ac298bc34758`
used seed `2026122601` with ten random records per source and domain cell.

| Queue | Pass | Fail | Uncertain |
| --- | ---: | ---: | ---: |
| Random | 208 | 41 | 1 |
| Separate diagnostics | 12 | 6 | 1 |

The weighted random estimate is 13.58–13.79% of rows (conservative 95%
interval 0–28.74%) and 18.92–19.35% of scored positions on affected
demonstrations. The endpoints vary the uncertain verdict. They measure
exposure to whole demonstrations. Magpie, OpenCodeInstruct and
OpenMathInstruct2 contributed an estimated 13.47 percentage points of that
exposure. Individual source estimates are noisy.

There were no exact example or final-target matches across 57,960 held-out
records. Independent checks covered at least one property on 503,119 rows.
They covered just two of the 41 blind failures, both with a Python syntax
check. Upstream tests missed the difference between an underscore and an
alphanumeric character, and between JSON booleans and numbers. Two earlier
passes with correct final numbers had incorrect intermediate equalities.
The old clean replay included no decision ledgers.

## What policy v11 changes

- [Content checks](../../src/aro/data/posttrain_quality.py) cover speaker
  boundaries, prompt slots, visible constraints, tool inputs and actions,
  Python contracts, and arithmetic assumptions. Whole-conversation digests
  exclude context-specific reviewed failures. On the frozen reviews, general
  rules exclude 30 failures and the digests exclude 17. All 220 v7 passes and
  both uncertain examples remain eligible under these rules.
- [Python eligibility](../../src/aro/data/posttrain_sources.py) requires two
  distinct calls on the same function and at least one result check beyond a
  null expectation. Matching all 248,095 published code prompts to the
  pinned source tests identified 6,169 ineligible plans, including 5,797
  suites expecting only `None`. This comparison parsed the tests as data.
  A null check alone cannot verify a side effect. One such suite supplied a
  host directory to a recursive deletion function.
- Content checks exclude 3,660 rows and overlap the test screen on 118.
  Together these screens affect 9,711 rows with 1,746,537 scored positions
  (1.73% of the packed total). Some otherwise useful rows can be lost. This
  comparison measures neither replacement quality nor residual error.
- [The v8 recipe](data_v8.json) shifts 1.5 percentage points from Magpie to
  rewrites (+1) and generated chat (+0.5). Local sources now target 37.8%
  within a 38% limit. A local check on pinned, nonexecutable inputs reached
  the chat, reasoning and tool totals with the existing same-domain fallback
  from summaries to system chats and from Hermes to Synth-APIGen. Check actual
  shares after packing. The [campaign](campaign_v8.json) preserves the
  parent, domain budgets, total target and spend limits.

## Before training

1. Verify effective worker isolation with harmless controls in the actual
   runtime before processing imported programs or tests. Keep them off the
   host and away from credentials, network and mounted data. Distinguish
   timeouts from wrong results. Preserve records of any earlier host access.
2. Pin the builder, runtime, mirrors and seeds. Use a new ID and keep the
   candidate private. Compare ordered metadata, token IDs, masks, exclusions
   and scheduled exposure on deterministic replay. Resolve drift before
   treating a second build as the reviewed candidate.
3. Run the [review workflow](https://github.com/mkanat/post-training-skills/blob/main/skills/sft-review/references/automatic-review.md)
   with all four earlier reviews, including v7. Check the held-out panels,
   changed examples and replacement distribution. Predeclare a new seed,
   sample sizes and a decision rule. Review the final candidate blind before
   publication. Keep diagnostic rows out of the random estimate. Resolve
   inconsistent judgments and run the strict replay on the completed review.
4. Check that the released hashes match the reviewed artifacts. A new
   candidate needs its own evidence. Reassess quality and cost before
   authorizing any GPU work.
