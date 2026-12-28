# CD2 SFT v9 evidence

The [decision plan](SFT_PLAN.md) uses the cooled 21B CD2 parent at step
160,000. The v5 SFT checkpoint at step 3,970 remains the incumbent. This
record distinguishes a supply estimate, a screened preview, a packed release
and an executed schedule. None implies approval of the next stage.

## Source inventory and isolated verification

On 2026-12-27 I screened 32 pinned OpenCodeInstruct shards, six
OpenMathInstruct2 shards and the chat, tool and grounding sources below.
I used the production adapters, B01 tokenizer and exclusion checks. I reserved
future prompts by a deterministic family hash before sampling, rejected prior
negative matches and capped identical Python solutions at four. The
post-screening inventory is measured in supervised tokens. It includes
replacement candidates beyond the first cut. Keep source terms and attribution
with the private inputs. No raw data or test programs are included here.

| Imported source | Available tokens | Preview 1 tokens |
|---|---:|---:|
| No Robots train via Tülu | 970,321 | 901,223 |
| HelpSteer2 | 538,713 | 508,459 |
| SmolTalk2 everyday | 163,318 | 150,264 |
| WildChat via Tülu | 620,636 | 589,556 |
| SmolTalk2 OpenHermes | 174,025 | 161,975 |
| SmolTalk2 rewrite | 3,030,908 | 1,848,457 |
| SmolTalk2 summarize | 548,751 | 462,116 |
| SQuAD evidence | 1,709,881 | 924,250 |
| OpenCodeInstruct | 10,192,639 | 6,007,226 |
| OpenMathInstruct2 | 5,324,791 | 2,310,484 |
| SmolTalk2 Hermes tools | 73,958 | 57,763 |
| Synth-APIGen | 1,049,222 | 173,298 |
| HotpotQA | 621,593 | 277,267 |

The five natural chat pools yield 2,467,013 tokens after cross-source
deduplication. This includes the targeted expansion to both OpenHermes shards.
Many OpenHermes tasks are short quiz answers. Counting those as dialogue would
overstate supply. The original 33,554,432-token comparison needs at least
3,355,444 natural chat tokens. I reduced the larger target to 23,068,672 and
kept 16,777,216 as the shorter target. These are provisional ceilings subject
to review. Within imported Python I used only the concise conversion to keep
the exact tested program in the answer.

The raw test scanner covered all 3,200,000 candidate rows. It flagged 43,877
null-only suites, 2,150 clock reads, 1,864 large expansions, 1,329 unparsed
workloads and 1,012 deletion leads. Counts can overlap. The policy excluded
these leads. After adding example and independent assertions, scanning the
107,846 transformed suites returned no findings. There were 53,549
evol-instruct and 54,297 self-instruct candidates. Of these, 73,577 had
example assertions and 2,122 had independent family checks.

I used ephemeral isolated Modal CPU workers with no mounted corpus, network,
credentials or Modal access. The first controls caught a same-line loop that
eluded line tracing. I added backward jump monitoring and tested the controls
again. Later pilots exposed work that multiplies across nested loops. A stricter
pre-dispatch bound excluded 176 large inputs. Three uncached repetitions
of the 761-case pilot on seeds 42 and 43 agreed. Three reproducible work-limit
cases stayed quarantined.

Two further uncached passes covered all 107,667 remaining occurrences. I
matched IDs, program hashes, test hashes and both seeds against a roster
derived from the dispatch inputs. Decisions changed for three cases. Across
the two passes I excluded 305 occurrences including those three, 299 work
limits, two wall timeouts and one CPU limit. The remaining 107,362 matched
exactly, with 103,618 passes and 3,744 test failures. No resource failure
counts as a wrong answer. The conservative cost through these trials was
$0.654104. I verified teardown after the jobs.

The private evidence lives under `tmp/sft9`. It includes `pools/*.json`
with input and intermediate hashes, `raw/group*/report.json`,
`admissions/all01/verified.json`, the raw pass ledgers and the two
`*_against_dispatch.json` comparisons. The worker digest begins
`de1e4fa35152`, the packet digest `07eeb5371d48` and the resolved ledger
digest `e4912e79225d`. The worker checks the exact bytes again on consumption.

## First inert preview

The production selection hook exported 250,458 records with 270,529 assistant
turns, 23,106,486 scored tokens and 72,981,429 body tokens before packing.
Generated records contributed 37.80% of tokens and 34.76% of records.
`preview/r01/preview.json` binds the reader export `a6838fa8b553` and
ordered identities, tokens and masks `eeb1e197d45c`. The blind design,
limits and initial audit are in `work/frozen-design.md`,
`reviews/r01/limits.json` and `reviews/r01/pre`. The initial draw includes
1,300 random examples plus 44 diagnostic cases.

**Reject the first preview.** Independent reviewers read 373 cases again,
including negatives, uncertainties and a blinded random subset of passes.
A third independent review and case-level adjudication resolved how to
count 59 disagreements. The random sample has 1,079 passes, 201 failures
and 20 unresolved. The separate targeted queue has 27 passes, 15 failures
and two unresolved. No single decision changes the outcome.

| Measure | Lower | Upper | Limit |
|---|---:|---:|---:|
| Population-weighted rows | 12.98% | 13.70% | 10% |
| Scored tokens on affected rows | 14.63% | 16.01% | 12% |
| OpenCodeInstruct sample | 31% | 32% | 10% |
| OpenMathInstruct2 sample | 5% | 5% | 12% |
| Generated sample | 3.12% | 3.44% | 1% |

The columns count uncertain judgments either way. The conservative 95%
sampling interval for rows is 7.81–18.87%. Separately, 10,000 stratified
bootstrap draws of the random cases gave conditional 95% intervals of
11.69–17.62% and 13.01–19.00% for the two scored-token estimates.
These intervals condition on the observed strata and miss defects absent
from a small sample. See `conditional_intervals.json` and `summary.json`
in the review directory. The targeted queue is excluded from estimates.

Of 201 random failures, 192 had no automatic flag. All 31 failed Python
examples passed syntax and the isolated test admission. The prompts
included conflicting worked examples. OpenCodeInstruct alone accounts
for 8.83 points of the lower scored-token estimate. Natural dialogue also
needs content review. No Robots, HelpSteer2 and WildChat failed 40, 37
and 33 cases respectively in samples of 100. Keep only individually
reviewed Python and natural dialogue candidates for the next preview,
including the reserves. Recheck their rendered identities.

The ten generated failures and one uncertainty all came from the old
formatting tasks. They taught operational updates with specific outcomes
unsupported by the prompt. Replace the generator with one based on supplied
facts. Independently checking the separate constrained-writing tasks found
13,908 distinct groups and no failed content or format checks.

Across 57,960 held-out records, the scanner found 1,363 shared
prompt-and-target pairs in the everyday data, including generic greetings.
Retire this source. A separate turn-level comparison found one shared
normalized program and three matching tool calls. Exclude those along
with matching substantive turns. The initial comparison also covered
544 prior failures and 50 uncertainties across six audits. Keep the
102 pending prior labels separate. The defensive exclusion file contains
1,684 imported prompts, including earlier flags and disputed cases.
Recheck replacement rows and the actual scheduled exposure before training.

## Natural dialogue after individual review

Removing everyday and screening the remaining four sources left 10,431
conversations with 2,298,688 scored tokens. After 7,451 decisions, even
accepting every unread item would have yielded at most 1,665,958 tokens.
The final count before historical and duplicate exclusions was 1,416,839.
The smaller experiment requires at least 1,677,722.

I revised supply by reading the other 50,295 WildChat rows in the same
[Tülu 3 training split](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
at revision `b14afda60f1bbebe55d5d2fa1e4df5042f97f8be`. The second shard
has SHA-256 prefix `c612164eabfacb99`. After the same admission policy,
additional content checks and 31 future reservations, 1,610 conversations
entered blind review. Of these, 984 passed, 554 failed and 72 were uncertain.

Across both rosters the reviewers read all 12,041 conversations in full.
The 7,743 passes, 3,895 failures and 403 uncertainties each matched the
exact text and source digest on replay. I dropped all failures and
uncertainties. Historical exclusions, shared turns and duplicate families
removed a further 35 passes.

| Source | Conversations | Scored tokens | In multi-turn conversations |
|---|---:|---:|---:|
| No Robots | 3,793 | 629,438 | 28,468 |
| HelpSteer2 | 1,171 | 298,083 | 0 |
| WildChat | 2,188 | 664,406 | 121,695 |
| SmolTalk2 OpenHermes | 556 | 111,924 | 0 |
| Total | 7,708 | 1,703,851 | 150,163 |

Prioritize the 651 multi-turn conversations. They provide 8.81% of this
pool by scored tokens. The private ledgers `blind/nat1/final.json` and
`blind/nat2/final.json` bind both reviews. The admitted inventory is
`work/admitted-natural.jsonl`, digest prefix `a98e04ac3fcc`. Its surplus
of 26,129 tokens falls to about 22,525 after builder headroom. Test only
the 16,777,216-token recipe if the actual schedule, fresh random reviews
and the remaining checks qualify. The larger comparison has insufficient
dialogue supply.

### Reconciliation before selection

The second inventory contains 169,622 review candidates. I replayed
each occurrence through the B01 training renderer and decoded its actual
mask. The request, demonstrations and scored count matched the review
input. For each of the 72,000 Python candidates I also checked the program
and test hashes against the two-pass verifier roster. These counts measure
coverage of the inputs. Individual content decisions and the random audit
remain separate.

The rewrite and summary pools contain 523 shared user prompts. The
system messages can request different work on the same passage.
An initial diagnostic join on the prompt alone attributed some historical
rewrites to summaries. Matching by source and prompt reproduced all
105,196 shared records from the rejected first preview, including answer
text, token IDs and masks. For selection, quarantine faults by family and
take at most one occurrence of a shared prompt across sources. Require
the source, frozen occurrence, rendered conversation, ordered training
IDs and mask to match the approved row before either packing pass.

The private reserve now has 10,366 rendered records for future stages
(`work/proof1/reserved.jsonl`, digest prefix `9f420aff0854`). Check
individual turns, programs and calls alongside the original prompt
and family exclusions. These checks and the negative review ledgers
removed a further 19 dialogue passes. The remaining 7,689 conversations
provide 1,701,791 scored tokens before final cross-source exclusions.
At the builder target of 1,681,326 tokens, this leaves 20,465 tokens
of headroom. Retain 3.70 points of No Robots, 1.75 of HelpSteer2,
3.90 of WildChat and 0.65 of OpenHermes within the ten dialogue points.

## Generated candidate checks

I reconstructed the generated portion using the production allocation,
the B01 tokenizer and the firewall. The 9,801 fixed evaluation exclusions
matched the previous manifest. One Python tool request from an uncertain
historical review reappeared with a different first action. Its earlier
answer had modeled a script error and recovery. The new answer went
directly to the calculation. Quarantine the request across sources and
answer variants. The release configuration now pins 2,289 normalized
prompt exclusions. The corrected allocation removed that conversation
and added two shorter ones. The other four domains were byte-identical.

| Generated domain | Conversations | Scored tokens | Checks on the rendered conversation |
|---|---:|---:|---|
| Chat | 22,327 | 1,345,082 | Required facts, wording, markers, fields and 1,307 revisions |
| Code | 8,212 | 672,536 | Printed examples, typed results and mutation controls |
| Math | 25,124 | 3,026,388 | Independent solution of the visible question and exact final answer |
| Tools | 3,318 | 672,638 | Declarations, arguments, call order, results, totals and budget comparisons |
| Grounding | 5,117 | 638,935 | 3,838 answers with matching documents and 1,279 appropriate abstentions |
| Total | 64,098 | 6,355,579 | Before packing and scheduling |

Each of two uncached, shuffled passes in isolated CPU workers accepted
all 8,212 generated Python solutions on 33,669 structured cases. Those
cases included 5,424 examples displayed in prompts. The tests rejected
all 5,206 provided program mutations. In separate passes, a print
recorder checked the single integer printed by all 1,573 Python tool
scripts against answers independently derived from their requests.
All 1,573 deliberately changed expectations failed. Each pass used
both verifier seeds. The CPU workers shut down after each job.

The first cross-check of this revised allocation found no duplicate
groups or remaining exact matches against the comparison panel, future
reserve, held-out sets and recorded negative controls. The imported pool
was still under review. Recheck all final decisions and match generated
records to the actual preview, ordered wire bytes, masks and scheduled
exposure. These controls do not establish complete reasoning quality.

## Screening for the second preview

Keep the 16,777,216 target. Preserve the 59,789 earlier screening judgments
and read the other 85,792 examples in disjoint batches. The new reviewers
used Sol medium after a 240-example calibration. On that deliberately hard
challenge they held 126 of 130 reference defects but also withheld 11 of 88
agreed clean controls. That result supports screening with independent checks.
It cannot measure prevalence in a proposed build.

The first screen covered 145,581 examples across eight imported sources in
addition to the separate natural dialogue review. We matched all newly
assigned items to their full text in the recorded reviewer inputs. Five
items were missing from otherwise complete batches. A fresh reviewer read
all five separately. We retained the original ballots.

| First judgment | Second pass | Second failure | Second uncertain |
|---|---:|---:|---:|
| Pass, sampled within source and review round | 11,074 | 720 | 88 |
| Fail, all | 2,860 | 21,843 | 338 |
| Uncertain, all | 409 | 663 | 700 |

All 26,813 first concerns and 808 newly flagged passes stayed out. The
second pass covered 11,882 of 118,768 first passes. Separate diagnostic
review of five examples per source found seven failures and five uncertain
examples, all already withheld. All 16 shared passes in this targeted
check were acceptable. No disputed item can enter through a majority vote.
The fresh probability samples and the final schedule determine quality.

### Supply after exclusions

After overlap checks the initial rewrite pool fell short by 30,107 scored
tokens even before independent second judgments. Each of the next 2,400
ranked rewrites received two blind reviews. Both passed 1,390. The Hermes
tool source had only 41,104 eligible scored tokens against an initial
requirement of 42,033. The new split assigns 0.20 percentage points to
Hermes and 0.80 to Synth-APIGen. Four points remain generated closed-loop
examples. The overall tool share stays at 5%.

These counts include the reserve needed to fill the last packing step.
The available records include candidates beyond the selection cutoff.

| Imported source | Eligible records | Scored tokens | Needed | Surplus |
|---|---:|---:|---:|---:|
| HelpSteer2 | 1,171 | 298,083 | 294,232 | 3,851 |
| No Robots | 3,781 | 628,815 | 622,091 | 6,724 |
| SmolTalk2 OpenHermes | 556 | 111,924 | 109,286 | 2,638 |
| Tülu WildChat | 2,181 | 662,969 | 655,717 | 7,252 |
| HotpotQA | 8,566 | 247,711 | 201,759 | 45,952 |
| OpenCodeInstruct | 44,146 | 4,495,168 | 4,371,448 | 123,720 |
| OpenMathInstruct2 | 14,944 | 1,989,217 | 1,681,326 | 307,891 |
| SmolTalk2 Hermes | 326 | 40,908 | 33,627 | 7,281 |
| SmolTalk2 rewrite | 11,824 | 1,472,489 | 1,345,061 | 127,428 |
| SmolTalk2 summarize | 15,574 | 355,591 | 336,265 | 19,326 |
| SQuAD evidence | 15,385 | 682,235 | 672,530 | 9,705 |
| Synth-APIGen | 3,743 | 189,822 | 134,506 | 55,316 |

The 122,197 eligible imports supply 11,174,932 scored tokens. The
64,098 generated examples passed a fresh check for duplicated groups,
historical defects and held-out material, including superseded evaluation
prompts. The resulting preview still needs independent review.

## Second preview and recovery

The primary census covered 160,022 imported candidates, including the
12,041 natural dialogue examples and the 2,400 additional rewrites. All
5,431 disagreements between the paired screeners received a separate
blind Astra medium review. The third reviewers marked 3,968 pass, 1,126
fail and 337 uncertain. All disputed examples remained excluded. These
cases were deliberately selected for disagreement, so those proportions
do not estimate defects in the candidate.

The [recovery bundle](sft_v9/README.md) records source coordinates,
ballots, exclusions, test additions, generator draws, B01 and the exact
preview order. The local Git branch `recovery/aro-sft-v9-r02` at `8de4556`
retains preview 2. I verified all 50 public source revisions, file sizes and
digests and separately fetched a missing HelpSteer2 shard. From a clean
export of that commit I recovered the 12 input streams, configuration,
tokenizer and preview. All 517,429,169 bytes matched. The ordered token and
mask digest began `7482ea6b6f7b`. Raw sources or a mirror are still required.

### Blind audit of preview 2

**Hold this candidate.** Its 177,542 records expose 16,814,330 scored tokens
before packing. The seeded draw (431275) had 1,198 passes, 72 failures
and 10 uncertainties. The separate targeted queue had 24 passes and six
failures. A second reviewer assessed 248 examples. All 49 disagreements
received a fresh blind third vote and an explicit ruling. No previous
negative or held-out identity matched the preview in the independent
comparison. We retained every adverse judgment for defensive exclusion.

| Measure | Lower | Upper | Limit |
|---|---:|---:|---:|
| Population-weighted rows | 3.02% | 3.36% | 10% |
| Scored tokens on affected rows | 4.11% | 4.72% | 12% |
| OpenCodeInstruct sample | 3% | 4% | 10% |
| OpenMathInstruct2 sample | 0% | 0% | 12% |
| Generated sample | 0.625% | 0.625% | 1% |

The conservative row interval is 0.04–8.50%. A separate conditional
stratified bootstrap with 10,000 draws gave 95% intervals of 2.55–6.02%
and 3.03–6.74% for the two scored-token estimates. These do not capture
unknown failure modes. Of 72 random failures, 69 had no automatic flag.
No Robots, HelpSteer2 and WildChat accounted for 47 of the failures,
including unsupported details, unmet constraints and lost meaning.

The generated code sample revealed an unbounded decimal conversion before
range filtering. A separate apparent think-block omission came from the
review display. The original audit estimate still counts that judgment.
A reviewer's view must distinguish the supervised rationale from visible
answer content. The conservative exclusion file holds 122 records with
any adverse vote, including three generated examples. After applying those
holds and related exclusions, natural dialogue supplies 1,681,073 scored
tokens against a packing allowance of 1,681,326. Keep future reservations
out of the build. Evaluate the separate OASST1 subset of the same pinned
Tülu train shard for replacements and repeat the full blind sample after
any material change.

## Third preview

I screened the OASST1 portion of the same pinned Tülu 3 training shard.
Of 7,131 conversations, 1,087 reached two independent Sol medium reviewers.
They both accepted 405. A separate Astra medium reviewer assessed each of
the 96 disagreements and found 43 passes, 28 failures and 25 uncertain.
All 96 stayed out. Removing one shared turn and one held-out user match
left 403 candidates with 106,213 scored tokens. The 31 examples assigned to
the future partition never entered the screen.

After the previous holds, the five dialogue sources together supplied
1,786,739 scored tokens. I kept the 10% allocation and set the shares of
all scored positions to 3.6% No Robots, 1.6% HelpSteer2, 3.65% WildChat,
0.6% OpenHermes and 0.55% OASST1. The full imported pool has 122,475
eligible records from 161,109 individual screening decisions. Each of
the 13 sources supplies at least 7,281 tokens beyond its required count.

The local Python generator now bounds the value of each decimal run
before converting it. The tests include a 5,000-digit run of leading
zeroes. The regenerated pool has 64,014 demonstrations with 6,355,799
scored tokens. Each of two isolated CPU passes accepted 8,127 Python
programs and rejected 5,206 mutations. The checks include 188 revised
decimal examples. Each pass on Python tool use verified all 1,573
references and rejected all 1,573 false results. Both jobs shut down.

The production preview contains 177,418 records and 16,814,611 scored
positions, including 348 OASST1 conversations with 92,496 scored positions.
We changed the generator and source mix, so this preview receives a
fresh probability sample with seed 441275 and a separate targeted review.

### Blind audit of preview 3

**Hold this candidate.** Of 1,300 probability draws, 1,203 passed, 74 failed
and 23 were uncertain. The 33 separate targeted checks yielded 25 passes,
six failures and two uncertainties. A second reader assessed 263 records.
All 57 disagreements received a blind Astra medium opinion and a separate
ruling. Hold all 137 records with any concern, including five generated
examples. The comparison against 70,684 held-out rows found no matching
identity. This check alone cannot establish semantic separation.

| Measure | Lower | Upper | Limit |
|---|---:|---:|---:|
| Population-weighted rows | 3.51% | 4.31% | 10% |
| Scored tokens on affected rows | 4.66% | 5.80% | 12% |
| OpenCodeInstruct sample | 5% | 6% | 10% |
| OpenMathInstruct2 sample | 1% | 2% | 12% |
| Generated sample | 0.625% | 1.25% | 1% |

These bounds vary how uncertain decisions are counted. Sampling variation
is separate. The conservative 95% row interval is 0.04–9.45%. Conditional
stratified bootstraps with 10,000 draws gave 95% scored-token intervals of
2.96–6.65% and 3.98–7.90% for the lower and upper estimates.

### Why errors survived screening

A total of 171,981 records retained their wire and prompt digests between
previews 2 and 3. Of the 74 random failures, 71 had appeared in preview 2,
and none of those 71 had been judged in its formal audit. Three were new.
The exclusions worked on the specific records previously identified. The
second sample exposed failures that the earlier screening had let through.

| Approval route | Preview rows | Random draws | Pass | Fail | Uncertain |
|---|---:|---:|---:|---:|---:|
| One import screen | 102,312 | 889 | 799 | 71 | 19 |
| Two import screens | 11,092 | 91 | 88 | 1 | 2 |
| Generated | 64,014 | 320 | 316 | 2 | 2 |

These are raw diagnostics. Source composition, selection and sampling rates
differ between groups. They cannot measure the advantage of one reviewer
or model. Separately, 71 of 74 failures had no automatic flag. The counts
of previously present, singly screened and unflagged failures happen to
match. They describe different properties.

Natural dialogue contributed 49 failures and 17 uncertain cases in 340
draws. Rewrites and summaries contributed 13 failures in 200 draws. Most
review effort on disagreements went to examples already withheld. That
work did little to protect these retained approvals. The [diagnostic
tool](../../tools/review_sft.py) identifies 7,472 dialogue and 25,530 edit
records beyond the direct holds. The dialogue pool had 1,786,739 scored
tokens. Removing the 20,235 directly held tokens leaves at most 1,766,504
against 1,681,326 needed. Further losses of more than 85,178 tokens across
these sources would exhaust aggregate supply. An individual source can run
short earlier. Recheck the margins before scaling.

Two local math decisions and two ambiguous interval tasks made the local
limit unresolved. One math target did omit an explicitly requested check.
On reinspection, the other subtraction was correct. In `3450 − 67 = 3383`
the tens borrow reduces the hundreds digit to 3. The hundreds and thousands
then both compute `3 − 0 = 3`. Two readers had treated the repeated step as
an error. Preserve the original estimates and hold. Examine generated
families directly before accepting an apparent consensus.

### Testing a revised procedure

Two independent Sol medium readers checked 25 private development controls.
Requiring both to pass withheld all ten defective and both ambiguous controls,
but also two of 13 valid controls. They included the correct subtraction and
a harmless omission of incidental detail. We clarified place value, evidence
for omissions and legitimate alternate interpretations.

Two fresh Sol medium readers then received different orders of 32 distinct
controls, including three earlier misses and six related arithmetic regression
probes. Neither saw the key. The pair withheld 13 of 13 defective and both
ambiguous controls and retained all 17 valid ones. One reader alone passed a
change from a tentative finding to a fact. Both labeled a specific diagnosis
of an unseen program uncertain. The key classified that assertion as a
failure. The guide now makes this distinction explicit. Delivery checks
found the text and individual evidence for all 114 readings across both panels.

These small, intentionally difficult panels test the procedure. They give
no estimate of corpus quality or certainty about unseen families. The final
wording change, realistic long batches and new families still need independent
qualification before a production screen. The [revised procedure](SFT_V9_REVIEW.md)
applies prospectively. Replaying the old ballots reproduces all 25 source cells,
including 1,070 records without second judgments. The revised gate rejects them.

The local [recovery snapshot](sft_v9/README.md) at `92ffa52` on branch
`recovery/aro-sft-v9-r03` restored 16 files totaling 517,585,862 bytes from
the pinned sources, including the input preview before these holds. It
preserves historical decisions without raw reviewer notes. No bulk recheck,
packed release or SFT run follows from this audit.

An offline replay split the 33,002 direct survivors into 700 pilot records
and a disjoint remainder of 32,302. Neither group matched any of the 1,954
historical wire exclusions. This checks the proposed assignments only.
Separately, the schedule decoder reproduced the 773,417 demonstrations and
100,675,063 scored tokens in 3,970 archived v5 updates. The v9 admission
fixtures reject a one-token change or a shifted mask bit at unchanged counts.

## Bounded review after preview 3

The [diagnostic report](SFT_V9_DIAGNOSIS.md) records the two larger
qualification panels, independent re-review of 1,000 previously accepted
examples and checks of 63,738 generated demonstrations. Both calibration
attempts stopped. The 32,302-row remainder remains unopened. Keep the
additional 350 diagnostic holds and the earlier 1,954 wire exclusions.
The [decision rule](SFT_V9_RESIDUAL.md) predates the larger panels.
