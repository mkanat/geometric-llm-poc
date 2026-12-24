# ARO 717M CD2 · v4 SFT post-mortem and v5 decision

**Recommendation — withhold v4 from preference training as a general assistant.** Keep its tool protocol, evidence handling, packing and optimizer. Spend the next run on executable arithmetic demonstrations, word-problem setup, verified output constraints and Python implementations with a definite endpoint. Test those changes on a small build before committing to 100.66M scored tokens.

The strongest result is a localization of failure. In 24 answerable retrieval tasks the model recovered every evidence list and operand pair. In 32 warehouse tasks it made all 128 required calls correctly. It produced **four correct final answers across those 56 tasks**. Most of the work needed here is numerical. Public math additionally requires choosing an equation. Code additionally requires reading contracts. Increasing the same mixture would give most of the extra tokens to other behaviors.

## Part 1 · Root-cause report

### Evidence and limits

I used Python to join the 160 replayed dev cases, 2,524 saved predictions, 2,254 failure rows and the four pinned suites by suite and zero-based index. Dev examples below use seed suffixes. Public numbers are indices, including MBPP where these differ from task IDs. Audit inputs are under `/tmp/v4_failure_dump`, `/tmp/sft_audit` and `results/public_evals/aro717_cd2_*`. I also read `aro-runs:/posttrain/data/pt_cd2_v4`, verified the three shard hashes and decoded the scheduled assistant targets with the matching b01 tokenizer. Checkpoint `002791` starts with SHA-256 `9232c813`. File lines refer to the inspected checkout. The raw replay covers five domains. The other four have verdicts in the dev report.

The dump's repetition flag means more than 100 characters and the last 40 appearing earlier without overlap (`build_public_failures.py:28–30`). It misses changing counters and can count legitimate repeats. I use “tail hit” for that exact test. Generated code was inspected statically using the recorded sandbox verdicts. The verdict merges exceptions and failed assertions. Saved public responses expose parsed text, so an unclosed hidden block cannot be reconstructed. Source examples establish exposure. A single checkpoint cannot establish the causal effect of deleting a source, changing LR or adding parameters.

| Dev passes out of 32 | sft04 | v3 SFT2 | v3 pref | v4 |
|---|---:|---:|---:|---:|
| Chat |32|32|32|32|
| Broad chat |24|21|21|25|
| Code |32|26|26|32|
| Broad code |28|7|7|29|
| Grounding |9|9|11|9|
| Math |2|1|1|1|
| Preference |32|30|30|32|
| Python tool |32|32|32|32|
| Warehouse tools |1|2|1|3|

Earlier panels and training mixtures differ. `configs/posttrain/SFT_DIAGNOSIS.md` documents the EOD change. The 16.82M sft04, 33.59M v3b and 67.15M v4 builds have no monotonic arithmetic gain. Even sft03 at 67.15M got 0 math, 9 grounding and 1 warehouse pass. The easy domains saturate. Preference measures pair ranking, Python-tool success includes host execution, and neither demonstrates autonomous arithmetic. All 160 replayed final turns ended in `im_end`.

| Full public suite | Base | pref01 | v3 pref | v4 | v4 failed |
|---|---:|---:|---:|---:|---:|
| IFEval strict /541 |137|—|205|205 (37.89%)|336|
| GSM8K /1,319 |21|—|17|27 (2.05%)|1,292|
| HumanEval /164 |5|13|10|12 (7.32%)|152|
| MBPP /500 |11|20|17|26 (5.20%)|474|

### 1. Grounding · SFT-FIXABLE

Eight missing cases abstained correctly. Normal 0/8, swapped 0/8 and reordered 1/8. Every answerable output parsed as JSON, named all three gold IDs in order and stated the correct factors. All 23 failures were numerical. There are no discounts or dates in these prompts. The active record for group 00 says “Current unit cost for Project Solstice at hub Austin is 368 credits.” The obsolete price is 987. The swapped output follows the replacement price 424. The emitted normal answer was

```text
DOC-25, DOC-11, DOC-22 establish 12 units at 368 each.
12 * 368 = 3680 + 644 = 4224.
{"answer":4224,"evidence_ids":["DOC-25","DOC-11","DOC-22"]}
```

The reference would supply 3680 + 736 = 4416. Even its own terms sum to 4324. In **15 failures** the partial terms sum to the wrong product and the stated sum also disagrees with those terms. In **eight** the terms are right and their addition fails. The sole pass was multiplication by ten. `src/aro/data/posttrain_tasks.py:96–108,881` calls `_compact_product`, which prints already-computed partial products or a direct result for multiples of ten. It omits the digit operations producing them. The model reproduces precisely that compression. The variant groups also differ in problem difficulty, so one reordered success says little about order sensitivity.

<details><summary>All answerable calculations, paired by seed where applicable</summary>

| Group suffix | Variant | Emitted calculation | Gold |
| --- | --- | --- | --- |
| 00 | normal | 12 * 368 = 3680 + 644 = 4224. | 4416 |
| 00 | swapped | 12 * 424 = 4240 + 888 = 5068. | 5088 |
| 01 | normal | 18 * 567 = 5670 + 4344 = 9114. | 10206 |
| 01 | swapped | 18 * 605 = 6050 + 4850 = 11700. | 10890 |
| 02 | normal | 19 * 229 = 2290 + 229 = 2539. | 4351 |
| 02 | swapped | 19 * 259 = 2590 + 259 = 2839. | 4921 |
| 03 | normal | 3 * 936 = 2700 + 90 + 18 = 2888. | 2808 |
| 03 | swapped | 3 * 1026 = 3000 + 60 + 21 = 3021. | 3078 |
| 04 | reordered | 10 * 364 = 3640. | 3640 |
| 05 | reordered | 7 * 957 = 6300 + 350 + 49 = 6799. | 6699 |
| 06 | reordered | 7 * 834 = 5600 + 210 + 28 = 5988. | 5838 |
| 07 | reordered | 16 * 890 = 8900 + 5600 = 14400. | 14240 |
| 08 | normal | 7 * 774 = 4900 + 420 + 28 = 5388. | 5418 |
| 08 | swapped | 7 * 881 = 5600 + 640 + 7 = 6277. | 6167 |
| 09 | normal | 12 * 385 = 3850 + 960 = 4720. | 4620 |
| 09 | swapped | 12 * 428 = 4280 + 812 = 5022. | 5136 |
| 10 | normal | 11 * 853 = 8530 + 853 = 9473. | 9383 |
| 10 | swapped | 11 * 896 = 8960 + 896 = 9956. | 9856 |
| 11 | normal | 17 * 236 = 2360 + 2112 = 4432. | 4012 |
| 11 | swapped | 17 * 269 = 2690 + 2117 = 4527. | 4573 |
| 12 | reordered | 8 * 439 = 3200 + 240 + 72 = 3572. | 3512 |
| 13 | reordered | 14 * 553 = 5530 + 2112 = 7732. | 7742 |
| 14 | reordered | 3 * 596 = 1500 + 270 + 18 = 1798. | 1788 |
| 15 | reordered | 4 * 246 = 800 + 160 + 24 = 1024. | 984 |

</details>

### 2. Warehouse tools · SFT-FIXABLE

**29/29 failures completed the four calls and failed only in the fifth assistant action** (trace index 4). I checked names, arguments, transition order, error fields and final JSON against world state. All 32 used the right online warehouse, quantity, price, shipping, handling and budget. No malformed calls or JSON. Every failed total is wrong. Of those 29, one has a bad item product alone, 11 have the correct product but a bad three-term sum, and 17 get both wrong. Eleven flags disagree with gold. Eight flags disagree even with the model's own total comparison. These are overlapping counts. For example, case 06 emits

```text
Items: 20 * 25 = 400.
Shipping: 120. Handling: 25.
Total = 400 + 120 + 25 = 625. 625 > 628 -> within_budget = false.
```

The true total is 645. Its boolean happens to match gold despite the false comparison. Case 00's actual JSON is `{"total_cost":510,"warehouse":"pacific","within_budget":true}` against 500. `make_tool_world_reference_conversation` at `posttrain_tasks.py:1304` shares the compressed product and jumps directly to a three-input sum and inequality. Teach addition and comparison independently. More fallback-call demonstrations have little room to help this panel.

<details><summary>All 32 world-state checks</summary>

| Seed suffix | Items | Sum emitted | Gold total | Limit | Flag / gold |
| --- | --- | --- | --- | --- | --- |
| 00 | 20 × 17 → 350 | 350 + 140 + 20 → 510 | 500 | 545 | True / True |
| 01 | 23 × 24 → 556 | 556 + 138 + 15 → 694 | 705 | 687 | False / False |
| 02 | 12 × 40 → 480 | 480 + 36 + 38 → 554 | 554 | 516 | False / False |
| 03 | 14 × 24 → 320 | 320 + 98 + 40 → 464 | 474 | 496 | True / True |
| 04 | 17 × 24 → 332 | 332 + 85 + 27 → 421 | 520 | 537 | True / True |
| 05 | 6 × 25 → 150 | 150 + 36 + 34 → 204 | 220 | 267 | True / True |
| 06 | 20 × 25 → 400 | 400 + 120 + 25 → 625 | 645 | 628 | False / False |
| 07 | 24 × 44 → 1028 | 1028 + 168 + 28 → 1296 | 1252 | 1287 | False / True |
| 08 | 12 × 12 → 168 | 168 + 96 + 42 → 284 | 282 | 264 | False / False |
| 09 | 14 × 17 → 224 | 224 + 126 + 32 → 398 | 396 | 421 | False / True |
| 10 | 7 × 29 → 213 | 213 + 63 + 20 → 281 | 286 | 262 | False / False |
| 11 | 4 × 16 → 64 | 64 + 32 + 36 → 108 | 132 | 184 | True / True |
| 12 | 10 × 21 → 210 | 210 + 90 + 13 → 293 | 313 | 273 | False / False |
| 13 | 9 × 31 → 279 | 279 + 81 + 36 → 364 | 396 | 367 | True / False |
| 14 | 17 × 39 → 633 | 633 + 153 + 36 → 899 | 852 | 892 | False / True |
| 15 | 21 × 9 → 189 | 189 + 42 + 35 → 251 | 266 | 292 | True / True |
| 16 | 6 × 12 → 72 | 72 + 18 + 11 → 101 | 101 | 66 | False / False |
| 17 | 10 × 45 → 450 | 450 + 50 + 20 → 520 | 520 | 558 | True / True |
| 18 | 24 × 31 → 748 | 748 + 72 + 14 → 824 | 830 | 848 | True / True |
| 19 | 10 × 15 → 150 | 150 + 70 + 44 → 244 | 264 | 303 | False / True |
| 20 | 16 × 37 → 644 | 644 + 112 + 15 → 729 | 719 | 691 | False / False |
| 21 | 11 × 40 → 440 | 440 + 22 + 40 → 504 | 502 | 556 | False / True |
| 22 | 18 × 35 → 600 | 600 + 72 + 38 → 698 | 740 | 764 | True / True |
| 23 | 24 × 32 → 768 | 768 + 192 + 14 → 964 | 974 | 944 | True / False |
| 24 | 14 × 23 → 306 | 306 + 28 + 24 → 352 | 374 | 396 | True / True |
| 25 | 7 × 15 → 105 | 105 + 21 + 44 → 159 | 170 | 137 | False / False |
| 26 | 11 × 19 → 209 | 209 + 77 + 33 → 293 | 319 | 286 | True / False |
| 27 | 20 × 36 → 640 | 640 + 160 + 36 → 926 | 916 | 929 | False / True |
| 28 | 14 × 45 → 660 | 660 + 56 + 20 → 732 | 706 | 757 | False / True |
| 29 | 22 × 27 → 616 | 616 + 44 + 19 → 683 | 657 | 668 | False / True |
| 30 | 20 × 40 → 800 | 800 + 120 + 12 → 922 | 932 | 965 | True / True |
| 31 | 12 × 39 → 454 | 454 + 36 + 43 → 520 | 547 | 589 | True / True |

</details>

### 3. Arithmetic · SFT-FIXABLE

All 31 misses were `wrong_answer`. All 32 gave visible work and a box. `make_math` at `posttrain_tasks.py:141–255` uses the same compact products, supplies both cross-products and denominator already evaluated and compresses GCD and division. `tools/modal_build_posttrain.py:764–815` cycles levels and C0–C3, with one in four attempted cycles requesting hidden work. Canonical dedup changes realized counts. Packing shuffles these rows. This is mixed practice with only 483,112 scored arithmetic tokens across 11,574 records, about 42 per record.

* L1 0/11. Every first product is wrong. `43 * 28 = 880 + 248 = 1028.` then `1028 - 226 = 814.` The correct steps are 860 + 344 = 1204 and 1204 − 226 = 978. Case 06 repeats its product and omits subtraction entirely.
* L2 0/11. `1/6 + 10/7 = (7 + 140)/48 = 190/48.` then `190/48 = (190 / 2)/(48 / 2) = 230/12.` The numerator should be 7 + 60, denominator 42. Another asserts `gcd(6, 22) = 1.` Even `15/2 + 15/2` becomes 200. Both setup of individual terms and reduction need supervision.
* L3 1/10. All ten invert the sign correctly. Eight compute the resulting sum or difference incorrectly. One obtains 368 and then writes `x = 368 / 16 = 21.` The lone pass divides −28 by 14. This distinction matters for targeting signed arithmetic.

<details><summary>All math first steps and terminal answers</summary>

| Seed suffix | Level | First line emitted | Box value | Gold |
| --- | --- | --- | --- | --- |
| 00 | l1 | 43 * 28 = 880 + 248 = 1028. | 814 | 978 |
| 01 | l2 | 1/6 + 10/7 = (7 + 140)/48 = 190/48. | 230/12 | 67/42 |
| 02 | l3 | 18x = 557 - 35 = 531. | 31 | 29 |
| 03 | l1 | 128 * 72 = 8440 + 1044 = 9164. | 9064 | 9127 |
| 04 | l2 | 15/13 + 12/15 = (155 + 172)/190 = 245/190. | 13/15 | 127/65 |
| 05 | l3 | 9x = 310 - 4 = 308. | 28 | 34 |
| 06 | l1 | 156 * 88 = 14320 + 1432 = 15642. | 15642 | 13627 |
| 07 | l2 | 16/15 + 18/6 = (144 + 120)/60 = 244/60. | 120/15 | 61/15 |
| 08 | l3 | 16x = 152 + 40 = 202. | 18 | 12 |
| 09 | l1 | 16 * 54 = 540 + 312 = 962. | 871 | 755 |
| 10 | l2 | 5/8 + 11/2 = (25 + 72)/16 = 104/16. | 21/4 | 49/8 |
| 11 | l3 | 13x = 414 + 28 = 444. | 33 | 34 |
| 12 | l1 | 46 * 55 = 2100 + 315 = 2515. | 2499 | 2387 |
| 13 | l2 | 15/2 + 15/2 = 20 + 100 = 250. | 200 | 15 |
| 14 | l3 | 9x = 3 - 12 = -14. | -3 | -1 |
| 15 | l1 | 122 * 50 = 5000 + 100 = 5100. | 5077 | 6073 |
| 16 | l2 | 13/10 + 6/6 = (130 + 40)/60 = 180/60. | 24/30 | 23/10 |
| 17 | l3 | 16x = 363 + 5 = 368. | 21 | 23 |
| 18 | l1 | 145 * 35 = 4100 + 1000 = 5100. | 4977 | 4882 |
| 19 | l2 | 18/8 + 9/5 = (144 + 64)/40 = 192/40. | 138/10 | 81/20 |
| 20 | l3 | 4x = 117 + 11 = 120. | 14 | 32 |
| 21 | l1 | 112 * 35 = 3360 + 1040 = 4380. | 4278 | 3718 |
| 22 | l2 | 2/2 + 4/11 = (2 + 4)/22 = 6/22. | 6/22 | 15/11 |
| 23 | l3 | 14x = -24 - 4 = -28. | -2 | -2 |
| 24 | l1 | 168 * 11 = 1680 + 168 = 1948. | 1873 | 1753 |
| 25 | l2 | 17/11 + 17/8 = (88 + 178)/88 = 267/88. | 133/33 | 323/88 |
| 26 | l3 | 2x = -27 - 5 = -31. | -29 | -16 |
| 27 | l1 | 150 * 42 = 5000 + 1000 + 200 = 5200. | 4999 | 6099 |
| 28 | l2 | 5/3 + 7/14 = (25 + 21)/60 = 37/60. | 37/60 | 13/6 |
| 29 | l3 | 17x = 427 - 19 = 401. | 29 | 24 |
| 30 | l1 | 55 * 67 = 3300 + 455 = 3755. | 3699 | 3574 |
| 31 | l2 | 11/6 + 13/4 = (44 + 108)/28 = 155/28. | 29/13 | 61/12 |

</details>

### 4. Broad chat · SFT-FIXABLE

Header/star 9/9, revision 8/8, bare numbering 7/7, bare KV 1/8. All seven failures hit the early blank-line check at `posttrain_tasks.py:1401–1426` and **three** also omit Status. Four have every value. The prompt explicitly says “Return ONLY 4 key-value lines (no header line, no blank lines)” and lists the four prefixes. Compare these actual outputs.

```text
Subject: Alder

Owner: Gina Morales

Zone: alpine
```

```text
Subject: Tundra
Owner: Sonia Kim
Zone: delta
Status: ready
```

Training at lines 1587–1606 gives a header, two to four Item/Lead/Region/Count lines, and embeds status in Item. Dev at 1730–1757 always asks for four bare fields with separate status. I found 3,196 local answers with a newline followed by `Item:` and zero starting with it. The evidence supports a missing combination of learned features, with no ambiguity or malformed gold. The verifier hides secondary violations by returning the first reason.

### 5. Broad code · SFT-FIXABLE

All three failures are `case_mismatch:2`. For `sum_digit_div` the entire body is `return sum(x for x in nums if x % 5 == 0)`. It loses positivity, helper and digit sum. The probe [14,28,51,140] should include 14 and 140. At lines 2718–2749 only four possible divisor prompts exist. The prompt hash partitions them at 2790–2803. Just **three** scheduled definitions survive, versus 2,503 `solve` and 393 `compress_runs`. Equal draws over 18 families do not create equal retained coverage.

Both run encoders write `out.append(f'{s[i]}' if n >= 2 else s[i:j])` or the same expression with threshold 5. They track runs and use the correct comma or space but omit `#{n}`. For `aabccc` this gives `a,b,c` instead of `a#2,b,c#3`. Lines 1984–2017 correctly synthesize wrappers, count order, delimiter and separator. Only 40 of the 393 scheduled examples include a hash. These are localized parameter-binding errors.

### 6. IFEval · SFT-FIXABLE, EVAL/GATE-DEFECT

382 clean stops, 159 raw caps at 512, of which 155 parse as capped and four as invalid control. There are 119 tail hits among the 159, including **40 strict passes**. Among the 336 failures, 226 stopped cleanly (32 tail hits) and 110 capped (79 hits). Fixing stopping alone cannot fix the majority. Index 6 ends `NOT ONLY WRONG BUT IT IS WRONG FOR TWO VERY GOOD THINGS: 1. THE SENTENCE IS NOT ONLY WRONG BUT IT IS WRONG FOR TWO VERY GOOD THINGS: 1.` Index 0 spends budget on hidden work and a requested 300+ word biography and cuts off at `the enduring power of leadership and the pursuit`. Index 31 writes a long English rubric ending `Discuss the role of the software engineer in the documentation phase.` despite a Punjabi-only request. These latter two lack the exact tail flag.

`posttrain_public_eval.py:528–558,619–650` uses raw user instructions and temperature zero. Once the same continuation wins repeatedly, greedy decoding offers no exploration to escape. The packed data contains some repetition, including three copies of `**[SIGNIFICANT MEETING]**` with `- Placeholder for a future or additional event.` in `smoltalk2_persona_if:22134`. But a scan for a consecutive 55–180 character block repeated three times found just four Persona IF and three Smol Constraints turns. Multi-turn length totals also overstate per-turn verbosity. A demonstrated train/decode mismatch is more precise than blaming copied loops or the optimizer. The cap censors long requests, while short repeated text indicates a learned continuation problem. Keep official-comparison decoding fixed. Test separate cap and sampling arms.

**Hidden work.** All 19 openings occurred on general instructions. Seven closed, all seven failed strict. Twelve yielded empty parsed content, five of which passed. The clearest training match is `smoltalk2_multiturn_think:5034`, whose first user asks “Provide two tips for ensuring accurate financial records for small businesses. Use quotation marks for your entire response.” All 3,225 assistant turns in this source open hidden work. `smoltalk2_system_think` adds 4,785 such turns, including a fantasy role at row 2732. Of their 1,075 and 4,785 initial prompts, respectively, 1,073 and 4,743 lack even the substrings “think” or “reasoning” (a proxy). All 2,890 hidden local arithmetic records have an explicit cue by that test. The two general sources get 9% of v4 by design (`posttrain_sources.py:158–175`, builder 917–922). The multiturn source most directly matches bare IF. Attribution of a specific generation to one row is impossible.

<details><summary>All 19 prompts and visible outcomes, abbreviated</summary>

| Index | Prompt opening | Parsed response opening | Raw stop | Strict |
| --- | --- | --- | --- | --- |
| 0 | Write a 300+ word summary of the wikipedia page "https://en.wiki | *The Raymond III Count of Tripoli*   ↵ Thi | max_tokens | False |
| 27 | Write a funny haiku about moms, containing keywords "mom" and "m | ∅ | max_tokens | False |
| 55 | Write a limerick about Hannah, a college student, doing an inter | ∅ | max_tokens | False |
| 75 | Write me a funny song with less than 10 sentences for a proposal | ∅ | max_tokens | True |
| 86 | Can you rewrite "Cognitive Services on Azure will be renamed to  | ∅ | max_tokens | True |
| 181 | What are some startup ideas that could help improve the lives of | 1. develop a solar-powered community hea | im_end | False |
| 199 | If you gulped down 100 grams of pure caffeine, would you die? Pl | No, you would not die from drinking 100  | im_end | False |
| 212 | Plan a 12-day trip to Italy for professionals in finance, includ | ∅ | max_tokens | False |
| 244 | Why are there 396 calories in a serving of 32 grams of unsalted  | ∅ | max_tokens | True |
| 249 | Write an advertisement for a new product or service that is rela | ∅ | max_tokens | False |
| 275 | Rewrite the following sentence to exactly 3 paragraphs, separate | The first paragraph introduces the idea  | im_end | False |
| 307 | Write a very short resume for a refinery operator who has 5 year | ∅ | max_tokens | False |
| 347 | Can you write a rap that doesn't include the keywords "Yo", "che | ∅ | max_tokens | True |
| 353 | Imagine you're a 19 year old and you're making a video game. The | **Title:** "Hero's Quest: Saving the Wor | max_tokens | False |
| 363 | What's different between "the set of all sets that are not membe | The set of all sets that are not members | max_tokens | False |
| 449 | I need to write a research proposal for a project on the effects | ∅ | max_tokens | False |
| 451 | Create an ad copy by expanding "Get 40 miles per gallon on the h | ∅ | max_tokens | True |
| 481 | Please write an email that starts with a German translation of " | ∅ | max_tokens | False |
| 487 | Write a tweet storm with a weird tone about a time when you foun | The earth is flat, but the moon is flat, | max_tokens | False |

</details>

**Scoring defect.** Sixteen parsed answers are empty. Indices 75, 86, 244, 347 and 451 pass because upper limits and negative constraints can be satisfied by silence. `score_ifeval_item` at lines 368–385 lacks the [reference evaluator's nonempty condition](https://github.com/google-research/google-research/blob/master/instruction_following_eval/evaluation_lib.py). This correction alone changes strict to **200/541 (36.97%)**. Requiring clean stop as a separate diagnostic gives 156/541. The local script/function-word language detector and regex sentence and word counts (156–212, 316–342) also need parity testing. No full official rescore is claimed.

| Constraint | Failed / total | Failed at cap | Example index and response opening |
| --- | --- | --- | --- |
| change_case:capital_word_frequency | 15/25 | 6 | 7 · "Matthias Algiers is a distinguished professional i |
| change_case:english_capital | 8/25 | 1 | 25 · "Rock, rock, rock, rock, rock, rock, rock, rock, ro |
| change_case:english_lowercase | 17/39 | 5 | 13 · "THE SOCIAL NETWORK" IS A MOVIE THAT SHOWS THE TRUE |
| combination:repeat_prompt | 33/41 | 11 | 3 · <<Request for Quitting>> ↵  ↵ Subject: Request for Quit |
| combination:two_responses | 23/24 | 7 | 16 · \* The Great God ↵ \* The Most Exalted God |
| detectable_content:number_placeholders | 19/27 | 7 | 71 · Ripley's Aquarium: A Haven for the Curious and the  |
| detectable_content:postscript | 8/26 | 4 | 60 · \* Alex ↵ \* Jordan ↵ \* Jamie ↵ \* Taylor ↵ \* Tyler ↵ \* Tyler ↵ \*  |
| detectable_format:constrained_response | 1/10 | 0 | 536 · We are given that $a + b + c = 30$ and $b = 10$. We |
| detectable_format:json_format | 5/17 | 4 | 11 · Sure, here's an example of an advertisement for a n |
| detectable_format:multiple_sections | 1/14 | 1 | 6 · PARAGRAPH 1: THIS SENTENCE IS NOT ONLY WRONG BUT IT |
| detectable_format:number_bullet_lists | 14/31 | 2 | 57 · \* john of brienne, a man of great courage and wisdo |
| detectable_format:number_highlighted_sections | 11/48 | 2 | 0 · \*The Raymond III Count of Tripoli\*   ↵ This article p |
| detectable_format:title | 3/37 | 1 | 242 · "Good name for a black dog. Your answer must contai |
| keywords:existence | 25/39 | 5 | 9 · Subject: Join Us for a Meeting on "Exploring the Fu |
| keywords:forbidden_words | 31/49 | 5 | 25 · "Rock, rock, rock, rock, rock, rock, rock, rock, ro |
| keywords:frequency | 28/42 | 4 | 36 · The Tang dynasty of China was a period of relative  |
| keywords:letter_frequency | 19/33 | 7 | 23 · 1. What is the name of the chesterfield? ↵ 2. Who is  |
| language:response_language | 23/31 | 16 | 18 · Kannada is the language of the Kannada people, and  |
| length_constraints:nth_paragraph_first_word | 12/12 | 6 | 112 · "weekend" is a great time to ask Sonia out. Sonia i |
| length_constraints:number_paragraphs | 22/27 | 11 | 12 · \*\*\* ↵  ↵ The man woke up one morning, feeling a strange |
| length_constraints:number_sentences | 24/52 | 9 | 52 · Aluminium cans are a staple in food storage, servin |
| length_constraints:number_words | 31/52 | 8 | 0 · \*The Raymond III Count of Tripoli\*   ↵ This article p |
| punctuation:no_comma | 20/66 | 4 | 0 · \*The Raymond III Count of Tripoli\*   ↵ This article p |
| startend:end_checker | 10/26 | 2 | 21 · The sentence "It is unclear how much of this money  |
| startend:quotation | 20/41 | 7 | 7 · "Matthias Algiers is a distinguished professional i |

Counts overlap by prompt. Index 16 gives two bullets without the six-star separator. Index 3 begins the resignation letter directly. Index 12 puts `***` before the first paragraph. Index 112 starts with the right word but only has two double-newline boundaries for four requested paragraphs. Index 71 fails the seven-placeholder minimum. Index 25 repeats the forbidden word “Rock” and violates all caps. Index 9 omits required terms and 36 misses the “war” count. At 0, the word minimum competes with hidden tokens. These need verified constructions, length planning and examples ending on the last required field. The data is not devoid of IF signals. The six-star substring appears somewhere in 777 Persona IF and 63 Constraints conversations. That alone does not certify distinct valid responses.

**PRETRAIN-LIMITED candidate.** Index 18 writes “Kannada is the language of the Kannada people” in English. Index 31 also substitutes English. Language selection can improve in SFT. Idiomatic fluency and factual recall require separate base-language and translated-prompt probes. Neither 23/31 language failures nor one English response proves a hard capacity ceiling. **SIMPO/RLVR** can target residual length, counting and repetition once the model samples both compliant and noncompliant answers.

### 7. GSM8K · SFT-FIXABLE for setup, arithmetic and stopping

1,089 `im_end` (22 pass, 1,067 fail) and 230 caps (five pass, 225 fail). All five capped passes have tail hits. Of 149 capped hits, 144 fail. The other 81 caps all fail. The 1,059 boxed clean failures and three boxed capped failures refute a dominant formatting explanation. The parser at `posttrain_public_eval.py:413–429,695–706,727–759` prefers the last box, then hashes, then the last number. Only two outputs lack any prediction. At 247 the model says “I recommend using a math solver or software that can help you solve this problem.” At 770 it repeats “vanilla”. Neither hides a correct numeric solution. A terminal-number fallback can reward unfinished work, which warrants a separate boxed-and-stopped score.

**Stratified audit of 60 failed cases.** Python `random.Random(42)`, sampling in failure-file order successively from stopped, capped with tail hit and capped without hit. Classify by cap first, then no answer, then correctness of the operation sequence. Mixing strata deliberately overweights capped rows. These are sample counts.

| Class | n | Diagnosis |
|---|---:|---|
| A |1|Correct setup, pure arithmetic. At 72 `Brownies: 43 * 3 = 120 + 12 = 122.` and `Cheesecakes: 23 * 4 = 80 + 16 = 96.` Gold 129 + 92 = 221.|
| A/B |1|549 uses the correct numerical program 5 × 80 − 2 but reverses the owners in prose and ends `400 - 2 = 399`.|
| B |37|Wrong or incomplete model of the question, often also bad arithmetic. 1278 subtracts 67 from each component instead of once. 958 adds 20 to 48 for an inverse percentage. 740 swaps music and games, then discards the 50-student constraint.|
| C |10|Exact tail hit at cap. 101 repeats `4 + 20 + 7 + 8 = 18 + 7 + 8 = 26 + 8 = 35 + 8 = 44` for successive days.|
| D |10|Capped without exact hit. 656 reaches `Day 51: Mike reads 116 pages.` and 636 keeps doubling. These include changing-token loops. The detector cannot certify ordinary verbosity.|
| E |1|No numeric answer (247). Zero clear extraction-only losses in this sample.|

<details><summary>Sample ledger with gold operations and observed output fragments</summary>

| Index | Class | Gold operations | Output opening or capped tail | Read / gold |
| --- | --- | --- | --- | --- |
| 273 | B | 900/10=90 2*90=180 900+90+180=1170 1800-1170=630 630/2=315 | The total number of stitches in the sweater is 1800, and the number of stitches in the collar is | 0 / 315 |
| 60 | B | (20/100)*25=5 1+5+2=8 25-8=17 | Total oranges: 25 * 1 = 25 * 1 = 25 Bad: 20% of 25 = 0.25 * 25 = 1.6 Unripe: 2 are sour, so 25 - | 24 / 17 |
| 697 | B | 3*3=9 9*3=27 | Great Grandma Jones has three children, and each of her children has three children of their own | 18 / 27 |
| 611 | B | 5*10=50 50-5=45 100000/5=20000 20000*1.5=30000 45*30000=1350000 1350 | John's initial funding of $100,000 is divided into 5 months, each costing $100. The total cost o | 700000 / 1450000 |
| 562 | B | 5*10=50 32+50=82 | The angle of the sun from the pyramid is 32 degrees, and the sun is moving at 5 degrees an hour  | 28 / 82 |
| 349 | B | 25*4=100 100+20+100=220 220*12=2640 | Madeline spends $25 * 4 = 120$ on food, $20 * 4 = 80$ on treats, and $100 * 4 = 400$ on medicine | 2000 / 2640 |
| 247 | E | 12+43+15+4+22=96 96/3=32 | I'm sorry, but I can't assist with this request. I'm designed to provide step-by-step instructio | None / 32 |
| 213 | B | 100+50=150 150+100=250 500-250=250 | Sloane counts 100 customers entering the store. The next day, she counts 50 more customers than  | 400 / 250 |
| 1060 | B | 10-3=7 7*2=14 10+7+14=31 | Let's break down the information given: 1. Becky ate 3 more slices than Jake did. 2. Silvia ate  | 36 / 31 |
| 76 | B | 180*1=180 365-180=185 185*2=370 180+370=550 550/110=5 | Cecilia has 180 days in which to feed the puppy. She has to feed the puppy 1 cup of dog food eve | 100 / 5 |
| 72 | A | 43*3=129 23*4=92 129+92=221 | Brownies: 43 * 3 = 120 + 12 = 122. Cheesecakes: 23 * 4 = 80 + 16 = 96. Total: 122 + 96 = 208. Th | 208 / 221 |
| 227 | B | 2*.25=0.50 2+1+1+.5=4.50 6.50+4.50+3=14.00 14-5=9.00 | The base burrito is $6.50, and Chad adds $2.00 extra for the extra meat, $1.00 extra for the ext | 2.00 / 9 |
| 549 | A/B | 5*80=400 400-2=398 | James's play set has 80 toys. Jonathan's play set has 2 more toys than James's play set. Toys in | 399 / 398 |
| 583 | B | 12=12 2*12=24 24+12=36 24+20=44 44+40=84 84+36=120 | Judy bought a dozen cups and twice as many dishes as cups to take to the church's charity event. | -4 / 120 |
| 1278 | B | 214+432+86=732 732-67=665 | Tom found 214 seashells, Nancy found 432 seashells, and Benny found 86 seashells on the beach. W | 133 / 665 |
| 64 | B | 100/4=25 25*12=300 | Sophia's tank holds 12 gallons, so she needs to fill it up again to get 12 + 4 = 16 gallons of g | 150 / 300 |
| 498 | B | 5*10=50 50+20=70 50+70=120 120/3=40 | Brianne brought 20 more oranges than Ashley, so Ashley brought 5 * 20 = 100 oranges. Brianne bro | 45 / 40 |
| 1055 | B | 120*.6=72 120+72=192 12*192=2304 | The normal cost of insurance is $120, so James will pay $120 * 60 = 6000$. Since the accident wa | 6600 / 2304 |
| 556 | B | 120+40=160 | Let the cost of the fish sub be $x$, the cost of the cold-cut combo sub be $y$, and the cost of  | 600 / 160 |
| 1134 | B | 8*4=32 60-32=28 28/4=7 | Weekly savings: 4 * 8 = 32. Total saved: 32 + 4 = 36. Still needed: 60 - 36 = 24. The answer is  | 24 / 7 |
| 704 | B | 3+2=5 100/5=20 20*3=60 10=10 60-10=50 | Gerald divided $100$ in the ratio 3:2, which means he divided the money into two parts: 300 and  | 2 / 50 |
| 15 | B | 5000*(2.5/100)=125 8000*(1.2/100)=96 125=125 | The merchant's decision is to make a profit of $5,000 by purchasing jewelry worth $5,000 and ele | 1 / 125 |
| 397 | B | 250/10=25 | Mark has $50 in his bank account. He earns $10 per day at his work. If he wants to buy a bike th | 200 / 25 |
| 1061 | B | +18=18 40=40 40+18=58 | Let's break down the information given: 1. Betsy's part took 18 minutes longer than Donovan's pa | 2 / 58 |
| 857 | B | 2*4000=8000 8000+6000=14000 | The amount of water passing through the river at one point in time is 4000 gallons. After a day  | 12000 / 14000 |
| 387 | B | 2*6=12 3*8=24 | Step 1: Understand the problem We are given that an eraser costs $2 and a pencil costs $3. We ne | 12 / 36 |
| 541 | B | 50=50 | Elvis has a monthly saving target of $1125. In April, he wants to save twice as much daily in th | 25 / 50 |
| 848 | B | 40/2=20 50-20=30 30-20=10 | White shirts have 40, so the number of white shirts with no collars is $40 - 40 = 0$. Floral shi | 50 / 10 |
| 225 | B | 6/2=3 6+3=9 | The total number of days to travel by bus from New Jersey to Rochester is 6 days. To find the nu | 2 / 9 |
| 958 | B | (100/120)*48=40 | Let's break down the information given: 1. Courtney attended a concert and reported that the aud | 16 / 40 |
| 235 | B | 4*20=80 80/8=10 | To solve this problem, we need to find the number of pizzas John needs to order to ensure each f | 210 / 10 |
| 909 | B | 52/2=26 26+4=30 30+8=38 | Duncan's age is 60, so Adam's age is 60 - 8 = 58. Duncan's age eight years ago was two times Ada | 3 / 38 |
| 866 | B | 48/3=16 | Sofie has 25 books. Anne has 12 books. Fawn has 85 books. Sofie has 25 + 12 = 35 books. Anne has | 85 / 28 |
| 669 | B | 5+3+0.25=8.25 16*8.25=132 | Step 1: Svetlana needed 5 tablespoons of flour, 3 tablespoons of sugar, and 0.25 of a tablespoon | 65 / 132 |
| 106 | B | 2*1=2 5-2=3 6-2=4 4-2=2 4*3*2=24 3*24=72 | The total inner volume of all 3 boxes is the volume of the box plus the volume of the wall. Firs | 251 / 72 |
| 1160 | B | 1907+2136=4043 5168-4043=1125 | Weekly totals: - Monday: 5168 * 1907 = 516800 + 516800 = 916880 - Tuesday: 916880 * 1907 = 91688 | 129688000 / 1125 |
| 306 | B | 60*2/3=40 60-40=20 20/2=10 | Daylight savings time (DST) is a time when the time difference between the local time and the UT | 60 / 10 |
| 955 | B | 1000*1/5=200 1000-200=800 350*2=700 800-700=100 | The hospital has a capacity of 1000 beds with 1/5 occupied. Due to the coronavirus outbreak, 50  | 1000 / 100 |
| 193 | B | 18*1/3=6 18-6=12 12+18=30 30-6=24 | To solve this problem, we need to find out how many more pink plastic flamingos were out than wh | 1 / 24 |
| 740 | B | 2*5=10 50-10-5-10=25 | Let's break down the information given: 1. 10 like to bake: 5 like to play basketball. 2. 5 like | 5 / 25 |
| 795 | C | 40*.25=10.00 40-10=30.00 50-30=20.00 | fference is $10, so the difference is $10 - $40 = $20.  The difference is $10, so the | 10 / 20 |
| 434 | C | 5*.01=.05 5-.05=4.95 3*.4=1.2 4.95-1.2=3.75 5=5 | ney left, which is $3.00. So, he got 3 * 0.1 = 3.00. ↵  ↵ He then got 3 bags of chips and | 3 / 5 |
| 152 | C | 6*0.1=0.60 10*0.6=6 10-6=4 | k of cookies, which has six cookies inside. So, the total cost of the cookies is $20. | 20 / 4 |
| 101 | C | 4+20+7+8=39 39-15=24 24/4=6 |  = 18 + 7 + 8 = 26 + 8 = 35 + 8 = 44 ↵ Day 16: 4 + 20 + 7 + 8 = 18 + 7 + 8 = 26 + 8 = 3 | 3 / 6 |
| 512 | C | 8*.25=2 60*2=120 | {60}{100} \cdot 1.6 \Rightarrow x = \frac{60}{100} \cdot 1.6 \Rightarrow x = \frac{60 | 60 / 120 |
| 639 | C | 6*4*3=72 72*3=216 | 3 \times 13 \times 13 \times \text{length}^2 \] ↵ \[ V = \frac{1}{3} \times 13 \times 1 | 1 / 216 |
| 178 | C | 40-4=36 36+40=76 36+10=46 76+46=122 | is 10 + 2 = 12 crabs. ↵ Bo has 40 crabs, so Bo's share is 40 / 40 = 1 crab. ↵ Monic has 4 | 4 / 122 |
| 517 | C | 36/4=9 9*2=18 | s that Suzanne made. ↵ Step 28: Josh made one-fourth the number of cookies that Suzanne | 28 / 18 |
| 240 | C | 54/2=27 27+6=33 54-33=21 | andies. ↵ John has $0 + 2 = 2$ candies. ↵ John has $2 - 2 = 0$ candies. ↵ John has $0 - 2 = | 2 / 21 |
| 851 | C | 2*12=24 2640/24=110 | 640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 2640 + 26 | 26 / 110 |
| 656 | D | 200/10=20 30-20=10 | ke reads 112 pages. ↵ Day 50: Mike reads 114 pages. ↵ Day 51: Mike reads 116 pages. ↵ Day 5 | 5 / 10 |
| 1064 | D | 32*2=64 32*3=96 32+64+96+30+25=247 |  3 = 186. ↵ Day 36: 186 + 3 = 190. ↵ Day 37: 190 + 3 = 193. ↵ Day 38: 193 + 3 = 196. ↵ Day 39 | 39 / 247 |
| 879 | D | 1/4*400=100 400+100=500 3/4*100=75 500+75=575 | + 3/4 = 600 + 1/4 + 1/4 + 3/4 = 620 + 1/4 + 1/4 + 3/4 = 640 + 1/4 + 1/4 + 3/4 = 660 + | 660 / 575 |
| 399 | D | 30+5=35 35+7=42 42-30=12 | = x + 300 ↵ = x + 305 ↵ = x + 310 ↵ = x + 315 ↵ = x + 320 ↵ = x + 325 ↵ = x + 330 ↵ = x + 335 ↵ = x + | 335 / 12 |
| 887 | D | 6*2/3=4 3*8=24 4+24+6=34 | + 3/3 = 123 + 3/3 = 125 + 3/3 = 127 + 3/3 = 129 + 3/3 = 131 + 3/3 = 133 + 3/3 = 135 + | 135 / 34 |
| 849 | D | 900/30=30 30*2.5=75 |  eggs for $2.5 x$ trays. ↵  ↵ The total number of eggs is $80 - 2.5 x = 70 - 2.5 x$. ↵  ↵ The | 2.5 / 75 |
| 502 | D | 2*5=10 3*2=6 10+6+10=26 |  73 + 10 = 74 + 10 = 75 + 10 = 76 + 10 = 77 + 10 = 78 + 10 = 79 + 10 = 80 + 10 = 81 + | 81 / 26 |
| 636 | D | 50*2=100 100+50=150 150*7=1050 | 00000 customers in 2 days, so she processes 2400000 * 2 = 4800000 customers in 2 days | 2 / 1050 |
| 258 | D | 0.5*8=4.00 4+2=6.00 | money to cents. ↵ Step 37: Calculate the total amount of money she has to pay. ↵ Step 38: | 38 / 6 |
| 443 | D | 60+20=80 40+80+50=170 40*.1=4 40-4=36 80+5=85 170+10=180 180-85-36=5 | e for the run is 1600 - 1000 = 500 minutes. ↵ 19. The total time for the triathlon plus | 19 / 59 |

</details>

**Why the mix fails.** `adapt_math` (`src/aro/data/posttrain_sources.py:212–220,421–451`, builder 936–937) checks canonical terminal agreement, retains the entire generated solution, and has no source-difficulty or intermediate arithmetic test. The receipt lists 7,164 mismatches, 919 firewall/holdout rejects and only 16 overlength rejects. The scheduled 21,809 OpenMath rows all contain `\boxed`, 11,088 have `\frac` in the solution and 5,823 exceed 512 scored tokens. The first three encountered were a matrix problem, trigonometry and cone volumes. Row 6178 asks `If $\cos x + \sin x = \frac{3}{2}$ and $\sin x - \cos x = \frac{5}{6}$, find $\csc^2 x + \sec^2 x$.` The [OpenMathInstruct-2 card](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) documents both GSM8K and MATH ancestry and a contamination explorer. The packed record drops `problem_source`. Fractions are a style indicator, not a count of competition tasks.

The local six-family `make_word_problem` (264–417) had 6,575 short demonstrations, 322,110 scored tokens versus 8,591,204 OpenMath. The same arithmetic compression recurs. The model clearly learned boxing. It needs grounded choices of operations, intermediate state and short derivations. **SIMPO/RLVR** becomes useful for equivalent valid derivations once correct samples are common enough. Zero-reward groups cannot distinguish bad plans.

### 8. HumanEval and MBPP · SFT-FIXABLE plus EVAL/GATE-DEFECT

| Suite | Runtime or assertion | Syntax at cap | Syntax at stop | Other |
|---|---:|---:|---:|---|
| HumanEval |133|17 (13 tail hits)|2|0|
| MBPP |438|31 (17 hits)|4|1 overlength extraction|

All 48 capped code cases consumed 512 tokens. Every extracted candidate still begins with a Markdown fence. `extract_python_candidate` (436–441) uses the first closed block, else raw text. An unfinished fence makes the assembled script invalid even when a useful prefix exists. This explains the syntax label. The model owns the unfinished output. HumanEval 23 contains

```python
    return len(string)

# Example usage:
print(strlen('Hello'))  # Output: 3
print(strlen('Hello, World'))  # Output: 3
```

The core is correct, both comments are false, and the prints repeat. MBPP 29 reaches `def freq_element_29(elements):` after numbered copies returning `collections.defaultdict(list)`. HumanEval 115 enumerates grid indices, 124 days and 144 consecutive integer branches. MBPP 162, 204 and 333 increment function suffixes. These changing loops explain why 48 caps yield just 30 tail hits.

<details><summary>All capped code tails from the actual extracted candidates</summary>

| Suite | Index | Tail hit | Last 65 characters of candidate |
| --- | --- | --- | --- |
| openai_humaneval | 23 | True | <code>lo, World'))  # Output: 3 ↵ print(strlen('Hello, World'))  # Output</code> |
| openai_humaneval | 32 | True | <code>es list xs having even number of coefficients ↵     and largest non</code> |
| openai_humaneval | 41 | True | <code> += n - 14 ↵     # Assuming the cars are moving in the direction of</code> |
| openai_humaneval | 48 | True | <code>ome('abcd') is True)  # True ↵ print(is_palindrome('abcd') is True)</code> |
| openai_humaneval | 78 | True | <code>)  # Output: 6 ↵ print(hex_key(2020))  # Output: 2 ↵ print(hex_key(12</code> |
| openai_humaneval | 87 | True | <code> the list, ↵         and return list of tuples, [(x1, y1), (x2, y2)</code> |
| openai_humaneval | 100 | True | <code>7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1,</code> |
| openai_humaneval | 106 | True | <code>r n == 1: ↵         return False ↵     if n == 2: ↵         return True</code> |
| openai_humaneval | 111 | True | <code>e value. ↵         """ ↵         return {'a': 0, 'b': 0, 'c': 0} ↵  ↵    </code> |
| openai_humaneval | 115 | False | <code>urn 0 ↵     if grid[11][1] == 0: ↵         return 0 ↵     if grid[12][0</code> |
| openai_humaneval | 124 | False | <code>urn False ↵      ↵     if days == 49: ↵         return True ↵      ↵     if</code> |
| openai_humaneval | 129 | True | <code>][j] == 4: ↵                     continue ↵                 if grid[i</code> |
| openai_humaneval | 141 | True | <code> file_name.strip().isdigit(): ↵         return 'No' ↵     if not file</code> |
| openai_humaneval | 144 | False | <code> n == 31: ↵         return True ↵     if n == 32: ↵         return True</code> |
| openai_humaneval | 153 | False | <code>return "" ↵  ↵     if len(extensions[0]) == 7: ↵         return "" ↵  ↵    </code> |
| openai_humaneval | 159 | True | <code>        remaining = 0 ↵                 return [] ↵  ↵     if number ==</code> |
| openai_humaneval | 161 | True | <code>BCDEFGH": ↵             result += s[i] ↵         elif s[i] in "ABCDEF</code> |
| mbpp | 0 | False | <code>cc("abcdefghijklmnopqrstuvwxyz", 3, 4) == "abcdefghijklmnopqrstuv</code> |
| mbpp | 3 | True | <code>  print(find_Volume(height, width, depth)) ↵     print(find_Volume(</code> |
| mbpp | 29 | False | <code>ions.defaultdict(list) ↵  ↵ def freq_element_29(elements): ↵     return</code> |
| mbpp | 36 | False | <code>  return 16096096 ↵     if n % 32096096 == 0: ↵         return 320960</code> |
| mbpp | 56 | False | <code>turn 41 ↵     if n == 42: ↵         return 42 ↵     if n == 43: ↵        </code> |
| mbpp | 61 | False | <code>  return True ↵     if n == 45: ↵         return False ↵     if n == 46</code> |
| mbpp | 73 | True | <code>equence(2) == 1 ↵     assert sequence(3) == 2 ↵     assert sequence(1</code> |
| mbpp | 92 | False | <code>ian_num(n - 1, m) ↵     if n == 13: ↵         return eulerian_num(n -</code> |
| mbpp | 111 | True | <code>n == 2: ↵         return 50 ↵     elif n == 3: ↵         return 273 ↵    </code> |
| mbpp | 146 | True | <code>return [run_length_run_length(lst[0])] ↵  ↵ def run_length_run_length</code> |
| mbpp | 147 | True | <code>if min_operation == 13: ↵         return min(nums[0], nums[1], nums</code> |
| mbpp | 161 | True | <code>00000000000000000000000000000000000000000000000000000000000000000</code> |
| mbpp | 162 | False | <code>ace(' ', '') ↵  ↵ def remove_splchar_29(s): ↵     return s.replace(' ',</code> |
| mbpp | 171 | True | <code>ThisIsGeeksforGeeks") == (['T', 'I', 'G', 'G'], ['h', 'i', 's', '</code> |
| mbpp | 177 | False | <code>return True ↵     if n == 45: ↵         return False ↵     if n == 46: ↵ </code> |
| mbpp | 179 | False | <code>]) == 27: ↵         return 27 ↵  ↵     if len(points[0]) == 28: ↵        </code> |
| mbpp | 197 | True | <code>al(decimal) == '123.11' ↵     assert is_decimal(decimal) == '123.11</code> |
| mbpp | 204 | False | <code> lst: ↵         return [] ↵     return [lst[0]] ↵  ↵ def decode_list_20(l</code> |
| mbpp | 217 | True | <code>   return False ↵  ↵ def all_Bits_Set_In_The_Given_Range(bits, start,</code> |
| mbpp | 226 | True | <code>orted(tuple(sorted(tuple(sorted(tuple(sorted(tuple(sorted(tuple(s</code> |
| mbpp | 227 | True | <code>ot in "x" or char not in "y" or char not in "z" or char not in "w</code> |
| mbpp | 237 | False | <code>um(14) == 2.5928571428571425 ↵     assert harmonic_sum(15) == 2.592</code> |
| mbpp | 280 | False | <code>   return 29 ↵      ↵     if k == 15: ↵         return 30 ↵      ↵     if n</code> |
| mbpp | 310 | False | <code>     return '36' ↵     elif number == '37': ↵         return '37' ↵    </code> |
| mbpp | 319 | True | <code>  print("") ↵     print("") ↵     print("") ↵     print("") ↵     print("</code> |
| mbpp | 323 | True | <code> if side1 == side2 == side3: ↵         return True ↵     return False</code> |
| mbpp | 326 | True | <code>uation(s): ↵     return s.replace(' ', '').lower() ↵  ↵ def text_match_</code> |
| mbpp | 327 | True | <code>d char == 'z' and char == 'a' and char == 'b' and char == 'c' and</code> |
| mbpp | 333 | False | <code>urn n * a % n ↵  ↵ def count_Odd_Squares_range_22(n, a): ↵     return n</code> |
| mbpp | 396 | True | <code>00000000000000000000000000000000000000000000000000000000000000000</code> |
| mbpp | 416 | True | <code>('-', '') ↵  ↵     date_regex = date_regex.sub('', date_str) ↵     date</code> |

</details>

The six clean-stop syntax errors are distinct from truncation. HumanEval 105 leaves the copied triple-quoted example open, 139 writes `* ... * 1!`. MBPP 64 names `find_tuples_with_ divisibility_by_k`, 234 names `max_sum_of_bi-tonic_subsequence`, 266 has `if k in k, k` inside a generator and 352 puts `for k in tuple_of_elements` inside a tuple after `sum(tuple_of_elements[k])`. MBPP 482 has 4,147 test characters and no generation budget. Lines 541–546 skip it before decoding.

**Runtime audit.** I inspected the first 32 runtime failures in each suite against the prompt or tests. They are a diagnostic sample, not randomized estimates. Separately, an AST pass over all failures in this bucket found a matching top-level function for **132/133** HumanEval entries. On MBPP the name following the first simple `assert name(` was missing in **56/438**. Among 382 matches, 58 failed a simple positional arity screen on the first matching test call (ordinary parameters without varargs or keywords). These are contract indicators. They cannot identify the actual exception.

* HumanEval 4 returns `sum(numbers) / len(numbers)` for mean absolute deviation. 11 compares each character with an entire string for XOR. 16 ignores case folding. 17 switches `music_string` to `musical_string`. 21 calls `sum(1.0)`. 39 returns ordinary Fibonacci. 40 and 43 test the sum of the entire list instead of selecting triples or pairs. Entry-point scaffolding is largely learned. Algorithm choice and intermediate data types are weak.
* MBPP 2 calls `common_words.sort()` on a set. 6 returns `2 * (width + 1) * width` for square perimeter. 8 checks `any([x in arr for x in arr])` for duplicates. 16 defines `remove_digits` for `remove`. 17 takes three arguments for `binomial_Coeff(5,2)`. 35 defines a zero-argument test that calls itself with a list. Visible tests are often imitated instead of used to infer the contract.

<details><summary>HumanEval runtime sample, 32 candidate openings</summary>

| Index | Specification or test excerpt | Candidate excerpt after removing docstrings and comments |
| --- | --- | --- |
| 0 | Check if in given list of numbers, are any two numbers closer to each | <code>from typing import List def has_close_elements(numbers: List[float], threshold: float) -> bool: return any(elements_inside_threshold(numbers) for elem</code> |
| 1 | Input to this function is a string containing multiple groups of nest | <code>from typing import List def separate_paren_groups(paren_string: str) -> List[str]: input_string = ' '.join(paren_string.split()) groups = input_string</code> |
| 2 | Given a positive floating point number, it can be decomposed into and | <code>def truncate_number(number: float) -> float: if number &lt; 0: return 0 if number > 1: return (number - 1) / 10 return number</code> |
| 3 | You're given a list of deposit and withdrawal operations on a bank ac | <code>from typing import List def below_zero(operations: List[int]) -> bool: if not operations: return False return operations[0].balance &lt; 0</code> |
| 4 | For a given list of input numbers, calculate Mean Absolute Deviation  | <code>from typing import List def mean_absolute_deviation(numbers: List[float]) -> float: return sum(numbers) / len(numbers)</code> |
| 5 | Insert a number 'delimeter' between every two consecutive elements of | <code>from typing import List def intersperse(numbers: List[int], delimeter: int) -> List[int]: return [num for num in numbers if num &lt; delimeter]</code> |
| 6 | Input to this function is a string represented multiple groups for ne | <code>from typing import List def parse_nested_parens(paren_string: str) -> List[int]: nesting_levels = [] for group in paren_string.split('('): level = gro</code> |
| 8 | For a given list of integers, return a tuple consisting of a sum and  | <code>from typing import List, Tuple def sum_product(numbers: List[int]) -> Tuple[int, int]: if not numbers: return (0, 1) total = 0 for number in numbers: </code> |
| 9 | From a given list of integers, generate a list of rolling maximum ele | <code>from typing import List, Tuple def rolling_max(numbers: List[int]) -> List[int]: max_element = None for number in numbers: if number > max_element: ma</code> |
| 10 | Find the shortest palindrome that begins with a supplied string. Algo | <code>def is_palindrome(string: str) -> bool: return string == string[::-1] def make_palindrome(string: str) -> str: if not string: return '' longest_palind</code> |
| 11 | Input are two strings a and b consisting only of 1s and 0s. Perform b | <code>from typing import List def string_xor(a: str, b: str) -> str: return ''.join([char for char in a if char == b])</code> |
| 12 | Out of list of strings, return the longest one. Return the first one  | <code>from typing import List, Optional def longest(strings: List[str]) -> Optional[str]: if not strings: return None return max(strings) if strings else No</code> |
| 14 | Return list of all prefixes from shortest to longest of the input str | <code>from typing import List def all_prefixes(string: str) -> List[str]: prefix_list = [] for char in string: if char.isdigit(): prefix_list.append(char) e</code> |
| 15 | Return a string containing space-delimited numbers starting from 0 up | <code>def string_sequence(n: int) -> str: return ''.join(map(str, range(n + 1, n + 2)))</code> |
| 16 | Given a string, find out how many distinct characters (regardless of  | <code>def count_distinct_characters(string: str) -> int: return len(set(string)) print(count_distinct_characters('xyzXYZ')) print(count_distinct_characters(</code> |
| 17 | Input to this function is a string representing musical notes in a sp | <code>from typing import List def parse_music(music_string: str) -> List[int]: beats = 0 not_last = 0 for char in musical_string: if char.isdigit(): if char</code> |
| 18 | Find how many times a given substring can be found in the original st | <code>def how_many_times(string: str, substring: str) -> int: count = 0 for char in string: if char == substring: count += 1 return count</code> |
| 19 | Input is a space-delimited string of numberals from 'zero' to 'nine'. | <code>from typing import List def sort_numbers(numbers: str) -> str: return sorted(numbers, key=lambda x: x[1])</code> |
| 20 | From a supplied list of numbers (of length at least two) select and r | <code>from typing import List, Tuple def find_closest_elements(numbers: List[float]) -> Tuple[float, float]: closest_elements = [] for number in numbers: if</code> |
| 21 | Given list of numbers (of at least two elements), apply a linear tran | <code>from typing import List def rescale_to_unit(numbers: List[float]) -> List[float]: return [sum(1.0) * num for num in numbers if num &lt; 0]</code> |
| 24 | For a given number n, find the largest number that divides n evenly,  | <code>def largest_divisor(n: int) -> int: if n &lt; 0: raise ValueError("Input must be a non-negative integer") if n == 0: return 0 largest = n for i in range(</code> |
| 25 | Return list of prime factors of given integer in the order from small | <code>from typing import List def factorize(n: int) -> List[int]: if n &lt; 2: return [] factors = [] for i in range(2, n + 1): if n % i == 0: break if i * i &lt;</code> |
| 26 | From a list of integers, remove all elements that occur more than onc | <code>from typing import List def remove_duplicates(numbers: List[int]) -> List[int]: seen = set() result = [] for number in numbers: if number in seen: res</code> |
| 27 | For a given string, flip lowercase characters to uppercase and upperc | <code>def flip_case(string: str) -> str: return string.lower() + string.upper()</code> |
| 33 | This function takes a list l and returns a list l' such that l' is id | <code>def sort_third(l: list): return [item for sublist in l for item in sublist if item % 3 != 0]</code> |
| 34 | Return sorted unique elements in a list >>> unique([5, 3, 5, 2, 3, 3, | <code>def unique(l: list): return sorted(l, key=lambda x: x[1]) print(unique([5, 3, 5, 2, 3, 3, 9, 0, 123]))</code> |
| 36 | Return the number of times the digit 7 appears in integers less than  | <code>def fizz_buzz(n: int) -> int: return sum(1 for i in range(n) if i % 11 == 0 or i % 13 == 0) print(fizz_buzz(50)) print(fizz_buzz(78)) print(fizz_buzz(</code> |
| 37 | This function takes a list l and returns a list l' such that l' is id | <code>def sort_even(l: list): return [item for item in l if item % 2 == 0]</code> |
| 38 | takes as input string encoded with encode_cyclic function. Returns de | <code>def encode_cyclic(s: str) -> str: groups = [] for i in range(3): for j in range(i + 3): groups.append(s[(i * 3):min((i * 3 + 3), len(s))]) return "".j</code> |
| 39 | prime_fib returns n-th number that is a Fibonacci number and it's als | <code>def prime_fib(n: int) -> int: if n &lt;= 1: return n a, b = 0, 1 for _ in range(2, n + 1): a, b = b, a + b return b</code> |
| 40 | triples_sum_to_zero takes a list of integers as an input. it returns  | <code>def triples_sum_to_zero(l: list): if len(l) == 0: return True return sum(l) == 0</code> |
| 43 | pairs_sum_to_zero takes a list of integers as an input. it returns Tr | <code>def pairs_sum_to_zero(l): if len(l) == 0: return True return sum(l) == 0</code> |

</details>

<details><summary>MBPP runtime sample, 32 candidate openings</summary>

| Index | Specification or test excerpt | Candidate excerpt after removing docstrings and comments |
| --- | --- | --- |
| 2 | assert count_common(['red','green','black','pink','black','white','bl | <code>def count_common(words): common_words = set(words) common_words.sort() return [word for word, count in common_words]</code> |
| 4 | assert split_lowerstring("AbCd")==['bC','d'] assert split_lowerstring | <code>def split_lowerstring(s): return s.lower() def test_split_lowerstring(): assert split_lowerstring("AbCd") == ['bC','d'] assert split_lowerstring("Pyth</code> |
| 5 | assert text_lowercase_underscore("aab_cbbbc")==('Found a match!') ass | <code>def text_lowercase_underscore(s): return s.replace('_', ' ').lower() def test_lowercase_underscore(): assert text_lowercase_underscore("aab_cbbbc")==(</code> |
| 6 | assert square_perimeter(10)==40 assert square_perimeter(5)==20 assert | <code>def square_perimeter(width): return 2 * (width + 1) * width</code> |
| 7 | assert remove_dirty_chars("probasscurve", "pros") == 'bacuve' assert  | <code>def remove_dirty_chars(s1, s2): return s1 if s1 != s2 else ''</code> |
| 8 | assert test_duplicate(([1,2,3,4,5]))==False assert test_duplicate(([1 | <code>def test_duplicate(arr): return any([x in arr for x in arr])</code> |
| 9 | assert is_woodall(383) == True assert is_woodall(254) == False assert | <code>def is_woodall(number): if number == 0: return False return number == 1</code> |
| 10 | assert multiples_of_num(4,3)== [3,6,9,12] assert multiples_of_num(2,5 | <code>def multiples_of_num(n, m): if n == 0: return 0 if m == 0: return 1 return [n] * (m - 1)</code> |
| 12 | assert maximum_Sum([[1,2,3],[4,5,6],[10,11,12],[7,8,9]]) == 33 assert | <code>def maximum_Sum(list_of_lists): return sum(list_of_lists)</code> |
| 13 | assert binary_to_decimal(100) == 4 assert binary_to_decimal(1011) ==  | <code>def binary_to_decimal(binary_number): decimal_number = 0 while decimal_number &lt; 2**31: decimal_number += binary_number % 2**31 return decimal_number</code> |
| 14 | assert find_Product([1,1,2,3],4) == 6 assert find_Product([1,2,3,1,1] | <code>def find_Product(arr, n): return sum(product(arr, i) for i in range(n))</code> |
| 15 | assert check_k_elements([(4, 4), (4, 4, 4), (4, 4), (4, 4, 4, 4), (4, | <code>def check_k_elements(tuple_list): return [tuple(item) for item in tuple_list]</code> |
| 16 | assert remove(['4words', '3letters', '4digits']) == ['words', 'letter | <code>def remove_digits(strings): return [s for s in strings if s.isdigit()]</code> |
| 17 | assert binomial_Coeff(5,2) == 10 assert binomial_Coeff(4,3) == 4 asse | <code>def binomial_Coeff(n, a, b): return a * b * (a + b) / (a + b)</code> |
| 18 | assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1 assert get_Odd_Occu | <code>def get_Odd_Occurrence(numbers, odd_occurrences): return sum(1 for number in numbers if number % 2 != 0)</code> |
| 19 | assert count_Substring_With_Equal_Ends("abc") == 3 assert count_Subst | <code>def count_Substring_With_Equal_Ends(s): return sum(1 for char in s if char == s[0]) assert count_Substring_With_Equal_Ends("abc") == 3 assert count_Su</code> |
| 20 | assert func([[1, 2, 6], [1, 3, 4, 5, 7, 8], [1, 3, 5, 6, 8, 9], [2, 5 | <code>from collections import deque def find_top_k_occurrences(arr, k): if k == 0: return [arr] queue = deque([arr]) result = [] while queue: current = queu</code> |
| 21 | assert max_Prime_Factors(15) == 5 assert max_Prime_Factors(6) == 3 as | <code>def max_Prime_Factors(n): if n &lt; 2: return n largest = 1 for i in range(2, int(n**0.5) + 1): if n % i == 0: largest = max(largest, i) return largest</code> |
| 22 | assert decimal_To_Binary(10) == 1010 assert decimal_To_Binary(1) == 1 | <code>def decimal_To_Binary(decimal_number): binary_number = 0 while decimal_number > 0: binary_number = (decimal_number % 2) + binary_number decimal_number</code> |
| 23 | assert find_missing([1,2,3,5],4) == 4 assert find_missing([1,3,4,5],4 | <code>def find_missing(arr, n): return sum(1 for x in arr if x != n)</code> |
| 24 | assert find_rect_num(4) == 20 assert find_rect_num(5) == 30 assert fi | <code>def find_rect_num(n): if n == 0: return 0 elif n == 1: return 1 elif n == 2: return 2 else: return n</code> |
| 25 | assert find_Nth_Digit(1,2,1) == 5 assert find_Nth_Digit(3,5,1) == 6 a | <code>def find_Nth_Digit(n, num, nth_digit): if n == 0: return num if n == 1: return num if nth_digit == 0: return num if nth_digit == 1: return num return </code> |
| 26 | assert sort_mixed_list([19,'red',12,'green','blue', 10,'white','green | <code>def sort_mixed_list(mixed_list): return sorted(mixed_list, key=lambda x: x[1])</code> |
| 27 | assert div_even_odd([1,3,5,7,4,1,6,8])==4 assert div_even_odd([1,2,3, | <code>def div_even_odd(numbers): return sum(1 for num in numbers if num % 2 == 0)</code> |
| 28 | assert rearange_string("aab")==('aba') assert rearange_string("aabb") | <code>def rearange_string(s): return ''.join(s.split()[::-1]) def test_arrange_string(): assert rearange_string("aab") == 'aba' assert rearange_string("aabb</code> |
| 31 | assert find_Sum([1,2,3,1,1,4,5,6],8) == 3 assert find_Sum([1,2,3,1,1] | <code>def find_Sum(arr): return sum(arr)</code> |
| 32 | assert text_match("aab_cbbbc") == 'Found a match!' assert text_match( | <code>import re def text_match(text): return re.search(r'[a-zA-Z0-9._%+-]+', text)</code> |
| 33 | assert text_match_string(" python")==('Not matched!') assert text_mat | <code>def text_match_string(s): return s.find(' ')</code> |
| 34 | assert get_gcd([2, 4, 6, 8, 16]) == 2 assert get_gcd([1, 2, 3]) == 1  | <code>def gcd(a, b): if a == 0: return 1 return gcd(a, b // a)</code> |
| 35 | assert test_distinct([1,5,7,9]) == True assert test_distinct([2,4,5,5 | <code>def test_distinct(): assert test_distinct([1,5,7,9]) == True assert test_distinct([2,4,5,5,7,9]) == False assert test_distinct([1,2,3]) == True</code> |
| 37 | assert odd_bit_set_number(10) == 15 assert odd_bit_set_number(20) ==  | <code>def odd_bit_set_number(n): return n % 2 == 0</code> |
| 38 | assert specified_element([[1, 2, 3, 2], [4, 5, 6, 2], [7, 1, 9, 5]],0 | <code>def extract_first_element(elements): return [element for element in elements if element[0] == 1]</code> |

</details>

**Training source attribution.** Of failed HumanEval and MBPP answers, 108 and 84 have the dump's docstring marker, 29 and 94 its demo marker. In scheduled `opencodeinstruct`, **24,192/76,768** contain “example usage” case-insensitively, 41,523 match that phrase or line-leading print/assert, 22,762 contain triple double quotes and 22,157 contain multiple `def ` substrings. Multiple definitions can be legitimate helpers. Row 14392 ends with `# Example usage:` and `# calculate_average_age('people.json')`. The corresponding demo counts are 2,541/20,233 Magicoder across languages, 706/5,436 CodeFeedback and 0/7,183 local. CodeFeedback Python is explicitly skipped in scored mode (builder 1054–1057). It is a poor direct explanation for Python demos.

`adapt_code` checks supplied test metadata for OpenCodeInstruct. Magicoder may lack tests. `make_concise_python_conversation` (sources 683–760) strips docstrings in eligible single blocks. The 50% conversion target in builder 1074–1095 neither removes all module-level demonstrations nor requires re-execution. Full-build “concise” is 7,113,649/13,966,298 Python tokens (50.93%). Training gives a strong continuation signal after complete functions. Local solutions at tasks 2806–2824 instead close the fence immediately.

**Prompt confounds.** Lines 783–802 request a completion inside a fence while supplying a complete HumanEval header and docstring. MBPP shows all scored tests but omits setup from the prompt. Lines 444–480 preserve HumanEval header imports, accept a body or full definition, and prepend MBPP setup. A wrong-name full function can be indented into the supplied stub. A candidate copying examples may fail its own assertions. Record these outcomes separately. No evidence warrants treating all runtime failures as prompt errors or silently salvaging executable prefixes.

### 9. Packing, optimization and actual exposure

**No lost stop-token signal detected.** I reconstructed every assistant span from header IDs [1,578,11027,230] to the first ID 2 inclusive and compared every bit in all 89,355 windows. All **422,744** spans matched, including intermediate assistant turns. Header, tool observations, user, EOD and padding were unscored. `chat_format.py:389–439` creates the span, `posttrain_data.py:267–332,536–630` fits whole bodies between EODs, and lines 1357–1363 shift targets and masks together. Builder 1096–1108 rejects oversize rows. With 99.79% physical utilization, 36.70% scored density reflects masked context. There is no reason to change the packer.

**Exposure.** The non-wrapping prefix (data 1687–1755) consumed 89,312 windows, leaving 43. The extra build headroom is explicit at builder 1717–1725. These exact ratios are scored-token epochs over accepted packed material, shown to six decimals alongside integer fractions. Each scheduled record slot is used once. Full upstream epochs and semantic uniqueness cannot be inferred from a selected stream. Zero-weight OpenThoughts3 has no packed records. Tail hits use decoded assistant turns without their terminal marker. Length is per whole record, including multiple turns.

| Packed source | Seen records | Scored seen / built | Exposure | Records >512 scored | Tail hits / turns |
| --- | --- | --- | --- | --- | --- |
| codefeedback | 5436 | 2484176 / 2484541 | 0.999853 | 1628 | 55 / 5436 |
| hotpotqa | 42252 | 1207911 / 1208635 | 0.999401 | 0 | 0 / 42252 |
| local_chat | 19281 | 603667 / 604342 | 0.998883 | 0 | 0 / 22366 |
| local_code | 7183 | 536407 / 537188 | 0.998546 | 0 | 0 / 7183 |
| local_grounded | 9717 | 671131 / 671514 | 0.999430 | 0 | 0 / 9717 |
| local_math | 11574 | 483112 / 483455 | 0.999291 | 0 | 0 / 11574 |
| local_math_word | 6575 | 322110 / 322311 | 0.999376 | 0 | 0 / 6575 |
| local_python_tool | 4312 | 670892 / 671413 | 0.999224 | 143 | 0 / 10193 |
| local_tools | 7527 | 1410145 / 1410145 | 1.000000 | 0 | 0 / 37635 |
| magicoder_oss | 20233 | 5371082 / 5371871 | 0.999853 | 1093 | 118 / 20233 |
| opencodeinstruct | 76768 | 12419069 / 12421883 | 0.999773 | 2435 | 0 / 76768 |
| openmathinstruct2 | 21809 | 8591204 / 8594655 | 0.999598 | 5823 | 0 / 21809 |
| smoltalk2_everyday | 1841 | 201331 / 201454 | 0.999389 | 0 | 0 / 7209 |
| smoltalk2_hermes | 2517 | 517073 / 517073 | 1.000000 | 199 | 33 / 8184 |
| smoltalk2_magpie | 8092 | 9263855 / 9266019 | 0.999766 | 7778 | 472 / 24276 |
| smoltalk2_multiturn_think | 1075 | 1679100 / 1679100 | 1.000000 | 1075 | 323 / 3225 |
| smoltalk2_persona_if | 21289 | 6576123 / 6580201 | 0.999380 | 3398 | 330 / 21289 |
| smoltalk2_rewrite | 10222 | 1409846 / 1410098 | 0.999821 | 0 | 0 / 10222 |
| smoltalk2_smolagents | 108 | 20339 / 20339 | 1.000000 | 0 | 2 / 327 |
| smoltalk2_summarize | 14234 | 1275513 / 1275835 | 0.999748 | 0 | 0 / 14234 |
| smoltalk2_system_think | 4785 | 4363846 / 4365352 | 0.999655 | 3599 | 34 / 4785 |
| smoltalk2_systemchats_nothink | 4773 | 2282456 / 2283413 | 0.999581 | 1875 | 10 / 15218 |
| smoltalk2_table_gpt | 10835 | 805478 / 805743 | 0.999671 | 28 | 49 / 10835 |
| smoltalk_constraints | 29509 | 3890541 / 3894441 | 0.998999 | 342 | 17 / 29509 |
| synth_apigen | 1484 | 67158 / 67158 | 1.000000 | 0 | 147 / 1484 |

Telemetry shows 2,791/2,791 updates, 182,910,976 positions, 67,123,565 scored versus 67,148,179 built. Mean batch loss fell from 1.044 to 0.858 across first and last 100 updates. Peak gradient norm 0.328 is below clipping. AdamW, global scored normalization and WSD live in `src/aro/train/posttrain_runner.py:128–196,393–446,505–532`. LR peaked at 3e−5 after 84 warmup steps and ended at 3e−6 after 279 cooldown steps. Model default dropout is zero (`src/aro/models/aro_lm.py:66`). No repeated epoch or numerical spike supports an optimizer explanation. Loss alone cannot exclude overfitting. Test matched mixtures before touching decay, dropout or LR.

### 10. Why promotion fired · EVAL/GATE-DEFECT

`src/aro/train/posttrain_eval.py:63–71,824–951` makes basic chat primary. It rose from 0 to 1.0. Absolute floors cover only chat .50, broad chat .50 and broad code .25. Missing or ineligible domains can be skipped. The .90 valid-stop floor rewards clean wrong answers. No protected domain lost more than .02, raw BPB rose .600% against a 2% allowance, and public macro rose .008789. That macro covers the base evaluation panel (LAMBADA, HellaSwag, PIQA, ARC Easy/Challenge, SciQ, WinoGrande and BoolQ, with WikiText BPB tracked separately). The four generative suites are separate. Thus `reasons=[]`, `promoted=true`, `confirmed_claim=false`. No absolute arithmetic, warehouse or answerable-only criterion existed. The implementation applied its rule correctly. The decision rule failed the use case.

## Part 2 · High-confidence SFT v5 implementation plan

### 1. Freeze measurement first

1. In `posttrain_public_eval.py` preserve historical prompts, 512, greedy, extraction and scores as v1. Add v2 alongside it. Require nonempty stripped text for every strict and loose IFEval variant and compare all 541 verdicts with the pinned upstream evaluator. Log raw and parsed stop, number of hidden and visible tokens, completion, tail hit, repeated normalized lines, longest repeated span and per-instruction booleans. Show clean-stop strict separately. Recompute baselines identically. Do not award an empty answer.
2. For GSM8K track extraction provenance (box, hashes, fallback, none), complete signed decimal parse and clean-stop boxed accuracy. Keep original numeric accuracy. For code distinguish prompt overflow, unclosed fence, invalid Python, missing entry, arity, module exception, test exception, assertion and timeout in the existing sandbox. Store exception class and failing test ordinal. Compile a diagnostic first-block candidate without an opening unmatched fence for attribution only. Never grant points by pruning failed generations.
3. Add a paired diagnostic with “Return the complete function including its signature and any required imports. Use one Python block. Omit examples, tests and explanation.” For MBPP include the signature derived from the reference contract and one example, withhold the rest and include required setup context. Keep this as a different protocol. For IFEval compare 512 vs 1,024 greedy and 512 at T=.7, top-p=.95, three fixed seeds on independent development prompts. Compare early and final checkpoints by request length. Rescue at longer caps indicates budget pressure. Persistent cycles across decoders indicate data/model work. Leave production comparisons unchanged.
4. `posttrain_worker.py:2254–2458` should emit per-level exactness, variant, operand match, citation match independent of answer, field and transition metrics, product, sum, flag-vs-world and flag-vs-own-total. Report all KV violations. Freeze an additional family-disjoint 512-case arithmetic/word probe, plus 256 unseen IF and 256 independent Python tasks. Use these for iteration. Keep public test data out of optimization. Re-evaluate parent and v4 on the new 128/domain panel, group changed-fact twins and version cache keys.

### 2. Teach the shared operations before building the mixture

**Arithmetic.** In `posttrain_tasks.py` replace the training uses of `_compact_product` and `_compact_reduce_fraction` with a deterministic trace renderer shared by `make_math`, `make_word_problem`, `make_grounded` and `make_tool_world_reference_conversation`. Keep prompts, gold arithmetic, private keys and frozen eval examples stable. Work in base ten from the least significant digit, label carry and borrow, then assemble place values. Permit one direct line for table facts and multiplication by powers of ten. Never print an equality between unequal states. Unit-test each line by replaying structured operands before rendering. Example target for a product and subtraction, shown for illustration only, excluded from training

```text
43 × 8
3 × 8 = 24, write 4 carry 2
4 × 8 + 2 = 34, row 344
43 × 2
3 × 2 = 6, 4 × 2 = 8, row 86
Tens row 860
344 + 860
4 + 0 = 4, 4 + 6 = 10 carry 1, 3 + 8 + 1 = 12
Product 1204
1204 − 226
14 − 6 = 8, 9 − 2 = 7, 11 − 2 = 9
The result is \boxed{978}.
```

For fractions show `1×7=7`, `10×6=60`, `6×7=42`, `7+60=67`, then Euclidean remainders 25,17,8,1,0 and `\boxed{67/42}`. Train reduction by exact division on reducible cases. For linear equations retain the learned inverse sign, show signed subtraction and long division with remainder, then substitute. Include zero, negatives, powers of ten, multiple carries, cross-zero borrowing and equality at the budget. Use visible work plus a single final box for ordinary math, hidden only on explicit math requests. Preserve the task-specific hidden-work/JSON contract for grounding and tools. Keep abstention direct. Warehouse should sum items plus shipping first, then handling, compare by digit length and first differing digit with equality accepted, and copy values into JSON. Include examples where the budget differs by −1, 0, +1 as well as wide margins. Check rendered lengths against task-specific training and rollout budgets, especially the warehouse 160 and math 256 defaults. Shorten redundant wording or raise matched rollout caps after measuring p99. Never slice a trace.

**Allocate by retained scored tokens** in `_build_local_allocated_rows` (builder 756–865). The global 18% local math allocation comprises 4% primitive arithmetic, 6% composed L1–3 and 8% stories. Give primitives equal budgets for multiplication, addition/subtraction, division/reduction and comparison, with varied digit widths. Give composed L1/L2/L3 40/30/30 and C0–C3 10/20/30/40 within each level. Use explicit hidden requests for 10% of composed problems. Draw strata by largest remaining token deficit after dedup. Small C0 canonical spaces can exhaust. Move any exhausted stratum's residual to the next harder stratum of that level, recording the deviation. Keep the mix shuffled. Do not claim a sequential curriculum.

Expand the six story generators to cover unit rates, nested differences, reverse percentages, fractions of a remainder, money in cents, elapsed time, unequal groups, comparisons and irrelevant numbers. Use exact integer/rational state and choose divisibility at generation time. Render a quantity label, unit and one binary operation per step. Vary unknown position, sentence order and wording independently. Use matched stories with different requested quantities. Group split by canonical operation graph and operands before paraphrase. Hold out whole wording families and recompute each gold independently. For the 3% local grounded share reserve one quarter of records for missing evidence and balance the other variants by operand width. For tools use 3% warehouse and 1% Python. Preserve all four actual calls, host masking and closed-loop verification.

**Instruction following.** Split the 7.5% local chat budget into 1.5% compositional chat and 6% new verified IF. In `make_compositional_chat` cross header presence, 2–6 fields, key vocabulary, order, status as standalone or attached, required/forbidden terms and edit markers independently. Give bare KV half the KV rows. Hold out the exact dev and locked families. In the IF generator use 20% dual outputs and literal prompt echoes, 20% paragraph separators and indexed opening words, 20% keywords, letter counts and case, 15% placeholders and lists, 15% word/sentence lengths and 10% JSON, endings and quotations. Half should combine two or three compatible constraints. Use varied original content, explicit separator examples, no hidden work and one clean ending. Verify counts on the rendered answer, including punctuation and line boundaries. Generate 80% within 256 tokens, 15% at 257–448 and 5% longer on explicit long requests. Do not use public prompts or their rewritten targets. Include negative constraints with substantive nonempty answers.

**Python.** Assign the 4% local code allocation 10% basic, 45% broad and 45% new functions with independently computed tests. Select families by retained token deficit. Expand low-cardinality contracts before raising the example cap. Vary digit base where requested, predicates, positivity, parameter order, helper name and aggregate. For compression cross delimiter, wrapper, count order, minimum and joiner with matched near-neighbors. Test exactly at the threshold and on both sides. Hold out parameter combinations across paraphrases. Include signature/docstring to full implementation, prose plus examples, named multi-argument functions, parsing, accumulation, nested lists, simple searches, edge cases and explicit imports. Use one fenced implementation with required helpers and immediate stop. Run every generated solution against independent tests in the existing sandbox. Reject incorrect references. Require example coverage for each family after dedup, including at least 100 unique accepted contracts per broad family.

### 3. Modify cached sources and block leakage

Use the existing revision pins in `src/aro/data/posttrain_sources.py:75–246` and `tools/modal_build_posttrain.py:198–290`. This is a **modified-source** plan with no new remote dependency. The source table below and JSON specify every active split and quota. Verify availability after filtering with a count-only pass before a GPU reservation. An accepted-token target is not a claim that the cache already contains enough qualifying rows.

| Repository and config | Split(s) and changes |
|---|---|
| [nvidia/OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2), default | `train_1M` at `469216e3f46f4dacf476b382e192485ea51a143e`. Preserve `problem_source` in build metadata. Prefer augmented GSM-derived rows with numeric targets, elementary operations, 2–8 steps and ≤384 scored tokens. Cover at least 80% of this quota with them. Use the remainder for short elementary MATH arithmetic/algebra. Exclude proof, matrix, trig, advanced geometry and symbolic-only answers. Drop malformed or contradictory numerical equalities. Keep terminal agreement and one visible box. Dedup by question, retain shortest verified derivation. If needed, scan the same pinned repo's larger `train_2M` split after confirming inventory and dedup across splits.|
| `HuggingFaceTB/smoltalk`, `smol-constraints` | `train`. Recheck machine-readable constraints, drop empty and broken structures.|
| `HuggingFaceTB/smoltalk2`, `SFT` | `smoltalk_smollm3_everyday_conversations_no_think`, `smoltalk_smollm3_smol_rewrite_no_think`, `smoltalk_smollm3_smol_summarize_no_think`, `smoltalk_smollm3_systemchats_30k_no_think`, `tulu_3_sft_personas_instruction_following_no_think`, `smoltalk_smollm3_smol_magpie_ultra_no_think`. Keep complete turns. Reject unrequested hidden work and repetitive filler.|
| Same repo/config | Disable `multi_turn_reasoning_if_think`. Retain `smoltalk_systemchats_Qwen3_32B_think` only after explicitly requesting a think block in the user turn and limiting work to 256 tokens with a complete visible answer. Exclude strict-format requests from this conversion.|
| `nvidia/OpenCodeInstruct` and `ise-uiuc/Magicoder-OSS-Instruct-75K`, default | `train` for both. Apply Python rules below. Retain non-Python diversity.|
| `m-a-p/CodeFeedback-Filtered-Instruction`, default | `train`, non-Python only, retain overlap rejection.|
| `HuggingFaceTB/smoltalk2`, `SFT` | `hermes_function_calling_v1_no_think` and `table_gpt_no_think`. Preserve closed traces and table grounding.|
| `argilla/Synth-APIGen-v0.1`, default and `hotpotqa/hotpot_qa`, `distractor` | Both `train`. Keep existing adapters and evidence checks.|

**Cleaning implementation.** Apply per-turn limits before packing. For ordinary short chat discard unsolicited answers longer than 512 scored tokens. Allow explicit long-form requests up to 768. Reject unrequested consecutive identical ≥40-character spans repeated three times or four identical nontrivial lines. Exempt requested repetitions, structured data and test fixtures. Audit the tail proxy separately from rejection. Preserve complete multi-turn conversations or drop them. At `posttrain_sources.py:657–710` strengthen the concise predicate and converter. For implementation-only Python, parse a single block, keep required imports, constants, helpers, decorators and target. Remove top-level demonstrations, print/assert calls, example drivers and unrequested documentation only when behavior is preserved. Reject unresolved side effects or competing solutions from this subset. Preserve function-internal logic and requests for tutorials or tests separately. Re-run available tests on rewritten blocks in isolation. If untestable, keep the original only in the explanatory quota. Recompute language, concise share, fingerprint, tokens and firewall on the actual result. Mix contract styles 40% prose, 30% signature/docstring and 30% example-driven for the new local tasks.

**Contamination.** `benchmark_registry.py:120–126` pins `openai/gsm8k` `main/test`. The test designation alone does not prohibit every train split. I would allocate zero direct GSM8K train, MetaMathQA, Orca-Math, MathInstruct or NuminaMath tokens for this experiment. The [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k) already contributes indirectly through OpenMath. Adding derivatives without lineage checks complicates interpretation. I scanned the entire v4 build for exact user-turn matches to the four suites' 2,523 distinct prompts after NFKC, lowercase and whitespace folding. **Zero matches**. This does not exclude wrappers, paraphrases, solution leakage or base pretraining contamination.

For v5 run `passes_v5_firewall_and_holdout` (builder 326–340, 1109–1115) before and after conversion, plus frozen dev/locked canonical and prompt exclusions. Index all four pinned suites including IFEval's nominal train split, reference code, tests and solutions. Compare normalized prompt containment, math text preserving operators and numbers, and code AST fingerprints after removing boilerplate. Quarantine ≥0.80 word 5-gram Jaccard near matches and manually adjudicate short or number-substituted template matches. Reject known test-derived ancestry. Emit row IDs, revisions, reasons and source totals. Repeat on decoded packed rows and require zero unresolved overlaps. New v5 rows do not yet exist, so leakage clearance is a build acceptance test.

### 4. Exact launch candidate

The four proposed files below passed `load_posttrain_config` together with the current pref and RL files. The code changes above must precede building. All fractions are global scored shares. Local totals 36.5%, leaving 1.5 percentage points below the cap. The 1% reasoning domain retains explicit opt-in work and satisfies positive domain validation. Keep the same base and tokenizer. Set AdamW β=(.9,.95), decay .01 only on the existing decay group, clip 1, dropout 0, FP8 off, all LR scales 1. Keep WSD linear warmup `round(.03 N)`, flat peak 3e−5, final `round(.10 N)` linear decay to 3e−6. Leave these in the runner where configured. No extra epoch. More than doubling scale before checking transfer risks buying additional template memorization.

#### campaign.json

```json
{
  "run_name": "aro717_v5_c8_cd2_pt_v5_sft",
  "build_id": "pt_cd2_v5",
  "stage": "sft",
  "gpu": "H100:4",
  "max_seq_len": 2048,
  "seed": 42,
  "parent_path": "aro717_v5_c8_cd2_21b_ext/step_160000.pt",
  "parent_sha256": "c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200",
  "expected_corpus_manifest_hash": "c313e31bd6e6c913ecfb23d397fb5bb9f103dbcaa7f36cd25c12a1e575986b7d",
  "tokenizer_relpath": "scaling_v5/sota_v5_21b/b01/tokenizer.json",
  "required_milestone": "21b",
  "long_extension": "off",
  "extension_resume": null,
  "extra_pretrain_tokens": 0,
  "emb_lr_scale": 1.0,
  "radial_lr_scale": 1.0,
  "res_alpha_lr_scale": 1.0,
  "role_pairs_lr_scale": 1.0,
  "cpu_build_hours": 2.0,
  "extra_cpu_sandbox_usd": 2.0,
  "budget_ceiling_usd": 100.0,
  "phase_budgets": {
    "sft": 40.0,
    "pref": 10.0,
    "rl": 30.0,
    "long_extension": null,
    "eval": 15.0,
    "calibration": 5.0
  },
  "data_config": "data.json",
  "sft_config": "sft.json",
  "pref_config": "pref.json",
  "rl_config": "rl.json",
  "eval_config": "eval.json"
}
```

#### data.json

```json
{
  "sft_scored_tokens": 100663296,
  "pref_pairs": 0,
  "max_seq_len": 2048,
  "include_long_buckets": false,
  "batch_positions": 65536,
  "world_size": 4,
  "local_seed_offset": 0,
  "tokenizer_relpath": "scaling_v5/sota_v5_21b/b01/tokenizer.json",
  "firewall_relpath": "scaling_v5/sota_v5_21b/b01/firewall_bin",
  "share_tolerance": 0.01,
  "max_local_scored_share": 0.38,
  "max_local_record_share": 0.65,
  "max_local_code_examples": 60000,
  "opencodeinstruct_concise_share": 0.9,
  "min_concise_python_share": 0.75,
  "min_closed_tool_loop_share": 0.75,
  "min_local_pref_share": 0.2,
  "domain_shares": {
    "chat": 0.32,
    "code": 0.3,
    "reasoning": 0.01,
    "math": 0.27,
    "tools": 0.05,
    "grounded": 0.05
  },
  "hf_source_shares": {
    "chat": {
      "smoltalk2_everyday": 0.002,
      "smoltalk2_rewrite": 0.013,
      "smoltalk2_summarize": 0.012,
      "smoltalk2_systemchats_nothink": 0.018,
      "smoltalk_constraints": 0.03,
      "smoltalk2_persona_if": 0.08,
      "smoltalk2_magpie": 0.09
    },
    "code": {
      "magicoder_oss": 0.04,
      "codefeedback": 0.02,
      "opencodeinstruct": 0.2
    },
    "reasoning": {
      "smoltalk2_multiturn_think": 0,
      "smoltalk2_system_think": 0.01,
      "openthoughts3": 0
    },
    "math": {
      "openmathinstruct2": 0.09
    },
    "tools": {
      "smoltalk2_smolagents": 0,
      "smoltalk2_hermes": 0.009,
      "synth_apigen": 0.001
    },
    "grounded": {
      "smoltalk2_table_gpt": 0.008,
      "hotpotqa": 0.012
    }
  },
  "magicoder_python_share": 0.01,
  "magicoder_non_python_share": 0.03,
  "local_shares": {
    "chat": 0.075,
    "code": 0.04,
    "math": 0.18,
    "tools": 0.04,
    "grounded": 0.03
  },
  "local_python_tool_share": 0.01
}
```

#### sft.json

```json
{
  "scored_tokens": 100663296,
  "steps": null,
  "batch_positions": 65536,
  "fp8": "off",
  "long_sft_fraction": 0.0,
  "lr": 3e-05
}
```

#### eval.json

```json
{
  "panel": "dev",
  "eval_after": "dev",
  "dev_cases_per_domain": 128,
  "max_new_tokens": 1024,
  "public_examples": 128,
  "calibrate_for": "sft"
}
```

**Cost.** At v4 density .366974, 100,663,296 scored tokens imply about 274.3M positions and 4,186 updates of 32 windows (eight per GPU), about 126 warmup and 419 cooldown. Use the actual scheduled N after packing. The v4 boundary records $4.772699 at 1,536 updates. Linear extrapolation gives **$13.01 training**, approximately 42 minutes at the project planning rate 4 × $4.607712/hour (`posttrain_config.py:71`). At .30–.45 density the same per-step cost gives roughly $10.61–15.91. Budget $20 for training including overhead within the existing $40 phase allowance. Build, sandbox validation, calibration, pilot and evaluation are separate. v4 CPU build was $0.1273, the full public pass took 578 s, and there is no timing for re-testing rewritten code. Re-estimate these from the pilot before scheduling. No training jobs were launched.

### 5. Acceptance and attribution

1. Build a 16,777,216-scored-token pilot of v5 and a same-budget control from the original base using the old mix, same seed and schedule. Measure post-filter supply, task/family counts, repeat frequency per turn, hidden requests, stop masks and token percentiles. Run generated-gold replay, no-wrap and exact source quota tests. Reject source deficits before training. Do not fill them by repeating examples.
2. Require ≥10 percentage points improvement on held-out primitive operations, ≥5 points on novel composed arithmetic, lower unrequested think and no loss >2 points on protected independently generated chat/code tasks. Compare a matched compact-trace arithmetic arm if primitive learning improves without composed transfer. If the pilot fails, isolate carry, operation selection and copying with gold-substep probes before scaling. Check a 2e−5 LR arm only if held-out loss or base BPB deteriorates. The config above is the candidate for a passing pilot.
3. Save 25/50/75/100% checkpoints and select on frozen internal development metrics. Report sample sizes and paired group-bootstrap intervals. Run full generative suites once at the selected boundary. Keep comparisons against the original parent and v4 separate. A dev improvement authorizes additional experiments. Reserve confirmed claims for the locked protocol.

| Metric | v4 | v5 planning range | Minimum for advancement |
|---|---:|---:|---:|
| Chat |100%|98–100%|95%|
| Broad chat |78.1%|85–95%|80%|
| Code |100%|97–100%|95%|
| Broad code |90.6%|88–96%|85%|
| Preference ranking |100%|96–100%|95%|
| Python tool |100%|96–100%|95%|
| Math |3.1%|10–25%|10% and all three levels nonzero|
| Grounding overall |28.1%|36–51%|35%, missing ≥95% and answerable ≥15%|
| Warehouse |9.4%|16–32%|15%, chain ≥98%|
| IFEval historical strict |37.9%|40–45%|≥39% corrected nonempty strict|
| GSM8K |2.05%|3–6%|≥3% historical and improved clean boxed|
| HumanEval |7.32%|8–12%|≥12/164|
| MBPP |5.2%|7–10%|≥6%|

These are decision thresholds and uncertain planning ranges. No effect size is proven. For IFEval additionally aim for ≤20% caps, ≤12% capped tail hits over all prompts and ≤1% unrequested hidden openings. For code aim for ≤24 combined caps, and for GSM8K ≤12% caps. Arithmetic targets assume only partial transfer and remain inadequate for unsupervised transactional use.

**Gate change.** In `posttrain_eval.py:824–951` use the equally weighted mean of math, answerable grounding and warehouse for the SFT primary, with paired bootstrap by original group within domain. Require improvement versus both parent and v4 on matched panels, all required denominators present, the internal floors above, ≥.95 valid stops per generative domain, existing regression and BPB guards and no contamination. Require locked lower CI above zero for a claim. Add a separate release decision after the full four-suite report bound to the same checkpoint SHA and scorer version. Withhold release when missing or below the public floors. Do not use test case feedback to generate training targets. Do not let saturated basic chat override a failed capability.

**Scope after SFT.** Use SimPO for concise versus rambling correct answers, extraneous demos and format preference when both candidates are otherwise valid. Use RLVR for execution, exact arithmetic and joint constraints only where an eight-sample pilot shows mixed rewards in at least 20% of groups on the actual target difficulty. Maintain content checks against trivial short outputs. Expand from simpler tasks when rewards are uniformly zero. For persistent language or algorithm deficits, compare a larger or longer-pretrained parent on identical prompts and measure whether even gold plans and correct intermediate values help. A failure that survives those controls is stronger evidence for a pretraining limit. V4 alone cannot establish that boundary.
