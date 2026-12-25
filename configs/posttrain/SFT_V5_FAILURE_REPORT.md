# ARO-717M CD2 v5 SFT decision

**Option 1. Freeze step 003970 as the SFT parent. Build targeted SimPO pairs, then run a gated RLVR pilot. Withhold release.** The public gate is short by 2 strict prompts, 23 valid stops and 1 recorded HumanEval pass. Two of the 11 code passes use a broken test boundary. Require 12 after isolating the test helpers. The apparent IFEval loose regression vanishes under a common scorer.

## Evidence and comparability

The run is `aro717_v5_c8_cd2_pt_v5_sft_19ecc924`, SHA-256 `f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643` in dev and release metadata. The target was 100,663,296 scored tokens, the scheduled prefix and telemetry end at 100,675,063, and the packed manifest contains 100,701,602. All 3,970 updates stepped. Last 50 mean loss was 0.502232. The supplied spend is $14.98. No checkpoint bytes were available locally to rehash.

Sources used throughout

* Public scores and release decision come from `results/public_evals/aro717_cd2_{base,v4_sft,v5_sft}_pt_public/posttrain_report.json` and the v5 `release_gate.json`. Public comparisons use the saved 512-token evaluation. Dev uses a separate panel and budget in `configs/posttrain/eval.json`.
* Python joined both `/tmp/v{4,5}_sft_public_predictions.jsonl` files with `/tmp/eval_cache_public/{ifeval,gsm8k,openai_humaneval,mbpp}.json` by suite and zero-based index, checking every available key/task ID. All 2,524 rows per model matched. Examples use IFEval keys, MBPP task IDs, HumanEval suffixes and GSM8K indices. Code analysis uses AST inspection and recorded sandbox outcomes. No generated code was executed.
* Local audit files in `/tmp/aro717_v5_paired_audit/` contain one joined JSONL per suite, `dev.jsonl` (case, family, target lines, v4, pilot, full), and `flips.md` with every changed prompt verbatim. S means strict, L loose only, F neither. The key lists below survive temporary file cleanup.
* Training counts use `/tmp/pt_cd2_v5_receipt.json` scheduled_prefix unless labeled build, `/tmp/pt_cd2_v5_manifest.json`, `/tmp/v5_full_sft_telemetry.jsonl` and `configs/posttrain/{data,sft,campaign}.json`. Dev comparisons use `/tmp/v5_full_eval/{baseline,reference,eval}_report.json`, `/tmp/v5_pilot2_eval/eval_report.json`, `/tmp/v5_pilot2_telemetry_full.jsonl` and `/tmp/v5_pilot2_transcripts.json`.

| Public metric | Base saved | v4 saved | v5 saved | Paired losses / gains, saved |
|---|---:|---:|---:|---:|
| IFEval strict /541 | 25.32% | 205 | 209 | 40 / 44 |
| IFEval loose /541 | 27.73% | 235 | 224 | 58 / 47 |
| IFEval stop /541 | 33.83% | 382 | 410 | +28 net |
| GSM8K /1,319 | 21 | 27 | 61 | 20 / 54 |
| HumanEval /164 | 5 | 12 | 11 | 4 / 3 |
| MBPP /500 | 11 | 26 | 31 | 11 / 16 |

Dev promotion is credible for its own tasks. On the 128-case domains, v4 → v5 grounding went 46 → 128, tools 8 → 126, math 8 → 89, broad code 120 → 123, Python tool 128 → 128 and chat 128 → 128. All 1,152 v5 cases stopped. Raw BPB worsened 0.83289 → 0.83789 → 0.84153 across base, v4 and v5. Internal public_macro went 0.55859 → 0.56738 → 0.56934. Neither number substitutes for the public gate.

## 1. IFEval

### The loose drop is a scoring artifact

The old scorer at git revision `43fa2f4`, function `_ifeval_loose_variants`, supplied empty strings even when trimming a single-line answer. Current `src/aro/train/posttrain_public_eval.py` lines 96–148 require visible content and skip empty trims. I ran its `score_ifeval_item` on all 1,082 responses. It reproduces every stored v5 result. Base is shown as archived only.

| Same v2 scorer | v4 | v5 | Difference |
|---|---:|---:|---:|
| Strict | 200/541 (36.97%) | 209/541 (38.63%) | +1.66 pp |
| Loose | 215/541 (39.74%) | 224/541 (41.40%) | +1.66 pp |
| Loose only | 15 | 15 | 0 |

Of 16 empty v4 outputs, keys 1381, 1476, 2311, 2811 and 3362 got historical strict credit. All five now fail v4 and pass v5. Another 15 loose-only credits disappear, 14 on single-line responses. For example, 301 forbids “like” and “kid”. V4 begins “To ride a bike like a kid” and repeats both at the end of the same line. The empty variant passes. At 3166 removing both outer lines genuinely rescues v4, while v5 still violates the step/steps ban. At 1075 trimming both ends recovers v4 JSON only. Saved strict rose 4 and loose-only fell 15, hence −11 loose. Common scoring removes 5 strict and 20 loose from v4. The common strict gains/losses are 49/40, loose 55/46. These are small net changes against large turnover.

### What hits the cap

Every v5 non-stop is max_tokens at 512. The repeated-line test counts a normalized alphanumeric line of at least four characters appearing at least three times. A tail hit means the final 40 characters appeared earlier without overlap in a response over 100 characters (public evaluator lines 342–356).

| v5 | Both | Tail only | Line only | Neither | Total |
|---|---:|---:|---:|---:|---:|
| Cap | 49 | 66 | 2 | 14 | 131 |
| im_end | 16 | 47 | 2 | 345 | 410 |

Thus 117/131 caps have repetition evidence, versus 65/410 stops. V4 had 159 caps, 164 tail hits and 58 line repeats under the same tests. V5 has 178 tails and 69 repeats despite fewer caps. On v5, 114/443 prompts under 50 whitespace words cap versus 17/98 longer ones. The limit ends the generation, but prompt length poorly explains it. Key 1259 repeats “Baba, baba, baba,” 51 times for a Marathi haiku. Key 1132 loops on the explicitly forbidden “rock” within one line. Key 2811 advances empty verse numbers through 74 and evades both repetition tests. Keys 3567 and 3744 exhaust the budget with empty parsed content. Key 1548 repeats “Title: The Rainbow Cafe” ten times and still stops. Legitimate refrains can trigger either proxy.

45/131 capped outputs pass strict, including 37 with tail hits. Only 164/541 both stop and pass strict. Monitor that intersection. A universal shorter-answer reward could remove valid answers. The scheduled mix includes Magpie 10,621,366, persona IF 5,537,226, local IF 5,285,525 and SmolTalk constraints 3,020,416 tokens. There is no row-to-generation provenance or source ablation. None of these counts identifies a guilty source. Prefer controlled same-prompt endings and loop negatives. A longer-cap diagnostic on fresh prompts can separate continued loops from recoverable truncations.

### Individual checks

These are overlapping instruction counts from strict_insts and the cached kwargs, using `src/aro/data/ifeval_verifier.py` lines 140–147, 182–187 and 228–246.

| Check | Passed | Observed failures |
|---|---:|---|
| Two distinct responses | 0/24 | 14 omit six stars, 9 use them multiple times, 1 ends with a single delimiter and no second answer (3748). 16 yield one nonempty part and 8 yield more than two. 1098 gives two bullets, 1107 repeats the same rocket joke with stars inside it. 17 failures stop. |
| Paragraphs | 6/27 | 13 omit triple stars, 3 have too few splits with stars, 5 too many. 1082 starts with a separator for a two-paragraph story, creating an empty segment. 9 failures cap. |
| Repeat prompt | 11/41 | 28 miss the case-insensitive requested string entirely, 2 contain it away from the start. 1012 opens with “<<Request for Quitting>>” instead of copying the request. 10 failures cap. |
| Word bounds | 15/52 | 29 undershoot a minimum, 8 breach a strict upper bound. 36/37 errors stop normally. 1000 gives 195/300 words and 1069 gives 223/500 under the verifier regex. |
| Bullet count | 13/31 | 11 over, 4 short but nonzero, 3 zero. All 18 stop. 1305 lists 11 baby names for 10 before the postscript. |
| Language | 8/31 | 23 failures across 17 language codes. 1108 describes Kannada in English. 1259 repeats Latin script. |

The generator already teaches the exact six-star separator (`posttrain_tasks.py` lines 5362–5367), with explicit “on its own line” wording. The build has 6,190 combo records, not a count of six-star examples. Public 1098 asks for “6 asterisk symbols”. The model can emit the delimiter, yet transfers placement poorly. Use contrasts on paraphrases and empty, extra or duplicated parts. Require useful content in both parts.

## 2. MBPP

The evaluator (`posttrain_public_eval.py` lines 855–873) supplies the raw description, “Your code should pass these tests”, a Python fence containing all three assertions on 500/500 items, and a fenced-solution request. It supplies no separate signature. Using the first non-builtin named call in the tests (lines 391–397), only 16/499 identifiable names occur as whole words in the prose. A name occurrence need not be a signature.

I parsed the fenced functions and compared positional capacity with the first visible call, accounting for defaults and varargs. All 61 missing entries define other functions. All 62 arity labels correspond to incompatible entry signatures, 42 too few and 20 too many. Of the 42 short, 26 faced two inputs, 11 three, 4 four, 1 six. The 123 are disjoint by first recorded failure. A renamed function can also have wrong arity.

| Task | Visible contract | Generated result |
|---|---|---|
| 62, smallest number | smallest_num([10,20,1,45,99]) | find_smallest_number(numbers) correctly scans for the minimum on nonempty lists. The test cannot call it. |
| 45, array GCD | get_gcd([2,4,6,8,16]) | find_gcd(a,b) returns a // b when a is nonzero. Renaming alone fails. |
| 27, remove digits | remove(list_of_strings) | remove_digits(strings) references undefined string and joins characters. |
| 11, remove first/last occurrence | remove_Occ("hello","l") | remove_Occ(s,start,end) slices s[start:end+1]. |
| 34, missing number | find_missing([1,2,3,5],4) | find_missing(arr) infers n from len(arr). |
| 14, triangular prism | find_Volume(10,8,6) | find_Volume takes four sides. |

The same static check finds 358 compatible v4 definitions vs 363 v5, 56 → 61 renamed, 39 → 42 short, 19 → 20 extra, 27 → 13 without a parsed function and one unknown each. These are first-fence diagnostics, distinct from sandbox labels. Official syntax errors fell 35 → 12. V5 also has 239 assertion errors, 94 other runtime errors, 8 invalid Python, 4 unclosed fences, 1 prompt overflow and 31 passes. Even perfect interface correction would leave the 333 assertion/runtime failures to solve.

**Specific shortcut.** The build's 5,520 examples-style contracts (543,705 tokens) put a typed signature in the prose before three assertions. All 17 prose branches do this (`posttrain_tasks.py` lines 8424–8461 and 8504–9418). I generated train seeds 0–299 in examples mode and found the name before the tests in 300/300. The model can ignore those tests during training and still know what to define. The public prose rarely provides that shortcut. Scheduled OpenCodeInstruct contributes 20,335,499 tokens and Magicoder OSS 3,824,809 vs 1,811,933 local contract tokens. Passing source tests does not guarantee the prompt exposes the test calls (`posttrain_sources.py` lines 1628–1641). The receipt cannot quantify signature exposure in those two sources. Do not assign them causal blame.

Remove the shortcut in preference prompts. Generate names independent of prose and vary optional-looking sizes, then contrast identical bodies under correct and wrong headers. This directly tests the missing skill while using the 363 compatible signatures as evidence of existing ability. Keep the public template frozen.

## 3. HumanEval

| Outcome | HumanEval suffixes |
|---|---|
| Both pass | 28, 29, 30, 31, 35, 42, 47, 53 |
| v4 only | 7, 13, 22, 58 |
| v5 only | 38, 48, 50 |
| Both fail | Other 149 |

* 7 reverses v4's `substring in s` into `x in substring`. At 13 Euclid's loop becomes selection of an operand. At 22 `isinstance(x, int)` becomes `x >= 0`, unsafe for heterogeneous values. At 58 sorted set intersection becomes an unsorted append loop retaining duplicates.
* 48 correctly compares text with its reverse. **38 and 50 are false positives.** The harness appends candidate code after the prompt header, then tests in the same namespace (`posttrain_public_eval.py` lines 262–285). The cached tests call the global encoder on 100 random strings of length 10–20. At 38 the candidate redefines encode_cyclic to join unchanged chunks, then the decoder calls that identity. At 50 both functions reverse and pad to width five, so padding never acts and reversal cancels. For “abc” the true cyclic encoder produces “bca”, which the submitted decoder leaves unchanged. Neither implementation solves the specified inverse. No v4 passing first fence defined a second top-level function. Discounting these two leaves **9/164 (5.49%)** provisional v5 passes. Preserve the official 11/164 and rerun with trusted helper globals isolated from candidate globals on both checkpoints.
* The receipt's public_contamination counts **213 AST matches plus one prompt containment** for HumanEval and 56 MBPP AST matches. Only 200/270 sample rows are listed. The 157 visible HumanEval rows map to 35 ×143, 8 ×4, 7 ×3, 13 ×2, 55 ×2, 96 ×2 and 61 ×1. Thus 3/12 v4 wins overlap, including 2/4 lost wins (7, 13) and shared 35. No visible match for 22 or 58. Both checkpoints implement 35 as `return max(l)`. A common trivial AST can collide. The v4 receipt in `/tmp/sft_audit` lacks row-level inclusion evidence. Neither 214 distinct leaked problems nor v4 training on these exact rows is established. V5 decoded clearance found 0 hits over 773,628 records under this filter.

V5's 153 failures partition into 102 assertion, 42 runtime, 1 missing entry, 1 arity, 6 invalid Python (17, 55, 83, 105, 131, 139) and 1 unclosed fence (62, the only non-stop). The 23 TypeErrors overlap 21 runtime, one missing and one arity label. Examples include next(list) at 9, iterating an integer at 15 and string subtraction at 27. At 55 the expression contains `(n 1)`, at 83 the loop reads `for i from 1 to n`. At 0 the loop decrements j only while positive then tests j < 0, effectively always returning true.

86/102 assertion failures have multiple non-expression top-level statements in the entry body. No parsed entry was just pass, ellipsis, a docstring, a lone raise or a single literal return. Median output fell 118.5 → 54.5 tokens, with 91.52% concise Python in the build. Yet 7/106 outputs ≤64 tokens pass vs 4/58 longer, and both 7 and 22 were already short correct v4 comprehensions. Length is confounded by difficulty. The observable dominant problem is incorrect computation, with little evidence for truncation or literal stubs.

## 4. GSM8K

7 shared wins, 54 gains, 20 losses and 1,238 shared failures. V5 uses the boxed extractor 1,282 times, fallback 34, none 3. All 61 wins are clean boxed stops. **1,218 failures have a strict boxed prediction and im_end**. Only 27 cap. No hidden think was used, yet visible reasoning is abundant.

I stratified by the number of `<<` calculation markers in the reference answer, a reproducible complexity proxy. For each band I read the first ten failures in cache order. The categories below give one primary diagnosis per output. Setup takes precedence when the model binds quantities incorrectly, omission when it stops at a partial calculation or skips a necessary factor, arithmetic when the target expression is present but computed incorrectly. This purposive sample estimates no population shares.

| Markers | Overall v5 wins | Setup / wrong relation | Arithmetic | Omission |
|---|---:|---|---|---|
| 0–2 | 35/440 (7.95%) | 0, 4, 13, 21, 23, 24, 27, 28 | 3, 26 | — |
| 3–4 | 24/654 (3.67%) | 2, 7, 11, 12, 14, 15, 17, 18 | 16 | 19 |
| 5+ | 2/225 (0.89%) | 8, 9, 10, 25, 38, 39, 47, 66 | — | 5, 63 |

Totals are 24 setup, 3 arithmetic, 3 omission, 0 pure copying and 0 unsupported answer-only guesses. Secondary errors are common. At 0 seven consumed eggs become seven sold and the $2 factor disappears (gold 18). At 3 the model says 3 × 3 = 12 and 12 × 60 = 600 (540). At 26 the full correct sum is written, then 3 × 16.50 becomes 42.5 (final 63.5 vs 243). At 16 it gets 80 + 150 = 135 and adds a spurious division. At 19 it stops at 12/4 = 3.33, omitting remaining distance and time (6). At 5 it omits every-second-glass pricing and gives 16 × 5 = 72 (64). At 63 it sums two monthly rates without six months each (276.40 vs 1,596).

The scheduled mix already includes 7,046,059 local word, 4,027,167 primitive, 7,047,602 local math and 9,059,949 OpenMathInstruct2 tokens. The receipt's 84.344% GSM-derived share applies to OpenMathInstruct2 (`tools/modal_build_posttrain.py` lines 3077–3082). At 10 the digit/carry trace correctly computes 60 × 3 but assigns it to month one and triples again. At 7 a digit trace adds 20 to 2400 as 2600. A visible “carry” word or spaced ASCII arrow appears in 89 outputs with 1 win, vs 60/1,230 elsewhere. This is an association with problem mix, not an ablation. More trace imitation has no demonstrated advantage here. Reward quantity selection and exact results on fresh verifiable tasks. Dev L2 has 22/43 correct, 12 wrong and 9 unreduced, so enforce reduced form independently. The 2/225 hardest result warrants a separate capability probe before allocating sparse-reward updates.

## 5. Broad chat

I reconstructed the 128 dev families and target lengths from seed suffixes via `make_compositional_chat`. The three panel hashes match (27798f3e…). Pilot 2 ended at step 665 with 16,790,297 scored tokens. This is a separate training trajectory. For example, the two telemetry files give different step-500 losses (0.56116 and 0.75640) at the same LR. The comparison does not isolate token count.

| Family | v4 | Pilot 2 | Full |
|---|---:|---:|---:|
| Bare subject/owner | 11/26 | 26/26 | 14/26 |
| Header plus stars | 31/31 | 28/31 | 22/31 |
| Bare numbered | 40/40 | 40/40 | 40/40 |
| Dash to star revision | 31/31 | 31/31 | 31/31 |

**21 new failures and three recoveries.** All 12 KV failures have the same output token count as the passing pilot on the same prompt, including 6020001 (20) and 6020006 (18). Ten were also v4 failures. The verifier removes one trailing newline, checks any blank line first, then checks count and later facts (`posttrain_tasks.py` lines 2339 onward). Zero recorded KV violations cannot certify unexamined facts. A changed newline token could preserve length. The raw placement is unknown.

All nine star failures are shorter than the passing pilot by 5 tokens (3), 6 (5) or 7 (1). Failures by **requested bullets** are 6/11 for two, 3/7 for three, 0/9 for four and 0/4 for five. This fits omission of a line. It cannot identify which line. Pilot transcripts 6020051, 6020105 and 6020126 actually contain header plus four of five bullets. For example CHECK-6466 ends after “* Units count is 73”, omitting latency 94. All three now pass. The full report contains no generated text, only verdicts and lengths. I could inspect pilot output directly but cannot quote full-run failures or establish a source-level cause without replay.

The build contains 49,660 compositional records across six train families. Train already crosses bare/headed KV with four held-out-vocabulary alternatives and varies order, status and count. Header bullets sample 2–5 items and four markers including stars (`posttrain_tasks.py` lines 2432–2460, 2520–2529, 2566–2596, 2754–2812). Scheduled compositional chat is 1,510,004/32,216,418 chat tokens (4.69%). Both correct forms were learned on these same cases. The evidence favors unstable formatting and count selection on held-out combinations. It does not show missing examples of the underlying operations, factual collapse, or one particular HF source teaching blank lines.

## Stage assignment

Each row has one owner. Bucket D is a hypothesis for experimental triage. One model size and one pretraining budget cannot demonstrate a capacity ceiling. Scorer drift, helper shadowing and incomplete provenance are measurement defects to correct before interpreting training effects. They are outside the model-training taxonomy.

| Owner | Root cause or operational diagnosis | Deciding evidence |
|---|---|---|
| A · SFT | No demonstrated prerequisite requiring another SFT pass | Even the strongest shortcut, typed contract prose, coexists with 363 compatible public definitions. Test header choice with paired examples before funding a new run. |
| B · SimPO | Overcontinuation and repetitive endings | 117/131 caps flagged, 65 stopped outputs also flagged |
| B · SimPO | Delimiter placement, exact copying, word and list bounds | 17/24 two-response misses, 36/37 word misses and 18/18 bullet misses stop |
| B · SimPO | KV spacing and header/list length | All 21 full failures passed in pilot |
| B · SimPO | Reliance on named signatures over displayed calls | 61 renamed, 42 short, 20 extra. Controlled header negatives isolate this choice. |
| C · RLVR | Executable Python semantics, type handling, syntax and edge cases | 102 HumanEval assertion failures, 42 runtime, 6 invalid Python, 333 MBPP assertion/runtime |
| C · RLVR | Quantity binding, arithmetic, missing operations and reduction on tasks with reward variation | 24/30 sampled setup errors, 9/43 unreduced L2 |
| D · capability probe | Language production outside reliable coverage | 8/31 language passes. Compare identical prompts with a stronger parent and native-language review. |
| D · capability probe | Long dependency chains and difficult algorithms that remain unsolved given a scaffold | 2/225 high-marker math wins. No defensible count of capacity-limited code tasks. Probe gold plans, intermediate values and fixed signatures before assigning any individual miss to capacity. |

## Next run specification

These are proposed budgets, allocations and acceptance targets, not predicted lifts. Do not train on any public prompt, failure text, test or dev seed. Keep the frozen parent and existing exclusions. Use fresh held-out equivalents for checkpoint selection. Run the full public suites at stage boundaries only.

1. **Measurement first.** Freeze v2 IFEval and the existing 512-token public cap. Give HumanEval tests a private namespace with original prompt helpers and pass only the candidate callable into check. Regression-test 38 and 50 with the two known bogus answers and canonical positives. Version and rerun that harness on both parents. Keep legacy results separate. Capture full dev chat text on the next evaluation.
2. **SimPO.** Build a new preference manifest. The current one has zero pairs, and `tools/modal_build_posttrain.py::_make_local_pref_candidate` covers code, math, tools and grounding. Extend it for the following explicit mix. Use 2,048 unique pairs, batch 32, 64 updates, 2,048 positions, LR 3e−6, seed 42, beta 2.0, gamma 0.5 and anchor 0.1 (`pref.json`, `posttrain_losses.py` lines 34–45). Preserve the $10 campaign cap. Check the packed chosen/rejected masks include the intended endings. Compare updates 32 and 64 on fresh development prompts.
   * 640 ending pairs, split 320 inline loops and 320 repeated lines. Same useful answer before the bad continuation. Include long valid positives and short incomplete negatives elsewhere to control length bias.
   * 512 instruction pairs, 128 each for two outputs, paragraph dividers, copied prefixes and word bounds. Split the last 64/64 minimum and maximum. Verify all constraints and content.
   * 384 chat pairs, 192 bare KV with one added blank as rejection and 192 star lists equally split across 2–5 bullets with one added or dropped line.
   * 384 tests-only contracts, 192 wrong names, 128 missing and 64 extra parameters. Strip signatures from generated prose, show calls, sandbox positives and confirm negatives fail for the intended reason.
   * 128 retention pairs, 32 each for grounded answers, tools, arithmetic and Python. Keep the exclusion scan and decoded firewall on both sides.
3. **SimPO targets.** On the stage audit seek ≥433/541 stops, ≥211 strict, ≥224 loose, ≥180 joint strict-and-stopped, ≤50 repeated lines, ≤145 tails, ≥4/24 two responses, ≤95 MBPP signature failures and ≥31 MBPP passes. Dev targets are ≥118 broad chat, ≥123 broad code, ≥89 math, ≥126 tools and ≥127 each grounding and Python tool. Check the blind panel before release. Do not treat success on formatting alone as release.
4. **RLVR.** Use `rl.json` with 512 training prompts, 16 per batch, group 4, 2,048 rollouts, 32 rollout batches, two optimizer minibatches each, LR 3e−6, KL coefficient 0, maximum 1,024 new tokens within context, mean 256 for costing, $30 ceiling. Change the actual `_RL_TASK_CYCLE` and dispatch in `posttrain_worker.py` lines 826–944. The current cycle has only one basic code slot and no contract slot. Proposed 16 slots are 6 word (3 c1, 3 c2), 4 arithmetic (2 L2, 1 each L1/L3), 4 executable code (2 calls-only, 2 docstring), 1 Python tool and 1 rotating grounding/warehouse. Add contract sandbox verification and keep oracle helpers private. Reward only valid stops with exact reduced answers or all hidden tests passed. Log setup, arithmetic, syntax, signature and test failures separately.
5. **Pilot before spending the RL budget.** Run eight separate batches, 128 groups, 512 samples. Require an untruncated pilot with ≥32 mixed groups overall per the configured 0.25 gate. Also require ≥12/48 word, ≥8/32 arithmetic and ≥8/32 code groups with both success and failure. If a stratum misses, change difficulty and repeat the pilot inside budget. All-zero groups need easier scaffolds, all-one groups need harder cases. Do not infer mixed rates from greedy pass@1. The existing gate checks the aggregate only (`posttrain_worker.py` lines 1480–1492).
6. **Final targets.** Seek ≥80/1,319 GSM8K, ≥28/43 L2 with ≤4 unreduced, ≥36/500 MBPP and ≥12/164 helper-isolated HumanEval while retaining instruction and dev targets. Apply the complete public gate after SimPO and again after RLVR. Keep the existing 0.39 strict, 0.80 stop and 12 HumanEval minima. Use them for release, not as a requirement to begin preference training. If the final gate fails, withhold release.

## Appendix · Exact IFEval flips

Lost means v4 passed and v5 failed. Gained means the reverse. Saved uses the archived scores. v2 applies the current scorer to both.

| Comparison | Direction | Count | IFEval keys |
|---|---|---:|---|
| saved Strict | Lost | 40 | 122, 1251, 1259, 1481, 1548, 1779, 1813, 2015, 2023, 209, 2143, 2209, 2230, 2273, 2355, 2422, 2432, 2467, 247, 2482, 2591, 2820, 2825, 2853, 2859, 2889, 2909, 3025, 3035, 3156, 3198, 3223, 334, 337, 3386, 3456, 3479, 3518, 3682, 3724 |
| saved Strict | Gained | 44 | 1021, 1040, 1087, 1094, 1139, 1153, 1236, 127, 1372, 1593, 1653, 1658, 1675, 1686, 1739, 1837, 1902, 2142, 2169, 218, 2304, 2324, 2341, 2359, 2471, 2497, 2616, 2739, 2759, 2828, 2871, 2880, 2997, 3081, 3126, 3131, 3243, 3245, 3276, 3351, 3453, 3563, 3743, 3753 |
| saved Loose | Lost | 58 | 1075, 1174, 122, 1251, 1259, 1348, 1548, 1779, 1813, 1928, 1964, 1967, 2015, 2023, 2034, 209, 2143, 2230, 2273, 2355, 2422, 2432, 2467, 247, 2482, 2591, 2674, 2683, 2820, 2825, 2853, 2859, 2889, 2908, 2909, 301, 3025, 3035, 3156, 3166, 3188, 3198, 3223, 3315, 332, 334, 337, 3386, 340, 3414, 3445, 3456, 3478, 3479, 3518, 3682, 3691, 3709 |
| saved Loose | Gained | 47 | 1021, 1040, 1082, 1087, 1094, 1107, 1139, 1153, 1236, 127, 1305, 1372, 1593, 1653, 1658, 1686, 1739, 1902, 2078, 2142, 2169, 218, 2304, 2324, 2337, 2341, 2465, 2471, 2590, 2616, 2739, 2759, 2832, 2871, 2880, 2997, 3081, 3126, 3131, 3243, 3245, 3351, 3453, 3557, 3563, 3743, 3753 |
| v2 Strict | Lost | 40 | 122, 1251, 1259, 1481, 1548, 1779, 1813, 2015, 2023, 209, 2143, 2209, 2230, 2273, 2355, 2422, 2432, 2467, 247, 2482, 2591, 2820, 2825, 2853, 2859, 2889, 2909, 3025, 3035, 3156, 3198, 3223, 334, 337, 3386, 3456, 3479, 3518, 3682, 3724 |
| v2 Strict | Gained | 49 | 1021, 1040, 1087, 1094, 1139, 1153, 1236, 127, 1372, 1381, 1476, 1593, 1653, 1658, 1675, 1686, 1739, 1837, 1902, 2142, 2169, 218, 2304, 2311, 2324, 2341, 2359, 2471, 2497, 2616, 2739, 2759, 2811, 2828, 2871, 2880, 2997, 3081, 3126, 3131, 3243, 3245, 3276, 3351, 3362, 3453, 3563, 3743, 3753 |
| v2 Loose | Lost | 46 | 1075, 122, 1251, 1259, 1548, 1779, 1813, 1928, 1967, 2015, 2023, 2034, 209, 2143, 2230, 2273, 2355, 2422, 2432, 2467, 247, 2482, 2591, 2683, 2820, 2825, 2853, 2859, 2889, 2908, 2909, 3025, 3035, 3156, 3166, 3198, 3223, 3315, 332, 334, 337, 3386, 3456, 3479, 3518, 3682 |
| v2 Loose | Gained | 55 | 1021, 1040, 1082, 1087, 1094, 1107, 1139, 1153, 1236, 127, 1305, 1372, 1381, 1476, 1593, 1653, 1658, 1675, 1686, 1739, 1837, 1902, 2078, 2142, 2169, 218, 2304, 2311, 2324, 2337, 2341, 2465, 2471, 2590, 2616, 2739, 2759, 2811, 2832, 2871, 2880, 2997, 3081, 3126, 3131, 3243, 3245, 3276, 3351, 3362, 3453, 3557, 3563, 3743, 3753 |
