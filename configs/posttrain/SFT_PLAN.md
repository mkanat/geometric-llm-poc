# ARO 717M c8 SFT decision plan

For the completed smaller trial, see the [v9 results](SFT_V9_TRIAL_RESULTS.md).
The [v10 run record](SFT_V10.md) covers the subsequent one-pass SFT,
its updated data and the optimized continuation.

See the [chat diagnosis](SFT_V10_CHAT_DIAGNOSIS.md), [revised capability tests](SFT_CAPABILITY_EVAL.md) and [public evaluation plan](SFT_PUBLIC_EVAL.md).

## Historical planning baseline

Planning baseline `cfd254a` · 2026-12-27 · No candidate has cleared review.

**Prove that we can supply 16,777,216 clean assistant tokens, then test the
value of doubling to 33,554,432.** Give both sizes the same task mix, a fresh
start from the cooled CD2 model and a complete learning-rate schedule. Prefer
the smaller checkpoint when the larger one adds no measurable generalization.
Treat 67M as a conditional extension. There is no requirement to fill 100.7M.

The [third preview](SFT_V9_CORPUS_AUDIT.md#blind-audit-of-preview-3)
remains on hold. The [bounded diagnostic](SFT_V9_DIAGNOSIS.md) stopped
both qualification attempts and found a dialogue supply deficit even for
the smaller arm. Keep v5 as the incumbent. Preserve v6–v8 and their evidence.
Require a material change to the import supply, an independently checked
calibration key and a qualified procedure before scaling the review. No
full build, GPU calibration or training is authorized by these diagnostics.

## What the model needs to learn

SFT should teach the model how to complete a user's task, including choosing
the right operation, following revisions, using evidence, finishing a tool
interaction and ending its turn. A response that obeys a format while giving
the wrong answer is a failure. Preference training can refine choices among
plausible answers. Later RL needs some correct samples on new problems at
useful difficulty levels. Neither stage should be counted on to introduce a
missing skill or repair systematic errors in the demonstrations.

### Evidence behind the priorities

I matched the saved [v4](../../results/public_evals/aro717_cd2_v4_sft_pt_public_v3)
and [v5](../../results/public_evals/aro717_cd2_v5_sft_pt_public_v3) predictions
by suite and index, checking keys, gold numbers or task IDs. These are 512-token
generations. I rescored the visible text with the [current v5 scorer](../../src/aro/train/posttrain_public_eval.py).
Code counts use archived v3 verdicts. They require fresh isolated verification
for a current release decision.

| Measure | v4 | v5 | Implication |
|---|---:|---:|---|
| IFEval strict | 200/541 | 208/541 | 48 gains and 40 losses. Test transfer across wording and combined requirements. |
| Strict and stopped at the turn boundary | 156/541 | 163/541 | 45 v5 strict passes lacked a valid stop. Score both properties together. |
| Valid IFEval stops | 383/541 | 410/541 | Include short complete answers and examples where another line is required. |
| GSM8K correct | 25/1,319 | 61/1,319 | 1,218 v5 wrong answers had both a box and a stop. Check the setup and computation. |
| HumanEval / MBPP passes | 12 / 26 | 9 / 31 | 146 of 164 v5 HumanEval cases failed at runtime or on an assertion. MBPP also had 123 missing-entry or arity failures. |

The archived v5 dev runs share panel hash prefix `27798f3e54b3`. From the
16.8M pilot to the 100.7M run, math went from 36 to 89 passes out of 128,
tools from 34 to 126, and broad chat from 125 to 107. Different builds and
schedules prevent a causal interpretation. The internal tasks alone cannot
tell us whether the model generalizes. Exclude the [30 overlapping Hermes
cases](SFT_V5_CORPUS_AUDIT.md) from independent claims about v5.

I counted contiguous assistant spans in the scheduled packed masks, checked
their final token was ID 2 and reconciled them to record counts. In v5, 20.4%
of chat turns exceeded 256 scored tokens and consumed 55.2% of chat loss
positions. Only 1.0% exceeded 512. Review length by **turn** and by task.
Cutting whole conversations at 512 would discard useful exchanges and says
little about the cause of run-on answers.

## Candidate data mix

These are proposed percentages of all **scored assistant tokens**. Only
count a row after rendering, exclusions, deduplication and verification.
The 33.55M column gives planning quantities in millions.

| Skill | Total | Local | Imported | At 33.55M | What earns a place |
|---|---:|---:|---:|---:|---|
| Chat and instruction following | 32% | 8% | 24% | 10.74 | Useful direct answers, transformations, revisions and realistic constraints |
| Python | 30% | 4% | 26% | 10.07 | Exact interface, executable solution and meaningful tests |
| Math and reasoning | 28% | 18% | 10% | 9.40 | Correct relations, intermediate steps, units and result |
| Tools | 5% | 4% | 1% | 1.68 | Schema, arguments, observation and supported conclusion |
| Grounded answers | 5% | 3.8% | 1.2% | 1.68 | Evidence use, answerability and appropriate abstention |
| Total | 100% | 37.8% | 62.2% | 33.55 | One pass over distinct demonstrations |

Keep the broad allocation close to [v8](data_v8.json) to limit simultaneous
changes. Move the separate 1% system-think quota to worked math. Preserve
explicitly requested thinking in verified tasks and test that ordinary requests
get direct answers. Report actual think tokens across domains. Keep the 38%
local token and 65% local record ceilings, 60,000 local code limit, 75% concise
Python and 75% closed-loop tool minimums. Retain the 1-point domain tolerance
and report any source substitution explicitly.

### How to fill it

1. **Start with chat.** Of the 24 imported points, aim for 10 in natural
   dialogue, explanations, drafting and multi-turn revision, 8 in rewriting,
   2 in summarization and 4 in reading, extraction and short QA. Sample
   [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) train,
   selected conversational subsets of [Tülu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
   and SmolTalk2 everyday first. Test WildChat only in newly screened strata.
   Use SmolTalk2 rewrite and summary and selected FLAN tasks for their actual
   skills. Verify each fact against the input where possible. Reject role
   merges, missing context, false factual claims, padding and wrong edits.
   Preserve a separate multi-turn allocation within natural chat. Review
   consecutive assistant turns in context. Short labels cannot fill dialogue.
2. **Replace weak local instruction generation.** Use two points for
   structured edits, one for formatting and five for coherent constrained
   tasks. Generate a source record and an answer outline first, then render
   related facts in the requested document form. Check every requested fact,
   order, audience, count, ending and revision independently. Cover both
   concise and longer tasks. Retire shuffled tip paragraphs and validate
   across unseen combinations of topic, location and audience.
3. **Python.** Start with OpenCodeInstruct at the highest edge-case rating
   as a candidate filter. Sample both generation methods across all shards
   and difficulty bands. Keep the 90% concise target within this source and
   four-copy solution cap. Verify the exact final code after conversion.
   Supplement supplied tests with independent boundary and property checks
   where an oracle exists. Review the remainder for prompt/test agreement.
   Mix named signatures, examples of calls, and natural descriptions. Include
   return types, mutation, empty inputs and errors. Keep local contract and
   broader algorithm families. Ratings and passing weak tests are insufficient.
4. **Math.** Start local allocation at 4 points of primitives, 7 of arithmetic
   and algebra and 7 of word problems. Vary irrelevant facts, units, operation
   order and which quantity is unknown. Derive targets independently from
   structured problem data. Use OpenMathInstruct2 for the imported portion,
   retaining the augmented-MATH cap and deduplicating by problem. Verify the
   derivation before preferring a shorter answer. Exclude unsupported steps,
   incorrect rounding and incomplete solutions even when the final number
   matches. Keep some multi-step examples that require genuine composition.
5. **Tools and grounding.** Retain one point of local Python tool usage,
   three of other local tool tasks, verified Hermes/API examples, local
   evidence tasks and supported HotpotQA answers. Include cases requiring
   clarification or no tool. Change observations and evidence to test whether
   the answer follows. Check the complete chain and exclude invented results.

The [SmolLM2 experiments](https://arxiv.org/html/2502.02737v1#S6) motivate
matching complexity to the base. [Tülu 3's mixture ablations](https://arxiv.org/html/2411.15124v1#S4)
motivate preserving both diverse chat and skill-specific examples. The choices
above are hypotheses for ARO. Measure them here.

## First decision — can the data support the experiment?

| Scheduled requirement | 16.78M | 33.55M | 67.11M | Old 100.66M size |
|---|---:|---:|---:|---:|
| Imported chat | 4.03M | 8.05M | 16.11M | 24.16M |
| Of which natural chat | 1.68M | 3.36M | 6.71M | 10.07M |
| Imported concise Python | 3.93M | 7.85M | 15.70M | 23.56M |

I recomputed the four-copy upper bound from the 32 saved
`tmp/v9_checks/oci_details_*.tsv` inventories by summing the four largest
concise lengths per solution hash. It is 16.55M **before** tests and prompt
deduplication. The inventory assumptions still need a production replay.
At 67M even a modest rejection rate could exhaust that pool. At 33.55M
the cached No Robots estimate of 1.55M would leave at least 1.80M natural
chat tokens to source even if every candidate qualified for this category.
The smaller run matches a previously informative pilot size. Doubling it
leaves room to discard over half the nominal concise Python supply. This
is why 33.55M is the main candidate. Neither size has verified supply yet.

**Bound the search.** First count supply by skill on the pinned local mirrors
and the cached Tülu shard. For each shortfall, try one targeted expansion,
such as the remaining WildChat shards with the same filters, or independently
curated replacements for the missing task. Recompute after cross-source
deduplication. If a cell is still short, reduce the total proportionally to
the smallest supported cell, allowing for actual packing losses. A smaller
preview can diagnose problems. Below 16.78M, report the binding deficit and
revise the sourcing strategy before pursuing the size comparison. Do not
repeat filler, silently increase code or relax a quality limit to hit quota.

### Evidence required before a build

- Make the inert preview and builder use the same selection implementation.
  Version the current v11 policy and caches before changing behavior. Pin
  source revisions, split, source terms and attribution, tokenizer, order,
  shuffle buffer, transformations and verifier. Register new adapters and
  local strata explicitly. Account for all conversions and rejected controls.
  Resolve the false rejections on terminating decimals, explicitly requested
  booleans and constant-sized loops. Test neighboring invalid cases.
- Partition by problem, conversation and near-duplicate family before
  sampling. Reserve separate future preference and RL prompts. Check the
  B01 firewall, dev and locked panels, all 13 public suites and new probes,
  including embedded turns, answer spans, programs and tool calls. Replay
  every earlier failure and uncertainty against final content and variants.
  Preserve earlier passes as controls. Diagnose matches individually.
- Scan all raw test suites statically. Execute untrusted code only in
  isolated disposable workers. Repeat uncached admissions on transformed
  programs across shards, including stress and borderline cases. Match
  seeds, program/test hashes, reasons and decisions. Resolve resource failures
  separately from wrong answers. Require independent ordered build replay
  including masks and scheduled membership before GPU work.
- Freeze a fresh blind review for the preview and another for each final
  scheduled population. Use the SFT review workflow with prior ledgers,
  actual action masks and replacement rows. Start with 20 random examples
  per source/domain/stratum, expand major imported sources to at least 100
  each and local data to at least 300 pooled. Include all targeted leads
  separately. From revision 4, two blind readers independently judge every
  random and targeted example. Check agreements as well as disputes. Keep
  verdicts, evidence and corrections separate. Report weighted row and token
  estimates, unresolved-label bounds and sampling uncertainty separately.
  If one decision changes eligibility, double that cell once using a
  precommitted draw for diagnosis. Preserve both estimates. Hold unresolved
  decisions. This expansion never applies to the fixed confirmation.
- Apply the [residual decision](SFT_V9_RESIDUAL.md) on both preview and
  schedule. Require the exact upper limit to fit 1% by rows and scored
  positions globally and for generated examples, and 2% by both measures
  in dialogue, edits and imported Python separately. Count unresolved
  uncertainty against the budget. The third bad draw in any fixed test
  stops that candidate. Keep the older `tmp/sft_skill_prebuild/limits.json`
  gross checks as well. Their 10% row and 12% exposure limits are
  insufficient on their own. Source
  sample ceilings are 10% OpenCodeInstruct, 12% OpenMathInstruct2, 1%
  pooled local and 15% Magpie with zero speaker merges. For new sources
  inspect failure patterns and contributions explicitly. No known faulty
  demonstration goes forward. After a material repair draw fresh examples.
  Drop a repeatedly failing source instead of adding example-specific rules.

## Second decision — does more exposure buy useful behavior?

1. **Freeze the comparison first.** In addition to existing dev, create a
   disjoint transfer panel with 128 families each for everyday chat, combined
   constraints and revisions, Python, math, tools and grounding. Include
   paraphrases, novel combinations, easy and hard tasks, and tasks where an
   answer must be withheld. Keep all variants in one family. Freeze prompts,
   references, rubrics, decoding and hashes before viewing output. Use 512
   generated tokens for single-turn comparisons and the existing 1,024
   dev budget for tool chains. Compare v5 and candidates blind, with order
   randomized. Require substantive correctness, requested form and a valid
   stop together. Use independent graders for generated families. Preserve
   raw text and failure reasons. Never tune on locked or public examples.
2. **Run short then standard if qualified.** Use a stratified nested sample,
   seed 42, one pass per run, with extra distinct problems in the larger arm.
   Keep shared examples in the same relative order. Verify each scheduled
   prefix separately. Start each at cooled CD2 step 160,000 with fresh AdamW,
   B01, 2,048 positions, four H100s, strict FP32, 65,536 global packed
   positions, peak LR 3e-5, betas 0.9/0.95, existing decay groups, clip 1,
   3% warmup and 10% cooldown to 0.1× peak. Use global shifted assistant
   action NLL including turn ends. Mask input roles, observations and padding.
   At v8 density expect roughly 687 and 1,374 updates. Resolve exact counts
   from manifests. This compares two complete training recipes. A midway
   checkpoint lacks its own cooldown.
3. **Control risk.** Before launch verify [the observability contract](../../src/aro/SCALING.md#required-observability-standard-mandatory-for-all-future-runs),
   prefix and shift parity, packing isolation, uneven-rank gradient scaling,
   nonfinite handling, checkpoint reload, deterministic resume and grader
   controls. Record update counts, actual token mix, per-domain loss, gradient
   and update norms, clipping, skips, ARO probes, inference parity and spend.
   Save quarter checkpoints for diagnostics. Stop on broken lineage, leakage,
   nonfinite updates or invalid telemetry. Diagnose collapsed outputs or
   retention loss before scaling. A short run missing final skill floors can
   still justify the larger comparison if skills are developing.
4. **Choose on dev.** Apply [the implemented SFT promotion rules](../../src/aro/train/posttrain_eval.py)
   against the cooled parent and configured v4 reference. Retain the primary
   math/answerable-grounding/tools test, domain floors, stop and chain checks,
   2% relative raw BPB ceiling and protected regression limits. Compare
   eligible candidates with v5 on the new transfer panel. Average variants
   within family, then families within skill, then the six skills equally.
   Use 10,000 paired family bootstrap draws stratified by skill. Report
   gains and losses separately. For eligibility require dev promotion and a
   positive transfer delta versus v5 with no skill dropping more than 2
   points. If both qualify, prefer the smaller unless the larger has a
   positive lower 95% bound on their difference. If neither qualifies, keep
   v5 and diagnose the weakest skill. These extra selection rules are proposed.
   If the interval versus v5 includes zero, label the advantage uncertain
   and seek confirmation on fresh families before replacing it.
5. **Spend the next experiment on the observed limitation.** If the larger
   run improves transfer convincingly and extra verified supply exists,
   consider 67.11M from base. If one skill stalls, compare a single replacement
   within that skill at fixed tokens, LR and seed. For retention damage with
   otherwise useful gains, compare 2e-5 on identical data. Confirm a close
   ranking with another order seed if affordable. Do not search every axis.
6. **Confirm one selection.** Run the untouched locked comparison with the
   required group counts, raw and long-context evidence and positive paired
   bounds. Separately apply the [four-suite public gate](../../src/aro/train/posttrain_public_eval.py)
   with matching scorer, generation budget, sandbox and baseline. Report
   public release eligibility separately from readiness as a research parent.
   If confirmation fails, preserve the incumbent and document the miss.

Use the [campaign](campaign_v8.json) caps as planning assumptions across all
attempts. Leave $10 preference and $30 RL untouched. That leaves at most $60
for this work including builds, review compute, sandbox, checkpoints and
evaluation. The $5 calibration, $40 SFT and $15 evaluation ceilings cannot
all be spent in full once build costs are included. Check phase and total
admission with 1.2× remaining cost using measured rates. If constrained,
protect confirmation and one qualified 33.55M run ahead of extra comparisons.
If only 16.78M qualifies, evaluate that run on its merits and leave scaling open.
Use ephemeral jobs and verify teardown.

## Handoff

Archive the selected checkpoint and tokenizer hashes, exact SFT manifest,
exclusion roster, review and replay evidence, transcripts, per-skill deltas,
known weaknesses and cost. Rebind downstream parent references to the actual
winner. For readiness, report free-generation success alongside preference
ranking, and sampled correct, mixed and all-wrong groups by difficulty on
separate diagnostic prompts. A domain with no successes needs easier
prerequisite probes before assuming it is learnable by reward. No preference
or RL updates are part of this plan.

Verified local identities for this decision are
`tmp/aro_717m_cd2_21b_cooled.pt` (`c7e1e0e1…`) and
`tmp/sft_v5_data/checkpoint_step_003970.pt` (`f448f966…`).
The similarly named `tmp/aro_717m_cd2_sft05.pt` has a different digest.
