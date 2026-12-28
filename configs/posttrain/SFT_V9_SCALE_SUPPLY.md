# What would support a larger CD2 SFT?

2026-12-28 UTC. **The current pools cannot support the 33.55M mix.**
The [small run](SFT_PLAN.md) also remains on hold. These are planning
calculations. They confer no approvals on data, reviewers or training.

## Dialogue

Use one family-partitioned inventory for the size comparison. The smaller
run draws a nested subset. Each run starts from the cooled parent and uses
each selected example once. The quantities below are totals for the larger
inventory, so the smaller run's requirement is already included.

The [supply check](SFT_V9_DIALOGUE_SUPPLY.md) found 4,710,861 new candidate
assistant positions, including 332,604 in complete multi-turn conversations.
The old pool has at most 1,713,458 and 169,905 respectively after known
holds. **Even perfect retention gives only 6,424,319 in total and 502,509
in multi-turn conversations.** The 67.11M mix exceeds both ceilings.

For planning, the [earlier loss scenario](SFT_V9_DIAGNOSIS.md#is-there-enough-supply)
leaves 1,092,928 in the old pool, including about 76,810 in multi-turn
conversations. Both reader qualifications failed and only 59 sampled
conversations had multiple exchanges. The old supply is uncertain.

| Total scored SFT | Dialogue with builder allowance | Multi-turn target | Follow-up replies within it | New dialogue needed under scenario | Share of new pool required | Share of new multi-turn pool required |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16.78M | 1,681,326 | 167,177 | 95,369 | 588,398 | 12.5% | 27.2% |
| 33.55M | 3,359,048 | 334,354 | 190,738 | 2,266,120 | 48.1% | 77.4% |
| 67.11M | 6,714,491 | 668,708 | 381,476 | 5,621,563 | 119.3% | 178.0% |
| Historical 100.66M size | 10,069,933 | 1,003,062 | 572,214 | 8,977,005 | 190.6% | 278.5% |

Dialogue sums the current per-source shares rounded by the
[builder](../../tools/modal_build_posttrain.py) after adding 36,045 positions
once per run. Source substitutions may change rounding. Scale the earlier
preview's multi-turn positions and its later assistant replies separately
to protect follow-up behavior. The last two columns divide the gap after
old supply by the corresponding new pool. They exclude any extra reserve.

### How many more candidates to source?

For an illustrative **20% selection reserve** and **40% retention by scored
tokens** after mechanical screening, the 33.55M run needs about **2.63M
more candidate positions**, including **0.48M multi-turn**, beyond the
4.71M already identified. At the observed averages of 216 and 341 positions
per conversation, that is about 10,000 more single-turn candidates and
1,400 more multi-turn candidates. For 67.11M the corresponding figures are
12.70M more positions, about 52,000 single-turn and 4,350 multi-turn
candidates. The 67.11M scenario already includes the 33.55M subset.

For each category, multiply the target by 1.2, subtract old retained
supply, divide by the assumed retention rate and subtract the new candidates
already counted. Floor each deficit at zero. A 25% yield increases the
33.55M gap to 7.04M positions. Even a 60% yield leaves about 208,000
additional multi-turn positions to source. Replace these illustrative rates
with conservative per-skill pilot estimates before committing review effort.

## What to borrow from published methods

- [OpenAI's original ChatGPT](https://openai.com/index/chatgpt/) used
  trainers to play both roles with access to model suggestions. Use careful
  manual authorship where the desired interaction is hard to find.
- [Meta's Llama 3 report, §§4.2–4.3](https://arxiv.org/html/2407.21783v3#S4)
  describes sampling 10–30 responses per human-collected prompt, ranking
  them with a reward model, filtering near-duplicates and executing code.
  The team also repeated selected sources. Our size experiment specifically
  tests additional distinct demonstrations. Repetition would test a
  different question.
- [DeepSeek-V3, §5.1](https://arxiv.org/html/2412.19437v1#S5.SS1) used a
  previous model and human verification for general answers, and specialist
  generators for reasoning. [Qwen3, §4.5](https://arxiv.org/html/2505.09388v1#S4.SS5)
  describes teacher-generated training responses for students including
  its 0.6B model. Its later on-policy step is outside this SFT plan.
- [Tülu 3, Table 9](https://arxiv.org/html/2411.15124v1#S4) reports
  weaker results on several skills when the team removed WildChat.
  [SmolLM2, §5.1](https://arxiv.org/html/2502.02737v1#S5.SS1) evaluated
  different mixtures and synthesized targeted conversation and editing data.
  These findings motivate keeping genuine user language and testing additions
  on ARO. They do not establish an optimal share for this model.

## Proposed sourcing sequence

1. **Find requests independently of answer quality.** In the 11 cached
   [WildChat files](https://huggingface.co/datasets/allenai/WildChat-4.8M),
   409,288 records yielded 174,703 unflagged English single exchanges.
   A narrow wording and content screen kept 13,887 requests. Removing
   overlaps, future reservations, holdouts and duplicates left 6,547
   possible prompt families. We excluded the full Dolci WildChat prompt
   set. These requests add zero to the token inventory until completed
   and checked. The files were partly targeted, so avoid extrapolating
   to the other 75. Screen those for complete follow-ups first.
2. **Diversify origins.** Track all WildChat derivatives together. A
   second candidate is the [Arena user prompt release](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k).
   Its card gives user prompts and model responses different terms.
   Consider self-contained requests only after rights, privacy, benchmark
   and family checks. Group complete sessions before reserving preference
   and RL prompts. Keep all existing reservations and adverse holds.
3. **Compare answer sources before expanding.** After reader qualification,
   use fresh, permitted, unseen requests. In a blind pilot compare the
   original with one strong teacher answer. Test whether a second candidate
   pays for itself on difficult tasks. Rank candidates, then independently
   verify the selected answer. Allow every candidate to fail. Predeclare how
   any adverse vote holds the family. Measure accepted positions per cost,
   coverage, shared errors and performance on held-out task families.
   Record teacher provenance and account for generated content explicitly.
   The current 37.8% local share has only 0.2 percentage points of room
   under the 38% cap. Any larger locally generated allocation needs a
   separate mix decision. No teacher or price has been selected.
4. **Protect whole exchanges.** Keep a follow-up only when it still makes
   sense given the preceding answer. Check carried constraints, changed
   intent, corrections and appropriate stopping. If a new answer breaks
   the exchange, discard the branch. Simulated follow-ups such as those in
   [NVIDIA's chat dataset](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4)
   could be tested separately. Give them no credit toward genuine
   multi-turn supply in this estimate.

## Other constraints at 33.55M

The ceiling below adds every unread candidate in the existing ranked pools
to the old inventory outside direct holds. It assumes all pass, even before
further family exclusions, renewed screening and packing. Extra examples
from one skill cannot cover a missing skill.

| Imported skill | Optimistic ceiling | Required | Minimum gap |
| --- | ---: | ---: | ---: |
| Python | 8,200,343 | 8,733,524 | 533,181 |
| Rewriting | 2,317,599 | 2,687,238 | 369,639 |
| Summarization | 434,992 | 671,810 | 236,818 |
| Reading and extraction | 1,490,740 | 1,343,619 | 0 |
| Math | 5,066,154 | 3,359,048 | 0 |
| Tools, pooled | 1,010,611 | 335,905 | 0 |
| Grounded answers | 522,058 | 403,086 | 0 |

The Hermes tool source alone is short by 30,477. Changing the source
split requires a recorded decision and a check of actual closed-loop
coverage. Generated data must also expand and pass verification at each size.

Prioritize the remaining 18 of 50 OpenCodeInstruct shards, then additional
independently specified problems with isolated execution and boundary tests.
For edits, obtain new source texts, preserve actors, dates, quantities and
commitments, and check each rewrite or summary against the original.
For math, tools and grounding, check the unused ranked material before
pursuing a new source. Rebuild and verify any changed local families.

The private calculations in `tmp/sft9/work/dialogue-supply/` use
`scale_inventory.py`, `verify_code_supply.py` and `prompt_leads.py`.
The Python recount used existing verification receipts and inert records.
The old [decision plan](SFT_PLAN.md) and [residual checks](SFT_V9_RESIDUAL.md)
still govern. Compare 33.55M only after the entire mix qualifies. Consider
67.11M only if the larger run improves held-out transfer and fits the budget.
