# Dialogue supply for the 16.78M CD2 SFT

2026-12-28 UTC. **Keep preview 3 on hold.** This is an inventory and a
proposal for a new mix. Zero new examples have passed content review.
The [review decision](SFT_V9_DIAGNOSIS.md) still applies. See the separate
[scaling analysis](SFT_V9_SCALE_SUPPLY.md) for larger runs.

## How much do we need?

Keep 10% of the 16,777,216 scheduled assistant positions in natural dialogue.
That requires 1,677,722 positions on the schedule and 1,681,326 with the
current builder allowance. After removing known held records, the old
inventory has at most 1,713,458 positions. OpenHermes alone is short by
3,562 under the old source allocations. Reopen the source shares within
dialogue and report the change before selection.

The earlier [screening projection](SFT_V9_DIAGNOSIS.md#is-there-enough-supply)
implies a shortfall of 588,398 positions. It assumes every unused position
survives, and the readers did not qualify. Use it only to size the search.
**Aim to secure one million new accepted positions**, enough for about
2.09M in total if that projection holds. The excess allows for exclusion,
mixing and packing losses. Schedule only what the recipe needs.

Preview 3 had 7,557 dialogue records and 1,681,876 scored positions. Its
700 multi-turn records provided 167,177 positions, of which 95,369 were
in assistant replies **after the first**. The old inventory outside direct
holds has only 169,905 positions in whole multi-turn conversations. Preserve
at least the preview's multi-turn exposure and check the later replies
separately. A lengthy first answer and a perfunctory follow-up teach very
little about carrying a correction through a conversation.

## Measured candidates before content review

| Source and scope | Conversations | Scored positions | In later replies |
| --- | ---: | ---: | ---: |
| [Dolci Instruct SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT), WildChat subset | 20,264 | 4,378,257 | 0 |
| [WildChat](https://huggingface.co/datasets/allenai/WildChat-4.8M), three sampled files | 148 | 48,406 | 28,673 |
| [OpenAssistant 2](https://huggingface.co/datasets/OpenAssistant/oasst2), train trees | 106 | 39,936 | 17,847 |
| WildChat, eight additional files | 722 | 244,262 | 142,013 |
| **Multi-turn subtotal** | **976** | **332,604** | **188,533** |
| **All new candidates** | **21,240** | **4,710,861** | **188,533** |

All 302,406 Dolci WildChat records were single-turn. The source card describes
GPT-4.1 answers to WildChat requests. We removed 71 empty or malformed pairs,
44,089 matches to the original Tülu dialogue families and 32,480 repeats in
an initial prompt census. The final candidate check applied the text filters
before choosing one example per family. A new answer to a previously held
request cannot restore it.

For original WildChat, keep two to four complete exchanges with English
turns, excluding flagged or redacted conversations and turns. Three seeded
files yielded 108, 25 and 15 candidates. We then examined eight files near
the first. This targeted extension measures only those files. For
OpenAssistant 2, select at most one complete English branch per new root,
with positively reviewed, undeleted, non-synthetic messages, top-ranked
assistant replies, quality and content checks, and no missing parent.

The check applied the existing WildChat text and length rules, B01 tokenizer
and firewall, public benchmark filters, historical exclusions, future family
partition and cross-source matches. We checked the scored lengths and
digests of the token IDs and masks again from the original messages for
all 21,240 candidates and from the prior preview for its dialogue rows.
Semantic duplicates, sensitive information, source terms, contamination,
task fit and answer quality still require review on the final population.

## Proposed next decision

1. **Protect the behaviors.** Separate direct assistance, explanation,
   drafting, clarification and revision. Track concise and longer replies.
   Check whether a follow-up really depends on the earlier exchange and
   whether the assistant honors changed requirements without losing earlier
   ones. Exclude disconnected turns, trivia, standalone edits, rote labels
   and incomplete answers from the dialogue count. Track Tülu WildChat,
   Dolci WildChat and direct WildChat as one origin for concentration and
   overlap. Keep high-quality independent sources in the mix.
2. **Qualify the readers first.** Independently establish a fresh key from
   real misses, verified valid neighbors and ambiguous examples. Include
   factual support, conflicting constraints and genuine changes of intent.
   Freeze the decision and use fresh blind readers. Keep both failed
   attempts in the history. A failed qualification stops expansion.
3. **Measure yield before a large pass.** After reconciling exclusions and
   source terms, take a blinded random pilot of 100 conversations per new
   source, stratified by task and length, and sample the old survivors
   again with the qualified procedure. Keep targeted cases separate. Require
   both Sol medium readers to support every turn. Check disputes and a
   seeded sample of agreements independently with Astra medium and verify
   the evidence. Preserve all adverse holds. Use the sampling weights to
   estimate accepted positions and uncertainty per source and skill.
4. **Fill the remaining gaps.** One possible split is 875,000 new
   single-turn positions and 125,000 in multi-turn conversations. That
   requires about 20.0% and 37.6% of the respective candidate tokens to
   survive. Applying the earlier per-source projection to multi-turn losses
   alone leaves about 76,810 positions in the old pool. Adding 125,000
   would give about 20% headroom over 167,177. Only 59 of the 500 sampled
   conversations were multi-turn, so use this scenario for planning only.
   Recompute the actual deficit
   from the rechecked old pool, including later replies. If the lower
   yield estimates cannot cover it, source fresh families in the short
   category before expanding the review. For a follow-up shortage, check
   additional original conversations and protect the full exchange. If
   answer quality limits yield, test independently authored answers to
   fresh, self-contained requests with permission for that use. Track these
   separately, verify them blind and never replace a turn if it would change
   the meaning of a later request. Do not consume preference or RL
   prompts, repeat examples or weaken the quality limits.
5. **Verify the actual mix.** Freeze the new shares, source adapters,
   exclusions, content decisions and recovery inputs. Require reviewed
   replacements, the [fixed residual checks](SFT_V9_RESIDUAL.md) on the
   preview and packed schedule, and an independent context-free SFT review
   before any training. Dialogue must clear the 2% limit by both records
   and scored positions. Global and other subgroup limits still apply.

## Inventory provenance

The private directory `tmp/sft9/work/dialogue-supply/` holds the file
manifests, checksums, count scripts, candidate digests and `recount.json`.
The scripts use the historical private screening workspace. This is a
feasibility check. It has no approved training manifest or frozen votes.

| Train release | Revision | Shards in counting order |
| --- | --- | --- |
| allenai/Dolci-Instruct-SFT | `bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221` | 11, 12, 13 |
| allenai/WildChat-4.8M | `c827c6df8fcf008219ffaffa4d1dd77491099367` | 20, 32, 57 |
| OpenAssistant/oasst2 | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | 0 |
| Same WildChat release | Same revision | 16–19, 21–24 |
