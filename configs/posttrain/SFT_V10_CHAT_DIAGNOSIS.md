# Why v10 failed the status note

**Historical record.** See the [current SFT decision](README.md) and [completed public comparison](SFT_PUBLIC_RESULTS.md).

V10 has a real weakness following combined instructions without supplied
content. The development test amplified it. **All 128 prompts were the
same request with a different number in the heading.** A single wrong
decision about ending a line turned into 128 failures. The original
[development result](SFT_V10.md#development-decision) stands.

## What changed in the data

I decoded the scheduled assistant turns from the packed training shards,
verified the masks, digests and scheduled totals, and matched each reply
to its preceding user turn. V5 used its complete-update prefix. V9 counts
one pass through the smaller set, which it trained on twice. V10 used one pass.

| Exposure | v5 | v9 per pass | v10 |
|---|---:|---:|---:|
| Chat turns | 230,084 | 73,212 | 357,325 |
| Distinct pair of dash bullets below one heading | 1,679 | 359 | 4,326 |
| Requests containing “exactly 2 bullet lines” | 2,860 | 581 | 3,071 |
| Of those, with supplied fact blocks | 2,120 | 366 | 2,413 |
| With supplied notes | 0 | 215 | 658 |
| With neither | 740 | 0 | 0 |
| One-turn, single-line prompts with that wording, line 1, explicit dash marker and matching identifier above two dash bullets | 96 | 0 | 0 |

The [v9 audit](SFT_V9_CORPUS_AUDIT.md) found unsupported operational
claims. V5 had 14,634 generated tasks asking for formatted writing without
source facts. The replacement taught formatting supplied notes. Across
both v10 sources using that instruction, the number of slash-separated
notes matched the number of output items in **11,606 of 11,606** turns.
A model could succeed by copying one item per note. V10 also added
54,996 fictional writing and list tasks, with different language, topics
and headings. They contributed 2,374 of its two-dash examples. The gap
was in the combination of cues, despite greater total exposure.

V5 used only four different bodies across 128 answers. The two lines of
its most common body occurred separately in 170 and 189 training replies.
None of the four exact pairs occurred together verbatim. Neither stock
v10 sentence occurred verbatim in v10 chat. This is consistent with reuse
of familiar phrases. It does not establish that changing a particular
set of examples caused the regression. V9 also lacked the 740 examples
and passed 115 cases, but 102 of those passes repeated the same bullet.

## What the checkpoints did

I used strict FP32 CPU inference on saved weights, greedy decoding, the
B01 tokenizer and the original chat prefix. **The step 3,120 checkpoint
already failed 128/128** with the right heading, a single bullet and a
normal end of turn. The later BF16 switch cannot have introduced this
failure. The final model produced the same first bullet on 127/128 cases.

For eight evenly spaced development headings, I measured the next-token
probability after the first bullet's final word, before punctuation.
The tokenizer has separate tokens for a period and a period plus newline.
Given the common v10 first line, v10 gave the combined token **0.66%**
probability. With the same two sentences supplied below the unchanged
instruction, that probability rose to **99.87%** and it copied both
sentences on all eight trials. Supplying only the first sentence gave
0.46%. With the period alone, the next token ended the turn with 99.90%
probability. With the newline included it was a dash over 99.99% of the
time. The choice happened before the stop.

With the same v5 first line supplied as a prefix to both models, v5 gave
the period-plus-newline token 99.35% and v10 gave it 3.06%. A different
first sentence alone did not explain the result.

## Sensitivity to wording

I froze eight phrasings crossed with two ways of describing the same
two bullet lines and four development headings. All retained the exact
heading, dash marker, forbidden word, no source text, scorer and stop
rule. Both checkpoints got the same 64 requests. These are repeat
measurements on a single task, with no independent capability estimate.

| Original scorer | v5 | v10 |
|---|---:|---:|
| “exactly 2 bullet lines” across eight frames | 19/32 | 2/32 |
| “exactly two bullet points” in those frames | 20/32 | 16/32 |
| All wording variants | 39/64 | 18/64 |
| Also requiring distinct bullets | 39/64 | 15/64 |

Other diagnostic changes to the original request used eight headings.
Changing the marker to an asterisk produced 7/8 passes on v10. Spelling
out the number alone produced 0/8. Appending eight different sentence
pairs produced two distinct bullets on 7/8 for v10 and 8/8 for v5.
V10 reproduced both sentences exactly on 4/8 and v5 on 2/8. Exact copying
was a diagnostic only. In the fixed two-sentence example v5 gave two
bullets but wrote about a rollout instead of copying the supplied facts.

The old panel measured sensitivity to one wording and gave credit for
duplicate or invented content. Broader chat improved from 107 to 117 of
128 under its original rubric, which also has limitations. Preserve the
historical evidence, compare future models on varied tasks with checks
for content, and keep the [public comparison](SFT_PUBLIC_EVAL.md) separate.
No training or locked scoring was performed for this diagnosis.

The wording design digest begins `959c69aa56ba`. Local diagnostic scripts
and private outputs are under `tmp/sft10/narrow/`. The historical panel
digest begins `15ded07969ab`. Use the original source snapshot on
`6e9ce82e6bb9` for historical replay.
