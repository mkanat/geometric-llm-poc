# ARO 717M CD2 post-training

**Keep V5 SFT step 3,970.** SFT and the two SimPO trials are complete.
None of the four preference checkpoints passed the
[development criteria](PREFERENCE_V2_AUDIT.md#v5-decision-rule-fixed-before-training-on-29-december).
The [configured recipe](campaign_pref.json) reproduces the completed corrective
trial. No preference checkpoint advanced to the full public comparison or RL.
The locked panel is untouched. Neither SFT checkpoint qualified for public release.

**RL recipe v9 is ready for a frozen pilot.** V5 remains unchanged. Each batch
has two [developer exercises](../../src/aro/POST_TRAINING.md#developer-exercises).
On the [local check](../../src/aro/EXPERIMENT_LEDGER.md#v5-developer-exercises-2026-12-29),
V5 answered correctly on 1 of 192 unassisted draws, 73 with a worked example
and suggestions, and 67 when the suggestions were reversed. When it picked
a suggestion, accuracy was near chance. Check independent answers separately.
The last full
[Modal pilot](../../src/aro/EXPERIMENT_LEDGER.md#v5-frozen-rl-pilot-with-broader-tasks-2026-12-29)
tested v7. No RL weights were produced.

## Which evidence answers the question?

| Question | Start here |
| --- | --- |
| Which weights feed preference training? | [campaign_pref.json](campaign_pref.json) names V5 step 3,970. Match both the path and SHA-256 against the [public runner](../../tools/modal_posttrain_public_eval.py). V10 step 4,260 is the challenger. |
| Why keep V5? | The completed [14-suite public comparison](SFT_PUBLIC_RESULTS.md) favored V5 on strict IFEval and MBPP. See the [public protocol and runner](SFT_PUBLIC_EVAL.md) for reproduction. |
| Did preference training help? | [SimPO v2](PREFERENCE_V2_AUDIT.md#v5-simpo-v2-results) improved ranking but cut correct answers from 41/128 to 19. [SimPO v3](PREFERENCE_V2_AUDIT.md#v5-simpo-v3-results) reached 50/128. Eight of nine net gains came from key-value formatting. Broad Python lost six passes and Python tool use lost ten. |
| What improved on development tasks? | The revised `capabilities_v2` comparison scored V10 at 14.06% and V5 at 8.85%. Warehouse tools accounted for 17 of the 20 additional primary passes. Neither passed the promotion criteria. |
| How do I reproduce the RL pilot? | [campaign_rl.json](campaign_rl.json) pins V5 SFT and the existing exclusion data. The [pilot walkthrough](../../src/aro/POST_TRAINING.md#reproduce-the-frozen-v5-pilot) explains the dry run, budget and private samples. |
| How do I trace the implementation? | Follow the [review walkthrough](../../src/aro/POST_TRAINING.md#9-aro-review-walkthroughs) with the actual run configuration and receipts. |

See the [revised panel](SFT_CAPABILITY_EVAL.md) and [paired results](SFT_CAPABILITY_RESULTS.md).
The [task builder](../../src/aro/data/posttrain_eval_tasks.py) identifies this panel as `capabilities_v2`.

## Replay a historical run

Run `git fetch origin tag aro-sft-replay-v1` once. The tag retains the
original source revisions and compact receipts outside the active tree.
Use a full fetch for a shallow clone. Follow the [V9 reconstruction](sft_v9/README.md)
or [V10 recovery](SFT_V10.md#independent-review-and-recovery) instructions.
For the revised comparison, export the tag with `git archive aro-sft-replay-v1`
and read `tmp/sft10/dev2/README.md` in the export. Use the original private
artifacts where indicated. Git excludes weights, raw training data and private
evaluation transcripts.

## Historical evidence

- **Original development panel.** The 89.32% V5 and 93.23% V10 scores used
  different tasks from the revised panel. The old narrow chat prompts repeated
  one instruction and broad chat could credit invented facts. The revised
  panel uses paired tasks. Preserve old scores for replay and check whether a
  suspected defect affects the revised task or a decision before rescoring.
- **Run chronology.** Entries in the experiment ledger record what was known
  at each stage. Later comparisons supersede statements that evaluation was
  pending. For a new run, verify its own manifest and checkpoint identity.
