# ARO 717M CD2 post-training

**Use RL v9 step 64 for development.** It passed the
[paired comparison with V5](../../src/aro/EXPERIMENT_LEDGER.md#v5-vs-rl-v9-development-decision-2026-12-29)
at 41.96% versus 41.07%. The gain came from Python tool use. The 95% interval
includes zero. Both chat sections and grounding remain at 0/128 each.
The locked panel is untouched. No checkpoint qualifies for public release.

The selected weights are on `aro-runs` at
`posttrain/aro717_v5_c8_cd2_pt_v5_rl_v9_63103939/rl/checkpoint_step_000064.pt`.
The [training record](../../src/aro/EXPERIMENT_LEDGER.md#v5-dr-grpo-training-and-developer-transfer-2026-12-29)
gives the checkpoint digest, training inputs and recovery details.

**V5 SFT step 3,970 remains the training parent.**
None of the four preference checkpoints passed the
[development criteria](PREFERENCE_V2_AUDIT.md#v5-decision-rule-fixed-before-training-on-29-december).
The [configured recipe](campaign_pref.json) reproduces the completed corrective
trial. No preference checkpoint advanced to the full public comparison or RL.

On [new developer exercises](../../src/aro/POST_TRAINING.md#developer-exercises)
from the training templates, Python repairs improved from 4/16 to 8/16.
Both models solved 0/48 reviews without hints and 8/48 with suggestions
in both orders.

## Which evidence answers the question?

| Question | Start here |
| --- | --- |
| Which weights feed preference training? | [campaign_pref.json](campaign_pref.json) names V5 step 3,970. Match both the path and SHA-256 against the [public runner](../../tools/modal_posttrain_public_eval.py). V10 step 4,260 is the challenger. |
| Why train from V5? | The completed [14-suite public comparison](SFT_PUBLIC_RESULTS.md) favored V5 on strict IFEval and MBPP. See the [public protocol and runner](SFT_PUBLIC_EVAL.md) for reproduction. |
| Did preference training help? | [SimPO v2](PREFERENCE_V2_AUDIT.md#v5-simpo-v2-results) improved ranking but cut correct answers from 41/128 to 19. [SimPO v3](PREFERENCE_V2_AUDIT.md#v5-simpo-v3-results) reached 50/128. Eight of nine net gains came from key-value formatting. Broad Python lost six passes and Python tool use lost ten. |
| What changed between SFT checkpoints? | The revised `capabilities_v2` comparison scored V10 at 14.06% and V5 at 8.85%. Warehouse tools accounted for 17 of the 20 additional primary passes. Neither passed the SFT promotion criteria. The RL primary score averages a different set of tasks. |
| How do I reproduce RL? | [campaign_rl.json](campaign_rl.json) pins V5 SFT and the exclusion data. Start with the [frozen pilot](../../src/aro/POST_TRAINING.md#reproduce-the-frozen-v5-pilot), then follow the [training and development comparison](../../src/aro/POST_TRAINING.md#reproduce-the-v9-training-trial). |
| Did focused supervised practice help? | The [first run](../../src/aro/EXPERIMENT_LEDGER.md#maintenance-sft-and-frozen-pilot-2026-12-29) improved developer tasks but lost 40 net passes on the broader panel. [Adding general practice](../../src/aro/EXPERIMENT_LEDGER.md#maintenance-sft-with-general-practice-2026-12-29) brought the score back to 372/896. Basic Python and preference ranking still regressed. [Replay the training and diagnostics](../../src/aro/POST_TRAINING.md#reproduce-maintenance-sft). |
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
