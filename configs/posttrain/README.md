# ARO 717M CD2 post-training

**SFT is complete. V5 remains the configured preference parent.** Neither
checkpoint qualified for public release. The locked comparison has not run.
Update this guide when the selected parent, assessment protocol or decision
changes. Preserve the original run records.

The [active SimPO recipe](campaign_pref.json) is one corrective trial after [v2 failed](PREFERENCE_V2_AUDIT.md#v5-simpo-v2-results). It starts from V5 again. The training builder balances which answer contains a line break, and the peak learning rate drops from 3 × 10⁻⁶ to 5 × 10⁻⁷. The dev panel, objective, schedule and [selection rule](PREFERENCE_V2_AUDIT.md#v5-decision-rule-fixed-before-training-on-29-december) stay fixed. Compare steps 32 and 64 to the same V5 baseline and take only an eligible winner to the public benchmarks. If neither qualifies, retain V5 and end this experiment. No locked scoring or RL.

## Which evidence answers the question?

| Question | Start here |
| --- | --- |
| Which weights feed preference training? | [campaign_pref.json](campaign_pref.json) names V5 step 3,970. Match both the path and SHA-256 against the [public runner](../../tools/modal_posttrain_public_eval.py). V10 step 4,260 is the challenger. |
| Why keep V5? | The completed [14-suite public comparison](SFT_PUBLIC_RESULTS.md) favored V5 on strict IFEval and MBPP. See the [public protocol and runner](SFT_PUBLIC_EVAL.md) for reproduction. |
| Did preference training help? | [V5 SimPO v2](PREFERENCE_V2_AUDIT.md#v5-simpo-v2-results) improved ranking while correct answers fell from 41/128 to 33 at step 32 and 19 at step 64. Both checkpoints failed the development criteria. |
| What improved on development tasks? | The revised `capabilities_v2` comparison scored V10 at 14.06% and V5 at 8.85%. Warehouse tools accounted for 17 of the 20 additional primary passes. Neither passed the promotion criteria. |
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
