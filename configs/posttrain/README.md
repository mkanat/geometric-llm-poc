# ARO 717M CD2 post-training

**SFT is complete. V5 remains the configured preference parent.** Neither
checkpoint qualified for public release. The locked comparison has not run.
Update this guide when the selected parent, assessment protocol or decision
changes. Preserve the original run records.

## Which evidence answers the question?

| Question | Start here |
| --- | --- |
| Which weights feed preference training? | [campaign_pref.json](campaign_pref.json) names V5 step 3,970. Match both the path and SHA-256 against the [public runner](../../tools/modal_posttrain_public_eval.py). V10 step 4,260 is the challenger. |
| Why keep V5? | The completed [14-suite public comparison](SFT_PUBLIC_RESULTS.md) favored V5 on strict IFEval and MBPP. See the [public protocol and runner](SFT_PUBLIC_EVAL.md) for reproduction. |
| What improved on development tasks? | The revised `capabilities_v2` comparison scored V10 at 14.06% and V5 at 8.85%. Warehouse tools accounted for 17 of the 20 additional primary passes. Neither passed the promotion criteria. |
| How do I trace the implementation? | Follow the [review walkthrough](../../src/aro/POST_TRAINING.md#9-aro-review-walkthroughs) with the actual run configuration and receipts. |

For development work, check that the checkout contains
`src/aro/data/posttrain_eval_tasks.py` with `PANEL_VERSION = "capabilities_v2"`
and the matching worker. The local reports are `SFT_CAPABILITY_EVAL.md` and
`SFT_CAPABILITY_RESULTS.md` in this directory. If unavailable, record that
gap. The original panel cannot reproduce those results.

## Historical evidence

- **Original development panel.** The 89.32% V5 and 93.23% V10 scores used
  different tasks from the revised panel. The old narrow chat prompts repeated
  one instruction and broad chat could credit invented facts. The revised
  panel uses paired tasks. Preserve old scores for replay and check whether a
  suspected defect affects the revised task or a decision before rescoring.
- **Earlier recipes and audits.** The original SFT plan, versioned V4–V9
  reports, trial limits and reviewer instructions describe specific experiments.
  Preserve paths for reproduction. A CLI default or the largest version number
  alone cannot identify the selected checkpoint.
- **Run chronology.** Entries in the experiment ledger record what was known
  at each stage. Later comparisons supersede statements that evaluation was
  pending. For a new run, verify its own manifest and checkpoint identity.
