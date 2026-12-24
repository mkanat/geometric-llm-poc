# CD2 Base to 717M SFT v4

Run a single 67,108,864 scored-token pass from `aro717_v5_c8_cd2_21b_ext/step_160000.pt`. Use this as a testable baseline. The two historical chains change data, exposure, LR and restarts together. They cannot establish an optimum.

## Findings and fixes in priority order

1. **Restore exposure.** The three build receipts in `/tmp/sft_audit` show 2,999 + 713 updates versus 1,385. The earlier chain got about 2.5 times the scored tokens, including roughly 31.9M vs 11.8M chat and 26.0M vs 10.1M code. Both public comparisons include SimPO. The four strict/pass@1 changes were −1.11 points on IFEval, −15 correct on GSM8K, −3 on HumanEval and −3 on MBPP. Exposure is the strongest shared explanation. The small code deltas and longer MBPP outputs (80 to 113 tokens) do not identify a causal mechanism. Lower v3 training loss on easier, repeated tasks and slightly better raw BPB give no evidence of superior instruction following.
2. **Separate visible math work from termination.** The v3 public report has 312 extraction failures and 128 non-stops out of 1,319. At least 184 stopped generations failed extraction. Even perfect recovery of those extractions would not imply correct arithmetic. The scorer searches any number in parsed visible content, including intermediate results. It cannot see digits in think blocks. A premature end inside a block can count as a raw stop and yield empty content. Missing boxes alone do not explain this. No saved prediction breakdown establishes the exact causes. The v3 math budget bought roughly 45k local examples versus 8,072 OpenMath rows. Both local generators always hid the work, even for ordinary prompts. This is a plausible format bias. In `src/aro/data/posttrain_tasks.py`, `make_math` now hides work only on explicit request and `make_word_problem` shows steps followed by one box. In `src/aro/train/posttrain_public_eval.py`, `evaluate_posttrain_public_suite` now splits failures by raw stop and parsed outcome. Keep the historical scorer and 512-token public limit unchanged.
3. **Correct evaluation context.** In `src/aro/train/posttrain_worker.py`, `build_eval_panel_and_tasks` now prepends EOD to all nine domains including both preference branches, matching packed training, RL and public prompts. `eval_baseline_cache_index_relpath` in `posttrain_config.py` versions this change. Rerun parent and candidate together. This dev-only defect cannot explain public regressions.
4. **Train the missing operations.** Reconstructing seed 42 from `v3_sft2_eval.json` shows 0/8 dash-to-star revisions, 6/9 star headers and 15/15 other broad chat items. Training taught dash headers and dash-to-numbered revisions. `make_compositional_chat` now varies header markers and teaches marker-to-marker edits while reserving the exact dev edit. The pilot's all-one group fraction and greedy dev pass rate are different metrics.
5. **Distinguish computation from formatting.** All 32 v3 SFT cases stopped in each of math, grounding, warehouse and broad code. Math got 0/11 products, 0/11 fractions and 1/10 linear equations. Dev uses C3, the pilot uses C1/C2. In `tools/modal_build_posttrain.py`, `_build_local_allocated_rows` now cycles think requests across entire 12-cell runs so each difficulty/level sees both modes. `make_math` samples reducibility independently of seed parity, previously fixed per difficulty for L2. Deduplication still changes realized proportions. Packing shuffles the mixture, so this is not a sequential curriculum.
6. **Grounding and warehouse depend on arithmetic.** Eight of nine grounding successes were abstentions. Only 1/24 numeric cases passed. Answer checking precedes evidence matching, so citation quality remains unknown on failures. The builder now rotates easy examples across variants, targeting one third instead of about half. Dev requires up to 19 units times a three- or four-digit cost. All 30 warehouse failures reached valid JSON after the required transitions but mismatched at least one field. The records cannot isolate total, budget flag or warehouse. `make_tool_world_reference_conversation` labels shipping and handling separately before summing, keeping JSON clean. The pilot samples easier worlds.
7. **Increase Python coverage.** The old four-family score is incomparable to 18 families. v3 had just 134k local code tokens, shared with basic code. Fifteen failures were wrong case outputs. All three memory errors were on compress_runs and both unary-minus errors on top_k_words. There is no evidence for raising sandbox limits. Greedy success came from only three function names. Sampling at T=1 compounds errors across long programs. 0/224 provides no positive group signal. The current worker cycle uses basic code and omits broad code. Keep broad code out of RL until separately tested.
8. **Keep the working trainer.** Reviewed `chat_format.py` rendering and strict parsing, `posttrain_sources.py` math and code adapters, `posttrain_data.py` packing and shifted masks, `posttrain_runner.py` global token normalization, clipping and WSD, and worker scheduling. No demonstrated loss, mask, resume or LR defect. Assistant actions include control tokens and IM_END, excluding headers, user/tool observations, EOD and padding. OpenMath checks terminal answer agreement, not derivation correctness. OpenCodeInstruct relies on supplied test status. Concise conversion can strip docstrings without rerunning upstream tests. Inspect realized shares because source exhaustion and local code caps redistribute tokens.

## Exact build configuration

```json
{
  "sft_scored_tokens": 67108864,
  "pref_pairs": 0,
  "max_seq_len": 2048,
  "include_long_buckets": false,
  "batch_positions": 65536,
  "world_size": 4,
  "local_seed_offset": 0,
  "tokenizer_relpath": "scaling_v5/sota_v5_21b/b01/tokenizer.json",
  "firewall_relpath": "scaling_v5/sota_v5_21b/b01/firewall_bin",
  "share_tolerance": 0.02,
  "max_local_scored_share": 0.08,
  "max_local_record_share": 0.24,
  "max_local_code_examples": 8000,
  "opencodeinstruct_concise_share": 0.5,
  "min_concise_python_share": 0.35,
  "min_closed_tool_loop_share": 0.75,
  "min_local_pref_share": 0.2,
  "domain_shares": {
    "chat": 0.38,
    "code": 0.31,
    "reasoning": 0.09,
    "math": 0.14,
    "tools": 0.04,
    "grounded": 0.04
  },
  "hf_source_shares": {
    "chat": {
      "smoltalk2_everyday": 0.003,
      "smoltalk2_rewrite": 0.021,
      "smoltalk2_summarize": 0.019,
      "smoltalk2_systemchats_nothink": 0.034,
      "smoltalk_constraints": 0.058,
      "smoltalk2_persona_if": 0.098,
      "smoltalk2_magpie": 0.138
    },
    "code": {
      "magicoder_oss": 0.08,
      "codefeedback": 0.037,
      "opencodeinstruct": 0.185
    },
    "reasoning": {
      "openthoughts3": 0.0,
      "smoltalk2_multiturn_think": 0.025,
      "smoltalk2_system_think": 0.065
    },
    "math": {
      "openmathinstruct2": 0.128
    },
    "tools": {
      "smoltalk2_smolagents": 0.0003,
      "smoltalk2_hermes": 0.0077,
      "synth_apigen": 0.001
    },
    "grounded": {
      "smoltalk2_table_gpt": 0.012,
      "hotpotqa": 0.018
    }
  },
  "magicoder_python_share": 0.015,
  "magicoder_non_python_share": 0.065,
  "local_shares": {
    "chat": 0.009,
    "code": 0.008,
    "math": 0.012,
    "tools": 0.031,
    "grounded": 0.01
  },
  "local_python_tool_share": 0.01
}
```

All source weights are fractions of global scored tokens. Python subshares are included in their parents.

| Allocation | Rationale |
|---|---|
| Chat 38% | Restore the older share. Everyday, rewrite, summarize, system, constraints and persona approximate the sft03 realized volumes with room below observed exhaustion. Magpie fills the remainder after 0.9% local formatting. |
| Code 31% | Retain 1.5% Magicoder Python. Keep non-Python Magicoder below its observed 5.05M ceiling and CodeFeedback near v3 share. Shift the difference to tested Python. Target 50% concise versus 41% realized previously, with a 35% floor for feasible conversions. 0.8% local gives about 537k tokens. The 8,000 cap allows an average as low as 67 tokens. Every fourth attempt is basic. |
| Math 14% | Keep total math, give 12.8% to varied OpenMath and 1.2% to local practice, split 0.72% arithmetic and 0.48% word problems by the builder. |
| Reasoning 9% | Retain 2.5% multiturn and 6.5% system traces. OpenThoughts is explicitly zero because the 2K builder redirects it anyway. |
| Tools 4% | 2.1% warehouse and 1% Python tool retain more absolute tokens than v3. Smolagents and Hermes fit observed supply. Limit call-only APIGen to 0.1%, targeting 97.5% closed with the existing 75% floor. |
| Grounding 4% | TableGPT and Hotpot stay below sft03 observed volumes. 1% local is near v3 absolute volume with more hard examples. |
| Limits | Target 7% local, cap at 8% and 24% of records versus v3's 31.3% records. Keep ±2 points for domain validation. No preference build. The 20% local preference floor is inactive. Keep seed 42, offset 0, existing tokenizer and firewall. |

## Execution and monitoring

Use the same build and run name for calibration and training. Standalone SFT skips automatic calibration. The conservative default reserves $68.72 even at the nominal 2,048 steps, exceeding the existing $40 phase cap. The calibration probe is admitted and runs on a model copy. A simulated 2,999-step plan at 22,247 positions/s/GPU reserves $13.57 for SFT. Actual admission depends on the new measured rate.

```bash
modal run tools/modal_build_posttrain.py
modal run tools/modal_posttrain.py --stage calibrate
modal run tools/modal_posttrain.py --dry-run
modal run tools/modal_posttrain.py
```

Use four H100s, 32 windows of 2,048 per update, FP8 off, AdamW (0.9, 0.95), decay 0.01 on decay group, clip 1.0, all four LR scales 1.0. Keep steps null. At historical densities 0.342–0.370 expect roughly 2,770–3,000 updates. Linear warmup for round(0.03 N) steps to 3e-5, hold, then linear decay over round(0.10 N) to 3e-6. At N=2,999 this is 90 warmup and 300 cooldown steps. Budget about $10.86 or 34 minutes at v3 token throughput, plus build, calibration, evaluation and startup. Check the actual scheduled prefix before launch.

These are proposed operator thresholds. The runner automatically halts on nonfinite updates. Segment evaluations are separate checks and the orchestrator normally continues automatically.

- Stop on any nonfinite value or skipped update. Investigate grad norm above 0.6. Halt at 1.0 or three values above 0.6 in 20 steps. Historical maxima were 0.310 and 0.504.
- Use trailing 50-step mean masked NLL. Halt above 1.30 at step 50, 1.15 at 256, 1.08 at 512 or 1.05 at 1,024. Halt on two consecutive nonoverlapping 50-step means more than 0.10 above the prior best after warmup. The sft03 reference was 1.092, 0.994, 0.947 and 0.925 at these steps. A lower loss alone is not a promotion criterion.
- At each 512-step segment check cumulative consumed positions equal step × 65,536 and scored tokens match the manifest prefix. Check checkpoint reload and LR continuity. At 1,024 and 2,048 evaluate the same 32-case dev panel and a fixed 256-item held-out numeric probe with greedy decoding. Stop if two checkpoints have chat below 24/32, basic code below 16/32, numeric stop rate below 70%, or numeric extraction failure above 20%. Keep the full public tests for final comparison.
- Before RL require the configured promotion checks, at least 8/32 broad code, 24/32 broad chat, 3/32 math, 3/24 answerable grounding, 3/32 warehouse and at least 25% mixed groups overall in a fresh frozen pilot. Require ≥10% mixed groups per weak stratum before allocating it RL updates. For broad code use a separate 56-group probe at the intended temperature. Treat these as selection criteria, not predicted outcomes. Report the four full public suites on SFT alone before adding preference or RL.
