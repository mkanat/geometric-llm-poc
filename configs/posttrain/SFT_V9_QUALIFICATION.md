# CD2 SFT qualification

The [SFT plan](SFT_PLAN.md) requires numerical, data and recovery checks
before accepting a training run. The results below cover the exact controls
specified in each section. Keep v5 as incumbent until selection and
confirmation finish.

## Development probe and arithmetic

The fixed probe uses B01 development tokens at offset 262,272, after the
128 ordinary retention windows. There are 193 tokens within one document,
with 192 targets spanning 869 bytes. The short prefix has 32 targets.
Frequency buckets use the 512 most frequent tokens with positive byte
lengths in the development split, breaking ties by token ID. The probe
identity is `d362257faa925b354d071d34f9c9e9d344c52f95b95c863320557dc4af333ff0`.
This is a diagnostic slice. It carries no weight in promotion.

The cooled 717M CD2 parent on CPU exceeded the strict FP32 limit of 0.0001
in the original readout. Its maximum absolute probability change across
five seed-1234 transforms was 0.00016797. Rotation matrix defect was
0.000000596. The translation was 8.899 times the vocabulary RMS scale.
The same translated input evaluated in FP64 changed probabilities by
1.18e-13. Rounding the translated input to FP32 before FP64 evaluation
raised the change to 1.34e-6. Widening the QR decomposition alone failed
to fix the full transformation suite.

For a centered predicted point $p$ and vocabulary point $e_i$, every
normalized distance contains the same term $\|p\|^2 / D^2$.
It cancels identically when subtracting the smallest distance. The
computed distances on this prefix were 190–1,661 while the remaining
terms spanned roughly −5.24 to 5.22. Adding the common offset before
rounding loses bits that matter to small differences. Readout version
2 cancels that offset algebraically before rounding. Signed scores
stay unclamped until the minimum is subtracted. All trainable tensors,
geometry, loss and precision requirements are unchanged. Checkpoints
without a version field retain version 1. Use version 2 for all matched
comparisons in this campaign and distinguish historical scores.

| CPU control on the fixed panel | CD2 | v4 | v5 |
|---|---:|---:|---:|
| Version 1 maximum probability difference from FP64, 192 positions | 2.099e-4 | 1.354e-4 | 2.001e-4 |
| Version 2 maximum probability difference from FP64, 192 positions | 3.481e-6 | 3.601e-6 | 3.211e-6 |
| Version 2 five-transform maximum, 32 positions | 7.033e-6 | 3.695e-6 | 4.366e-6 |
| Maximum incremental vs full prediction difference, last 20 positions | 2.295e-6 | 3.695e-6 | 3.606e-6 |
| Incremental top-choice changes in those positions | 0 | 0 | 0 |

The final layer displacement warning is present on the original CD2
parent, with a mean displacement of 7.16 vocabulary scales over the
192-position probe. Preserve this reference and the paired final-layer
ablation for later comparisons. No candidate output informed the slice.
CPU measurements do not establish compiled H100 parity or throughput.

Private reports are under `tmp/sft9/qualification`. Preserve `d2` for
the failed check, `ablate1` for controlled reproductions, `d3` for the
repaired check and `parity1/{cd2,v4,v5}` for full CPU readback. Use the
v4 checkpoint at step 2,791 with digest prefix `9232c813`. The older
local `sft04` file belongs to a different run. The automated
controls cover geometry, mass and denominator accounting, uncapped PPL,
matched FP64, failure persistence, gradient equivalence on a tiny model,
selected vs dense scoring, serialization and incremental decoding.

## Matched retention inputs

Use the pinned B01 tokenizer and byte table on both sides of every
comparison. The first 128 nonoverlapping windows contain 2,049 tokens
each. Score the final 2,048 of each window. Select the first 2,049 tokens
of long document IDs 0–31 for development and 32–95 for confirmation.
Use the same final 32 targets at both input lengths, 1,024 and 2,048.
For the corruption control replace the oldest half of each input with
the same positions of the next document, wrapping within the split.

| Panel | Dev targets | Dev bytes | Locked targets | Locked bytes |
|---|---:|---:|---:|---:|
| Raw | 262,144 | 1,187,048 | 262,144 | 1,192,151 |
| Long, per condition | 1,024 | 5,040 | 2,048 | 9,245 |
| LAMBADA | 160 | 863 | 6,865 | 34,423 |
| WikiText-103, per length | 1,856 | 8,022 | 1,856 | 8,022 |

The development public comparison uses the first 128 examples per
suite, or the full suite when shorter. All nine suites are required.
WikiText-103 has 58 eligible documents from 64, with the same targets
after prefixes of 128, 256, 512 and 1,024 tokens. The macro averages
eight accuracy scores. WikiText-103 BPB is reported separately.

The offline check reproduced these counts using the actual assets. A
round trip of artificial NLLs through the worker serializer tested the
accounting on both splits. No locked predictions were generated.
The [retention verifier](../../src/aro/train/posttrain_retention.py)
checks all source hashes, document indices, tokens, target masks and
byte counts before cache lookup. Retain both content-addressed manifests
in `posttrain/eval_cache/retention` with each stage report. Replay the
per-document sums before accepting cached or external reports. The
development promotion gate rejects either missing raw BPB or missing
public macro for the child or parent. Synthetic raw windows require
explicit fixture mode.

## Public confirmation protocol

Use v5 as the named baseline. The [four-suite gate](../../src/aro/train/posttrain_public_eval.py)
requires a separate, verified baseline checkpoint and report. Compare
512-token greedy generations with the same batch size, strict FP32,
readout version 2, exact B01 tokenizer, ordered tasks, scorer and qualified
sandbox. Preserve the token IDs and archive digest. Execute each runnable
program twice in fresh disposable sandboxes. Hold on disagreement or
infrastructure failure. An absent baseline cannot establish improvement.
The baseline itself need not clear the absolute candidate thresholds.

The four pinned suites contain 541 IFEval, 1,319 GSM8K, 164 HumanEval
and 500 MBPP examples. Offline controls reject mismatched baselines,
unverified checkpoints, truncated tasks, changed
decoding and inconsistent repeats. This check does not give v5 or the
candidate a new public score.

## Evidence and dispatch

First follow the [CD2 corpus review procedure](SFT_V9_REVIEW.md). Approval
covers the exact release, its independent replay, the reviewer controls and
the two separate audits. Preview 3 is ineligible. The [private trial](SFT_V9_TRIAL.md)
has its own decision rule and [schedule](SFT_V9_TRIAL_RESULTS.md). The inference
and optimizer trials below require a fresh independent sign-off on a repaired release.

The [CD2 controller](../../tools/modal_cd2_sft.py) uses the single
`aro717-cd2-v9` ledger for publication, both calibrations and every attempt
at training or evaluation. Six CPU attempts through the first reference
checks account for $0.664350 using conservative elapsed-time estimates.
All six had an empty container list after exit. Subsequent checks through
the [generated program replay](SFT_V9_DIAGNOSIS.md#generated-examples)
bring total campaign CPU accounting to $1.384169. These figures exclude
local CPU work. Reviewer qualification stopped before any GPU trial.

Each dispatch has a unique attempt ID. The controller reopens the full
release, verifies the replayed schedule, checks the reviewer and code
hashes and reserves the worker timeout. A separate process verifies
teardown and reconciles durable output with the request and response.
The local fixtures distinguish a failed upload before dispatch from a
lost worker response. The former preserves the ID at zero compute cost.
The latter retains the entire authorized amount until reconciled.

1. Publish the exact approved artifacts and verify the three checkpoint
   hashes, B01 tokenizer, public suites and admission evidence on CPU.
2. Measure inference on development inputs with the same strict numerical
   policy used for comparison. Price both sides of every remaining test
   before admitting an optimizer trial. Include CD2, v4, v5 and the candidate
   on dev, and CD2, v4 and the candidate on locked. Include full generation
   budgets, ranking, intervention cases and independent sandbox calls.
3. Qualify four updates on the actual schedule with four H100s. Verify
   action probabilities, gradients, parameter changes, replay, telemetry
   and reload. Keep all trial weights separate from production.
4. Use both measured receipts to quote the full schedule and every
   remaining assessment with 20% headroom. Reserve within each phase and
   within $60 overall. Preserve $40 for subsequent preference and RL work.
5. Start production from the cooled CD2 parent. Accept a restart only at
   a verified production checkpoint with a matching settled request.
   For a lost final response, verify the checkpoint pair, pointer, sidecar,
   telemetry, snapshot and probes before recovering the result. Preserve
   unresolved attempts. Select on development and transfer evidence before
   confirmation. After both paid public runs, use
   `tools/modal_cd2_sft.py public-gate ROOT BUILD` to evaluate the archived
   evidence locally.

The local controller tests exercise this sequence with artificial
receipts and injected failures. CUDA qualification and measured rates
remain outstanding.

## Memory check before calibration

For one strict FP32 microbatch of 2,048 positions, the model has
2.674 GiB of parameters. A shape-only pass counted 17.75 GiB of
distinct additional storage saved for backward with activation
checkpointing and 42.11 GiB with it disabled. Keep checkpointing
enabled and finish the direct gradient comparison before allocating
the CUDA graph pool. This estimate uses PyTorch meta tensors. It
cannot establish the peak GPU allocation, workspace, communication
buffers, optimizer state or viability of graph capture. Check actual
peak allocated and reserved memory in calibration.
