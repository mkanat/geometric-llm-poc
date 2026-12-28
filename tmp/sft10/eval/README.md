# CD2 SFT v10 matched development assessment

The assessment scores the committed V10 inference checkpoint once on the
1,152-case V9 development panel `5bd79cb2faf217884114c0a4ac8adc9a872afe9c80be285405d0c308cc2ddeac`.
It uses the qualified strict FP32 V9 worker, one 80 GB H100, compiled CUDA graph
decoding, the B01 numerical probe, and the existing isolated Modal verifiers.
The frozen cooled CD2, V4, V5 and V9 controls come from the settled V9
development assessment. Their reports, probes and retention receipts must
match before the candidate is loaded.

The primary score equally weights math, answerable grounding and tools.
The comparison uses 10,000 paired group resamples with seed 42. Results
include case counts, domain and tool-chain verdicts, exact raw BPB, the
development retention suite, and the duplicate-bullet diagnostic. The V9-style
development gates are scored against cooled CD2 and V4, and the paired
comparison also reports differences against V5 and V9. The result applies only
to development.

## Offline control replay

Use the archived V9 evaluation runtime from the repository root. Rebuild it
from the local recovery ref if the clean export is missing.

```bash
umask 077
mkdir -p tmp/sft10/finish/clean-src
git archive 9457a751 src/aro | tar -x -C tmp/sft10/finish/clean-src
```

```bash
umask 077
PYTHONPATH=tmp/sft10/finish/clean-src/src:. .venv/bin/python tmp/sft10/eval/v10_dev.py controls
```

The command rebuilds the exact panel and verifies the four archived controls
without loading a model. The default paths point to the V9 archive and B01
assets in this workspace. Use `--help` for explicit archive and input paths.

## Dispatch

Use a fresh evaluation attempt ID. Supply the final V10 inference digest and
the file SHA-256 of the durable training `completion.json`. The assessment
checks those values against the training boundary, milestone telemetry and
inference checkpoint.

```bash
umask 077
PYTHONPATH=tmp/sft10/finish/clean-src/src:. .venv/bin/modal run tmp/sft10/eval/v10_dev.py::evaluate \
  --timeout-seconds 800 \
  --eval-attempt "${V10_EVAL_ATTEMPT}" \
  --training-attempt "${V10_TRAINING_ATTEMPT}" \
  --checkpoint-sha256 "${V10_INFER_SHA256}" \
  --training-receipt-sha256 "${V10_TRAIN_COMPLETION_SHA256}"
```

Allow 800 seconds from dispatch and a 900-second container limit. The
previous job took 1,262 seconds for four models. Scoring the V9 and V5
checkpoints individually took 284 and 281 seconds respectively. This run
scores V10 once and verifies all four archived controls. Verifier sandboxes have a 30-second lifetime.
Check provider teardown and the bill before settling the attempt. The worker
reports estimated sandbox usage in its completion receipt.

The local request and returned summary go under
`tmp/sft10/eval/dispatches/<eval-attempt>/`. The volume artifacts go under
`aro-runs:posttrain/aro717-cd2-v10-hopper2/evaluations/<eval-attempt>/`. Completed
reports, telemetry, transcripts and training lineage are committed separately
from the final completion receipt. A claimed attempt ID cannot be reused.

## Verify the completed assessment

Download the full evaluation attempt directory. Pass the corresponding local
dispatch request to replay the report, qualification probes, retention cells,
paired comparison and chat diagnostic.

```bash
umask 077
PYTHONPATH=tmp/sft10/finish/clean-src/src:. .venv/bin/python tmp/sft10/eval/v10_dev.py verify \
  --attempt-dir "${V10_EVAL_DOWNLOAD}" \
  --dispatch-request "tmp/sft10/eval/dispatches/${V10_EVAL_ATTEMPT}/request.json"
```

If the local client did not receive a result, keep its dispatch request and
inspect the same volume attempt. Accept it only after its committed
`completion.json` and the full replay verify. An incomplete attempt preserves
its claim, available telemetry and any failure receipt for diagnosis. A
permitted retry uses a fresh evaluation ID.
