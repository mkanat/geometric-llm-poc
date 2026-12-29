# Matched development assessment for capabilities_v2

The source snapshot for the worker is `9e6693dd2c10`.
Both checkpoints use the same seed, prompts, hidden verifiers, retention
data and strict FP32 execution. The initial B01 tokenizer replay and
packed training overlap receipts are in `tmp/sft10/narrow/validation-v2.json`.
This is an exploratory comparison. No training, promotion, locked scoring
or public generation suites are part of the assessment.

## Evidence

The private results are on the aro-runs volume under
`posttrain/aro717-cd2-v10-hopper2/evaluations/`. Each single-use attempt
contains its dispatch request, worker settings, checkpoint probe, chat
transcripts, telemetry, report and retention evidence. The local client
also saved these files directly from the completed call. Keep the full
records private. To recover one missing folder, download its contents
with `modal volume get` to the corresponding empty local destination.
The local dispatch.json can be restored from the matching request.json.

## Offline checks

Run these commands from the repository root with the B01 assets and
retention caches in their original locations. No model loading or scoring
is needed.

~~~bash
umask 077
export PYTHONPATH=src:.
D=tmp/sft10/dev2
.venv/bin/python -B "$D/replay.py"
.venv/bin/python -B "$D/diagnose.py"
.venv/bin/python -B "$D/bindings.py"
mkdir -p tmp/sft10/finish/clean-src
git archive 4dffa26f6b3a src | tar -x -C tmp/sft10/finish/clean-src
PYTHONPATH=tmp/sft10/finish/clean-src/src:. .venv/bin/python -B "$D/bridge.py"
.venv/bin/python -B "$D/bridge.py" cap2-v5-d01 cap2-v10-d01
~~~

The first script verifies the complete evidence chain, rechecks chat
answers and computes the original three-cell primary statistic and
10,000 grouped resamples. The next two report descriptive chat measures.
The fourth reconstructs the historical development prompt hashes using
the V9 source export. The last one compares identical inputs and
retention to the archived V5 and V10 runs. The diagnostic scripts
leave the formal grader and scores unchanged.

The paired.py entry point ran once with tag d01. It launches at most
one H100 at a time with no function retries and a 750 second provider
limit per call. The internal deadline is 690 seconds from dispatch.
An isolated verifier may retry a failed sandbox startup twice. Use
cost.py to reconcile the job and its verifier app after teardown.
The verifier application is shared, so only attribute the hourly total
if it matches the scoped job window.
