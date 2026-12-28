# CD2 V10 one-pass SFT

The frozen recipe starts from cooled CD2 at step 160,000 and uses the B01 corpus, tokenizer and diagnostic panel. It runs strict IEEE FP32 with TF32 and FP8 disabled on four H100s. One optimizer update covers 32 packed L2048 windows and 65,536 forward positions. Each rank accumulates eight one-window microbatches. The loss and gradient divide by the same global assistant-target count. The V5 optimizer recipe uses AdamW, a peak learning rate of 3e-5 and the existing warmup, stable and cooldown schedule. The V9 reference implementation supplies the compiled forward, backward CUDA Graph, optimizer, checkpointing and invariant probes.

A V10 release must use the standard V5 format under a directory named `pt_cd2_v10`. The controller requires exactly one bucket and a multiple of 32 windows. It checks the completion marker, manifest, evaluation exclusion fingerprints, standard packed files, each record's EOD-aligned target count, and the full assistant wire mask. The training plan freezes every file digest and the exact per-update target counts by domain. The schedule consumes the entire release once in published order. No record is eligible twice by its packed record ID. Separate data review controls the correspondence between record IDs and the selected corpus examples.

## Offline preparation

Run from the repository root. The production build path must already exist.

```sh
umask 077
export PYTHONPATH=src:.
export OMP_NUM_THREADS=4
v10_state=tmp/sft10/prod04
v10_build=tmp/sft10/release04/posttrain/data/pt_cd2_v10
v10=(.venv/bin/python -B -m tmp.sft10.train.control --state "$v10_state")
"${v10[@]}" prepare --build "$v10_build" --sft-cap 150 --campaign-cap 160 --external-usd 10
v10_plan_sha=$(sha256sum "$v10_state/plan.json" | cut -d ' ' -f 1)
"${v10[@]}" quote publish --attempt v10-publish01 --plan-sha256 "$v10_plan_sha"
```

`prepare`, `quote`, and `status` without `--live-attempt` are offline. The authorization freezes the caller's spend caps and external allowance. The default 100M–120M scored-token band can be set explicitly with `--min-scored` and `--max-scored` at preparation. The plan records the exact scored count, batch count and lineage. Review that plan and the bound source files before launching.

## Authorized Modal dispatch

Each command launches at most one synchronous ephemeral Modal function call. Publication uploads the frozen data to `aro-runs/posttrain/data/pt_cd2_v10` and checks it on CPU with the cooled parent, tokenizer and probe identities. Calibration starts fresh for four disposable optimizer updates on the exact production schedule. It checks eager versus captured gradients and updates, strict operands, exact consecutive graph execution, trajectory preservation with telemetry, optimizer and RNG reload, memory, and the five `Sim(N)` transforms. Production verifies the first four step logs against that qualification before advancing past them.

```sh
"${v10[@]}" launch publish --attempt v10-publish01 --plan-sha256 "$v10_plan_sha"
"${v10[@]}" launch calibrate --attempt v10-calibrate01 --plan-sha256 "$v10_plan_sha"
"${v10[@]}" quote train --attempt v10-train01 --plan-sha256 "$v10_plan_sha"
"${v10[@]}" launch train --attempt v10-train01 --plan-sha256 "$v10_plan_sha"
```

The training quote uses measured startup, warm update, probe, checkpoint, checkpoint readback and optimizer reload timings. It budgets an additional 45 seconds per resumed segment for cold checkpoint I/O and verification. The estimate uses measured startup on every segment. It prices 120-step checkpoints, the 540-second backup timer, quarter milestones and each segment end.

Every Modal remote call is capped at 1,800 seconds. The controller selects the largest next segment it can admit with shutdown headroom, the caller's caps, and enough time and money for the full remaining epoch. It reserves the current hard timeout and applies 20% headroom to the projected cost of all future segments, including their overhead. It also uses measured host settlement time in the deadline projection. The quote reports the nominal and reserved totals. If needed, `--segment-steps` limits the next segment. Longer plans require fresh attempt IDs and the same `launch train` command until completion. The authorization, reservations, releases and prior settlements are checked against the volume. Keep one active controller and preserve its state directory. The hard finish is 17:28 UTC on December 29, 2026.

The worker commits a private versioned record per attempt, including the optimizer and inference checkpoint pair, per-rank RNG state, schedule cursor, counters, interval logs, diagnostic probes, and the exact FP32 rotation, reflection and translation operand hashes. It retains the previous pair until the next one is durable. The worker periodically saves the latest available step journal after a successful volume commit. A work-in-progress training step may still be lost on preemption.

```sh
"${v10[@]}" status --live-attempt v10-train01
```

## Teardown and recovery

The launcher settles after the app exits. If settlement is interrupted or provider records have not appeared, run it again for the same attempt. It verifies an empty Modal container list, archives the provider lifecycle, logs and itemized billing, and charges the greater of itemized billing and a conservative elapsed-time bound. The latter uses the complete app lifecycle, extra replacement allocation time when recorded, and timestamp and dispatch margins. Unsettled reservations retain their full liability. Provider-reported dollars and the conservative charge are both retained.

```sh
"${v10[@]}" settle --attempt v10-train01
"${v10[@]}" status
"${v10[@]}" quote train --attempt v10-train02 --plan-sha256 "$v10_plan_sha"
"${v10[@]}" launch train --attempt v10-train02 --plan-sha256 "$v10_plan_sha"
```

The next production dispatch automatically selects the highest eligible settled boundary. It starts under a fresh attempt ID with the same global schedule and validates the immutable sidecar and milestone, lineage, exact packed-prefix counters and observed discarded updates. Normal settlement with matching returned and durable worker receipts verifies the listed file sizes and uses the worker's full checkpoint hashes. Settlement after an interrupted response streams and hashes both files. Each resumed worker independently verifies both before loading. Observed replay checks carry across additional partial interruptions. The optimizer loader verifies the resume digest before loading from the same open file. Updates beyond the previous durable cursor count as spent work. A valid final checkpoint can be recovered even if the Modal function died before returning its result.

The completed production attempt writes `posttrain/aro717-cd2-v10/attempts/<attempt>/completion.json` on `aro-runs`. It identifies the final inference file and digest, optimizer resume file and digest, exact final step and score counts, and training ancestry. The local settlement reports the completion file digest for the separate development evaluation.

## Offline checks

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp tmp/sft10/train/test-output tmp/sft10/train/test_v10_controls.py \
  tmp/sft10/train/test_settle_v10.py tmp/sft10/eval/test_v10_dev.py
```

The fixture tests cover V5 wire and record accounting, the provider charge bound and exact cap, a 4,260-step capped schedule, immutable milestone recovery, lost final responses, replay drift, actual transform hashes, and the Modal source allowlist. They operate on inert local fixture bytes.
