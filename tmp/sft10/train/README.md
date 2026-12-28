# CD2 V10 one-pass SFT

The unchanged schedule starts from cooled CD2 at step 160,000 with the B01 tokenizer and diagnostic panel. The stopped run committed 3,120 updates before the user authorized the optimized continuation. Preserve the original optimizer, counters and cursor. One update covers 32 packed 2,048-token windows. Use one eight-row microbatch per H100 with the compiled Hopper backbone, selective BF16, fused kernels, FP32 masters, readout v2, TF32 off and FP8 off. Divide by the global number of assistant targets. Keep AdamW and the original warmup, stable and cooldown schedule through 4,260. Reference probes remain in strict FP32.

A V10 release must use the standard V5 format under a directory named `pt_cd2_v10`. The controller requires exactly one bucket and a multiple of 32 windows. It checks the completion marker, manifest, evaluation exclusion fingerprints, standard packed files, each record's EOD-aligned target count, and the full assistant wire mask. The training plan freezes every file digest and the exact per-update target counts by domain. The schedule consumes the entire release once in published order. No record is eligible twice by its packed record ID. Separate data review controls the correspondence between record IDs and the selected corpus examples.

## Reproduce the checks

Run these offline commands from the repository root with the private release and local evidence in place.

```bash
umask 077
export PYTHONPATH=src:.
export OMP_NUM_THREADS=4
v10_state=tmp/sft10/fast02
v10=(.venv/bin/python -B -m tmp.sft10.train.control --state "$v10_state")
"${v10[@]}" status
.venv/bin/python -B -m tmp.sft10.finish.audit
```

The original training state is `tmp/sft10/prod04`. The rejected first pilot is preserved separately in `tmp/sft10/fast01`. The final plan embeds the corrected single-H100 replay from `tmp/sft10/fastfix/replay04-result.json`. The controller checks the pilot digest, run identity, fused launches, repeated gradients, exact optimizer reload, serialized full batches and speed. Initial production starts at step 3,120 with the original 4,260-step schedule. Before update 3,125, the worker checks the same four actual batches on four GPUs and requires at least 25,000 warm positions/s per rank. Pilot state is disposable.

The quote uses the slower of the measured replay and V5 calibration, with an allowance for communication and logging. It prices startup, probes, 600-step checkpoints, the 540-second backup timer, quarter milestones, the final save and readback. The provider limit is 1,800 seconds per app. The controller reserves the next call and checks all projected work with 20% headroom. Keep the transition experiments under $2 across both plans and the remaining training under $8. The continuation plan also limits local publication to a CPU verification of the existing release.

The worker commits a private versioned record per attempt, including the optimizer and inference checkpoint pair, per-rank RNG state, schedule cursor, counters, interval logs, diagnostic probes, and the exact FP32 rotation, reflection and translation operand hashes. It retains the previous pair until the next one is durable. The worker periodically saves the latest available step journal after a successful volume commit. A work-in-progress training step may still be lost on preemption.

```sh
"${v10[@]}" status --live-attempt v10-fasttrain01
```

## Teardown and recovery

The launcher settles after the app exits. If settlement is interrupted or provider records have not appeared, run it again for the same attempt. It verifies an empty Modal container list, archives the provider lifecycle, logs and itemized billing, and charges the greater of itemized billing and a conservative elapsed-time bound. The latter uses the complete app lifecycle, extra replacement allocation time when recorded, and timestamp and dispatch margins. Unsettled reservations retain their full liability. Provider-reported dollars and the conservative charge are both retained.

```sh
"${v10[@]}" settle --attempt v10-fasttrain01
"${v10[@]}" status
```

The next production dispatch automatically selects the highest eligible settled boundary. It starts under a fresh attempt ID with the same global schedule and validates the immutable sidecar and milestone, lineage, exact packed-prefix counters and observed discarded updates. Normal settlement with matching returned and durable worker receipts verifies the listed file sizes and uses the worker's full checkpoint hashes. Settlement after an interrupted response streams and hashes both files. Each resumed worker independently verifies both before loading. Observed replay checks carry across additional partial interruptions. The optimizer loader verifies the resume digest before loading from the same open file. Updates beyond the previous durable cursor count as spent work. A valid final checkpoint can be recovered even if the Modal function died before returning its result.

The completed production attempt writes `posttrain/aro717-cd2-v10-hopper2/attempts/<attempt>/completion.json` on `aro-runs`. It identifies the final inference file and digest, optimizer resume file and digest, exact final step and score counts, and training ancestry. The local settlement reports the completion file digest for the separate development evaluation.

## Offline checks

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -p no:cacheprovider tmp/sft10/train
PYTHONPATH=tmp/sft10/finish/clean-src/src:. OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -o pythonpath=tmp/sft10/finish/clean-src/src tmp/sft10/eval
```

The fixture tests cover V5 wire and record accounting, the provider charge bound and exact cap, a 4,260-step capped schedule, immutable milestone recovery, lost final responses, replay drift, actual transform hashes, and the Modal source allowlist. The fixed-pilot test reads only the recorded results. No test dispatches a remote function.
