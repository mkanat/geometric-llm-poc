# Reconstructing the CD2 SFT v9 candidate

**Preview 3 is on hold.** This snapshot reproduces the input to the audit,
including the 137 rows subsequently withheld. It cannot authorize
a training job. Use the matching Git revision for the adapters and generators.

## Recovery from a clean checkout

Run from the repository root. Use a private destination. This command fetches
only missing files at the pinned Hugging Face dataset revisions. The 50
upstream files total 7,454,965,748 bytes. Keep a private mirror if continued
access to those revisions matters. Keep source terms and attribution with
any recovered data. The manifest records the original source notes.

```sh
umask 077
PYTHONPATH="$PWD/src:$PWD" uv run --no-project --python 3.15.0rc3 \
  --with numpy==2.5.5 --with tokenizers==0.23.3 \
  --with pyarrow==27.0.0 --with huggingface-hub==2.8.0 \
  python -B -m tools.recover_sft --fetch \
  --mirror tmp/sft-mirror --out tmp/sft-recovered
```

Omit `--fetch` for a local mirror. Each file goes under
`<mirror>/<repo>/<revision>/<path>` using the exact names in `manifest.json`.
Use `uv run --offline` if the interpreter and dependencies are cached.
Use `--inputs-only` for the 13 curated JSONL streams and `data.json` alone.
The output directory must be new. No Modal credentials, review queues, worker
logs, prior builds, original cache filenames or dataset scripts are needed.

The default command also restores B01 `tokenizer.json` and the exact
`train.jsonl` preview. It verifies each input's size and SHA-256, all
122,475 selected rows in their source order via file digests, the 177,418
rendered rows in order, the scored count per record and all 16,814,611
scored positions. For each record the wire digest covers little-endian uint16
body token IDs followed by the corresponding mask bytes. The manifest hashes
the concatenation of the binary per-record digests. A changed digest stops
publication. Treat code and tests in the recovered data as untrusted. This
command never executes them.

## What survives loss of the working files

All ledgers are gzip-compressed ASCII TSV without headers. Indices are
zero-based unless stated otherwise. The ballots keep pass (`p`), fail (`f`),
uncertain (`u`) and absent (`-`) separately.

| File | Columns, in order |
| --- | --- |
| `screen.tsv.gz` | Source, shard index, row offset, four ballots (first, second, independent dispute review, spot check), disposition, input slot or -1, one-based test addition or 0 |
| `order.tsv.gz` | Source, input slot or generator seed, domain, row ID, scored tokens, import transformation or generator, draw index |
| `reserve.tsv.gz` | Source, shard index, offset, prompt hash, family hash, scored tokens |
| `audit.tsv.gz` | Candidate, stage, one-based record number, sample type, source, four ballots (first, second, independent dispute review, ruling), final label, category, hold reason, wire hash, prompt hash |
| `holds.tsv.gz` | Candidate, stage, exclusion type, SHA-256 digest |

The 161,109 screening decisions include rejected rows. An accepted slot
cannot contain an adverse vote. The 10,366 future reservations use the
training shard list followed by `reserve_only_shards`. The extra shard belongs
to a retired source and is unnecessary for training-input recovery.
The manifest separately identifies 31 OASST1 rows assigned to the future
partition before screening. All these coordinates remain outside the inputs.
The audit ledger preserves completed preview samples, targeted cases and
additional holds. The manifest records the separate estimates, sampling
limits, strata and uncertainty intervals. Recovery checks that each hold
retains both the original prompt digest and the exact wire digest. A single
adverse ballot keeps the example on hold even after a favorable ruling.
The exclusion ledger also identifies affected families, answers, program
bodies and individual conversation units. A shared short phrase alone does
not establish a defect in an unrelated example.

The snapshot omits imported conversations, private free-text notes, raw
sandbox receipts, external firewall and evaluation assets, and model weights.
The original upstream bytes or an equivalent mirror are indispensable.
A full run still requires separate isolation checks, an independent builder
replay, evaluation controls, a packed schedule audit and release review.
Whenever the candidate changes, retain the old snapshot under its Git
revision and freeze the new identities, holds, order and digests together.
Never apply an old approval to a changed example.
