# Reconstructing the CD2 SFT v9 candidate

**Preview 3 is on hold.** This snapshot reproduces the input to the audit,
including the 137 rows withheld in that audit and the 350 additional
[diagnostic holds](../SFT_V9_DIAGNOSIS.md). It cannot authorize training.
The current generators have changed. Reproduce the historical corpus with
the original adapters and generators on the local recovery branch below.
Its parent `92ffa5291584d0453234c62365953492474684d6` preserves the
original recovery without the subsequent decisions or private order option.

## Offline decision replay

From the repository root, export the recovery branch without switching the
working tree. The diagnostic replay uses only the Python standard library
and the files in the export. It checks the fixed sample, control matrices,
vote coverage, assignments, agreement checks, holds and supply calculation.

```sh
umask 077
dst=$(mktemp -d)
git archive recovery/aro-sft-v9-r03-second-look | tar -x -C "$dst"
cd "$dst"
export PYTHONPATH="$PWD/src:$PWD"
python3 -B -m tools.review_sft --second-look --out "$dst/review-history"
```

The printed report is grouped by source. The new directory contains
`review_history.json` with 2,304 historical wire exclusions and fingerprints
of 209 previously used controls and 220 historical failures unused in
calibration. These fingerprints permit matching. Retrieving examples from
earlier previews requires their original sources and transformations.
Validate reference labels and related families independently.
The [admission check](../../../src/aro/train/posttrain_review.py)
pins this history. A different training candidate needs a fresh review.

## Recovery from a clean checkout

Run from the root of that export. Use a private destination. This command fetches
only missing files at the pinned Hugging Face dataset revisions. The 50
upstream files total 7,454,965,748 bytes. Keep a private mirror if continued
access to those revisions matters. Keep source terms and attribution with
any recovered data. The manifest records the original source notes.

```sh
umask 077
PYTHONPATH="$PWD/src:$PWD" uv run --no-project --python 3.15.0rc3 \
  --with numpy==2.5.5 --with tokenizers==0.23.3 \
  --with pyarrow==27.0.0 --with huggingface-hub==2.8.0 \
  python -B -m tools.recover_sft --fetch --with-order \
  --mirror tmp/sft-mirror --out tmp/sft-recovered
```

Omit `--fetch` for a local mirror. Each file goes under
`<mirror>/<repo>/<revision>/<path>` using the exact names in `manifest.json`.
Use `uv run --offline` if the interpreter and dependencies are cached.
Replace `--with-order` with `--inputs-only` for the 13 curated JSONL streams
and `data.json` alone.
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

The optional `--with-order` restores the separate private `ordered.jsonl`
and checks its byte digest against the original preview audit. It contains
source, ID, scored length, wire digest, normalized user digest and group ID.
Group IDs can include generated text. Keep this file private. To verify
the archived votes against the restored messages and wires, repeat the
offline replay with both recovered paths.

```sh
python3 -B -m tools.review_sft --second-look \
  --preview tmp/sft-recovered/train.jsonl \
  --wire-order tmp/sft-recovered/ordered.jsonl
```

## Repaired template diagnostic

Use the separate local `recovery/aro-sft-v9-generated` branch for the
repaired generator. From the repository root export it to a new directory.
This diagnostic needs the checked-in tokenizer and generator selections
only. Once the interpreter and packages are cached it works offline.

```sh
umask 077
dst=$(mktemp -d)
git archive recovery/aro-sft-v9-generated | tar -x -C "$dst"
cd "$dst"
export PYTHONPATH="$PWD/src:$PWD"
uv run --no-project --python 3.15.0rc3 --with numpy==2.5.5 --with tokenizers==0.23.3 \
  python -B -m tools.recover_sft --generated-only --out "$dst/generated"
uv run --no-project --python 3.15.0rc3 --with numpy==2.5.5 --with tokenizers==0.23.3 \
  python -B -m tests.sft_template_census generated/train.jsonl \
  generated/ordered.jsonl generated/tokenizer.json > census.json
python3 -B -c 'import json,sys
record = json.load(open("configs/posttrain/sft_v9/template_checks.json"))
sys.exit(0 if json.load(open("census.json")) == record["rendered"] else 1)'
```

The additional `generated_order.tsv.gz` has the same columns as
`order.tsv.gz`. These 63,738 selections cover 54 generator settings.
Recovery checks the generator outputs, ordered records, token IDs and masks.
The census independently verifies the rendered content and derives Python
probes without executing any program. The compact receipt preserves the
earlier isolated outcomes. It cannot recreate raw worker records, establish
the firewall for a new mixture or approve training.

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
| `second_look.tsv.gz` | One-based preview position, source, curated slot, scored length, wire digest, prompt digest, rendered-row digest, eight marks, six comma-separated worker identifiers |
| `second_look_holds.tsv.gz` | One-based preview position, source, curated slot, scored length, wire digest, normalized user digest, family digest, hold reasons joined by `+`, comma-separated `channel:sha256:length` entries |

The 1,000 second readings preserve the two initial votes, a seeded Sol
check of clean agreements, the first Astra dispute opinion, an additional
Sol check after a control error, another Astra opinion, the independent
evidence check and the final ruling. The worker columns correspond to the
first six marks. Missing values are `-`. The prompt hashes all messages
except the last using Python's default `json.dumps` with sorted keys.
The rendered row hashes `{"messages": [...]}` in compact UTF-8 JSON with
sorted keys and no ASCII escaping. All digests here use SHA-256.

`second_look.json` binds these ledgers, the source inventories, designs,
two calibration panels and worker receipts. A panel case records the opaque
case ID, marks (reference, match, challenge, optional Astra), preview number,
unchanged flag, family, one-based original position, rendered-row digest
and prompt digest. A worker control records case ID, reference and vote
together, and 0 for a routine presentation or 1 for a separate investigation.
Each unused earlier failure records preview, one-based position and visible
row digest. The nine link findings bind position, wire, user digest and score.

The 350 additional holds distinguish `pair`, `later`, `batch` and `link`.
The normalized user digest covers the joined user turns after lowercasing
and collapsing whitespace. Channel hashes cover full messages, prefixes
before assistant turns, prefixes including those actions, calls without
IDs, and normalized users, longer assistant messages and Python bodies.
The structured channels use sorted-key JSON with Python defaults. The text
channels join case-folded alphanumeric runs with single spaces. Short
common matches require inspection.

`template_checks.json` preserves the generated checks separately, including
the generator and checker digests, counts by family and source, exposure,
CPU receipts and deliberate fault controls. The repaired generator used for
that diagnostic differs from the one retained here for historical replay.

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
