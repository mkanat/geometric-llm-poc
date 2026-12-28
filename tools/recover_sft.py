"""Restore the reviewed SFT input streams from immutable, locally mirrored source rows.

Run with python -m tools.recover_sft. The only external inputs are pinned upstream
shards. The bundle includes the original tokenizer. Never run source programs or
dataset scripts. This command cannot approve or train a build.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import re
import shutil
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NotRequired, Protocol, TypedDict, cast

from aro.data.posttrain_sources import extract_row_unit_tests
from tools.replay_sft_preview import replay

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping

type Row = dict[str, object]


class _Batch(Protocol):
    def to_pylist(self) -> list[Row]: ...


class _Parquet(Protocol):
    def iter_batches(
        self, *, batch_size: int, use_threads: bool
    ) -> Iterator[_Batch]: ...


class _Options(argparse.Namespace):
    bundle: Path = Path("configs/posttrain/sft_v9")
    mirror: Path | None = None
    out: Path = Path()
    fetch: bool = False
    inputs_only: bool = False
    with_order: bool = False
    generated_only: bool = False
    trial: bool = False


class Shard(TypedDict):
    """A single upstream file pinned by repository, revision and bytes."""

    repo: str
    revision: str
    path: str
    size: int
    sha256: str


class Source(TypedDict):
    """Expected output from one ordered source."""

    rows: int
    sha256: str


class HeldCoordinate(TypedDict):
    """Additional upstream row set aside before screening."""

    shard: int
    offset: int


class Preview(TypedDict):
    """Evidence for replay of the rendered record stream."""

    order_sha256: str
    tokenizer_sha256: str
    preview_rows: int
    preview_scored: int
    preview_sha256: str
    wire_sha256: str
    audits: NotRequired[list[dict[str, object]]]


class Manifest(Preview):
    """Checksums and the independent screened population."""

    schema: int
    screened: int
    shards: list[Shard]
    reserve_only_shards: list[Shard]
    reserved: int
    outside_screen_future_partition: list[HeldCoordinate]
    reserve_sha256: str
    audit_sha256: str
    holds_sha256: str
    hold_keys: int
    sources: dict[str, Source]
    test_additions: list[list[str]]
    config_sha256: str
    screen_sha256: str
    batch_seed: int


class Trial(Preview):
    """An audited subset of the original imports plus a new generator draw order."""

    parent_sha256: str
    slots_sha256: str
    config_sha256: str
    ordered_sha256: str
    sources: dict[str, Source]


class Pick(NamedTuple):
    """Selection of a zero-based input row for one output slot."""

    source: str
    slot: int
    addition: int


def checked(path: Path, expected: str) -> Path:
    """Fail closed before using an input or publishing an output."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def _encode(row: Mapping[str, object]) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _shard_path(root: Path, shard: Shard, *, fetch: bool) -> Path:
    repo, revision, name = shard["repo"], shard["revision"], shard["path"]
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
        or not re.fullmatch(r"[\w./-]+\.(?:parquet|jsonl\.gz)", name)
        or Path(name).is_absolute()
        or ".." in {*Path(repo).parts, *Path(name).parts}
    ):
        raise ValueError("Invalid source location")
    local = root / repo / revision
    path = local / name
    if not path.exists() and fetch:
        download = cast(
            "Callable[..., str]",
            importlib.import_module("huggingface_hub").hf_hub_download,
        )
        _ = download(
            repo_id=repo,
            repo_type="dataset",
            filename=name,
            revision=revision,
            local_dir=local,
        )
    if path.stat().st_size != shard["size"]:
        raise ValueError(f"Wrong shard size for {path}")
    return checked(path, shard["sha256"])


def _read_rows(path: Path) -> Iterator[Mapping[str, object]]:
    if path.suffix == ".parquet":
        reader = cast(
            "Callable[[Path], _Parquet]",
            importlib.import_module("pyarrow.parquet").ParquetFile,
        )
        for batch in reader(path).iter_batches(batch_size=1024, use_threads=False):
            yield from batch.to_pylist()
    else:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                if line.strip():
                    yield cast("Row", json.loads(line))


def _reserved(bundle: Path, meta: Manifest) -> set[tuple[int, int]]:
    total = len(meta["shards"]) + len(meta["reserve_only_shards"])
    path = checked(bundle / "reserve.tsv.gz", meta["reserve_sha256"])
    pairs: set[tuple[int, int]] = set()
    with gzip.open(path, "rt", encoding="ascii") as records:
        for line in records:
            _, index, offset, _, _, _ = line.split("\t")
            pair = int(index), int(offset)
            if pair in pairs or not 0 <= pair[0] < total or pair[1] < 0:
                raise ValueError("Repeated or invalid reserve coordinate")
            pairs.add(pair)
    if len(pairs) != meta["reserved"]:
        raise ValueError("Incomplete reservation ledger")
    for entry in meta["outside_screen_future_partition"]:
        pair = entry["shard"], entry["offset"]
        if pair in pairs or not 0 <= pair[0] < len(meta["shards"]) or pair[1] < 0:
            raise ValueError("Repeated or invalid future coordinate")
        pairs.add(pair)
    return pairs


def _screen(path: Path) -> Iterator[tuple[str, int, int, str, str, int, int]]:
    with gzip.open(path, "rt", encoding="ascii") as screen:
        for line in screen:
            source, index, row, votes, status, slot, extra = line.rstrip("\n").split(
                "\t"
            )
            yield source, int(index), int(row), votes, status, int(slot), int(extra)


def _verify_holds(bundle: Path, meta: Manifest) -> None:
    """Require every prior adverse vote to retain its prompt and precise wire identity."""
    keys: set[tuple[str, str, str, str]] = set()
    path = checked(bundle / "holds.tsv.gz", meta["holds_sha256"])
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for line in stream:
            case, phase, kind, digest = line.rstrip("\n").split("\t")
            item = case, phase, kind, digest
            if item in keys or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid or repeated hold")
            keys.add(item)
    if len(keys) != meta["hold_keys"]:
        raise ValueError("Incomplete exclusion ledger")
    path = checked(bundle / "audit.tsv.gz", meta["audit_sha256"])
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for line in stream:
            case, phase, _, _, _, votes, _, _, reason, wire, prompt = line.rstrip(
                "\n"
            ).split("\t")
            if not re.fullmatch(r"[pfu-]{4}", votes):
                raise ValueError("Invalid audit ballots")
            if reason == "-" and not set(votes) - {"p", "-"}:
                continue
            if (
                reason == "-"
                or (case, phase, "wire", wire) not in keys
                or (case, phase, "prompts", prompt) not in keys
            ):
                raise ValueError("Missing exclusion for an adverse review")


def selections(bundle: Path, meta: Manifest) -> dict[int, dict[int, Pick]]:
    """Validate the screen, audit, reservation and order files before reading any inputs."""
    _verify_holds(bundle, meta)
    _ = checked(bundle / "order.tsv.gz", meta["order_sha256"])
    path = checked(bundle / "screen.tsv.gz", meta["screen_sha256"])
    by_file: dict[int, dict[int, Pick]] = defaultdict(dict)
    seen = _reserved(bundle, meta)
    excluded = len(seen)
    slots: set[tuple[str, int]] = set()
    for source, index, offset, votes, status, slot, addition in _screen(path):
        if (
            source not in meta["sources"]
            or not re.fullmatch(r"[a-z0-9_]+", source)
            or not 0 <= index < len(meta["shards"])
            or offset < 0
            or (index, offset) in seen
        ):
            raise ValueError(
                f"Invalid, reserved or repeated coordinate for {source}, {index}, {offset}"
            )
        if (
            not re.fullmatch(r"[pfu][pfu-]{3}", votes)
            or not 0 <= addition <= len(meta["test_additions"])
            or (addition and source != "opencodeinstruct")
        ):
            raise ValueError(
                f"Invalid verdicts or test additions for {source}, {index}, {offset}"
            )
        seen.add((index, offset))
        if status != "accepted":
            if slot != -1:
                raise ValueError("A withheld input has a training slot")
            continue
        if (
            set(votes) - {"p", "-"}
            or not 0 <= slot < meta["sources"][source]["rows"]
            or (source, slot) in slots
        ):
            raise ValueError(
                f"Invalid, disputed or repeated selection for {source}, slot {slot}"
            )
        slots.add((source, slot))
        by_file[index][offset] = Pick(source, slot, addition)
    if len(seen) != excluded + meta["screened"] or len(slots) != sum(
        s["rows"] for s in meta["sources"].values()
    ):
        raise ValueError("Incomplete review or missing output slots")
    return by_file


def _selected(
    path: Path, picks: dict[int, Pick], meta: Manifest
) -> Iterator[tuple[Pick, bytes]]:
    pending = dict(picks)
    for offset, raw in enumerate(_read_rows(path)):
        pick = pending.pop(offset, None)
        if pick is None:
            continue
        row = dict(raw)
        if pick.addition:
            row["unit_tests"] = [
                *extract_row_unit_tests(raw),
                *meta["test_additions"][pick.addition - 1],
            ]
        yield pick, _encode(row)
        if not pending:
            break
    if pending:
        raise ValueError(f"Selected offsets beyond end of {path}")


def restore_imports(
    bundle: Path, mirror: Path, output: Path, meta: Manifest, *, fetch: bool
) -> None:
    """Reconstruct raw, amended inputs in review order and verify every file."""
    selected = selections(bundle, meta)
    config = checked(bundle / "data.json", meta["config_sha256"])
    settings = cast("dict[str, dict[str, str]]", json.loads(config.read_bytes()))
    if settings["curated_sft_sha256"] != {
        key: spec["sha256"] for key, spec in meta["sources"].items()
    }:
        raise ValueError("Source inventory diverged from the builder configuration")
    _ = shutil.copyfile(config, output / "data.json")
    streams: dict[str, dict[int, bytes]] = defaultdict(dict)
    for index, picks in sorted(selected.items()):
        path = _shard_path(mirror, meta["shards"][index], fetch=fetch)
        for pick, encoded in _selected(path, picks, meta):
            streams[pick.source][pick.slot] = encoded
    for source, spec in meta["sources"].items():
        path = output / f"{source}.jsonl"
        rows = streams.pop(source)
        with path.open("xb") as dest:
            dest.writelines(rows[i] for i in range(spec["rows"]))
        _ = checked(path, spec["sha256"])


def _audited_order(meta: Manifest) -> str:
    orders = [
        a["ordered_sha256"]
        for a in meta.get("audits", [])
        if a["stage"] == "pre" and a["train_sha256"] == meta["preview_sha256"]
    ]
    if len(orders) != 1 or not isinstance(orders[0], str):
        raise ValueError("Missing or ambiguous original preview order")
    return orders[0]


@contextmanager
def _publish(output: Path) -> Generator[Path]:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir(mode=0o700)
        # Publication deliberately happens only on normal exit.
        yield stage  # noqa: RUF075
        _ = stage.rename(output)


def _tokenizer(bundle: Path, stage: Path, expected: str) -> Path:
    tok = stage / "tokenizer.json"
    with (
        gzip.open(bundle / "tokenizer.json.gz", "rb") as source,
        tok.open("xb") as destination,
    ):
        shutil.copyfileobj(source, destination)
    return checked(tok, expected)


def recover_generated(bundle: Path, output: Path) -> None:
    """Replay the separately repaired local allocation. No source mirror or executions."""
    proof = cast("dict[str, object]", json.loads((bundle / "template_checks.json").read_bytes()))
    rendered = cast("dict[str, str]", proof["rendered"])
    order = checked(bundle / "generated_order.tsv.gz", str(proof["generated_order_sha256"]))
    with _publish(output) as stage:
        tok = _tokenizer(bundle, stage, rendered["tokenizer_sha256"])
        result = replay(stage, order, tok, set(), with_order=True)
        if result != (proof["records"], proof["scored"], rendered["wire_sha256"]):
            raise ValueError("Generated count, tokens or masks changed")
        _ = checked(stage / "train.jsonl", rendered["input_sha256"])
        _ = checked(stage / "ordered.jsonl", rendered["order_sha256"])


def _subset_imports(trial: Path, spec: Trial, original: Path, stage: Path) -> None:
    """Index the historical streams only after their hashes and screen have been checked."""
    config = checked(trial / "data.json", spec["config_sha256"])
    settings = cast("dict[str, dict[str, str]]", json.loads(config.read_bytes()))
    if settings["curated_sft_sha256"] != {
        name: src["sha256"] for name, src in spec["sources"].items()
    }:
        raise ValueError("Trial import inventory mismatch")
    _ = shutil.copyfile(config, stage / "data.json")
    order = checked(trial / "slots.tsv.gz", spec["slots_sha256"])
    slots: dict[str, list[int]] = defaultdict(list)
    with gzip.open(order, "rt", encoding="ascii") as rows:
        for line in rows:
            name, slot = line.rstrip("\n").split("\t")
            slots[name].append(int(slot))
    if slots.keys() != spec["sources"].keys():
        raise ValueError("Trial slots do not match the selected sources")
    for name, indices in slots.items():
        source = spec["sources"][name]
        if len(indices) != source["rows"] or indices != sorted(set(indices)) or indices[0] < 0:
            raise ValueError("Invalid trial slot selection")
        wanted = set(indices)
        filename = f"{name}.jsonl"
        with (original / filename).open("rb") as raw, (stage / filename).open("xb") as out:
            for i, record in enumerate(raw):
                if i in wanted:
                    wanted.remove(i)
                    _ = out.write(record)
        if wanted:
            raise ValueError("Trial slot outside the screened population")
        _ = checked(stage / filename, source["sha256"])


def recover_trial(bundle: Path, mirror: Path, output: Path, *, fetch: bool = False) -> None:
    """Recreate the private comparison inputs without running reviewers or any source programs."""
    trial = bundle / "trial"
    spec = cast("Trial", json.loads((trial / "manifest.json").read_bytes()))
    parent = checked(bundle / "manifest.json", spec["parent_sha256"])
    meta = cast("Manifest", json.loads(parent.read_bytes()))
    if (
        meta["schema"] != 2 or spec["tokenizer_sha256"] != meta["tokenizer_sha256"]
        or not spec["sources"] or not spec["sources"].keys() <= meta["sources"].keys()
    ):
        raise ValueError("Incompatible trial parent, tokenizer or source set")
    order = checked(trial / "order.tsv.gz", spec["order_sha256"])
    with _publish(output) as stage:
        with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
            restore_imports(bundle, mirror, Path(tmp), meta, fetch=fetch)
            _subset_imports(trial, spec, Path(tmp), stage)
        tok = _tokenizer(bundle, stage, spec["tokenizer_sha256"])
        result = replay(stage, order, tok, set(spec["sources"]), with_order=True)
        if result != (spec["preview_rows"], spec["preview_scored"], spec["wire_sha256"]):
            raise ValueError("Trial row count, token IDs or loss masks changed")
        _ = checked(stage / "train.jsonl", spec["preview_sha256"])
        _ = checked(stage / "ordered.jsonl", spec["ordered_sha256"])


def recover(  # noqa: PLR0913
    bundle: Path,
    mirror: Path,
    output: Path,
    *,
    fetch: bool = False,
    inputs_only: bool = False,
    with_order: bool = False,
) -> None:
    """Publish only a complete replay into a new directory."""
    meta = cast("Manifest", json.loads((bundle / "manifest.json").read_bytes()))
    if meta["schema"] != 2:
        raise ValueError("Unsupported SFT input manifest version")
    if inputs_only and with_order:
        raise ValueError("An order requires full preview recovery")
    expected_order = _audited_order(meta) if with_order else None
    with _publish(output) as stage:
        restore_imports(bundle, mirror, stage, meta, fetch=fetch)
        if not inputs_only:
            tok = _tokenizer(bundle, stage, meta["tokenizer_sha256"])
            result = replay(
                stage, bundle / "order.tsv.gz", tok, set(meta["sources"]), with_order=with_order
            )
            if result != (
                meta["preview_rows"],
                meta["preview_scored"],
                meta["wire_sha256"],
            ):
                raise ValueError("Preview counts, token IDs or loss masks changed")
            _ = checked(stage / "train.jsonl", meta["preview_sha256"])
            if expected_order is not None:
                _ = checked(stage / "ordered.jsonl", expected_order)


def main() -> None:
    """Restore locally or fetch missing pinned shards on explicit request."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--bundle", type=Path, default=_Options.bundle)
    _ = parser.add_argument("--mirror", type=Path)
    _ = parser.add_argument(
        "--trial", action="store_true",
        help="Reconstruct the private two-pass trial inputs and original training record order",
    )
    _ = parser.add_argument(
        "--generated-only", action="store_true",
        help="Restore the repaired template diagnostic and order without any imported sources",
    )
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument("--fetch", action="store_true")
    _ = parser.add_argument(
        "--with-order",
        action="store_true",
        help="Also restore the exact private ordered.jsonl for audit replay",
    )
    _ = parser.add_argument(
        "--inputs-only",
        action="store_true",
        help="Restore only the curated source files and data.json",
    )
    args = parser.parse_args(namespace=_Options())
    if args.generated_only:
        if args.fetch or args.inputs_only or args.with_order or args.mirror or args.trial:
            parser.error("Use --generated-only with just --out and optionally --bundle")
        recover_generated(args.bundle, args.out)
        return
    if args.mirror is None:
        parser.error("--mirror is required to recover imported examples")
    if args.trial:
        if args.inputs_only:
            parser.error("--trial requires full preview verification")
        recover_trial(args.bundle, args.mirror, args.out, fetch=args.fetch)
        return
    recover(
        args.bundle,
        args.mirror,
        args.out,
        fetch=args.fetch,
        inputs_only=args.inputs_only,
        with_order=args.with_order,
    )


if __name__ == "__main__":
    main()
