"""Replay a reviewed SFT preview directly from generator draws and approved source slots.

No worker dispatch, sampling, filters, dataset code, tests or generated programs run.
The final digest and every loss-mask count are checked by the recovery command.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, cast

from aro.data import chat_format as wire
from aro.data import posttrain_sources as sources
from aro.data import posttrain_tasks as tasks
from aro.data.scaling_corpus import load_verified_tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Literal

    from tokenizers import Tokenizer


class Entry(NamedTuple):
    """A single occurrence in the original preview order."""

    source: str
    offset: int
    domain: str
    row_id: str
    score: int
    mode: str
    draw: int


def _local(  # noqa: PLR0912
    entry: Entry, tokenizer: Tokenizer
) -> tuple[wire.ChatConversation, str]:
    mode, seed, draw = entry.mode, entry.offset, entry.draw
    match mode.split(":"):
        case ["comp_chat"]:
            task = tasks.make_compositional_chat(seed, split="train")
        case ["format_from_notes"]:
            task = tasks.make_format_from_notes(seed, split="train")
        case ["if", "brief"]:
            task = tasks.make_verified_if(seed, category="brief", split="train")
        case ["prim", op]:
            task = tasks.make_primitive_math(seed, op=cast("tasks.PrimitiveMathOp", op))
        case ["word", difficulty]:
            task = tasks.make_word_problem(
                seed, difficulty=cast('Literal["c1", "c2", "c3"]', difficulty)
            )
        case ["math", level, difficulty]:
            task = tasks.make_math(
                seed,
                level=int(level.removeprefix("l")),
                request_think=draw % 10 == 9,
                difficulty=cast("tasks.ArithmeticDifficulty", difficulty),
            )
        case ["code", "basic"]:
            task = tasks.make_code(seed, language="python", split="train")
        case ["code", "broad", family]:
            task = tasks.make_broad_code(seed, family=int(family), split="train")
        case ["code", "contract", style]:
            task = tasks.make_contract_code(
                seed, style=cast("tasks.ContractCodeStyle", style), split="train"
            )
        case ["tools", "py"]:
            task = tasks.make_python_tool_task(
                seed, stratum_idx=draw, include_debug_turn=False
            )
        case ["tools", "wh", difficulty]:
            world = tasks.make_tool_world(seed, train_easy=difficulty == "easy")
            if world.world_id != entry.row_id:
                raise ValueError(f"Tool world changed for {entry.row_id}")
            return tasks.make_tool_world_reference_conversation(world), world.world_id
        case ["grounded", name, difficulty]:
            task = tasks.make_grounded(
                seed,
                tokenizer,
                256,
                variant=cast("tasks.GroundedVariant", name),
                train_easy=difficulty == "easy",
            )
        case _:
            raise ValueError(f"Unexpected local generator {mode}")
    if task.task_id != entry.row_id or task.reference_conversation is None:
        raise ValueError(f"Generated task identity changed for {entry.row_id}")
    return task.reference_conversation, task.group_id


def _adapt(entry: Entry, raw: dict[str, object]) -> wire.ChatConversation:
    source = entry.source
    if source in sources.CURATED_CHAT_SOURCES:
        value = sources.adapt_curated_chat(source, raw)
    elif source == "opencodeinstruct":
        adapted = sources.adapt_code(raw, source_name=source)
        if adapted is None:
            raise ValueError(f"Source no longer adapts for {entry.row_id}")
        value = (
            sources.make_concise_python_conversation(adapted[0])
            if entry.mode == "concise"
            else adapted[0]
        )
    elif source == "openmathinstruct2":
        value = sources.adapt_math(raw, elementary_only=True, require_known_source=True)
    elif source == "hotpotqa":
        value = sources.adapt_hotpotqa(raw)
    elif source == "synth_apigen":
        value = wire.adapt_synth_apigen_row(raw)
    elif source in {"smoltalk2_rewrite", "smoltalk2_summarize", "smoltalk2_hermes"}:
        value = wire.adapt_smoltalk2_row(
            raw,
            forbid_think=True,
            require_closed_tool_loop=source == "smoltalk2_hermes",
        )
    else:
        raise ValueError(f"Unexpected import {source}")
    if value is None:
        raise ValueError(f"Adapter changed for {entry.row_id}")
    return value


def _ordered(values: dict[str, wire.JsonValue]) -> dict[str, wire.JsonValue]:
    # The preview parses the canonical wire text before producing the outer envelopes.
    return cast("dict[str, wire.JsonValue]", json.loads(wire.canonical_json(values)))


def _messages(conversation: wire.ChatConversation) -> Iterator[dict[str, object]]:
    for turn in conversation.turns:
        if turn.role == "tool":
            for observed in turn.tool_responses:
                yield {
                    "role": "tool",
                    "tool_call_id": observed.id,
                    "name": observed.name,
                    "content": wire.canonical_json(observed.content),
                }
            continue
        message: dict[str, object] = {"role": turn.role, "content": turn.content}
        if turn.think:
            message["reasoning"] = turn.think
        if turn.tools:
            message["tools"] = [
                replace(item, parameters=_ordered(item.parameters)).to_wire_dict()
                for item in turn.tools
            ]
        if turn.tool_calls:
            message["tool_calls"] = [
                replace(item, arguments=_ordered(item.arguments)).to_wire_dict()
                for item in turn.tool_calls
            ]
        yield message


def _entries(order: Path) -> Iterator[Entry]:
    with gzip.open(order, "rt", encoding="ascii") as rows:
        for line in rows:
            src, loc, domain, uid, score, mode, draw = line.rstrip("\n").split("\t")
            yield Entry(src, int(loc), domain, uid, int(score), mode, int(draw))


def _ordered_line(
    entry: Entry, conversation: wire.ChatConversation, digest: bytes, group: str
) -> bytes:
    # Reproduce the builder's normalize_fingerprint without importing Torch.
    prompt = "\n".join(t.content for t in conversation.turns if t.role == "user")
    normalized = " ".join(prompt.lower().split())
    users = hashlib.sha256(normalized.encode()).hexdigest()
    row = [entry.source, entry.row_id, entry.score, digest.hex(), users, group]
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def replay(
    directory: Path, order: Path, tokenizer_path: Path, sources_in_build: set[str],
    *, with_order: bool = False,
) -> tuple[int, int, str]:
    """Restore the exact unshuffled record stream, verifying loss masks and row identities."""
    tokenizer = load_verified_tokenizer(tokenizer_path)
    imports = {
        name: (directory / f"{name}.jsonl").read_bytes().splitlines()
        for name in sources_in_build
    }
    seen: set[tuple[str, str]] = set()
    tokens = 0
    wire_digest = hashlib.sha256()
    with (
        (directory / "train.jsonl").open("xb") as output,
        (directory / "ordered.jsonl").open("xb") if with_order else nullcontext() as index,
    ):
        for entry in _entries(order):
            src, uid = entry.source, entry.row_id
            if (src, uid) in seen or entry.offset < 0:
                raise ValueError(f"Invalid or repeated row {uid}")
            seen.add((src, uid))
            if src.startswith("local_"):
                conversation, group = _local(entry, tokenizer)
            else:
                raw = cast("dict[str, object]", json.loads(imports[src][entry.offset]))
                conversation = _adapt(entry, raw)
                group = uid
            rendered = wire.render_training_record(tokenizer, conversation)
            if sum(rendered.assistant_action_mask) != entry.score:
                raise ValueError(f"Scored exposure changed for {uid}")
            ids = rendered.record.body_ids
            digest = hashlib.sha256(
                struct.pack(f"<{len(ids)}H", *ids) + bytes(rendered.assistant_action_mask)
            ).digest()
            wire_digest.update(digest)
            if index is not None:
                _ = index.write(_ordered_line(entry, conversation, digest, group))
            tokens += entry.score
            obj = {
                "id": uid,
                "source": src,
                "domain": entry.domain,
                "scored_tokens": entry.score,
                "messages": list(_messages(conversation)),
            }
            _ = output.write(
                (
                    json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode()
            )
    return len(seen), tokens, wire_digest.hexdigest()
