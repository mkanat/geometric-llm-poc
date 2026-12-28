"""Read V8 local training records as inert role messages and render checked replacements."""

from __future__ import annotations

import base64
import json
import sqlite3
import struct
import sys
from collections.abc import Iterator
from pathlib import Path

from aro.data import chat_format as chat
from aro.data.scaling_corpus import load_verified_tokenizer

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[2]
TOKENIZER = ROOT / "tmp/sft_v8_data/tokenizer.json"
TOKENIZER_SHA = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
DATABASE = FOLDER.parent / "source/records.sqlite"
MANIFEST = ROOT / "tmp/sft_v8_data/pt_cd2_v8/manifest.json"
sys.path.insert(0, str(Path.home() / ".agents/skills/sft-review/scripts"))
sys.path.insert(0, str(FOLDER.parent / "source"))

from aro_v5.decode import Decoder, export_turn
from packed import iter_packed_records
from tests.sft_wires import _observation, _turn

LOCAL = (
    "local_chat", "local_if", "local_format_chat", "local_math", "local_math_prim",
    "local_math_word", "local_code", "local_code_broad", "local_code_contract",
    "local_grounded", "local_tools", "local_python_tool",
)


class Bundle:
    manifest = json.loads(MANIFEST.read_bytes())

    @staticmethod
    def tokenizer():
        return load_verified_tokenizer(TOKENIZER, expected_sha256=TOKENIZER_SHA)


class Reader(Decoder):
    def read_payload(self, raw_ids: bytes, mask: bytes) -> list[dict]:
        """Decode every turn and check the role mask directly against ID positions."""
        ids = list(struct.unpack(f"<{len(mask)}H", raw_ids))
        messages = []
        start = 0
        while start < len(ids):
            if start:
                assert ids[start:start + len(self.sep)] == self.sep, "turn separator"
                assert not any(mask[start:start + len(self.sep)]), "turn separator mask"
                start += len(self.sep)
            role, header = next((r, h) for r, h in self.headers.items() if ids[start:start + len(h)] == h)
            payload = start + len(header)
            end = ids.index(chat.IM_END_ID, payload)
            assert not any(mask[start:payload]), "turn header mask"
            assert mask[payload:end + 1] == bytes([role == "assistant"]) * (end + 1 - payload), "action mask"
            messages.extend(export_turn(self.turn(role, ids[payload:end])))
            start = end + 1
        return messages


def conversation(messages: list[dict]) -> chat.ChatConversation:
    turns = []
    observations = []
    for message in messages:
        if message["role"] == "tool":
            observations.append(_observation(message))
            continue
        if observations:
            turns.append(chat.ChatTurn("tool", tool_responses=tuple(observations)))
            observations.clear()
        turns.append(_turn(message))
    assert turns and not observations
    return chat.ChatConversation(tuple(turns), call_only=bool(turns[-1].tool_calls))


def encoded_row(tok, row_id: str, domain: str, source: str, conv: chat.ChatConversation):
    result = chat.render_training_record(tok, conv)
    ids = result.record.body_ids
    mask = bytes(result.assistant_action_mask)
    assert len(ids) <= 2047 and chat.EOD_ID not in ids and len(mask) == len(ids)
    assert sum(mask) > 0 and conv.turns[-1].role == "assistant"
    return {
        "row_id": row_id,
        "domain": domain,
        "source": source,
        "token_bytes": base64.b64encode(struct.pack(f"<{len(ids)}H", *ids)).decode("ascii"),
        "action_mask": base64.b64encode(mask).decode("ascii"),
    }, sum(mask)


def read_db(sources: tuple[str, ...]) -> Iterator[tuple[int, str, str, str, int, bytes, bytes]]:
    with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-32768")
        placeholders = ",".join("?" for _ in sources)
        yield from db.execute(
            f"SELECT idx, row_id, domain, source, score, tokens, mask FROM records "
            f"WHERE version='v8' AND source IN ({placeholders}) ORDER BY idx",
            sources,
        )


def read_shard(sources: tuple[str, ...]) -> Iterator[tuple[str, str, int, bytes, bytes]]:
    for record in iter_packed_records("v8", scheduled_only=False, sources=sources):
        yield record.row_id, record.source, record.scored_tokens, record.token_bytes, record.action_mask
