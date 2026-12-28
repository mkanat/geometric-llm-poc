"""Independent, read-only holdout contamination census for packed B01 rows."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import sqlite3
import struct
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["TOKENIZERS_PARALLELISM"] = "false"
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
V5 = ROOT / "tmp/sft_v5_data"
AUDIT = ROOT / "tmp/sft_v5_audit/run"
V9 = ROOT / "tmp/sft9"
RESERVES = ROOT / "configs/posttrain/sft_v9"
HISTORICAL_DB = WORK.parent / "source/records.sqlite"

TOKENIZER_SHA = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
V5_INPUTS_SHA = "2dd186e9f08dff791d8d1c94559f4dd628c665a5fe953062b7230c9fa16141f5"
V5_VIEWS_SHA = "17f008ec96762a04bc916c8a734ba84e8e51f58ad5efa5d0a1294376019c54a6"
V5_WITNESSES_SHA = "3267fcc97b130050fd4a7dcc1289cac3d7f70fecb7235ca68fc08159a9663ec6"
V9_UNION_SHA = "a2d0d7b686200b874b40870a1880cf6a5185d9519d158a8fc63d3d160300ce38"
V9_RESERVE_ROWS_SHA = "9f420aff08541bf993d6e530efea0080ebd74b53a29ad565fbda21e68f5fd88a"
V9_RESERVE_MANIFEST_SHA = "fd126d730b0536fedaa351b9bddf27085c9435f3f3490dfafd187748262e2b5d"
V9_FROZEN_SHA = "423d0e2066c04c083101a9f64c51cd685a96c703b495af9de23394d4530f95bf"
V9_TRANSFER_WIRE_SHA = "21b701aac1383a76b4dcebeac26e4d8ee0105a77d75036c14f3ea75fe0dc6944"
V9_TRANSFER_TASK_SHA = "fb0ae382398dd6e574510b99b28f5fbfe989c3b4b82eea9cbbeeadbcfe5aff25"
DEV_PANEL_SHA = "15ded07969abf26160d5c390f13559f1a50fc1f30dda951a8695b192682ca98f"
DEV_PROBE_SHA = "d362257faa925b354d071d34f9c9e9d344c52f95b95c863320557dc4af333ff0"

RAW_WINDOW = 64  # B01 token IDs, inside a single held document.
RAW_STEP = 32
RAW_SHORT_MIN = 24
RAW_SHORT_ANCHOR = 8
TRANSFER_NUMERIC_RE = re.compile(r"\d+")
FAMILY_WORD_RE = re.compile(r"[^\W_]+")
INDENT_FENCE_RE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", re.I | re.S)
RANGESIZE = 20_000
SCHEMA = "cd2-sft-v10-boundary-2"

# Lower numbers are earlier in a record's deterministic primary exclusion.
STRENGTH = {
    "held_complete_endpoint": 0,
    "held_token_document": 1,
    "held_generation_prefix": 2,
    "frozen_eval_fingerprint": 3,
    "future_reservation": 4,
    "held_prompt": 5,
    "held_prompt_embedded": 6,
    "public_prompt": 7,
    "public_prompt_embedded": 8,
    "public_joint": 9,
    "held_answer": 10,
    "held_code": 11,
    "held_raw_64_tokens": 12,
    "held_short_document_embedded": 13,
}


def sha(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def path_sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_path(path: Path, expected: str) -> None:
    actual = path_sha(path)
    if actual != expected:
        raise ValueError(f"Digest mismatch for {path.relative_to(ROOT)}: {actual}")


def json_read(path: Path, expected: str | None = None):
    raw = path.read_bytes()
    if expected is not None and sha(raw).hex() != expected:
        raise ValueError(f"Digest mismatch for {path.relative_to(ROOT)}")
    return json.loads(raw)


def json_rows(path: Path):
    with path.open("rb") as file:
        for line in file:
            yield json.loads(line)


def token_bytes(ids) -> bytes:
    return struct.pack(f"<{len(ids)}H", *ids)


def plain(text: str) -> str:
    return " ".join(text.lower().split())


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.translate(CURLY).split())


CURLY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u200b": "", "\ufeff": ""})


def material(text: str, *, words: int = 6, chars: int = 35) -> bool:
    return len(text) >= chars and len(FAMILY_WORD_RE.findall(text)) >= words


def reservation_family(text: str) -> bytes:
    body = " ".join(FAMILY_WORD_RE.findall(text.casefold()))
    return sha(TRANSFER_NUMERIC_RE.sub("#", body).encode("utf-8"))


def code_bodies(text: str):
    yield from INDENT_FENCE_RE.findall(text)


def canonical_code(text: str) -> str:
    # Keep case and interior indentation, which matter for Python.
    import textwrap

    return textwrap.dedent(text).replace("\r\n", "\n").strip("\n").rstrip()


@dataclass(frozen=True, slots=True, order=True)
class Ref:
    suite: str
    index: int
    family: str = ""


@dataclass(slots=True)
class Tables:
    headers: dict[tuple[int, ...], str]
    separator: tuple[int, ...]
    decoded: tuple[bytes, ...]

    def text(self, ids) -> str:
        return b"".join(map(self.decoded.__getitem__, ids)).decode("utf-8")


@dataclass(frozen=True, slots=True)
class Turn:
    role: str
    start: int
    end: int
    content: str
    codes: tuple[str, ...] = ()


def parse_turns(body: tuple[int, ...], tables: Tables, *, decode: bool = True):
    pos = 0
    while pos < len(body):
        if pos:
            if body[pos:pos + len(tables.separator)] != tables.separator:
                raise ValueError("Missing B01 turn separator")
            pos += len(tables.separator)
        for header, role in tables.headers.items():
            if body[pos:pos + len(header)] == header:
                break
        else:
            raise ValueError("Unrecognized B01 role header")
        start = pos + len(header)
        stop = body.index(2, start)
        pos = stop + 1
        text = ""
        if decode and role != "tool":
            # Keep system text apart from declarations and answer text apart
            # from reasoning. Wire matching still includes all control values.
            lo, hi = start, stop
            if role == "system":
                if 8 in body[lo:hi]:
                    hi = body.index(8, lo, hi)
                    if hi > lo:
                        sep_start = hi - len(tables.separator)
                        if body[sep_start:hi] != tables.separator:
                            raise ValueError("Missing separator before B01 tool declarations")
                        hi = sep_start
            elif role == "assistant":
                if lo < hi and body[lo] == 14:
                    lo = body.index(15, lo, hi) + 1
                if lo < hi and body[lo] == 10:
                    hi = lo
            text = tables.text(body[lo:hi])
        fenced = tuple(code_bodies(text)) if role == "assistant" and "```" in text else ()
        yield Turn(role, start, pos, text, fenced)


def read_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA cache_size=-4096")
    return db


def store(index: dict, key, ref: Ref) -> None:
    current = index.get(key)
    if current is None:
        index[key] = ref
    elif isinstance(current, Ref):
        if current != ref:
            index[key] = (current, ref)
    elif ref not in current:
        index[key] = (*current, ref)


def copies(value):
    if isinstance(value, Ref):
        return (value,)
    return value or ()


@dataclass(slots=True)
class Holdouts:
    # Large raw span map stores only one representative per matching raw suite.
    raw_spans: dict[bytes, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    raw_short: dict[bytes, list[tuple[bytes, Ref]]] = field(default_factory=lambda: defaultdict(list))
    token_docs: dict[bytes, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    wire_endpoints: dict[bytes, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    wire_prefixes: dict[bytes, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    prompts: dict[str, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    public_prompts: dict[str, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    joints: dict[tuple[str, str], Ref | tuple[Ref, ...]] = field(default_factory=dict)
    answers: dict[str, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    code: dict[str, Ref | tuple[Ref, ...]] = field(default_factory=dict)
    frozen: dict[bytes, Ref] = field(default_factory=dict)
    reserved_prompts: dict[bytes, Ref] = field(default_factory=dict)
    reserved_families: dict[bytes, Ref] = field(default_factory=dict)
    embedded: dict[str, tuple[tuple[str, int, bool], ...]] = field(default_factory=dict)
    inventory: dict[str, dict] = field(default_factory=dict)

    def source(self, name: str, path: Path, expected: str, rows: int, **metadata) -> None:
        check_path(path, expected)
        self.inventory[name] = {
            "file": str(path.relative_to(ROOT)),
            "sha256": expected,
            "rows": rows,
            **metadata,
        }

    def add_prompt(self, ref: Ref, text: str, *, public: bool = False, strong: bool = False) -> None:
        key = canonical(text)
        if key and (strong or material(key)):
            store(self.public_prompts if public else self.prompts, key, ref)
            # Sentence-final punctuation varies when the original prompt is
            # included under a heading. Arithmetic punctuation is preserved.
            if len(key) >= 30 and key.endswith(("?", ".", "!")):
                core = key.rstrip("?.!").rstrip()
                if material(core):
                    store(self.public_prompts if public else self.prompts, core, ref)

    def add_messages(self, ref: Ref, messages: list[dict], *, strong: bool = False) -> None:
        user_text: list[str] = []
        for message in messages:
            role, content = message["role"], message.get("content") or ""
            if role == "user":
                user_text.append(content)
                self.add_prompt(ref, content, strong=strong)
            if role == "assistant":
                body = canonical(content)
                if material(body, words=18, chars=100):
                    store(self.answers, body, ref)
                for code in code_bodies(content):
                    compiled = canonical_code(code)
                    if material(compiled, words=12, chars=75):
                        store(self.code, compiled, ref)
        if len(user_text) > 1:
            self.add_prompt(ref, "\n".join(user_text), strong=strong)

    def add_raw(self, ref: Ref, raw: bytes, *, index_span: bool = False) -> None:
        if len(raw) <= 2 * 2047:
            store(self.token_docs, sha(raw), ref)
        if not index_span:
            return
        end, step = RAW_WINDOW * 2, RAW_STEP * 2
        if RAW_SHORT_MIN * 2 <= len(raw) < end:
            anchor = raw[:RAW_SHORT_ANCHOR * 2]
            self.raw_short[anchor].append((raw, ref))
        for start in range(0, len(raw) - end + 1, step):
            span = raw[start:start + end]
            current = self.raw_spans.get(span)
            if current is None:
                self.raw_spans[span] = ref
            elif all(r.suite != ref.suite for r in copies(current)):
                store(self.raw_spans, span, ref)

    def near_index(self) -> None:
        """Choose a moderately rare anchor and later verify the full prompt."""
        frequencies: Counter[str] = Counter()
        for text in (*self.public_prompts, *self.prompts):
            if len(text) >= 65:
                frequencies.update(set(FAMILY_WORD_RE.findall(text)))
        index = defaultdict(list)
        for public, prompts in ((False, self.prompts), (True, self.public_prompts)):
            for text in prompts:
                if not material(text, words=12, chars=65):
                    continue
                words = [
                    m for m in re.finditer(r"\w+", text) if len(m.group()) >= 4
                ]
                if not words:
                    continue
                anchor = min(words, key=lambda m: (frequencies[m.group()], -len(m.group())))
                index[anchor.group()].append((text, anchor.start(), public))
        self.embedded = {word: tuple(values) for word, values in index.items()}

    def embedded_refs(self, candidate: str):
        if len(candidate) < 65:
            return
        for word in re.finditer(r"\w{4,}", candidate):
            for pattern, inner_offset, public in self.embedded.get(word.group(), ()):
                if len(candidate) <= len(pattern):
                    continue
                offset = word.start() - inner_offset
                end = offset + len(pattern)
                if offset < 0 or end > len(candidate):
                    continue
                if offset and pattern[0].isalnum() and candidate[offset - 1].isalnum():
                    continue
                if end < len(candidate) and pattern[-1].isalnum() and candidate[end].isalnum():
                    continue
                if candidate.startswith(pattern, offset):
                    registry = self.public_prompts if public else self.prompts
                    channel = "public_prompt_embedded" if public else "held_prompt_embedded"
                    for ref in copies(registry[pattern]):
                        yield channel, ref


def pinned_tables():
    from aro.data.chat_format import encode_literal
    from aro.data.scaling_corpus import load_verified_tokenizer, token_id_byte_table

    tok = load_verified_tokenizer(
        V5 / "tokenizer.json", expected_sha256=TOKENIZER_SHA, expected_vocab_size=49152, expected_eod_id=0,
    )
    tables = Tables(
        {(1, *encode_literal(tok, role + "\n")): role for role in ("user", "assistant", "system", "tool")},
        encode_literal(tok, "\n"),
        token_id_byte_table(tok),
    )
    return tok, tables


def add_capability(index: Holdouts, suite: str, path: Path, tables: Tables) -> int:
    observed = 0
    for observed, row in enumerate(json_rows(path), 1):
        body = tuple(row["body_ids"])
        if len(body) != len(row["assistant_payload_mask"]) or len(body) != len(row["control_mask"]):
            raise ValueError(f"Invalid held capability shape {suite}:{observed}")
        ref = Ref(suite, observed, str(row["source"]))
        if row["kind"] == "fim_psm":
            if body[0] != 4:
                raise ValueError("Invalid held FIM ordering")
            split, mid = body.index(5), body.index(6)
            reconstructed = body[1:split] + body[mid + 1:] + body[split + 1:mid]
            index.add_raw(ref, token_bytes(reconstructed), index_span=True)
            inventory = index.inventory[suite]
            inventory["fim_rows"] = inventory.get("fim_rows", 0) + 1
            if material(code := canonical_code(tables.text(reconstructed)), words=12, chars=75):
                store(index.code, code, ref)
            continue
        raw = token_bytes(body)
        turns = tuple(parse_turns(body, tables))
        last_users = []
        for turn in turns:
            if turn.role == "user":
                last_users.append(turn.content)
            if turn.role != "assistant":
                continue
            if turn.start >= 80 or any(material(canonical(user)) for user in last_users[-1:]):
                store(index.wire_prefixes, sha(raw[:2 * turn.start]), ref)
            if turn.end == len(body):
                store(index.wire_endpoints, sha(raw[:2 * turn.end]), ref)
        index.add_messages(ref, [
            {"role": turn.role, "content": turn.content} for turn in turns
        ])
    return observed


def add_public(index: Holdouts, suite: str, path: Path, tok) -> int:
    from aro.data.chat_format import encode_literal

    items = json_read(path)["items"]
    for n, item in enumerate(items, 1):
        ref = Ref(suite, n)
        prompt = item.get("prompt", item.get("question", item.get("text")))
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing public prompt {suite}:{n}")
        index.add_prompt(ref, prompt, public=True, strong=True)
        if item.get("suffix"):
            index.add_prompt(ref, prompt + item["suffix"], public=True, strong=True)
        if "choices" in item:
            target = item["choices"][item["answer"]]
        else:
            target = item.get("answer", item.get("target", item.get("code", item.get("canonical_solution"))))
        if isinstance(target, str) and target.strip():
            conv = canonical(prompt), canonical(target)
            store(index.joints, conv, ref)
            if suite in ("mbpp", "openai_humaneval"):
                answers = (target, prompt + target) if suite == "openai_humaneval" else (target,)
                for text in answers:
                    if material(program := canonical_code(text), words=12, chars=75):
                        store(index.code, program, ref)
        if suite in ("wikitext103", "lambada_openai"):
            passage = prompt + target if isinstance(target, str) else prompt
            index.add_raw(ref, token_bytes(encode_literal(tok, passage)), index_span=True)
    return len(items)


def add_old_suites(index: Holdouts, tok, tables: Tables) -> None:
    import numpy as np

    source_pins = json_read(AUDIT / "inputs.json", V5_INPUTS_SHA)
    sources = json_read(AUDIT / "view_manifest.json", V5_VIEWS_SHA)["inputs"][1:]
    if len(sources) != 19 or sum(source["lines"] for source in sources) != 57_960:
        raise ValueError("Unexpected historical holdout census")
    for source in sources:
        relative_path = source["path"]
        path = V5 / relative_path
        suite = path.stem
        expect = source["lines"]
        is_b01_raw = relative_path.startswith("b01_eval/") and "capability" not in suite
        index.source(
            suite, path, source_pins[relative_path]["sha256"], expect,
            decoded_view_sha256=source["sha256"],
            raw_span_index=is_b01_raw or suite in ("wikitext103", "lambada_openai"),
        )
        if relative_path.startswith("public_"):
            count = add_public(index, suite, path, tok)
        elif "capability" in suite:
            count = add_capability(index, suite, path, tables)
        elif path.suffix == ".bin":
            raw = path.read_bytes()
            positions = np.flatnonzero(np.frombuffer(raw, dtype="<u2") == 0).tolist()
            if positions[0] != 0 or positions[-1] * 2 != len(raw) - 2:
                raise ValueError(f"Invalid raw EOD framing for {suite}")
            count = len(positions) - 1
            for n, (lo, hi) in enumerate(zip(positions, positions[1:]), 1):
                index.add_raw(Ref(suite, n), raw[2 * (lo + 1):2 * hi], index_span=True)
        else:
            docs = json_read(path)
            if isinstance(docs, dict):
                if docs["count"] != len(docs["docs"]):
                    raise ValueError(f"Invalid raw document count for {suite}")
                docs = docs["docs"]
            count = len(docs)
            for n, doc in enumerate(docs, 1):
                if len(doc["token_ids"]) != doc["num_tokens"]:
                    raise ValueError(f"Invalid raw document shape {suite}:{n}")
                index.add_raw(Ref(suite, n), token_bytes(doc["token_ids"]), index_span=True)
        if count != expect:
            raise ValueError(f"Historical holdout census mismatch for {suite}: {count} != {expect}")


def add_transfer(index: Holdouts) -> None:
    union = V9 / "panels/union06.jsonl"
    wire = V9 / "panels/test6/wire.jsonl"
    tasks = V9 / "panels/test6/tasks.jsonl"
    index.source("v9_transfer_union", union, V9_UNION_SHA, 2358, final=1856, superseded=502)
    index.source("v9_transfer_wire", wire, V9_TRANSFER_WIRE_SHA, 1856, traces=1952)
    index.source("v9_transfer_tasks", tasks, V9_TRANSFER_TASK_SHA, 1856)
    transfer_case_ids = set()
    trace_count = 0
    for n, row in enumerate(json_rows(wire), 1):
        if row["case_id"] in transfer_case_ids:
            raise ValueError("Duplicate v9 wire case ID")
        transfer_case_ids.add(row["case_id"])
        ref = Ref("v9_transfer_wire", n)
        original = row["prefix"]
        if original[0] != 0:
            raise ValueError("Transfer prompt lacks its initial EOD")
        for trace in row["traces"]:
            trace_count += 1
            complete_prefix = trace["final_prefix"]
            generated = trace["generated"]
            hosts = trace["host_lengths"]
            if complete_prefix[:len(original)] != original or len(hosts) != len(generated) - 1:
                raise ValueError("Invalid transfer trace dimensions")
            length = len(original)
            for action, host in zip(generated[:-1], hosts, strict=True):
                if complete_prefix[length:length + len(action)] != action or host <= 0:
                    raise ValueError("Inconsistent transfer trace prefix")
                store(index.wire_prefixes, sha(token_bytes(complete_prefix[1:length])), ref)
                store(index.wire_endpoints, sha(token_bytes(complete_prefix[1:length] + action)), ref)
                length += len(action) + host
            if length != len(complete_prefix):
                raise ValueError("Transfer trace does not reach final prefix")
            store(index.wire_prefixes, sha(token_bytes(complete_prefix[1:])), ref)
            store(index.wire_endpoints, sha(token_bytes(complete_prefix[1:] + generated[-1])), ref)
    if len(transfer_case_ids) != 1856 or trace_count != 1952:
        raise ValueError("Unexpected v9 transfer wire census")
    unique_union = set()
    for n, row in enumerate(json_rows(union), 1):
        if row["id"] in unique_union:
            raise ValueError("Duplicate v9 union ID")
        unique_union.add(row["id"])
        index.add_messages(Ref("v9_transfer_union", n), row["messages"], strong=True)
    if len(unique_union) != 2358:
        raise ValueError("Unexpected v9 transfer union census")
    ids = set()
    for n, row in enumerate(json_rows(tasks), 1):
        ids.add(row["case_id"])
        ref = Ref("v9_transfer_tasks", n)
        for body in (row.get("target"), row.get("foil")):
            if not isinstance(body, str):
                continue
            if material(key := canonical(body), words=18, chars=100):
                store(index.answers, key, ref)
            if row["skill"] == "code":
                for code in tuple(code_bodies(body)) or (body,):
                    if material(compiled := canonical_code(code), words=12, chars=75):
                        store(index.code, compiled, ref)
    if ids != transfer_case_ids or n != len(ids):
        raise ValueError("V9 transfer source and wire rosters differ")


def add_reserves(index: Holdouts) -> None:
    manifest_path = RESERVES / "manifest.json"
    manifest = json_read(manifest_path, V9_RESERVE_MANIFEST_SHA)
    reserved = V9 / "work/proof1/reserved.jsonl"
    index.source("v9_future_rendered", reserved, V9_RESERVE_ROWS_SHA, 10366)
    for n, row in enumerate(json_rows(reserved), 1):
        index.add_messages(Ref("v9_future_rendered", n), row["messages"], strong=True)
    if n != 10_366 or manifest["reserved"] != n or manifest["reserved_rendered_sha256"] != V9_RESERVE_ROWS_SHA:
        raise ValueError("Unexpected future reservation source census")

    ledger = RESERVES / "reserve.tsv.gz"
    index.source("v9_future_coordinates", ledger, manifest["reserve_sha256"], 10_366)
    with gzip.open(ledger, "rt", encoding="ascii") as file:
        for n, line in enumerate(file, 1):
            _, _, _, prompt, family, _ = line.rstrip("\n").split("\t")
            ref = Ref("v9_future_coordinates", n)
            index.reserved_prompts.setdefault(bytes.fromhex(prompt), ref)
            index.reserved_families.setdefault(bytes.fromhex(family), ref)
    if n != 10_366:
        raise ValueError("Unexpected future reservation coordinate census")

    outside = manifest["outside_screen_future_partition"]
    index.source("v9_future_outside", manifest_path, V9_RESERVE_MANIFEST_SHA, 31)
    if len(outside) != 31:
        raise ValueError("Unexpected outside-screen future reservation census")
    for n, record in enumerate(outside, 1):
        ref = Ref("v9_future_outside", n)
        index.reserved_prompts.setdefault(bytes.fromhex(record["prompt"]), ref)
        index.reserved_families.setdefault(bytes.fromhex(record["family"]), ref)


def add_frozen(index: Holdouts) -> None:
    releases = (
        ("v5_frozen", V5 / "pt_cd2_v5/eval_exclusions.json",
         "01619f4fdfac959fc251c778063b3d5ae96f4475e415fdd122a17994fe8fd3e6"),
        ("v9_frozen", V9 / "release/r06b/posttrain/data/pt_cd2_v9_trial_01/eval_exclusions.json",
         V9_FROZEN_SHA),
    )
    for name, path, expect in releases:
        values = json_read(path, expect)
        fps = set(values["fingerprints"])
        if values["count"] != len(fps) or values["seed"] != 42 or values["cases_per_domain"] != 128:
            raise ValueError(f"Invalid frozen evaluation roster for {name}")
        index.source(name, path, expect, len(fps))
        for n, value in enumerate(sorted(fps), 1):
            index.frozen[bytes.fromhex(value)] = Ref(name, n)


def add_current_dev(index: Holdouts, tok, tables: Tables) -> None:
    from aro.train.posttrain_probes import load_probe_panel
    from aro.train.posttrain_worker import build_eval_panel_and_tasks

    corpus = V9 / "work/verified-corpus"
    inputs = json_read(AUDIT / "inputs.json", V5_INPUTS_SHA)
    check_path(corpus / "tokenizer.json", TOKENIZER_SHA)
    for name in ("dev.bin", "final.bin", "long_docs.json"):
        check_path(corpus / "eval" / name, inputs["b01_eval/" + name]["sha256"])
    check_path(corpus / "token_byte_lengths.bin", inputs["token_byte_lengths.bin"]["sha256"])
    probe = load_probe_panel(corpus / "eval/dev.bin", corpus / "token_byte_lengths.bin", TOKENIZER_SHA)
    if probe.digest() != DEV_PROBE_SHA:
        raise ValueError("B01 forward probe differs from its frozen identity")
    index.inventory["matched_dev_probe"] = {"rows": 1, "panel_sha256": DEV_PROBE_SHA}
    index.add_raw(Ref("matched_dev_probe", 1), token_bytes(probe.ids), index_span=True)
    panel, tasks, _, _ = build_eval_panel_and_tasks(
        tok, panel_id="aro_eval_dev_42", panel_kind="dev", cases_per_domain=128, seed=42,
        max_new_tokens=1024, model_max_seq_len=2048, tokenizer_path=corpus / "tokenizer.json",
        grounded_cases=128,
    )
    if len(panel.cases) != 1152 or panel.sha256() != DEV_PANEL_SHA:
        raise ValueError(f"Current development panel does not match the V9 matched roster: {panel.sha256()}")
    index.inventory["matched_dev"] = {
        "rows": len(panel.cases), "panel_sha256": DEV_PANEL_SHA,
        "case_domains": dict(Counter(case.domain for case in panel.cases)),
    }
    for n, case in enumerate(panel.cases, 1):
        if case.prompt_ids[0] != 0:
            raise ValueError("Development prompt lacks initial EOD")
        ref = Ref("matched_dev", n, case.domain)
        wire = token_bytes(case.prompt_ids[1:])
        store(index.wire_prefixes, sha(wire), ref)
        for alternate in (case.chosen_ids, case.rejected_ids):
            if alternate:
                if alternate[:len(case.prompt_ids)] != case.prompt_ids:
                    raise ValueError("Development preference branch diverges from prompt")
                store(index.wire_endpoints, sha(token_bytes(alternate[1:])), ref)
        prompt_body = tuple(case.prompt_ids[1:]) + (2,)
        for turn in parse_turns(prompt_body, tables):
            if turn.role == "user":
                index.add_prompt(ref, turn.content, strong=True)
        task = tasks.get(case.case_id)
        if task is not None:
            for k in ("golden_solution", "wrong_mutation"):
                target = task.private_key.get(k)
                if isinstance(target, str) and material(compiled := canonical_code(target), words=12, chars=75):
                    store(index.code, compiled, ref)


def find(index: Holdouts, table: Tables, row: tuple):
    idx, version, row_id, domain, source, score, wire, prompt, tokens, mask = row
    if (
        type(idx) is not int or idx <= 0 or type(score) is not int or score <= 0
        or not all(isinstance(s, str) and s for s in (version, row_id, domain, source))
        or not isinstance(tokens, bytes) or not isinstance(mask, bytes) or len(tokens) != 2 * len(mask)
        or len(mask) > 2047 or mask.count(1) != score or mask.count(0) + score != len(mask)
        or wire != sha(tokens + mask)
    ):
        raise ValueError("Invalid SQL row metadata, bytes, action count, or wire digest")
    body = struct.unpack(f"<{len(mask)}H", tokens)
    if max(body) >= len(table.decoded):
        raise ValueError("Token outside pinned B01 tokenizer")
    turns = tuple(parse_turns(body, table))
    action_turns = tuple(turn for turn in turns if turn.role == "assistant")
    mask_spans = tuple(m.span() for m in re.finditer(b"\x01+", mask))
    if (
        not action_turns or tuple((turn.start, turn.end) for turn in action_turns) != mask_spans
        or turns[-1].role != "assistant" or prompt != sha(tokens[:2 * action_turns[0].start])
    ):
        raise ValueError("Action spans or first prompt digest do not align with B01 roles")

    hits: set[tuple[str, Ref]] = set()

    def matches(channel: str, registry: dict, key) -> None:
        hits.update((channel, ref) for ref in copies(registry.get(key)))

    for turn in action_turns:
        prefix = prompt if turn is action_turns[0] else sha(tokens[:2 * turn.start])
        matches("held_generation_prefix", index.wire_prefixes, prefix)
        matches("held_complete_endpoint", index.wire_endpoints, sha(tokens[:2 * turn.end]))

    user_contents = [turn.content for turn in turns if turn.role == "user"]
    if not user_contents:
        raise ValueError("No user turn in packed conversation")
    closest_user = ""
    user_keys = set()

    for turn in turns:
        if turn.role == "user":
            closest_user = canonical(turn.content)
            user_keys.add(closest_user)
        if turn.role != "assistant":
            continue
        answer = canonical(turn.content)
        if answer:
            if closest_user:
                matches("public_joint", index.joints, (closest_user, answer))
            if len(answer) >= 100:
                matches("held_answer", index.answers, answer)
            # Match a standalone program by the exact code text, including indent.
            if domain in ("code", "tools") and len(turn.content) >= 75:
                matches("held_code", index.code, canonical_code(turn.content))
        for program in turn.codes:
            matches("held_code", index.code, canonical_code(program))

    if len(user_contents) > 1:
        user_keys.add(canonical("\n".join(user_contents)))

    for key in user_keys:
        if not key:
            continue
        matches("held_prompt", index.prompts, key)
        matches("public_prompt", index.public_prompts, key)
        terminal = key.rstrip("?.!").rstrip()
        if terminal != key and len(key) >= 30:
            matches("held_prompt", index.prompts, terminal)
            matches("public_prompt", index.public_prompts, terminal)
        hits.update(index.embedded_refs(key))

    for text in set(user_contents + ["\n".join(user_contents)]):
        norm = sha(plain(text).encode("utf-8"))
        matches("frozen_eval_fingerprint", index.frozen, norm)
        matches("future_reservation", index.reserved_prompts, norm)
        matches("future_reservation", index.reserved_families, reservation_family(text))

    asst_text = "\n".join(turn.content for turn in action_turns)
    xy_text = "\n".join(turn.content for turn in turns if turn.role in {"user", "assistant"})
    others_text = "\n---\n".join(f"{turn.role}:{turn.content}" for turn in turns if turn.role != "assistant")
    matches("frozen_eval_fingerprint", index.frozen, sha(others_text.encode("utf-8")))
    for text in (asst_text, xy_text):
        matches("frozen_eval_fingerprint", index.frozen, sha(plain(text).encode("utf-8")))

    # Whole short raw documents can be represented by one literal turn.
    # Test raw token spans including Unicode segmentation differences from the
    # decoded text checks. The held windows contain no role controls.
    for turn in turns:
        if turn.role != "tool":
            matches("held_token_document", index.token_docs, sha(tokens[2 * turn.start:2 * (turn.end - 1)]))
    width = RAW_WINDOW * 2
    last_raw = {}
    for offset in range(0, len(tokens) - width + 1, 2):
        key = tokens[offset:offset + width]
        item = index.raw_spans.get(key)
        if item is not None:
            for ref in copies(item):
                last_raw.setdefault(ref.suite, ref)
    hits.update(("held_raw_64_tokens", ref) for ref in last_raw.values())
    anchor = RAW_SHORT_ANCHOR * 2
    for offset in range(0, len(tokens) - RAW_SHORT_MIN * 2 + 1, 2):
        matches_short = index.raw_short.get(tokens[offset:offset + anchor], ())
        for raw, ref in matches_short:
            if tokens.startswith(raw, offset):
                hits.add(("held_short_document_embedded", ref))
    return hits


_INDEX = None
_TABLES = None
_SQL = None
_DB = None


def scan_part(bounds: tuple[int, int]) -> dict:
    lo, hi = bounds
    tally: Counter = Counter()
    exposures: Counter = Counter()
    evidence = []
    rolling = hashlib.sha256()
    with closing(read_db(_DB)) as db:
        for row in db.execute(_SQL, (lo, hi)):
            idx, version, row_id, domain, source, score, wire, prompt, _, mask = row
            try:
                hits = find(_INDEX, _TABLES, row)
            except (IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot check candidate idx={idx}: {exc}") from exc
            key = version, domain, source
            tally[key] += 1
            exposures[key] += score
            meta = json.dumps([idx, version, row_id, domain, source, score], ensure_ascii=True)
            rolling.update(meta.encode("ascii") + b"\x00" + wire + prompt)
            if hits:
                evidence.append((idx, version, domain, source, score, wire.hex(), sorted(hits)))
    return {
        "bounds": bounds, "tally": tally, "exposures": exposures,
        "evidence": evidence, "part_sha256": rolling.hexdigest(),
    }


def controls(index: Holdouts, tables: Tables, path: Path) -> dict:
    path_ref = AUDIT / "wire_witnesses.jsonl"
    check_path(path_ref, V5_WITNESSES_SHA)
    cases = [
        record for record in json_rows(path_ref)
        if record["kind"] == "tool_call_only" and record["source"] == "hermes"
        and record["scorable"] and record["matches"].get("final_target", {}).get("scheduled")
    ]
    if Counter(r["split"] for r in cases) != {"dev_capability": 19, "final_capability": 11}:
        raise ValueError("Unexpected historical contamination control count")
    results = []
    with closing(read_db(path)) as db:
        first, last, n = db.execute(
            "SELECT min(idx), max(idx), count(*) FROM records WHERE version = 'v5'",
        ).fetchone()
        if n != 773_628 or last - first + 1 != n:
            raise ValueError("Historical v5 SQLite ordering does not reconcile")
        for record in cases:
            _, old_ref = record["matches"]["final_target"]["ref"].split(":")
            _, held_ref = record["ref"].split(":")
            idx = first + int(old_ref) - 1
            row = db.execute(
                "SELECT idx,version,row_id,domain,source,score,wire,prompt,tokens,mask FROM records WHERE idx = ?",
                (idx,),
            ).fetchone()
            if row is None or row[1] != "v5":
                raise ValueError(f"No historical v5 source row for control idx {idx}")
            ref = Ref(record["split"], int(held_ref), "hermes")
            hits = find(index, tables, row)
            if ("held_complete_endpoint", ref) not in hits:
                raise ValueError(f"Failed to recover historical complete target control idx {idx}")
            results.append({"idx": idx, "wire_sha256": row[6].hex(), "target": record["ref"], "suite": ref.suite})
    return {"rows": len(cases), "recovered": len(results), "historical_witnesses_sha256": V5_WITNESSES_SHA, "matches": results}


def batches(db: sqlite3.Connection, table: str):
    query = db.execute(f'SELECT idx FROM "{table}" ORDER BY idx')
    while chunk := query.fetchmany(RANGESIZE):
        yield chunk[0][0], chunk[-1][0]


def queue(out: Path, table: str, db_path: Path, index: Holdouts, tables: Tables, jobs: int) -> dict:
    global _INDEX, _TABLES, _SQL, _DB
    _INDEX = index
    _TABLES = tables
    _SQL = (
        'SELECT idx,version,row_id,domain,source,score,wire,prompt,tokens,mask '
        f'FROM "{table}" WHERE idx BETWEEN ? AND ? ORDER BY idx'
    )
    _DB = db_path
    total: Counter = Counter()
    exposures: Counter = Counter()
    decision_rows: Counter = Counter()
    decision_scores: Counter = Counter()
    counts_by_suite: Counter = Counter()
    affected_strata: Counter = Counter()
    dropped_rows = dropped_scores = 0
    parts = []
    pending = time.monotonic()

    with closing(read_db(db_path)) as db:
        prepare = db.execute("PRAGMA data_version").fetchone()[0]
        expected_rows, expected_score = db.execute(f'SELECT count(*), sum(score) FROM "{table}"').fetchone()
        if not expected_rows or not expected_score:
            raise ValueError("Candidate table has no records or scored positions")
        group = list(batches(db, table))
        ctx = multiprocessing.get_context("fork")
        pool = ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) if jobs > 1 else None
        try:
            results = pool.map(scan_part, group) if pool is not None else map(scan_part, group)
            with (out / "drops.tsv.partial").open("w") as drops, (
                out / "evidence.jsonl.partial"
            ).open("w") as evidence:
                for result in results:
                    total.update(result["tally"])
                    exposures.update(result["exposures"])
                    parts.append({"range": result["bounds"], "sha256": result["part_sha256"]})
                    for idx, version, domain, source, score, wire, hits in result["evidence"]:
                        why = min((kind for kind, _ in hits), key=STRENGTH.__getitem__)
                        drops.write(f"{idx}\t{why}\n")
                        evidence.write(json.dumps({
                            "idx": idx, "version": version, "domain": domain, "source": source, "score": score,
                            "wire_sha256": wire, "reason": why, "targets": [
                                [kind, ref.suite, ref.index, ref.family] for kind, ref in hits
                            ],
                        }, sort_keys=True) + "\n")
                        dropped_rows += 1
                        dropped_scores += score
                        decision_rows[why] += 1
                        decision_scores[why] += score
                        affected_strata[(version, domain, source)] += 1
                        counts_by_suite.update({ref.suite for _, ref in hits})
                    current = time.monotonic()
                    if current - pending >= 30:
                        print(f"Scanned {sum(total.values()):,}/{expected_rows:,} SQL rows", flush=True)
                        pending = current
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)

        if db.execute("PRAGMA data_version").fetchone()[0] != prepare:
            raise ValueError("Candidate database changed while the release scan was running")
        if (sum(total.values()), sum(exposures.values())) != (expected_rows, expected_score):
            raise ValueError("Candidate rows or scored positions failed SQL reconciliation")

    return {
        "rows": expected_rows, "scored_tokens": expected_score,
        "excluded_rows": dropped_rows, "excluded_scored_tokens": dropped_scores,
        "primary_by_reason": {
            key: {"rows": value, "scored_tokens": decision_scores[key]} for key, value in sorted(decision_rows.items())
        },
        "affected_by_suite": dict(sorted(counts_by_suite.items())),
        "strata": [{
            "version": k[0], "domain": k[1], "source": k[2], "rows": total[k],
            "scored_tokens": exposures[k], "excluded_rows": affected_strata[k],
        } for k in sorted(total)],
        "partition_digests": parts,
    }


def main() -> int:
    os.umask(0o077)
    start = time.monotonic()
    code_sha = path_sha(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--controls-db", type=Path, default=HISTORICAL_DB)
    parser.add_argument("--expect-clean", action="store_true", help="Return 2 after reporting any excluded records")
    args = parser.parse_args()

    out = args.out.resolve()
    if not out.is_relative_to(WORK) or out == WORK:
        parser.error(f"--out must be a new subdirectory below {WORK.relative_to(ROOT)}")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.table) is None:
        parser.error("--table must be an unqualified ASCII identifier")
    if not args.db.is_file() or not args.controls_db.is_file():
        parser.error("Both candidate and control databases must exist")
    out.mkdir(parents=True, exist_ok=False)

    tok, tables = pinned_tables()
    index = Holdouts()
    add_old_suites(index, tok, tables)
    add_transfer(index)
    add_reserves(index)
    add_frozen(index)
    add_current_dev(index, tok, tables)
    index.near_index()
    historical = controls(index, tables, args.controls_db)
    print(f"Verified {len(index.inventory)} holdout artifacts and recovered 30 v5 controls", flush=True)

    run = queue(out, args.table, args.db, index, tables, args.jobs)
    if path_sha(Path(__file__)) != code_sha:
        raise ValueError("Boundary code changed during the scan")
    for filename in ("drops.tsv", "evidence.jsonl"):
        (out / (filename + ".partial")).rename(out / filename)
    summary = {
        "schema": SCHEMA, "status": "hits" if run["excluded_rows"] else "clean",
        "db": os.path.relpath(args.db.resolve(), ROOT), "table": args.table,
        "code_sha256": code_sha, "tokenizer_sha256": TOKENIZER_SHA,
        "inventory": index.inventory, "historical_positive_controls": historical,
        "policy": {
            "historical_splits": 19, "historical_split_rows": 57_960,
            "raw_step_tokens": RAW_STEP, "raw_window_tokens": RAW_WINDOW,
            "raw_short_document_min_tokens": RAW_SHORT_MIN,
            "scope": (
                "Exact B01 assistant generation prefixes and complete held assistant endpoints, "
                "normalized prompt and substantial answer or code identity, complete embedded prompts, "
                "frozen dev and locked fingerprints, future reservation prompt and family identity, "
                "whole raw token documents and sampled raw token spans, including FIM, "
                "public retention prose and the pinned forward probe."
            ),
            "remaining_limits": (
                "The mechanical scan cannot certify unrelated paraphrases. "
                "Raw excerpts under 95 identical B01 tokens may fall between sampled anchors."
            ),
        },
        "seconds": round(time.monotonic() - start, 2),
        "output_sha256": {name: path_sha(out / name) for name in ("drops.tsv", "evidence.jsonl")},
        **run,
    }
    (out / "summary.json.partial").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out / "summary.json.partial").rename(out / "summary.json")
    print(f"Scanned {run['rows']:,} rows, {run['scored_tokens']:,} scored tokens, {run['excluded_rows']:,} exclusions", flush=True)
    return 2 if args.expect_clean and run["excluded_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
