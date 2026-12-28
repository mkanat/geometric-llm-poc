"""Check every generated row in a CD2 preview or decoded scheduled population.

Use python -B -m tests.sft_template_census TRAIN_JSONL ORDERED_JSONL TOKENIZER_JSON.
This is an inert test over rendered inputs. For Python solutions it checks the
interface and constructs probes. A separate isolated execution is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

from aro.data.posttrain_python_checks import checks
from aro.data.scaling_corpus import load_verified_tokenizer, sha256_file
from tests.sft_actions import check_action_conversation
from tests.sft_chat import check_chat_conversation
from tests.sft_math import check_math_conversation
from tests.sft_wires import reader_wire

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tests.sft_actions import Message

_DOMAINS = {
    "local_code": "code",
    "local_code_broad": "code",
    "local_code_contract": "code",
    "local_chat": "chat",
    "local_if": "chat",
    "local_format_chat": "chat",
    "local_grounded": "grounded",
    "local_math": "math",
    "local_math_prim": "math",
    "local_math_word": "math",
    "local_python_tool": "tools",
    "local_tools": "tools",
}


class _Files(argparse.Namespace):
    preview: Path = Path()
    order: Path = Path()
    tokenizer: Path = Path()


class _Result(NamedTuple):
    family: str
    probes: int = 0
    examples: int = 0


def _python(source: str, uid: str, messages: Sequence[Message]) -> _Result:
    user, assistant = messages
    assert user.keys() == assistant.keys() == {"role", "content"}
    assert user["role"] == "user"
    assert assistant["role"] == "assistant"
    prompt, answer = user["content"], assistant["content"]
    assert isinstance(prompt, str)
    assert isinstance(answer, str)
    assert answer.startswith("```python\n")
    assert answer.endswith("```")
    program = answer.removeprefix("```python\n").removesuffix("```")
    family: int | str | None = None
    if source == "local_code_broad":
        # This recipe uses seed 42, offset 0, the basic stratum and 18 broad
        # strata in builder order. The family selects a solver, never an answer.
        assert re.fullmatch(r"broad_code_train_\d+", uid)
        family = (int(uid.rsplit("_", 1)[1]) - 1_400_042) // 100_000
        assert 0 <= family < 18
    elif source == "local_code_contract":
        match = re.fullmatch(r"contract_code_(\w+)_(prose|docstring|examples)_train_\d+", uid)
        assert match
        family = match[1]
    else:
        assert re.fullmatch(r"code_python_train_\d+", uid)
    result = checks(prompt, program, family)
    return _Result("basic" if family is None else str(family), result.probes, result.examples)


def _check(row: dict[str, object], source: str, uid: str) -> _Result:
    domain = row["domain"]
    assert _DOMAINS[source] == domain
    messages = cast("list[Message]", row["messages"])
    if domain == "code":
        return _python(source, uid, messages)
    if domain == "chat":
        family = check_chat_conversation(messages)
        assert (source == "local_format_chat") == (family == "notes")
        assert (source == "local_if") == family.startswith("brief_")
    elif domain == "math":
        family = check_math_conversation(messages)
        arithmetic = {"add-rationals", "linear", "product-subtract"}
        elementary = {"add", "subtract", "compare", "divide", "multiply", "gcd", "quotient", "remainder", "reduce"}
        assert (source == "local_math") == (family in arithmetic)
        assert (source == "local_math_prim") == (family in elementary)
    else:
        family = check_action_conversation(messages)
        expected = {"local_tools": "warehouse_", "local_python_tool": "python_", "local_grounded": "grounded_"}
        assert family.startswith(expected[source])
    return _Result(family)


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON field in demonstration")
    return obj


def census(preview: Path, order: Path, tokenizer: Path) -> dict[str, object]:  # noqa: PLR0914
    """Fail at the first unverified local row. Bind coverage to input bytes and ordered wires."""
    if not __debug__:
        raise RuntimeError("Template checks require Python assertions")
    sources: Counter[str] = Counter()
    tokenizer_digest = sha256_file(tokenizer)
    tok = load_verified_tokenizer(tokenizer, expected_sha256=tokenizer_digest)
    all_wires = hashlib.sha256()
    scores: Counter[str] = Counter()
    families: dict[str, Counter[str]] = defaultdict(Counter)
    inputs, ordered, wires = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    seen: set[str] = set()
    probes = examples = skipped = 0
    with preview.open("rb") as records, order.open("rb") as metadata:
        for n, (raw, key) in enumerate(zip(records, metadata, strict=True), 1):
            inputs.update(raw)
            ordered.update(key)
            row = cast("dict[str, object]", json.loads(raw, object_pairs_hook=_unique))
            src, uid, scored, wire, *_ = cast("tuple[str, str, int, str, *tuple[str, ...]]", json.loads(key))
            if (
                (src, uid, scored) != (row["source"], row["id"], row["scored_tokens"])
                or type(scored) is not int or scored <= 0 or type(row["scored_tokens"]) is not int
                or not re.fullmatch(r"[0-9a-f]{64}", wire)
            ):
                raise ValueError(f"Different record or invalid exposure at position {n}")
            try:
                measured = reader_wire(cast("list[Message]", row["messages"]), tok)
            except (AssertionError, IndexError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Malformed reader record at position {n} in {src}") from error
            if measured != (scored, wire):
                raise ValueError(f"Different rendered tokens or mask at position {n} in {src}")
            all_wires.update(bytes.fromhex(wire))
            if src != "local" and not src.startswith("local_"):
                skipped += 1
                continue
            if wire in seen:
                raise ValueError(f"Repeated generated wire at position {n}")
            seen.add(wire)
            wires.update(wire.encode())
            try:
                result = _check(row, src, uid)
            except (AssertionError, IndexError, KeyError, SyntaxError, TypeError, ValueError) as error:
                raise ValueError(f"Template check failed at position {n} in {src}") from error
            sources[src] += 1
            scores[src] += scored
            families[src][result.family] += 1
            probes += result.probes
            examples += result.examples
    if not sources:
        raise ValueError("No generated rows checked")
    return {
        "input_sha256": inputs.hexdigest(),
        "tokenizer_sha256": tokenizer_digest,
        "wire_sha256": all_wires.hexdigest(),
        "order_sha256": ordered.hexdigest(),
        "ordered_generated_wires_sha256": wires.hexdigest(),
        "sources": sources,
        "scores": scores,
        "families": families,
        "imports_skipped": skipped,
        "python_probes": probes,
        "python_examples": examples,
        "executed": False,
    }


def main() -> None:
    """Write one summary after checking every generated record."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("preview", type=Path)
    _ = parser.add_argument("order", type=Path)
    _ = parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args(namespace=_Files())
    report = census(args.preview, args.order, args.tokenizer)
    _ = sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
