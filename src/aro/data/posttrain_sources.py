"""Pinned post-training dataset source registry, adapters, and quarantine accounting (`POST_TRAINING.md` §3).

Reuses the v5 `chat_format` adapters for SmolTalk2, OpenThoughts3, and Synth-APIGen while adding
fail-closed adapters for OpenMathInstruct-2, Magicoder/OpenCodeInstruct, and UltraFeedback/Orca/local
preference pairs with explicit revision locking and quarantine counters.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    adapt_smoltalk2_row,
    render_training_record,
)
from aro.data.v5_recipe import V5_SOURCE_REVISIONS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tokenizers import Tokenizer

type PostTrainDomain = Literal["chat", "reasoning", "math", "code", "tools", "grounded", "preference"]

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#.-]*)\n(.*?)```", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", re.IGNORECASE)
_TRAILING_MATH_CLOSE_RE = re.compile(r"^(?:\$\$|\$|\\\)|\\\])*[ \t\r\n.!?;:]*$")

_LANG_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "java": "java",
    "c++": "cpp",
    "cpp": "cpp",
    "cxx": "cpp",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "sql": "sql",
}


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Pinned upstream dataset specification with verified 40-hex revision lock."""

    name: str
    domain: PostTrainDomain
    hf_repo: str
    hf_config: str | None
    hf_split: str
    hf_revision: str
    license_note: str

    def __post_init__(self) -> None:
        """Require a 40-hex commit SHA for every remote source."""
        if len(self.hf_revision) != 40 or any(c not in "0123456789abcdef" for c in self.hf_revision):
            raise ValueError(f"Source {self.name!r} requires a 40-hex revision SHA, got {self.hf_revision!r}")


# Pinned upstream revisions: v5 revisions reused directly; new post-training repos locked by SHA.
POSTTRAIN_SOURCES: dict[str, SourceSpec] = {
    "smoltalk2_magpie": SourceSpec(
        name="smoltalk2_magpie",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_smol_magpie_ultra_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_everyday": SourceSpec(
        name="smoltalk2_everyday",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_everyday_conversations_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_persona_if": SourceSpec(
        name="smoltalk2_persona_if",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="tulu_3_sft_personas_instruction_following_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk_constraints": SourceSpec(
        name="smoltalk_constraints",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk",
        hf_config="smol-constraints",
        hf_split="train",
        hf_revision="5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
        license_note="Apache-2.0",
    ),
    "smoltalk2_systemchats_nothink": SourceSpec(
        name="smoltalk2_systemchats_nothink",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_systemchats_30k_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_rewrite": SourceSpec(
        name="smoltalk2_rewrite",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_smol_rewrite_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_summarize": SourceSpec(
        name="smoltalk2_summarize",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_smol_summarize_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_table_gpt": SourceSpec(
        name="smoltalk2_table_gpt",
        domain="grounded",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="table_gpt_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "hotpotqa": SourceSpec(
        name="hotpotqa",
        domain="grounded",
        hf_repo="hotpotqa/hotpot_qa",
        hf_config="distractor",
        hf_split="train",
        hf_revision="1908d6afbbead072334abe2965f91bd2709910ab",
        license_note="CC-BY-SA-4.0",
    ),
    "smoltalk2_system_think": SourceSpec(
        name="smoltalk2_system_think",
        domain="reasoning",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_systemchats_Qwen3_32B_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_multiturn_think": SourceSpec(
        name="smoltalk2_multiturn_think",
        domain="reasoning",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="multi_turn_reasoning_if_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "openthoughts3": SourceSpec(
        name="openthoughts3",
        domain="reasoning",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="Mid",
        hf_split="OpenThoughts3_1.2M",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_hermes": SourceSpec(
        name="smoltalk2_hermes",
        domain="tools",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="hermes_function_calling_v1_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_smolagents": SourceSpec(
        name="smoltalk2_smolagents",
        domain="tools",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smolagents_toolcalling_traces_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "synth_apigen": SourceSpec(
        name="synth_apigen",
        domain="tools",
        hf_repo="argilla/Synth-APIGen-v0.1",
        hf_config=None,
        hf_split="train",
        hf_revision=V5_SOURCE_REVISIONS["argilla/Synth-APIGen-v0.1"],
        license_note="Apache-2.0",
    ),
    "openmathinstruct2": SourceSpec(
        name="openmathinstruct2",
        domain="math",
        hf_repo="nvidia/OpenMathInstruct-2",
        hf_config=None,
        hf_split="train_1M",
        hf_revision="469216e3f46f4dacf476b382e192485ea51a143e",
        license_note="CC-BY-4.0",
    ),
    "magicoder_oss": SourceSpec(
        name="magicoder_oss",
        domain="code",
        hf_repo="ise-uiuc/Magicoder-OSS-Instruct-75K",
        hf_config=None,
        hf_split="train",
        hf_revision="5f839b1f368a76b161028bb9edff055db34022b2",
        license_note="MIT",
    ),
    "opencodeinstruct": SourceSpec(
        name="opencodeinstruct",
        domain="code",
        hf_repo="nvidia/OpenCodeInstruct",
        hf_config=None,
        hf_split="train",
        hf_revision="8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
        license_note="CC-BY-4.0",
    ),
    "codefeedback": SourceSpec(
        name="codefeedback",
        domain="code",
        hf_repo="m-a-p/CodeFeedback-Filtered-Instruction",
        hf_config=None,
        hf_split="train",
        hf_revision="a08c213a9748c66c15d0225814be80a2e77adf4a",
        license_note="Apache-2.0",
    ),
    "ultrafeedback": SourceSpec(
        name="ultrafeedback",
        domain="preference",
        hf_repo="HuggingFaceH4/ultrafeedback_binarized",
        hf_config=None,
        hf_split="train_prefs",
        hf_revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        license_note="MIT",
    ),
    "orca_dpo": SourceSpec(
        name="orca_dpo",
        domain="preference",
        hf_repo="HuggingFaceH4/orca_dpo_pairs",
        hf_config=None,
        hf_split="train_prefs",
        hf_revision="31c9da6c8e51cf13a141ca1baa5f9f34470f0057",
        license_note="MIT",
    ),
}


@dataclass(frozen=True, slots=True)
class PreferencePair:
    """Validated preference pair sharing an identical prompt turn prefix."""

    pair_id: str
    source: str
    prompt_turns: tuple[ChatTurn, ...]
    chosen_turn: ChatTurn
    rejected_turn: ChatTurn
    chosen_conversation: ChatConversation
    rejected_conversation: ChatConversation
    score_gap: float | None = None
    chosen_body_ids: tuple[int, ...] | None = None
    chosen_final_span: tuple[int, int] | None = None
    rejected_body_ids: tuple[int, ...] | None = None
    rejected_final_span: tuple[int, int] | None = None


@dataclass(slots=True)
class QuarantineCounter:
    """Structured accept/quarantine tally across dataset adapters."""

    accepted: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def accept(self) -> None:
        """Record one accepted example."""
        self.accepted += 1

    def reject(self, reason: str) -> None:
        """Record one quarantined example under `reason`."""
        self.reasons[reason] = self.reasons.get(reason, 0) + 1


_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)")


def strip_outer_math_delims(raw: str) -> str:
    r"""Strip ONLY balanced outer math delimiters (`$$..$$`, `$..$`, `\(..\)`, `\[..\]`)."""
    s = raw.strip()
    changed = True
    while changed and s:
        changed = False
        for opener, closer in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if s.startswith(opener) and s.endswith(closer) and len(s) >= len(opener) + len(closer):
                s = s[len(opener) : len(s) - len(closer)].strip()
                changed = True
                break
    return s


def _canonical_math_answer(text: str) -> str | None:
    cleaned = strip_outer_math_delims(text).rstrip(".").strip()
    if any(tok in cleaned for tok in ("$", "\\(", "\\)", "\\[", "\\]")):
        return None
    cleaned = _THOUSANDS_RE.sub(lambda m: m.group(1).replace(",", ""), cleaned)
    if "," in cleaned or not cleaned:
        return None
    return " ".join(cleaned.split())


def _extract_balanced_boxed(text: str) -> tuple[list[str], int, bool]:
    out: list[str] = []
    marker = "\\boxed{"
    start = 0
    last_end = 0
    unclosed = False
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        pos = idx + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            out.append(text[idx + len(marker) : pos - 1])
            last_end = pos
        else:
            unclosed = True
        start = pos
    return out, last_end, unclosed


def _is_only_closing_math_trailer(raw: str) -> bool:
    s = raw.strip()
    return not s or _TRAILING_MATH_CLOSE_RE.match(s) is not None


def _is_only_opening_math_prefix(raw: str) -> bool:
    return raw.strip() in {"", "$", "$$", "\\(", "\\["}


def extract_terminal_math(text: str) -> tuple[str | None, str | None]:  # noqa: PLR0911, PLR0912
    """Strictly extract a single unambiguous terminal math answer (rejecting duplicates, alternatives, and trailers)."""
    boxed, last_end, unclosed = _extract_balanced_boxed(text)
    if unclosed:
        return None, "unclosed_boxed"
    final_matches = list(_FINAL_ANSWER_RE.finditer(text))
    if boxed:
        # Reject multiple `\boxed{...}` occurrences even if identical (`\boxed{12}\boxed{12}`).
        if len(boxed) > 1:
            return None, "multiple_boxed_answers"
        trailing = text[last_end:].strip()
        if not _is_only_closing_math_trailer(trailing):
            return None, "trailing_text_after_boxed"
        ans = boxed[0].strip()
        for fm in final_matches:
            raw_f = fm.group(1).strip()
            f_boxes, f_end, f_unclosed = _extract_balanced_boxed(raw_f)
            if f_unclosed:
                return None, "unclosed_boxed"
            if f_boxes:
                # Require the `Final Answer:` payload itself to contain ONLY the box (reject `99 or \boxed{12}`!).
                prefix_before_box = raw_f[: raw_f.find("\\boxed{")]
                suffix_after_box = raw_f[f_end:]
                if (
                    not _is_only_opening_math_prefix(prefix_before_box)
                    or not _is_only_closing_math_trailer(suffix_after_box)
                ):
                    return None, "conflicting_final_answers"
                cf = f_boxes[0].strip()
            else:
                cf = strip_outer_math_delims(raw_f).rstrip(".")
            if cf.rstrip(".") != strip_outer_math_delims(ans).rstrip("."):
                return None, "conflicting_final_answers"
        return ans, None
    if final_matches:
        if len(final_matches) > 1:
            return None, "multiple_final_answers"
        fm = final_matches[0]
        if not _is_only_closing_math_trailer(text[fm.end() :]):
            return None, "trailing_text_after_final_answer"
        return fm.group(1).strip(), None
    return None, "missing_final_answer"


def _accept(counter: QuarantineCounter | None) -> None:
    if counter is not None:
        counter.accept()


def _reject(counter: QuarantineCounter | None, reason: str) -> None:
    if counter is not None:
        counter.reject(reason)


def adapt_math(
    row: Mapping[str, object],
    *,
    for_rl: bool = False,
    counter: QuarantineCounter | None = None,
) -> ChatConversation | None:
    """Adapt an OpenMathInstruct-2 row, verifying extracted answer against original ground truth."""
    problem = row.get("problem")
    solution = row.get("generated_solution")
    expected = row.get("expected_answer")
    if (
        not isinstance(problem, str)
        or not isinstance(solution, str)
        or not isinstance(expected, str)
        or not problem.strip()
        or not solution.strip()
        or not expected.strip()
    ):
        _reject(counter, "missing_fields")
        return None
    is_majority = bool(row.get("majority_vote_only", False)) or str(
        row.get("problem_source", "")
    ).startswith("augmented")
    if for_rl and is_majority:
        _reject(counter, "majority_vote_quarantined_from_rl")
        return None
    raw_extracted, err = extract_terminal_math(solution)
    extracted = _canonical_math_answer(raw_extracted) if err is None and raw_extracted is not None else None
    exp_canon = _canonical_math_answer(expected)
    if extracted is None or exp_canon is None or extracted != exp_canon:
        _reject(counter, "answer_mismatch")
        return None
    _accept(counter)
    return ChatConversation(
        turns=(
            ChatTurn(role="user", content=problem.strip()),
            ChatTurn(role="assistant", content=solution.strip()),
        )
    )


def _detect_code_language(solution: str, hint: str | None) -> str | None:
    fences = cast("list[tuple[str, str]]", _CODE_FENCE_RE.findall(solution))
    for tag, body in fences:
        norm = _LANG_ALIASES.get(tag.strip().lower())
        if norm is not None and body.strip():
            return norm
    if hint is not None:
        return _LANG_ALIASES.get(hint.strip().lower())
    return None


_PASS_STRINGS: frozenset[str] = frozenset({"pass", "passed", "true", "ok", "success"})


def _is_passing_test_entry(item: object) -> bool:  # noqa: PLR0911
    """Explicit allowlist for passing OpenCodeInstruct test_results entries."""
    if isinstance(item, bool):
        return item is True
    if isinstance(item, (int, float)):
        return item == 1
    if isinstance(item, str):
        return item.strip().lower() in _PASS_STRINGS
    if isinstance(item, dict):
        d = cast("dict[str, object]", item)
        checked = False
        if "passed" in d:
            checked = True
            if d["passed"] is not True:
                return False
        for key in ("status", "verdict", "result"):
            if key in d:
                checked = True
                val = d[key]
                if isinstance(val, bool):
                    if val is not True:
                        return False
                elif isinstance(val, str):
                    if val.strip().lower() not in _PASS_STRINGS:
                        return False
                else:
                    return False
        return checked
    return False


def _passes_opencodeinstruct_tests(row: Mapping[str, object]) -> bool:  # noqa: PLR0911, PLR0912
    """Require explicit allowlisted passing unit-test evidence for OpenCodeInstruct rows."""
    score_raw = row.get("average_test_score")
    tests_raw = row.get("tests_list") if "tests_list" in row else row.get("unit_tests")
    results_raw = row.get("test_results") if "test_results" in row else row.get("execution_results")
    status_raw = row.get("tests_execution_status")
    has_evidence = False
    if score_raw is not None:
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float, str)):
            return False
        try:
            score_f = float(score_raw)
        except ValueError:
            return False
        if score_f != 1.0:  # noqa: RUF069
            return False
        has_evidence = True
    if results_raw is not None:
        if not isinstance(results_raw, list) or not results_raw:
            return False
        if not all(_is_passing_test_entry(item) for item in cast("list[object]", results_raw)):
            return False
        has_evidence = True
    if status_raw is not None:
        parsed_status: object = status_raw
        if isinstance(status_raw, str):
            try:
                parsed_status = cast("object", json.loads(status_raw))
            except ValueError:
                return False
        if not isinstance(parsed_status, list) or not parsed_status:
            return False
        if not all(_is_passing_test_entry(item) for item in cast("list[object]", parsed_status)):
            return False
        has_evidence = True
    if isinstance(tests_raw, list) and not tests_raw:
        return False
    return has_evidence


_CONCISE_CODE_BLOAT_MARKERS: tuple[str, ...] = (
    ":param ",
    ":return",
    ":rtype",
    "Args:",
    "Returns:",
    '"""',
    "'''",
)
_CONCISE_CODE_MAX_CHARS = 1_400
_CONCISE_PYTHON_MAX_CHARS = 1_200
_CONCISE_CODE_MAX_LINES = 35
_CONCISE_CODE_MAX_PROSE_CHARS = 120
_DOC_OR_EXPLAIN_REQUEST_RE = re.compile(
    r"(?:\b(?:docstrings?|documentation|well[- ]documented"
    + r"|document\s+(?:the|your|this|each)\s+(?:code|function|class|method|solution)"
    + r"|explain(?:ing|s)?|explanations?|walkthrough|commentary|step[- ]by[- ]step"
    + r"|describe\s+(?:how|the\s+approach|your\s+solution)|sphinx|args\s+and\s+returns|help)\b"
    + r"|__doc__)",
    re.IGNORECASE,
)


_PY_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_SAFE_ALGO_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "abc",
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "sys",
        "time",
        "typing",
    }
)


def _uses_docstring_introspection(tree: ast.AST, code: str) -> bool:
    """Allow stripping ONLY on pure algorithmic code without arbitrary imports, subclasses, or docstring access."""
    if "__doc__" in code:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".", 1)[0] not in _SAFE_ALGO_IMPORT_ROOTS for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".", 1)[0] not in _SAFE_ALGO_IMPORT_ROOTS:
                return True
        elif isinstance(node, ast.ClassDef) and node.bases:
            return True
        elif isinstance(node, ast.Name) and node.id in {"help", "__doc__", "getattr", "shortDescription"}:
            return True
        elif isinstance(node, ast.Attribute) and node.attr in {"__doc__", "getdoc", "help", "shortDescription"}:
            return True
    return False


def _strip_python_docstrings(code: str) -> str | None:
    """Strip module, class, and function docstrings using `ast.parse` while preserving comments and syntax."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if _uses_docstring_introspection(tree, code):
        return None
    lines = _PY_LINE_SPLIT_RE.split(code)
    drop_lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if len(node.body) <= 1:
            continue
        first = node.body[0]
        if not (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        start_ln = first.lineno
        end_ln = first.end_lineno or start_ln
        if not isinstance(node, ast.Module) and start_ln <= node.lineno:
            continue
        start_prefix = lines[start_ln - 1].encode("utf-8")[: first.col_offset].decode("utf-8", errors="strict")
        if start_prefix.strip():
            continue
        end_col = first.end_col_offset
        if end_col is not None:
            end_suffix = lines[end_ln - 1].encode("utf-8")[end_col:].decode("utf-8", errors="strict")
            if end_suffix.strip():
                continue
        for ln_idx in range(start_ln - 1, end_ln):
            drop_lines.add(ln_idx)
        if end_ln < len(lines) and not lines[end_ln].strip():
            drop_lines.add(end_ln)

    cleaned = "\n".join(ln.rstrip() for idx, ln in enumerate(lines) if idx not in drop_lines).strip("\n")
    try:
        _ = ast.parse(cleaned)
    except SyntaxError:  # pragma: no cover - guarded by standalone statement check above
        return None
    return cleaned


def is_concise_code_conversation(conv: ChatConversation) -> bool:
    """Return True when the final assistant reply is a concise executable code block without docstring bloat."""
    last = conv.turns[-1]
    if last.role != "assistant" or last.think is not None or last.tool_calls:
        return False
    text = last.content.strip()
    if len(text) > _CONCISE_CODE_MAX_CHARS:
        return False
    matches = list(_CODE_FENCE_RE.finditer(text))
    if len(matches) != 1:
        return False
    m = matches[0]
    body = m.group(2).strip()
    if not body or len(body.splitlines()) > _CONCISE_CODE_MAX_LINES:
        return False
    before = text[: m.start()].strip()
    after = text[m.end() :].strip()
    if len(before) + len(after) > _CONCISE_CODE_MAX_PROSE_CHARS:
        return False
    if before and len([ln for ln in before.splitlines() if ln.strip()]) > 1:
        return False
    if after and len([ln for ln in after.splitlines() if ln.strip()]) > 1:
        return False
    return not any(marker in body for marker in _CONCISE_CODE_BLOAT_MARKERS)


def make_concise_python_conversation(conv: ChatConversation) -> ChatConversation | None:  # noqa: PLR0911
    """Convert a passing Python code conversation into a concise code-only block when no docs/explanation were requested."""
    last = conv.turns[-1]
    if last.role != "assistant" or last.think is not None or last.tool_calls:
        return None
    user_text = "\n".join(t.content for t in conv.turns[:-1] if t.role == "user")
    if not user_text.strip() or _DOC_OR_EXPLAIN_REQUEST_RE.search(user_text) is not None:
        return None
    matches = list(_CODE_FENCE_RE.finditer(last.content))
    if len(matches) != 1:
        return None
    m = matches[0]
    if _LANG_ALIASES.get(m.group(1).strip().lower()) != "python":
        return None
    raw_code = m.group(2).strip("\r\n")
    if not raw_code.strip():
        return None
    cleaned = _strip_python_docstrings(raw_code)
    if cleaned is None:
        return None
    rendered = f"```python\n{cleaned}\n```"
    if len(rendered) > _CONCISE_PYTHON_MAX_CHARS or len(cleaned.splitlines()) > _CONCISE_CODE_MAX_LINES:
        return None
    out = ChatConversation(turns=(*conv.turns[:-1], ChatTurn(role="assistant", content=rendered)))
    return out if is_concise_code_conversation(out) else None


def adapt_code(  # noqa: PLR0911
    row: Mapping[str, object],
    *,
    source_name: str = "",
    counter: QuarantineCounter | None = None,
) -> tuple[ChatConversation, str] | None:
    """Adapt a Magicoder OSS (`problem`/`solution`) or OpenCodeInstruct (`input`/`output`) row."""
    prompt = row.get("problem") if "problem" in row else row.get("input")
    solution = row.get("solution") if "solution" in row else row.get("output")
    hint_raw = row.get("lang") if "lang" in row else row.get("language")
    hint = hint_raw if isinstance(hint_raw, str) else None
    if (
        not isinstance(prompt, str)
        or not isinstance(solution, str)
        or not prompt.strip()
        or not solution.strip()
    ):
        _reject(counter, "missing_fields")
        return None
    lang = _detect_code_language(solution, hint)
    if lang is None:
        _reject(counter, "unverified_language")
        return None
    has_test_fields = any(
        k in row
        for k in (
            "average_test_score",
            "test_results",
            "execution_results",
            "tests_execution_status",
            "tests_list",
        )
    )
    if source_name == "opencodeinstruct" or has_test_fields:
        if source_name == "opencodeinstruct" and lang != "python":
            _reject(counter, "non_python_opencodeinstruct")
            return None
        if not _passes_opencodeinstruct_tests(row):
            _reject(counter, "failed_or_missing_code_tests")
            return None
    _accept(counter)
    conv = ChatConversation(
        turns=(
            ChatTurn(role="user", content=prompt.strip()),
            ChatTurn(role="assistant", content=solution.strip()),
        )
    )
    return conv, lang


_CODEFEEDBACK_OVERLAP_MARKERS: tuple[str, ...] = ("magicoder", "oss-instruct", "oss_instruct")


def adapt_codefeedback(  # noqa: PLR0911
    row: Mapping[str, object],
    counter: QuarantineCounter | None = None,
) -> tuple[ChatConversation, str] | None:
    """Adapt a `CodeFeedback-Filtered-Instruction` row, rejecting Magicoder/OSS-Instruct overlap."""
    resource = row.get("resource")
    if isinstance(resource, str):
        res_l = resource.lower()
        if any(marker in res_l for marker in _CODEFEEDBACK_OVERLAP_MARKERS):
            _reject(counter, "overlapping_magicoder_resource")
            return None
    query = row.get("query")
    answer = row.get("answer")
    if (
        not isinstance(query, str)
        or not isinstance(answer, str)
        or not query.strip()
        or not answer.strip()
    ):
        _reject(counter, "missing_fields")
        return None
    lang_raw = row.get("lang")
    hint_lang: str | None = None
    if isinstance(lang_raw, str) and lang_raw.strip():
        hint_lang = _LANG_ALIASES.get(lang_raw.strip().lower())
        if hint_lang is None:
            _reject(counter, "unverified_language")
            return None
    fences = cast("list[tuple[str, str]]", _CODE_FENCE_RE.findall(answer))
    matched_lang: str | None = None
    for tag, body in fences:
        if not body.strip():
            continue
        fence_lang = _LANG_ALIASES.get(tag.strip().lower())
        if hint_lang is not None:
            if fence_lang == hint_lang:
                matched_lang = hint_lang
                break
        elif fence_lang is not None:
            matched_lang = fence_lang
            break
    if matched_lang is None:
        _reject(counter, "missing_or_mismatched_code_fence")
        return None
    _accept(counter)
    conv = ChatConversation(
        turns=(
            ChatTurn(role="user", content=query.strip()),
            ChatTurn(role="assistant", content=answer.strip()),
        )
    )
    return conv, matched_lang


def adapt_hotpotqa(  # noqa: PLR0911, PLR0912, PLR0914
    row: Mapping[str, object],
    counter: QuarantineCounter | None = None,
) -> ChatConversation | None:
    """Adapt a HotpotQA distractor row into multi-doc `[DOC-XX]` grounded QA with verified supporting facts."""
    question = row.get("question")
    answer = row.get("answer")
    ctx_raw = row.get("context")
    sf_raw = row.get("supporting_facts")
    if (
        not isinstance(question, str)
        or not isinstance(answer, str)
        or not question.strip()
        or not answer.strip()
        or not isinstance(ctx_raw, dict)
        or not isinstance(sf_raw, dict)
    ):
        _reject(counter, "missing_fields")
        return None
    ctx = cast("Mapping[str, object]", ctx_raw)
    sf = cast("Mapping[str, object]", sf_raw)
    ctx_titles = ctx.get("title")
    ctx_sents = ctx.get("sentences")
    sf_titles = sf.get("title")
    sf_sids = sf.get("sent_id")
    if (
        not isinstance(ctx_titles, list)
        or not isinstance(ctx_sents, list)
        or not isinstance(sf_titles, list)
        or not isinstance(sf_sids, list)
    ):
        _reject(counter, "invalid_context_schema")
        return None
    ctx_t_list = cast("list[object]", ctx_titles)
    ctx_s_list = cast("list[object]", ctx_sents)
    sf_t_list = cast("list[object]", sf_titles)
    sf_s_list = cast("list[object]", sf_sids)
    if (
        not ctx_t_list
        or len(ctx_t_list) != len(ctx_s_list)
        or not sf_t_list
        or len(sf_t_list) != len(sf_s_list)
    ):
        _reject(counter, "invalid_context_schema")
        return None

    docs_by_title: dict[str, list[str]] = {}
    doc_lines: list[str] = []
    doc_order: list[tuple[str, str]] = []
    for idx, (t_obj, s_obj) in enumerate(zip(ctx_t_list, ctx_s_list, strict=True)):
        if not isinstance(t_obj, str) or not t_obj.strip() or not isinstance(s_obj, list):
            _reject(counter, "invalid_context_schema")
            return None
        s_list = cast("list[object]", s_obj)
        sents = [s.strip() for s in s_list if isinstance(s, str)]
        if len(sents) != len(s_list) or not any(sents):
            _reject(counter, "invalid_context_schema")
            return None
        title = t_obj.strip()
        doc_id = f"DOC-{idx + 1:02d}"
        docs_by_title[title] = sents
        doc_order.append((doc_id, title))
        doc_lines.append(f"[{doc_id}] {title}: {' '.join(s for s in sents if s)}")

    sup_title_set: set[str] = set()
    for st_obj, sid_obj in zip(sf_t_list, sf_s_list, strict=True):
        if not isinstance(st_obj, str) or isinstance(sid_obj, bool) or not isinstance(sid_obj, int):
            _reject(counter, "invalid_supporting_facts")
            return None
        entry = docs_by_title.get(st_obj.strip())
        if entry is None or not (0 <= sid_obj < len(entry)) or not entry[sid_obj]:
            _reject(counter, "missing_supporting_fact_in_context")
            return None
        sup_title_set.add(st_obj.strip())

    sup_docs = [(doc_id, title) for doc_id, title in doc_order if title in sup_title_set]
    sup_ids = [doc_id for doc_id, _ in sup_docs]
    q_clean = question.strip()
    a_clean = answer.strip()
    key_seed = str(row.get("id", q_clean))
    style = int.from_bytes(hashlib.blake2b(key_seed.encode("utf-8"), digest_size=2).digest(), "little") % 2
    docs_block = "\n".join(doc_lines)
    if style == 0:
        prompt = (
            f"{docs_block}\n\n"
            f"Using only the documents above, answer the question concisely and cite the supporting document IDs.\n"
            f"Question: {q_clean}"
        )
        cite_str = ", ".join(f"{did} ({t})" for did, t in sup_docs)
        reply = f"{a_clean}\nSources: {cite_str}"
    else:
        prompt = (
            f"{docs_block}\n\n"
            f'Using only the documents above, answer the question in JSON: {{"answer": <str>, "evidence_ids": [<DOC IDs>]}}.\n'
            f"Question: {q_clean}"
        )
        reply = json.dumps({"answer": a_clean, "evidence_ids": sup_ids}, ensure_ascii=False, separators=(",", ":"))
    _accept(counter)
    return ChatConversation(
        turns=(
            ChatTurn(role="user", content=prompt),
            ChatTurn(role="assistant", content=reply),
        )
    )


def _extract_string_pair_turns(
    row: Mapping[str, object],
) -> tuple[tuple[ChatTurn, ...], ChatTurn, ChatTurn] | None:
    chosen_raw = row.get("chosen")
    rejected_raw = row.get("rejected")
    question = row.get("question")
    if (
        isinstance(question, str)
        and question.strip()
        and isinstance(chosen_raw, str)
        and isinstance(rejected_raw, str)
        and chosen_raw.strip()
        and rejected_raw.strip()
    ):
        sys_raw = row.get("system")
        prefix: list[ChatTurn] = []
        if isinstance(sys_raw, str) and sys_raw.strip():
            prefix.append(ChatTurn(role="system", content=sys_raw.strip()))
        prefix.append(ChatTurn(role="user", content=question.strip()))
        return (
            tuple(prefix),
            ChatTurn(role="assistant", content=chosen_raw.strip()),
            ChatTurn(role="assistant", content=rejected_raw.strip()),
        )
    return None


def _stable_pair_id(source: str, c_conv: ChatConversation, r_conv: ChatConversation) -> str:
    payload = {
        "source": source,
        "prompt": [(t.role, t.content) for t in c_conv.turns[:-1]],
        "chosen": (c_conv.turns[-1].think, c_conv.turns[-1].content),
        "rejected": (r_conv.turns[-1].think, r_conv.turns[-1].content),
    }
    h16 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return f"{source}:{h16}"


def build_validated_preference_pair(  # noqa: PLR0911, PLR0913
    prompt_turns: tuple[ChatTurn, ...],
    chosen_turn: ChatTurn,
    rejected_turn: ChatTurn,
    *,
    source: str,
    score_gap: float | None = None,
    pair_id: str | None = None,
    max_length_ratio: float = 2.0,
    tok: Tokenizer | None = None,
    max_slot_len: int | None = None,
    counter: QuarantineCounter | None = None,
    chosen_conversation: ChatConversation | None = None,
    rejected_conversation: ChatConversation | None = None,
) -> PreferencePair | None:
    """Validate and optionally pre-render a preference pair once (length ratio + optional slot-length cap)."""
    if chosen_turn == rejected_turn or chosen_turn.tool_calls or rejected_turn.tool_calls:
        _reject(counter, "identical_or_tool_pair")
        return None
    if (chosen_turn.think is None) != (rejected_turn.think is None):
        _reject(counter, "think_mode_mismatch")
        return None
    c_conv = (
        chosen_conversation
        if chosen_conversation is not None
        else ChatConversation(turns=(*prompt_turns, chosen_turn))
    )
    r_conv = (
        rejected_conversation
        if rejected_conversation is not None
        else ChatConversation(turns=(*prompt_turns, rejected_turn))
    )
    c_body: tuple[int, ...] | None = None
    c_span: tuple[int, int] | None = None
    r_body: tuple[int, ...] | None = None
    r_span: tuple[int, int] | None = None
    if tok is not None:
        c_rec = render_training_record(tok, c_conv)
        r_rec = render_training_record(tok, r_conv)
        c_body = c_rec.record.body_ids
        r_body = r_rec.record.body_ids
        c_span = c_rec.assistant_spans[-1]
        r_span = r_rec.assistant_spans[-1]
        if max_slot_len is not None and 1 + len(c_body) + 1 + len(r_body) + 1 > max_slot_len + 1:
            _reject(counter, "overlength_pair")
            return None
        c_len = max(1, c_span[1] - c_span[0])
        r_len = max(1, r_span[1] - r_span[0])
    else:
        c_len = max(1, len(chosen_turn.content) + len(chosen_turn.think or ""))
        r_len = max(1, len(rejected_turn.content) + len(rejected_turn.think or ""))
    ratio = max(c_len / r_len, r_len / c_len)
    if ratio > max_length_ratio:
        _reject(counter, "length_ratio_exceeded")
        return None
    _accept(counter)
    resolved_pid = (
        pair_id
        if pair_id is not None and pair_id.strip()
        else _stable_pair_id(source, c_conv, r_conv)
    )
    return PreferencePair(
        pair_id=resolved_pid,
        source=source,
        prompt_turns=prompt_turns,
        chosen_turn=chosen_turn,
        rejected_turn=rejected_turn,
        chosen_conversation=c_conv,
        rejected_conversation=r_conv,
        score_gap=score_gap,
        chosen_body_ids=c_body,
        chosen_final_span=c_span,
        rejected_body_ids=r_body,
        rejected_final_span=r_span,
    )


def adapt_pair(  # noqa: PLR0911, PLR0913
    row: Mapping[str, object],
    *,
    source: str = "unknown",
    min_score_gap: float = 2.0,
    max_length_ratio: float = 2.0,
    tok: Tokenizer | None = None,
    max_slot_len: int | None = None,
    require_scores: bool | None = None,
    counter: QuarantineCounter | None = None,
) -> PreferencePair | None:
    """Adapt UltraFeedback/Orca/local preference rows with strict score, think, and token-length checks."""
    must_have_scores = (source == "ultrafeedback") if require_scores is None else require_scores
    score_c = row.get("score_chosen")
    score_r = row.get("score_rejected")
    has_scores = (
        isinstance(score_c, (int, float))
        and not isinstance(score_c, bool)
        and isinstance(score_r, (int, float))
        and not isinstance(score_r, bool)
    )
    if must_have_scores and not has_scores:
        _reject(counter, "missing_scores")
        return None
    score_gap: float | None = None
    if has_scores:
        sc_f = float(cast("float", score_c))
        sr_f = float(cast("float", score_r))
        if not (math.isfinite(sc_f) and math.isfinite(sr_f)):
            _reject(counter, "nonfinite_scores")
            return None
        score_gap = sc_f - sr_f
        if score_gap < min_score_gap:
            _reject(counter, "score_gap_too_small")
            return None

    chosen_raw = row.get("chosen")
    rejected_raw = row.get("rejected")
    if isinstance(chosen_raw, list) and isinstance(rejected_raw, list):
        c_conv = adapt_smoltalk2_row({"messages": cast("list[object]", chosen_raw)})
        r_conv = adapt_smoltalk2_row({"messages": cast("list[object]", rejected_raw)})
        if c_conv is None or r_conv is None:
            _reject(counter, "invalid_pair_schema")
            return None
        if c_conv.turns[:-1] != r_conv.turns[:-1]:
            _reject(counter, "prompt_mismatch")
            return None
        prompt_turns, chosen_turn, rejected_turn = c_conv.turns[:-1], c_conv.turns[-1], r_conv.turns[-1]
    else:
        extracted = _extract_string_pair_turns(row)
        if extracted is None:
            _reject(counter, "invalid_pair_schema")
            return None
        prompt_turns, chosen_turn, rejected_turn = extracted
        c_conv = None
        r_conv = None
    raw_pid = row.get("pair_id")
    pid = str(raw_pid) if raw_pid is not None and str(raw_pid).strip() else None
    return build_validated_preference_pair(
        prompt_turns,
        chosen_turn,
        rejected_turn,
        source=source,
        score_gap=score_gap,
        pair_id=pid,
        max_length_ratio=max_length_ratio,
        tok=tok,
        max_slot_len=max_slot_len,
        counter=counter,
        chosen_conversation=c_conv,
        rejected_conversation=r_conv,
    )


__all__ = [
    "POSTTRAIN_SOURCES",
    "PostTrainDomain",
    "PreferencePair",
    "QuarantineCounter",
    "SourceSpec",
    "adapt_code",
    "adapt_codefeedback",
    "adapt_hotpotqa",
    "adapt_math",
    "adapt_pair",
    "build_validated_preference_pair",
    "extract_terminal_math",
    "is_concise_code_conversation",
    "make_concise_python_conversation",
    "strip_outer_math_delims",
]
