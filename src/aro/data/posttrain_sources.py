"""Pinned post-training dataset source registry, adapters, and quarantine accounting (`POST_TRAINING.md` §3).

Reuses the v5 `chat_format` adapters for SmolTalk2, OpenThoughts3, and Synth-APIGen while adding
fail-closed adapters for OpenMathInstruct-2, Magicoder/OpenCodeInstruct, and UltraFeedback/Orca/local
preference pairs with explicit revision locking and quarantine counters.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import symtable
import sys
import tempfile
import warnings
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
    from collections.abc import Mapping, Sequence

    from tokenizers import Tokenizer

type PostTrainDomain = Literal["chat", "reasoning", "math", "code", "tools", "grounded", "preference"]
type MathProblemSourceKind = Literal["augmented_gsm8k", "augmented_math", "raw_gsm8k", "raw_math", "other"]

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
    "no_robots": SourceSpec(
        name="no_robots",
        domain="chat",
        hf_repo="allenai/tulu-3-sft-mixture",
        hf_config=None,
        hf_split="train",
        hf_revision="b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
        license_note="HuggingFaceH4/no_robots via Tulu 3. CC-BY-NC-4.0",
    ),
    "tulu3_wildchat": SourceSpec(
        name="tulu3_wildchat",
        domain="chat",
        hf_repo="allenai/tulu-3-sft-mixture",
        hf_config=None,
        hf_split="train",
        hf_revision="b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
        license_note="WildChat via Tulu 3. Preserve upstream terms and attribution.",
    ),
    "tulu3_oasst1": SourceSpec(
        name="tulu3_oasst1",
        domain="chat",
        hf_repo="allenai/tulu-3-sft-mixture",
        hf_config=None,
        hf_split="train",
        hf_revision="b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
        license_note="OpenAssistant OASST1 via Tulu 3. Preserve upstream terms and attribution.",
    ),
    "helpsteer2": SourceSpec(
        name="helpsteer2",
        domain="chat",
        hf_repo="nvidia/HelpSteer2",
        hf_config=None,
        hf_split="train",
        hf_revision="990b2711a36180dd19d9c94b8627844866f8982a",
        license_note="NVIDIA HelpSteer2. CC-BY-4.0",
    ),
    "squad_evidence": SourceSpec(
        name="squad_evidence",
        domain="chat",
        hf_repo="rajpurkar/squad",
        hf_config="plain_text",
        hf_split="train",
        hf_revision="7b6d24c440a36b6815f21b70d25016731768db1f",
        license_note="SQuAD 1.1, Rajpurkar et al. Adapted extraction and quotation prompts. CC-BY-SA-4.0",
    ),
    "smoltalk2_magpie": SourceSpec(
        name="smoltalk2_magpie",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="smoltalk_smollm3_smol_magpie_ultra_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="Apache-2.0",
    ),
    "smoltalk2_openhermes": SourceSpec(
        name="smoltalk2_openhermes",
        domain="chat",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_split="OpenHermes_2.5_no_think",
        hf_revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        license_note="OpenHermes 2.5 via SmolTalk2. Apache-2.0",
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
        hf_split="train_2M",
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


_TULU_SUBSETS = {
    "no_robots": "ai2-adapt-dev/no_robots_converted_",
    "tulu3_wildchat": "ai2-adapt-dev/tulu_v3.9_wildchat_100k_",
    "tulu3_oasst1": "oasst1_",
}
CURATED_CHAT_SOURCES = frozenset({*_TULU_SUBSETS, "helpsteer2", "squad_evidence", "smoltalk2_openhermes"})
_EVIDENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"])')
_EVIDENCE_INSTRUCTIONS = (
    "Use the passage to answer the question. Give a short answer, then copy the supporting sentence on a new line.",
    "Answer briefly using only the text. On the next line, quote one complete sentence that supports your answer.",
    "Find the answer in the excerpt. Write it on one line and give the sentence it came from on the next.",
    "Return two lines. First give the answer as it appears in the passage. Then give the full sentence containing it.",
)


def _text_pair(prompt: str, answer: str) -> ChatConversation:
    return ChatConversation((ChatTurn(role="user", content=prompt), ChatTurn(role="assistant", content=answer)))


def _squad_evidence(row: Mapping[str, object]) -> ChatConversation | None:  # noqa: PLR0911
    """Use the annotated span location, including when a string occurs in multiple sentences."""
    context, question, answers = row.get("context"), row.get("question"), row.get("answers")
    if not isinstance(context, str) or not isinstance(question, str) or not isinstance(answers, dict):
        return None
    fields = cast("dict[str, object]", answers)
    raw_text, raw_offsets = fields.get("text"), fields.get("answer_start")
    if not isinstance(raw_text, list) or not isinstance(raw_offsets, list):
        return None
    texts, offsets = cast("list[object]", raw_text), cast("list[object]", raw_offsets)
    if len(texts) != 1 or len(offsets) != 1:
        return None
    answer, start = texts[0], offsets[0]
    if not isinstance(answer, str) or not isinstance(start, int) or isinstance(start, bool):
        return None
    if start < 0 or not answer.strip() or answer != answer.strip() or not context.startswith(answer, start):
        return None
    if not question.endswith("?") or "\n" in context or "\n" in question or len(answer.split()) > 15:
        return None
    end = start + len(answer)
    if (start and context[start - 1].isalnum()) or (end < len(context) and context[end].isalnum()):
        return None
    left, right = 0, len(context)
    for match in _EVIDENCE_BOUNDARY.finditer(context):
        if match.start() < start:
            left = match.end()
        else:
            right = match.start()
            break
    evidence = context[left:right]
    if not evidence.endswith((".", "?", "!")) or not 8 <= len(evidence.split()) <= 75 or end > right:
        return None
    if re.search(r"\b(?:[A-Z]|Dr|Mr|Ms|Prof|St|Jr|Mrs|Sr|et al|vs|U\.S)\.$", context[:left].rstrip()) or re.search(
        r"\b(?:[A-Z]|Dr|Mr|Ms|Prof|St|Jr|Mrs|Sr|et al|vs|U\.S)\.$", evidence
    ):
        return None
    variant = hashlib.sha256(question.encode()).digest()[0]
    instruction = _EVIDENCE_INSTRUCTIONS[variant % len(_EVIDENCE_INSTRUCTIONS)]
    prompt = f"{instruction}\n\n{context}\n\n{question}" if variant % 8 < 4 else f"{context}\n\n{question}\n\n{instruction}"
    return _text_pair(prompt, f"{answer}\n{evidence}")


def adapt_curated_chat(name: str, row: Mapping[str, object]) -> ChatConversation | None:
    """Keep source membership and upstream quality controls on the production admission path."""
    if name == "squad_evidence":
        return _squad_evidence(row)
    if name == "smoltalk2_openhermes":
        return adapt_smoltalk2_row(row, forbid_think=True) if row.get("source") == "OpenHermes-2.5" else None
    if name == "helpsteer2":
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str) or not prompt.strip() or not response.strip():
            return None
        if any(row.get(axis) != 4 for axis in ("helpfulness", "correctness", "coherence")):
            return None
        return _text_pair(prompt.strip(), response.strip())
    prefix, source_id = _TULU_SUBSETS.get(name), row.get("id")
    if not prefix or not isinstance(source_id, str) or not source_id.startswith(prefix) or not re.fullmatch(r"[0-9]+", source_id[len(prefix):]):
        return None
    return adapt_smoltalk2_row({"messages": row.get("messages")}, forbid_think=True)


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


_ELEMENTARY_NUMERIC_ANSWER_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:/\d+)?$")
_ADVANCED_MATH_RE = re.compile(
    r"(?:\\begin\{(?:[pbvBV]?matrix|smallmatrix|array)\}"
    + r"|\\(?:sin|cos|tan|csc|sec|cot|lim|int|binom|det)\b"
    + r"|\b(?:eigenvalues?|theorems?|lemmas?|proofs?|prove\s+that|matrix|matrices|complex\s+numbers?|polynomials?)\b)",
    re.IGNORECASE,
)
_INT_TOKEN_PAT = r"(?:\d{1,3}(?:,\d{3})+|\d{1,9})"
_SIGNED_INT_TOKEN_PAT = rf"-?{_INT_TOKEN_PAT}"
_BINARY_INT_EQ_RE = re.compile(
    r"(?:(?<=^)|(?<=[\n,;:.$(\[{])|(?<=\s))"
    + rf"({_SIGNED_INT_TOKEN_PAT})\s*(\+|-|\u2212|\*|\u00d7|\\times|\\cdot|/|\u00f7|\\div)\s*({_INT_TOKEN_PAT})\s*=\s*({_SIGNED_INT_TOKEN_PAT})"
    + r"(?=$|[\s;.!?$)\]}]|,(?!\d))"
)
_BINARY_FRAC_EQ_RE = re.compile(
    r"(?:(?<=^)|(?<=[\n,;:.$(\[{])|(?<=\s))"
    + rf"\\frac\{{\s*({_SIGNED_INT_TOKEN_PAT})\s*\}}\{{\s*({_SIGNED_INT_TOKEN_PAT})\s*\}}\s*=\s*({_SIGNED_INT_TOKEN_PAT})"
    + r"(?=$|[\s;.!?$)\]}]|,(?!\d))"
)
_DECIMAL_DIVISION = re.compile(
    r"(?<![\d.,/+-])\b(\d{1,10}) *(?:/|÷|\\div) *(\d{1,10}) *= *(\d{1,12})\.(\d{1,32})(?!\d|\.\d|\.\.|…|[%*/+])"
)
_X_MUL_PREFIX_RE = re.compile(r"(?:\d|[)\]}])\s+[xX]$")
_X_MUL_SUFFIX_RE = re.compile(r"^[xX](?:\s|$)")
_LEADING_MATH_CLOSE_RE = re.compile(r"^(?:\$\$|\$|\\\)|\\\])+")
_BENIGN_TRAILER_FORBIDDEN_RE = re.compile(
    r"\b(?:or|wrong|incorrect|mistake|wait|but|however|actually|instead|should|not|final|answer)\b",
    re.IGNORECASE,
)
_BINARY_EQ_CONT_PREFIX_ENDINGS: tuple[str, ...] = (
    "+",
    "-",
    "\u2212",
    "*",
    "\u00d7",
    "/",
    "^",
    "=",
    "(",
    "[",
    "%",
    "\\times",
    "\\cdot",
    "\\div",
    "\\pm",
    "\\mp",
    "\\over",
)
_BINARY_EQ_CONT_SUFFIX_STARTS: tuple[str, ...] = (
    "+",
    "-",
    "\u2212",
    "*",
    "\u00d7",
    "/",
    "^",
    "(",
    "\\times",
    "\\cdot",
    "\\div",
)
_MOD_SUFFIX_RE = re.compile(r"^\s*\(?\s*mod(?:ulo)?\b", re.IGNORECASE)
_REMAINDER_SUFFIX_RE = re.compile(
    r"^\s*(?:\$\$|\$|\\\)|\\\])?\s*(?:with\s+)?(?:remainder|rem\b|r\s*\d)",
    re.IGNORECASE,
)
_ELEMENTARY_MIN_STEPS = 2
_ELEMENTARY_MAX_STEPS = 8
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)]|step\s+\d+\s*[:.)])\s+", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+\s+|(?<=\d)[!?]+\s+|(?<=\d)\.\s+(?=[A-Za-z])")
_EQ_CLAUSE_SPLIT_RE = re.compile(r"[;,]|\b(?:and|then)\b", re.IGNORECASE)
_FINAL_LEADIN_RE = re.compile(
    r"^(?:(?:so|thus|hence|therefore|finally)[,\s]*)?"
    + r"(?:(?:the\s+)?(?:final(?:\s+answer)?|answer)(?:\s+is)?\s*[:=]?\s*)?$",
    re.IGNORECASE,
)
_DELIM_ONLY_RE = re.compile(r"^[\s$\\\[\]().,;:!?*#_-]+$")


def math_problem_source_kind(row: Mapping[str, object]) -> MathProblemSourceKind:
    """Classify an OpenMathInstruct-2 row's `problem_source` field into canonical source buckets."""
    raw = row.get("problem_source")
    if not isinstance(raw, str):
        return "other"
    norm = raw.strip().lower()
    if norm == "augmented_gsm8k":
        return "augmented_gsm8k"
    if norm == "augmented_math":
        return "augmented_math"
    if norm == "gsm8k":
        return "raw_gsm8k"
    if norm == "math":
        return "raw_math"
    return "other"


def _is_standalone_eq_span(text: str, start: int, end: int, *, leading_negative: bool = False) -> tuple[bool, str]:
    """Check whether `text[start:end]` is a clean standalone equality (not part of a larger expression/decimal/mod)."""
    if start >= 2 and text[start - 1] in {":", ","} and text[start - 2].isdigit():
        return False, ""
    suffix = text[end:]
    if suffix.startswith(".") and len(suffix) >= 2 and suffix[1].isdigit():
        return False, ""
    if suffix.startswith("!"):
        return False, ""
    prefix = text[:start].rstrip()
    if any(prefix.endswith(tok) for tok in _BINARY_EQ_CONT_PREFIX_ENDINGS):
        return False, ""
    if _X_MUL_PREFIX_RE.search(prefix) is not None:
        return False, ""
    if prefix.endswith(".") and len(prefix) >= 2 and prefix[-2].isdigit():
        return False, ""
    if leading_negative and prefix and (prefix[-1].isalnum() or prefix[-1] in {")", "]", "}"}):
        return False, ""
    suffix_l = suffix.lstrip()
    if any(suffix_l.startswith(tok) for tok in _BINARY_EQ_CONT_SUFFIX_STARTS):
        return False, ""
    if _X_MUL_SUFFIX_RE.match(suffix_l) is not None:
        return False, ""
    if _MOD_SUFFIX_RE.match(suffix_l) is not None:
        return False, ""
    return True, suffix_l


def _parse_int_tok(raw: str) -> int:
    return int(raw.replace(",", ""))


def has_inexact_division(prompt: str, answer: str) -> bool:
    """Check an isolated exact quotient by cross multiplication, skipping requested rounding."""
    if re.search(r"\b(?:round\w*|nearest|approximat\w*|decimal places?)\b", prompt, re.IGNORECASE):
        return False
    for m in _DECIMAL_DIVISION.finditer(answer):
        line = answer.rfind("\n", 0, m.start()) + 1
        if not _is_standalone_eq_span(answer[line:], m.start() - line, m.end() - line)[0]:
            continue
        # A later estimate does not qualify a standalone assertion of exact equality.
        nearby = answer[max(line, m.start() - 40):m.end() + 40].partition("\n")[0]
        if re.search(r"\b(?:rounded|approximately|approx)\b", nearby, re.IGNORECASE):
            continue
        if not int(m[2]) or int(m[1]) * 10 ** len(m[4]) != int(m[2]) * int(m[3] + m[4]):
            return True
    return False


def _has_contradictory_binary_equality(text: str) -> bool:
    """Return True if `text` contains a clean standalone binary integer equality `A op B = C` with `lhs != rhs`."""
    for m in _BINARY_INT_EQ_RE.finditer(text):
        a_str = m.group(1)
        ok_span, suffix_l = _is_standalone_eq_span(
            text, m.start(), m.end(), leading_negative=a_str.startswith("-")
        )
        if not ok_span:
            continue
        a_val = _parse_int_tok(a_str)
        op = m.group(2)
        b_val = _parse_int_tok(m.group(3))
        c_val = _parse_int_tok(m.group(4))
        if op in {"/", "\u00f7", "\\div"}:
            if _REMAINDER_SUFFIX_RE.match(suffix_l) is not None:
                continue
            if b_val == 0 or a_val != b_val * c_val:
                return True
            continue
        if op == "+":
            lhs = a_val + b_val
        elif op in {"-", "\u2212"}:
            lhs = a_val - b_val
        else:
            lhs = a_val * b_val
        if lhs != c_val:
            return True
    for m in _BINARY_FRAC_EQ_RE.finditer(text):
        ok_span, suffix_l = _is_standalone_eq_span(text, m.start(), m.end())
        if not ok_span or _REMAINDER_SUFFIX_RE.match(suffix_l) is not None:
            continue
        a_val = _parse_int_tok(m.group(1))
        b_val = _parse_int_tok(m.group(2))
        c_val = _parse_int_tok(m.group(3))
        if b_val == 0 or a_val != b_val * c_val:
            return True
    return False


def _normalize_inline_boxed_math_solution(solution: str) -> str | None:
    """Rewrite a single inline `\\boxed{ans}` followed by a benign unit clause into strict terminal `\\boxed{ans}`."""
    if _FINAL_ANSWER_RE.search(solution) is not None:
        return None
    boxed, box_end, unclosed = _extract_balanced_boxed(solution)
    if unclosed or len(boxed) != 1:
        return None
    ans = boxed[0].strip()
    if not ans:
        return None
    trailing = solution[box_end:].rstrip().lstrip(" \t")
    rest = _LEADING_MATH_CLOSE_RE.sub("", trailing).lstrip(" \t")
    if not rest or len(rest) > 120 or "\n" in rest or "\r" in rest:
        return None
    if any(ch.isdigit() for ch in rest) or any(ch in rest for ch in "=\\{}<>"):
        return None
    body = rest.rstrip(".!?\"')$ \t")
    if not body or any(ch in body for ch in ".!?"):
        return None
    if _BENIGN_TRAILER_FORBIDDEN_RE.search(body) is not None:
        return None
    box_start = solution.find("\\boxed{")
    unboxed = f"{solution[:box_start]}{ans}{solution[box_end:].rstrip()}"
    return f"{unboxed}\n\\boxed{{{ans}}}"


def _count_math_reasoning_steps(solution: str) -> int:
    """Count substantive derivation lines/sentences/equations before `\\boxed{...}`."""
    box_idx = solution.find("\\boxed{")
    prefix = solution[:box_idx] if box_idx != -1 else solution
    steps = 0
    for raw_line in prefix.splitlines():
        line = _LIST_PREFIX_RE.sub("", raw_line.strip()).strip()
        if not line:
            continue
        for raw_sent in _SENT_SPLIT_RE.split(line):
            sent = raw_sent.strip(" \t\r\n.,;:!?$()[]{}")
            if (
                not sent
                or len(sent) < 3
                or _DELIM_ONLY_RE.match(sent) is not None
                or _FINAL_LEADIN_RE.match(sent) is not None
            ):
                continue
            if "=" in sent:
                eq_parts = [part for part in _EQ_CLAUSE_SPLIT_RE.split(sent) if "=" in part]
                steps += max(1, len(eq_parts))
            else:
                steps += 1
    return steps


def adapt_math(  # noqa: PLR0911
    row: Mapping[str, object],
    *,
    counter: QuarantineCounter | None = None,
    elementary_only: bool = False,
    require_known_source: bool = False,
    source_kind: MathProblemSourceKind | None = None,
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
    if elementary_only or require_known_source:
        kind = math_problem_source_kind(row) if source_kind is None else source_kind
        if kind in {"raw_gsm8k", "raw_math"}:
            _reject(counter, "raw_benchmark_source")
            return None
        if require_known_source and kind not in {"augmented_gsm8k", "augmented_math"}:
            _reject(counter, "unknown_math_source")
            return None
    if elementary_only and "\\boxed{" not in solution:
        _reject(counter, "missing_boxed_answer")
        return None
    raw_extracted, err = extract_terminal_math(solution)
    if err == "trailing_text_after_boxed":
        norm_sol = _normalize_inline_boxed_math_solution(solution)
        if norm_sol is not None:
            solution = norm_sol
            raw_extracted, err = extract_terminal_math(solution)
    extracted = _canonical_math_answer(raw_extracted) if err is None and raw_extracted is not None else None
    exp_canon = _canonical_math_answer(expected)
    if extracted is None or exp_canon is None or extracted != exp_canon:
        _reject(counter, "answer_mismatch")
        return None
    if elementary_only:
        if _ELEMENTARY_NUMERIC_ANSWER_RE.match(exp_canon) is None:
            _reject(counter, "non_numeric_answer")
            return None
        if _ADVANCED_MATH_RE.search(problem) is not None or _ADVANCED_MATH_RE.search(solution) is not None:
            _reject(counter, "advanced_math_filtered")
            return None
        if _has_contradictory_binary_equality(solution):
            _reject(counter, "contradictory_arithmetic")
            return None
        steps = _count_math_reasoning_steps(solution)
        if steps < _ELEMENTARY_MIN_STEPS or steps > _ELEMENTARY_MAX_STEPS:
            _reject(counter, "step_count_out_of_range")
            return None
    _accept(counter)
    return ChatConversation(
        turns=(
            ChatTurn(role="user", content=problem.strip()),
            ChatTurn(role="assistant", content=solution.strip()),
        )
    )


_LONG_FORM_KEYWORD_RE = re.compile(
    r"\b(?:essay|article|blog\s+post|short\s+story|detailed\s+guide|comprehensive\s+guide|step[- ]by[- ]step\s+guide"
    + r"|in[- ]depth|long[- ]form|detailed\s+report|detailed\s+walkthrough|thorough\s+explanation"
    + r"|comprehensive\s+overview|speech|script|narrative|chapter)\b",
    re.IGNORECASE,
)
_LONG_FORM_WORDS_RE = re.compile(
    r"\b(?:at\s+least|more\s+than|over|around|approximately|minimum\s+of|write\s+(?:a|an))?\s*"
    + r"(\d{3,4})[- ]?words?\b",
    re.IGNORECASE,
)
_LONG_FORM_PARAS_RE = re.compile(
    r"\b(?:at\s+least|write|in|with)\s+(\d+)\s+paragraphs?\b",
    re.IGNORECASE,
)
_EXPLICIT_REPEAT_REQUEST_RE = re.compile(
    r"\b(?:repeat|echo|duplicate|placeholders?|same\s+line|verbatim|word\s+for\s+word)\b",
    re.IGNORECASE,
)
_TABLE_SEP_LINE_RE = re.compile(r"^[\s|:-]+$")
_JSON_KV_LINE_RE = re.compile(r'^\s*"[^"]+"\s*:')
_STRICT_FORMAT_REQUEST_RE = re.compile(
    r"(?:\b(?:json(?:\s+only|\s+format)?|valid\s+json|output\s+(?:only\s+)?json)\b"
    + r"|\b(?:exact(?:ly)?|at\s+least|at\s+most|no\s+more\s+than|less\s+than|fewer\s+than)\s+\d+\s+"
    + r"(?:words?|sentences?|lines?|paragraphs?|bullets?|bullet\s+points?|characters?|letters?)\b"
    + r"|\b(?:word|sentence|paragraph|line|character)\s+(?:count|limit)\b"
    + r"|\b(?:all\s+(?:uppercase|lowercase|caps|capital\s+letters?)|only\s+(?:uppercase|lowercase)\s+letters?|in\s+all\s+caps)\b"
    + r"|\b(?:no\s+commas?|without\s+(?:any\s+)?commas?|do\s+not\s+use\s+(?:any\s+)?commas?)\b"
    + r"|\b(?:no\s+blank\s+lines?|end\s+with\s+the\s+exact\s+phrase"
    + r"|wrap\s+(?:your\s+)?entire\s+response\s+in\s+(?:double\s+)?quot(?:es|ation\s+marks?)"
    + r"|repeat\s+the\s+(?:prompt|request)\s+(?:verbatim|word\s+for\s+word))\b"
    + r"|\*{3,6})",
    re.IGNORECASE,
)
_THINK_CUE_PRESENT_RE = re.compile(
    r"(?:\bthink\s+block\b|<think>|\bthink\s+carefully\s+inside\b)",
    re.IGNORECASE,
)
EXPLICIT_THINK_CUE = " Think carefully inside a think block before giving your final answer."
_REPEAT_CHUNK_MIN = 40
_REPEAT_ANCHOR_LEN = 20
_REPEAT_MAX_PERIOD = 4_096


def is_long_form_chat_request(user_text: str) -> bool:
    """Return True when `user_text` explicitly requests a long-form answer (essay, guide, >=250 words, >=4 paragraphs)."""
    if not user_text.strip():
        return False
    if _LONG_FORM_KEYWORD_RE.search(user_text) is not None:
        return True
    for m in _LONG_FORM_WORDS_RE.finditer(user_text):
        if int(m.group(1)) >= 250:
            return True
    return any(int(m.group(1)) >= 4 for m in _LONG_FORM_PARAS_RE.finditer(user_text))


def _has_consecutive_triple_repeat(text: str) -> bool:
    """Linear-time O(N) detector for a consecutive 3x repeat of any >=40-char substring."""
    n = len(text)
    if n < _REPEAT_CHUNK_MIN * 3:
        return False
    max_period = min(n // 3, _REPEAT_MAX_PERIOD)
    for g in range(0, n - _REPEAT_CHUNK_MIN * 2, _REPEAT_ANCHOR_LEN):
        anchor = text[g : g + _REPEAT_ANCHOR_LEN]
        limit = min(n, g + max_period + _REPEAT_ANCHOR_LEN)
        search_pos = g + _REPEAT_CHUNK_MIN
        checks = 0
        while checks < 4 and search_pos < limit:
            nxt = text.find(anchor, search_pos, limit)
            if nxt == -1:
                break
            checks += 1
            period = nxt - g
            if g + 2 * period <= n and text[g : g + period] == text[g + period : g + 2 * period]:
                # Count matching positions extending left of `g` and right of `g + period`.
                left = 0
                max_left = min(g, period)
                while left < max_left and text[g - 1 - left] == text[g + period - 1 - left]:
                    left += 1
                need_right = period - left
                right = 0
                max_right = min(need_right, n - (g + 2 * period))
                while right < max_right and text[g + period + right] == text[g + 2 * period + right]:
                    right += 1
                if left + right >= period:
                    return True
            search_pos = nxt + 1
    return False


def has_unrequested_repetition(text: str, user_text: str) -> bool:
    """Detect >=4 identical nontrivial lines or consecutive 3x >=40-char chunk repeats in O(N) time."""
    stripped = text.strip()
    if not stripped:
        return False
    if _EXPLICIT_REPEAT_REQUEST_RE.search(user_text) is not None:
        return False
    # Exempt pure JSON payloads.
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            _ = cast("object", json.loads(stripped))
        except ValueError:
            pass
        else:
            return False

    non_code = _CODE_FENCE_RE.sub("\n", stripped)
    line_counts: dict[str, int] = {}
    prose_lines: list[str] = []
    for raw_ln in non_code.splitlines():
        norm_ln = " ".join(raw_ln.strip().split())
        if not norm_ln:
            continue
        # Exempt markdown table rows and structured JSON key/value lines.
        if (norm_ln.count("|") >= 2) or _TABLE_SEP_LINE_RE.match(norm_ln) or _JSON_KV_LINE_RE.match(norm_ln):
            continue
        prose_lines.append(norm_ln)
        if len(norm_ln) >= 12:
            cnt = line_counts.get(norm_ln, 0) + 1
            if cnt >= 4:
                return True
            line_counts[norm_ln] = cnt

    return _has_consecutive_triple_repeat("\n".join(prose_lines))


def prepare_explicit_think_conversation(conv: ChatConversation) -> ChatConversation | None:
    """Validate explicit think+answer turns, reject strict-format prompts, and append an explicit think cue."""
    has_asst = False
    first_user_idx: int | None = None
    for idx, turn in enumerate(conv.turns):
        if turn.role in {"system", "user"}:
            if _STRICT_FORMAT_REQUEST_RE.search(turn.content) is not None:
                return None
            if turn.role == "user" and first_user_idx is None:
                first_user_idx = idx
        elif turn.role == "assistant":
            has_asst = True
            if turn.think is None or not turn.think.strip() or not turn.content.strip():
                return None
    if not has_asst or first_user_idx is None:
        return None
    u0 = conv.turns[first_user_idx]
    if _THINK_CUE_PRESENT_RE.search(u0.content) is not None:
        return conv
    turns_out = list(conv.turns)
    turns_out[first_user_idx] = ChatTurn(
        role="user",
        content=u0.content.rstrip() + EXPLICIT_THINK_CUE,
    )
    return ChatConversation(turns=tuple(turns_out), call_only=conv.call_only)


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
    """Explicit allowlist for passing OpenCodeInstruct `tests_execution_status` entries."""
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


def _passes_opencodeinstruct_tests(row: Mapping[str, object]) -> bool:  # noqa: PLR0911
    """Require explicit allowlisted passing unit-test evidence for OpenCodeInstruct rows."""
    score_raw = row.get("average_test_score")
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
    return has_evidence


def passes_python_source_review(row: Mapping[str, object], *, min_edge_score: Literal[4, 5] = 4) -> bool:
    """Use pinned OpenCodeInstruct ratings for screening, independently of execution.

    Upstream tests can all pass despite a missed requirement or a broken boundary case.
    Require full conformance and correctness scores, and at least 4/5 for edge cases.
    """
    ratings = row.get("llm_judgement")
    if isinstance(ratings, str):
        try:
            ratings = cast("object", json.loads(ratings))
        except (ValueError, RecursionError):
            return False
    if not isinstance(ratings, dict):
        return False
    for key, minimum in (("requirement_conformance", 5), ("logical_correctness", 5), ("edge_case_consideration", min_edge_score)):
        detail = cast("dict[str, object]", ratings).get(key)
        if not isinstance(detail, dict):
            return False
        score = cast("dict[str, object]", detail).get("score")
        if type(score) is not int or not minimum <= score <= 5:
            return False
    return True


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
_PRESERVE_PYTHON_REQUEST_RE = re.compile(
    r"(?:\b(?:docstrings?|documentation|well[- ]documented"
    + r"|document\s+(?:the|your|this|each)\s+(?:code|function|class|method|solution)"
    + r"|explain(?:ing|s)?|explanations?|walkthrough|commentary|step[- ]by[- ]step"
    + r"|describe\s+(?:how|the\s+approach|your\s+solution)|sphinx|args\s+and\s+returns|help"
    + r"|tutorials?|example\s+usage|usage\s+examples?"
    + r"|(?:define|declare|export|provide|include)\s+(?:a\s+|the\s+)?(?:(?:global|module(?:[- ]level)?)\s+)?constants?"
    + r"|(?:include|provide|show|add|write|give)\s+(?:an?\s+|some\s+|several\s+|usage\s+)?examples?"
    + r"|(?:write|include|provide|add|create|generate)\s+(?:comprehensive\s+|some\s+)?(?:unit\s+)?tests?"
    + r"|unit\s+test\s+suite|unittest|pytest|doctest)\b"
    + r"|__doc__)",
    re.IGNORECASE,
)
_EXAMPLE_COMMENT_RE = re.compile(
    r"#\s*(?:example\s+usage|usage\s+example|sample\s+usage|example\s*:|test\s+cases?|driver\s+code)\b",
    re.IGNORECASE,
)
_DEMO_COMMENT_LINE_RE = re.compile(
    r"^\s*#\s*(?:example(?:\s+usage)?|usage(?:\s+example)?|sample\s+(?:usage|input|output)"
    + r"|test(?:\s+cases?|\s+the\s+function|\s+code)?|driver\s+code|output\s*:)\b.*$",
    re.IGNORECASE,
)
# A detached demonstration can survive an upstream rewrite as comments
# without any corresponding print, test or sample data.
_DEMO_TAIL_RE = re.compile(
    r"^\s*#\s*(?:examples?|testing|tests?|sample|usage|driver|output|expected output"
    + r"|print\b|call the function|function call|given (?:list|input)|.*\bto test the function)\b",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBERED_DEF_SUFFIX_RE = re.compile(r"(?:_?v|_)?\d+$")
_UNSAFE_TOP_CALL_NAMES: frozenset[str] = frozenset(
    {"open", "input", "exec", "eval", "compile", "__import__", "breakpoint"}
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


def _safe_drop_node_lines(
    node: ast.AST,
    lines: Sequence[str],
    drop_lines: set[int],
    *,
    allow_trailing_comment: bool = True,
) -> bool:
    start_ln = getattr(node, "lineno", None)
    end_ln = getattr(node, "end_lineno", None) or start_ln
    col_off = getattr(node, "col_offset", None)
    end_col = getattr(node, "end_col_offset", None)
    if not isinstance(start_ln, int) or not isinstance(end_ln, int) or not isinstance(col_off, int):
        return False
    start_prefix = lines[start_ln - 1].encode("utf-8")[:col_off].decode("utf-8", errors="strict")
    if start_prefix.strip():
        return False
    if isinstance(end_col, int):
        end_suffix = lines[end_ln - 1].encode("utf-8")[end_col:].decode("utf-8", errors="strict")
        if end_suffix.strip() and not (allow_trailing_comment and end_suffix.lstrip().startswith("#")):
            return False
    for ln_idx in range(start_ln - 1, end_ln):
        drop_lines.add(ln_idx)
    return True


def _collect_docstring_drop_lines(tree: ast.Module, lines: Sequence[str]) -> tuple[set[int], bool]:
    drop_lines: set[int] = set()
    dropped_module_doc = False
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
        if not isinstance(node, ast.Module) and first.lineno <= node.lineno:
            continue
        if not _safe_drop_node_lines(first, lines, drop_lines, allow_trailing_comment=False):
            continue
        end_ln = first.end_lineno or first.lineno
        if end_ln < len(lines) and not lines[end_ln].strip():
            drop_lines.add(end_ln)
        if isinstance(node, ast.Module):
            dropped_module_doc = True
    return drop_lines, dropped_module_doc


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1):
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def _is_print_call(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "print"
    )


def has_competing_duplicate_defs(tree: ast.Module) -> bool:
    """Return True if module defines duplicate or competing numbered defs (e.g. `foo` + `foo_2` or `foo_1` + `foo_2`)."""
    top_names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if len(top_names) != len(set(top_names)):
        return True
    by_base: dict[str, list[str]] = {}
    for name in top_names:
        base = _NUMBERED_DEF_SUFFIX_RE.sub("", name)
        if base:
            by_base.setdefault(base, []).append(name)
    return any(len(group) >= 2 and any(n != base for n in group) for base, group in by_base.items())


def _has_unsafe_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in _UNSAFE_TOP_CALL_NAMES:
            return True
    return False


def _is_demo_bare_expr(node: ast.Expr, defined_names: set[str]) -> bool:
    val = node.value
    if isinstance(val, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set)):
        return True
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
        return val.func.id in defined_names
    return False


def _assign_simple_target_names(stmt: ast.Assign | ast.AnnAssign) -> list[str] | None:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
    names: list[str] = []
    for tgt in targets:
        if isinstance(tgt, ast.Name):
            names.append(tgt.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in tgt.elts):
            names.extend(cast("ast.Name", e).id for e in tgt.elts)
        else:
            return None
    return names


def _callable_or_alias(stmt: ast.Assign | ast.AnnAssign, names: list[str], locals_in_defs: set[str]) -> bool:
    """Retain aliases unless the binding is a demo argument or explicitly marked as a sample."""
    return isinstance(stmt.value, (ast.Lambda, ast.Name, ast.Attribute)) and not any(
        name in locals_in_defs or name.endswith("_example") or name.startswith("example_") for name in names
    )


def _exported_names(tree: ast.Module) -> set[str] | None:
    live: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and "__all__" in (_assign_simple_target_names(stmt) or ()):
            if not isinstance(stmt.value, (ast.Tuple, ast.List)):
                return None
            live.update(e.value for e in stmt.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
    return live


def _unused_tail_assignments(tree: ast.Module, code: str, dropped: set[int]) -> set[int] | None:
    """Trace module dependencies backward through the data after the last definition.

    Python's compiler resolves shadowing, closures, imports and comprehensions.
    A parameter read inside a function is not a read of a same-named demo variable.
    Preserve exported constants, callable aliases and dependencies of retained data.
    Return None when we cannot establish the scopes safely.
    """
    tail: list[tuple[int, ast.Assign | ast.AnnAssign]] = []
    for idx in reversed(range(len(tree.body))):
        if idx in dropped:
            continue
        stmt = tree.body[idx]
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            break
        tail.append((idx, stmt))
    if not tail or not any(isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for s in tree.body):
        return set()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            scopes = symtable.symtable(code, "<answer>", "exec").get_children()
    except (SyntaxError, ValueError, RecursionError):
        return None
    live = _exported_names(tree)
    if live is None:
        return None
    local_names: set[str] = set()
    # A trailing demo lambda may itself reference other demo data. Follow those
    # dependencies below only if its assignment survives.
    first_tail_line = tail[-1][1].lineno
    scopes = [scope for scope in scopes if scope.get_lineno() < first_tail_line]
    while scopes:
        scope = scopes.pop()
        scopes.extend(scope.get_children())
        live.update(sym.get_name() for sym in scope.get_symbols() if sym.is_global() and sym.is_referenced())
        local_names.update(sym.get_name() for sym in scope.get_symbols() if sym.is_local())
    if live.intersection({"globals", "eval", "exec"}):
        return None
    demo_inputs = {
        node.id
        for idx in dropped
        for node in ast.walk(tree.body[idx])
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    unused: set[int] = set()
    for idx, stmt in tail:
        names = _assign_simple_target_names(stmt)
        if names is None:
            # A mutation such as root.left = ... is not a detachable binding.
            return None
        if (
            not live.intersection(names)
            and not any(n.startswith("__") for n in names)
            and stmt.value is not None
            and not _callable_or_alias(stmt, names, local_names | demo_inputs)
            and not any(isinstance(node, ast.NamedExpr) for node in ast.walk(stmt))
        ):
            unused.add(idx)
        else:
            live.update(n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    return unused


def _has_demo_tail(tree: ast.Module, code: str) -> bool:
    if not tree.body:
        return False
    last = tree.body[-1]
    suffix = _PY_LINE_SPLIT_RE.split(code)[last.end_lineno or last.lineno :]
    return _DEMO_TAIL_RE.search("\n".join(suffix)) is not None


def has_unused_python_fixture(tree: ast.Module, code: str, prompt: str) -> bool:
    """Identify an orphaned demo fixture even when the original print has already gone."""
    if _PRESERVE_PYTHON_REQUEST_RE.search(prompt):
        return False
    unused = _unused_tail_assignments(tree, code, set())
    return unused is None or bool(unused) or _has_demo_tail(tree, code)


def _strip_python_docstrings_and_demos(code: str) -> str | None:  # noqa: PLR0911, PLR0912, PLR0915
    """Strip unrequested docstrings and top-level demo/print/assert/main-guard statements while preserving behavior."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if _uses_docstring_introspection(tree, code) or has_competing_duplicate_defs(tree):
        return None

    lines = _PY_LINE_SPLIT_RE.split(code)
    drop_lines, dropped_module_doc = _collect_docstring_drop_lines(tree, lines)

    first_def_idx: int | None = None
    defined_names: set[str] = set()
    for idx, stmt in enumerate(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if first_def_idx is None:
                first_def_idx = idx
            defined_names.add(stmt.name)
    if first_def_idx is None:
        return None

    drop_stmt_idxs: set[int] = set()
    for idx, stmt in enumerate(tree.body):
        if idx == 0 and dropped_module_doc:
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.TypeAlias)):
            continue
        if isinstance(stmt, ast.Assert) or _is_main_guard(stmt) or _is_print_call(stmt):
            drop_stmt_idxs.add(idx)
            continue
        if isinstance(stmt, ast.Expr):
            if idx > first_def_idx and _is_demo_bare_expr(stmt, defined_names):
                drop_stmt_idxs.add(idx)
                continue
            return None
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            if _has_unsafe_call(stmt):
                return None
            continue
        return None

    unused = _unused_tail_assignments(tree, code, drop_stmt_idxs)
    if unused is None:
        return None
    drop_stmt_idxs.update(unused)

    for idx in drop_stmt_idxs:
        if not _safe_drop_node_lines(tree.body[idx], lines, drop_lines, allow_trailing_comment=True):
            return None

    # If a demo suffix was removed, its standalone comments belong to it.
    if len(tree.body) - 1 in drop_stmt_idxs or _has_demo_tail(tree, code):
        last = next(stmt for idx, stmt in reversed(list(enumerate(tree.body))) if idx not in drop_stmt_idxs)
        lines = lines[:last.end_lineno or last.lineno]

    # A line starting with '#' inside a multiline literal is program data.
    literal_lines = {
        i
        for node in ast.walk(tree)
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and node.end_lineno
        if node.end_lineno > node.lineno
        for i in range(node.lineno - 1, node.end_lineno)
    }
    kept_lines: list[str] = []
    blank_run = 0
    for ln_idx, ln in enumerate(lines):
        if ln_idx in drop_lines:
            continue
        if ln_idx in literal_lines:
            kept_lines.append(ln)
            blank_run = 0
            continue
        if _DEMO_COMMENT_LINE_RE.match(ln) is not None:
            continue
        trimmed = ln.rstrip()
        if not trimmed:
            blank_run += 1
            if blank_run <= 2:
                kept_lines.append("")
        else:
            blank_run = 0
            kept_lines.append(trimmed)
    cleaned = "\n".join(kept_lines).strip("\n")
    if not cleaned:
        return None
    try:
        _ = ast.parse(cleaned)
    except SyntaxError:
        return None
    return cleaned


def _python_body_is_clean_concise(body: str) -> bool:
    """Verify a Python code block parses cleanly and contains no demos, top-level prints/asserts, or duplicate defs."""
    if _EXAMPLE_COMMENT_RE.search(body) is not None:
        return False
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return False
    unused = _unused_tail_assignments(tree, body, set())
    if has_competing_duplicate_defs(tree) or unused is None or unused or _has_demo_tail(tree, body):
        return False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assert) or _is_main_guard(stmt) or _is_print_call(stmt):
            return False
    return True


def is_concise_code_conversation(conv: ChatConversation) -> bool:  # noqa: PLR0911
    """Return True when the final assistant reply is a concise executable code block without docstring/demo bloat."""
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
    if any(marker in body for marker in _CONCISE_CODE_BLOAT_MARKERS):
        return False
    if _LANG_ALIASES.get(m.group(1).strip().lower()) == "python":
        return _python_body_is_clean_concise(body)
    return True


def make_concise_python_conversation(conv: ChatConversation) -> ChatConversation | None:  # noqa: PLR0911
    """Convert a passing Python code conversation into a concise code-only block when no docs/demos/tests were requested."""
    last = conv.turns[-1]
    if last.role != "assistant" or last.think is not None or last.tool_calls:
        return None
    user_text = "\n".join(t.content for t in conv.turns[:-1] if t.role == "user")
    if not user_text.strip() or _PRESERVE_PYTHON_REQUEST_RE.search(user_text) is not None:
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
    cleaned = _strip_python_docstrings_and_demos(raw_code)
    if (
        cleaned is None
        or "```" in cleaned
        or any(marker in cleaned for marker in _CONCISE_CODE_BLOAT_MARKERS)
        or _EXAMPLE_COMMENT_RE.search(cleaned) is not None
    ):
        return None
    rendered = f"```python\n{cleaned}\n```"
    if len(rendered) > _CONCISE_PYTHON_MAX_CHARS or len(cleaned.splitlines()) > _CONCISE_CODE_MAX_LINES:
        return None
    return ChatConversation(turns=(*conv.turns[:-1], ChatTurn(role="assistant", content=rendered)))


def extract_row_unit_tests(row: Mapping[str, object]) -> tuple[str, ...]:
    """Extract executable Python unit-test strings from `unit_tests` (JSON or Python list)."""
    raw = row.get("unit_tests")
    if raw is None:
        return ()
    parsed: object = raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return ()
        try:
            parsed = cast("object", json.loads(s))
        except ValueError:
            if s.startswith("["):
                try:
                    parsed = cast("object", ast.literal_eval(s))
                except (SyntaxError, ValueError):
                    return ()
            elif s.startswith("assert "):
                return (s,)
            else:
                return ()
    if isinstance(parsed, (list, tuple)):
        out = [
            item.strip()
            for item in cast("Sequence[object]", parsed)
            if isinstance(item, str) and item.strip()
        ]
        return tuple(out)
    return ()


def _tested_function_call(expr: ast.expr) -> ast.Call | None:
    """Look for a direct assertion on a result, including common numeric and iterator wrappers."""
    if isinstance(expr, ast.Compare) and len(expr.comparators) == 1:
        if any(isinstance(node, ast.Call) for node in ast.walk(expr.comparators[0])):
            return None
        expr = expr.left
    elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        expr = expr.operand
    if (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.args
        and expr.func.id in {"list", "tuple", "set", "abs", "round", "sorted", "len"}
    ):
        expr = expr.args[0]
    return expr if isinstance(expr, ast.Call) else None


def _test_rebinds_function(suite: ast.Module, functions: set[str]) -> bool:
    """Test setup may prepare inputs but must not supply a replacement implementation."""
    for node in ast.walk(suite):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in functions:
            return True
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node.id in functions:
            return True
        if isinstance(node, ast.alias) and (node.name == "*" or (node.asname or node.name.split(".")[0]) in functions):
            return True
    return False


def _tested_functions(code: str, tests: Sequence[str]) -> list[ast.FunctionDef]:
    calls: dict[str, set[str]] = {}
    observed_results: set[str] = set()
    tree = ast.parse(code)
    if has_competing_duplicate_defs(tree):
        return []
    functions = {s.name for s in tree.body if isinstance(s, ast.FunctionDef)}
    for test in tests:
        suite = ast.parse(test.strip())
        if _test_rebinds_function(suite, functions):
            return []
        for stmt in suite.body:
            if not isinstance(stmt, ast.Assert):
                continue
            call = _tested_function_call(stmt.test)
            if call and isinstance(call.func, ast.Name) and call.func.id in functions:
                calls.setdefault(call.func.id, set()).add(ast.dump(call))
                # A no-op satisfies every "is None" check on a side-effecting function.
                expr = stmt.test
                if not (
                    isinstance(expr, ast.Compare) and isinstance(expr.ops[0], (ast.Is, ast.Eq))
                    and isinstance(expr.comparators[0], ast.Constant) and expr.comparators[0].value is None
                ):
                    observed_results.add(call.func.id)
    return [
        s for s in tree.body
        if isinstance(s, ast.FunctionDef) and s.name in observed_results and len(calls[s.name]) >= 2
    ]


_SAMPLE_PAIR = re.compile(
    r"\bSample Input[ \t]*(\d*):?\**\s*\x60{3}(?:python3?|py|text|plaintext)?[ \t]*\r?\n"
    + r"([^\x60]{1,2048})\x60{3}\s*\**Sample Output[ \t]*\1:?\**\s*"
    + r"\x60{3}(?:python3?|py|text|plaintext)?[ \t]*\r?\n([^\x60]{1,2048})\x60{3}",
    re.IGNORECASE,
)


_INLINE_SAMPLE = re.compile(
    r"(?im)^[ \t*-]*(?:sample )?input\**:\**[ \t]*\x60([^\n\x60]{1,2048})\x60[ \t]*\r?\n"
    + r"[ \t*-]*(?:sample )?output\**:\**[ \t]*\x60([^\n\x60]{1,2048})\x60[ \t.]*$"
)
_INLINE_CALL = re.compile(
    r"(?im)^[ \t*-]*\x60(\w+\([^\n\x60]{0,2048}\))\x60 should return \x60([^\n\x60]{1,2048})\x60[ \t.]*$"
)


_VARIABLE_RESULT = re.compile(
    r"\b(?:random(?:ly|ized)?|shuffl(?:e|ed|ing)|current (?:date|time)|may vary"
    + r"|order\b[^.!?\n]{0,64}\b(?:does not matter|doesn't matter|is (?:irrelevant|unimportant|not (?:important|guaranteed)))"
    + r"|any (?:order|valid|one of)|no particular order|possible (?:answer|output|solution))\b",
    re.IGNORECASE,
)


def _literal_node(tree: ast.AST) -> str | None:
    """Re-serialize only literal data. Exclude calls, expressions, sets and approximate numbers."""
    try:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Call, ast.Name, ast.Set)) or (
                isinstance(node, ast.Constant) and (isinstance(node.value, (float, complex)) or node.value is Ellipsis)
            ):
                return None
        return repr(cast("object", ast.literal_eval(tree)))
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


def _literal_sample(value: str) -> str | None:
    text = value.strip()
    try:
        return _literal_node(ast.parse(text, mode="eval"))
    except (ValueError, SyntaxError, RecursionError):
        return None


def _sample_arguments(raw: str, fn: ast.FunctionDef, names: tuple[str, ...], *, expects_string: bool) -> str | None:
    """Recognize a direct example call, a complete named literal mapping, or one literal."""
    raw = raw.strip()
    if expects_string and len(names) == 1 and re.fullmatch(r"[A-Za-z0-9_]+", raw) and raw not in {"True", "False", "None"}:
        return repr(raw)
    try:
        suite = ast.parse(raw)
    except (ValueError, SyntaxError, RecursionError):
        return None
    values: list[ast.expr] = []
    if len(suite.body) == 1 and isinstance(suite.body[0], ast.Expr):
        node = suite.body[0].value
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == fn.name and not node.keywords:
                values = node.args
        elif len(names) == 1:
            arg = _literal_node(node)
            if arg is not None and (not expects_string or arg.startswith(("'", '"'))):
                return arg
    elif len(suite.body) == len(names):
        named: dict[str, ast.expr] = {}
        for stmt in suite.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                return None
            named[stmt.targets[0].id] = stmt.value
        if set(named) == set(names):
            values = [named[name] for name in names]
    if len(values) != len(names):
        return None
    literals = [_literal_node(v) for v in values]
    return None if None in literals else ", ".join(v for v in literals if v is not None)


def _sample_assertions(prompt: str, fn: ast.FunctionDef) -> tuple[str, ...]:
    """Cross-check explicit examples only when the complete input and output are clear."""
    args = fn.args
    names = tuple(arg.arg for arg in args.posonlyargs + args.args)
    if not names or args.kwonlyargs or args.vararg or args.kwarg or _VARIABLE_RESULT.search(prompt):
        return ()
    expects_string = bool(re.search(r"\b(?:a single|given a|input is a) string\b", prompt, re.IGNORECASE))
    assertions: list[str] = []
    for pattern in (_SAMPLE_PAIR, _INLINE_SAMPLE, _INLINE_CALL):
        for pair in pattern.finditer(prompt):
            raw_in, raw_out = pair.groups()[-2:]
            inputs, outputs = raw_in.strip().splitlines(), raw_out.strip().splitlines()
            cases = zip(inputs, outputs, strict=True) if len(inputs) == len(outputs) else [(raw_in, raw_out)]
            for raw_arg, raw_value in cases:
                expected = _literal_sample(raw_value)
                if expected is None:
                    continue
                arg = _sample_arguments(raw_arg, fn, names, expects_string=expects_string)
                if arg is not None:
                    operator = "is" if expected in {"True", "False", "None"} else "=="
                    assertions.append(f"assert {fn.name}({arg}) {operator} {expected}")
    return tuple(dict.fromkeys(assertions))


_UNSEEDED_INPUT = re.compile(
    r"\b(?:datetime\.(?:now|utcnow|today)|date\.today|time\.(?:time|monotonic|perf_counter)(?:_ns)?"
    + r"|SystemRandom|urandom|getrandom|uuid[14]|secrets\.\w+)\s*\("
    + r"|\b(?:from\s+secrets\s+import|import\s+secrets)\b"
    + r"|\b(?:Random|random\.seed)\s*\(\s*(?:None\s*)?\)"
)

MAX_PYTHON_LITERAL_EXPANSION_UNITS: int = 100_000
MAX_PYTHON_POWER_BITS: int = 100_000

type PythonExitReason = Literal[
    "pass",
    "test_fail",
    "sandbox_blocked",
    "work_budget",
    "cpu_limit",
    "memory_limit",
    "wall_timeout",
    "signal_killed",
    "empty_input",
]

UNRESOLVED_PYTHON_EXIT_REASONS: frozenset[str] = frozenset(
    {"work_budget", "cpu_limit", "memory_limit", "wall_timeout", "signal_killed"}
)

_VALID_PYTHON_EXIT_REASONS: frozenset[str] = frozenset(
    {
        "pass",
        "test_fail",
        "sandbox_blocked",
        "work_budget",
        "cpu_limit",
        "memory_limit",
        "wall_timeout",
        "signal_killed",
        "empty_input",
    }
)


@dataclass(frozen=True, slots=True)
class PythonTestResult:
    """Structured per-program Python verification receipt."""

    program_sha256: str
    tests_sha256: str
    seed: int
    verdict: bool | None
    reason: PythonExitReason
    exit_code: int | None = None
    signal_num: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable receipt mapping."""
        return {
            "program_sha256": self.program_sha256,
            "tests_sha256": self.tests_sha256,
            "seed": self.seed,
            "verdict": self.verdict,
            "reason": self.reason,
            "exit_code": self.exit_code,
            "signal_num": self.signal_num,
        }


def python_program_sha256(code: str) -> str:
    """Return the SHA-256 hex digest of the exact Python source string."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def python_tests_sha256(tests: Sequence[str]) -> str:
    """Return the SHA-256 hex digest of the canonical JSON test list."""
    payload = json.dumps(list(tests), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _eval_const_int(node: ast.AST, env: Mapping[str, int], *, cap: int) -> int | None:  # noqa: PLR0911
    """Evaluate a pure constant integer AST expression without risking huge bignum allocation."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_const_int(node.operand, env, cap=cap)
        if val is None:
            return None
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_const_int(node.left, env, cap=cap)
        right = _eval_const_int(node.right, env, cap=cap)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return max(-cap, min(cap, left + right))
        if isinstance(node.op, ast.Sub):
            return max(-cap, min(cap, left - right))
        if isinstance(node.op, ast.Mult):
            prod = left * right
            return max(-cap, min(cap, prod))
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.Pow) and right >= 0:
            if abs(left) <= 1:
                return cast("int", left**right)
            if right > 64 or right * abs(left).bit_length() > 64:
                return cap
            val = cast("int", left**right)
            return max(-cap, min(cap, val))
    return None


def _is_oversized_power(node: ast.BinOp, env: Mapping[str, int]) -> bool:
    """Detect giant integer exponentiation like `2 ** 100000` before execution."""
    if not isinstance(node.op, ast.Pow):
        return False
    base = _eval_const_int(node.left, env, cap=MAX_PYTHON_POWER_BITS + 1)
    exp = _eval_const_int(node.right, env, cap=MAX_PYTHON_POWER_BITS + 1)
    if base is None or exp is None or abs(base) < 2 or exp <= 0:
        return False
    return exp * abs(base).bit_length() > MAX_PYTHON_POWER_BITS


def _estimate_call_seq_units(
    node: ast.Call,
    env: Mapping[str, int],
    seq_env: Mapping[str, int],
    *,
    cap: int,
) -> int | None:  # noqa: PLR0911
    fn_name = (
        node.func.id
        if isinstance(node.func, ast.Name)
        else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
    )
    if fn_name == "range":
        vals = [_eval_const_int(arg, env, cap=cap) for arg in node.args[:3]]
        if len(vals) == 1 and vals[0] is not None:
            return min(cap, max(0, vals[0]))
        if len(vals) >= 2 and vals[0] is not None and vals[1] is not None:
            step = vals[2] if len(vals) >= 3 and vals[2] not in {None, 0} else 1
            if step is None or (step > 0 and vals[1] <= vals[0]) or (step < 0 and vals[1] >= vals[0]):
                return 0
            return min(cap, (abs(vals[1] - vals[0]) + abs(step) - 1) // abs(step))
        return None
    if fn_name == "repeat" and len(node.args) >= 2:
        count = _eval_const_int(node.args[1], env, cap=cap)
        if count is not None:
            elem_u = _estimate_seq_units(node.args[0], env, seq_env, cap=cap)
            return min(cap, max(0, count) * max(1, elem_u or 1))
        return None
    if fn_name in {"list", "tuple", "set", "frozenset", "bytearray", "bytes"} and len(node.args) == 1:
        arg_i = _eval_const_int(node.args[0], env, cap=cap)
        if arg_i is not None and fn_name in {"bytearray", "bytes"}:
            return min(cap, max(0, arg_i))
        return _estimate_seq_units(node.args[0], env, seq_env, cap=cap)
    if fn_name == "join" and isinstance(node.func, ast.Attribute) and len(node.args) == 1:
        sep_u = _estimate_seq_units(node.func.value, env, seq_env, cap=cap) or 0
        arg_u = _estimate_seq_units(node.args[0], env, seq_env, cap=cap)
        if arg_u is not None:
            return min(cap, arg_u * max(1, sep_u))
    return None


def _estimate_seq_units(  # noqa: PLR0911, PLR0912
    node: ast.AST,
    env: Mapping[str, int],
    seq_env: Mapping[str, int],
    *,
    cap: int,
) -> int | None:
    """Return bounded static expanded element/character units for sequence/string/iterable expressions."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return min(cap, max(1, len(node.value)))
    if isinstance(node, ast.Name) and node.id in seq_env:
        return seq_env[node.id]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if not node.elts:
            return 0
        total = 0
        for elt in node.elts:
            eu = _estimate_seq_units(elt, env, seq_env, cap=cap)
            total = min(cap, total + (max(1, eu) if eu is not None else 1))
        return total
    if isinstance(node, ast.Dict):
        if not node.keys:
            return 0
        total = 0
        for key, val in zip(node.keys, node.values, strict=True):
            ku = _estimate_seq_units(key, env, seq_env, cap=cap) if key is not None else None
            vu = _estimate_seq_units(val, env, seq_env, cap=cap)
            total = min(cap, total + (max(1, ku) if ku is not None else 1) + (max(1, vu) if vu is not None else 1))
        return total
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_i = _eval_const_int(node.left, env, cap=cap)
        right_i = _eval_const_int(node.right, env, cap=cap)
        if left_i is not None and right_i is None:
            su = _estimate_seq_units(node.right, env, seq_env, cap=cap)
            return None if su is None else min(cap, max(0, left_i) * max(1, su))
        if right_i is not None and left_i is None:
            su = _estimate_seq_units(node.left, env, seq_env, cap=cap)
            return None if su is None else min(cap, max(0, right_i) * max(1, su))
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lu = _estimate_seq_units(node.left, env, seq_env, cap=cap)
        ru = _estimate_seq_units(node.right, env, seq_env, cap=cap)
        if lu is not None or ru is not None:
            return min(cap, (lu or 0) + (ru or 0))
        return None
    if isinstance(node, ast.Call):
        return _estimate_call_seq_units(node, env, seq_env, cap=cap)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        mult = 1
        known = False
        for gen in node.generators:
            gu = _estimate_seq_units(gen.iter, env, seq_env, cap=cap)
            if gu is not None:
                mult = min(cap, mult * max(1, gu))
                known = True
        if not known:
            return None
        if isinstance(node, ast.DictComp):
            ku = _estimate_seq_units(node.key, env, seq_env, cap=cap) or 1
            vu = (_estimate_seq_units(node.value, env, seq_env, cap=cap) if node.value is not None else None) or 1
            elt_u = max(1, min(cap, ku + vu))
        else:
            elt_u = max(1, _estimate_seq_units(node.elt, env, seq_env, cap=cap) or 1)
        return min(cap, mult * elt_u)
    if isinstance(node, ast.Starred):
        return _estimate_seq_units(node.value, env, seq_env, cap=cap)
    return None


def max_python_literal_expansion(
    sources: Sequence[str],
    *,
    cap: int = MAX_PYTHON_LITERAL_EXPANSION_UNITS + 1,
) -> int:
    """Return the maximum static sequence/string/iterable expansion size across Python snippets."""
    peak = 0
    env: dict[str, int] = {}
    seq_env: dict[str, int] = {}
    for src in sources:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                iv = _eval_const_int(stmt.value, env, cap=cap)
                if iv is not None:
                    env[stmt.targets[0].id] = iv
                else:
                    su = _estimate_seq_units(stmt.value, env, seq_env, cap=cap)
                    if su is not None:
                        seq_env[stmt.targets[0].id] = su
                        peak = max(peak, su)
            for node in ast.walk(stmt):
                if isinstance(node, ast.BinOp) and _is_oversized_power(node, env):
                    return cap
                su = _estimate_seq_units(node, env, seq_env, cap=cap)
                if su is not None:
                    peak = max(peak, su)
                    if peak >= cap:
                        return cap
    return peak


def has_oversized_literal_expansion(
    code: str,
    tests: Sequence[str],
    *,
    max_units: int = MAX_PYTHON_LITERAL_EXPANSION_UNITS,
) -> bool:
    """Deterministically screen oversized literal/sequence/range expansions before verifier dispatch."""
    return max_python_literal_expansion((code, *tests), cap=max_units + 1) > max_units


def python_test_plan_with_reason(
    conv: ChatConversation,
    tests: Sequence[str],
) -> tuple[tuple[str, tuple[str, ...]] | None, str | None]:
    """Validate Python test eligibility and return `(plan, rejection_reason)`."""
    if len(conv.turns) < 2 or conv.turns[-2].role != "user" or conv.turns[-1].role != "assistant":
        return None, "missing_or_weak_python_tests"
    blocks = list(_CODE_FENCE_RE.finditer(conv.turns[-1].content))
    if len(blocks) != 1 or _LANG_ALIASES.get(blocks[0][1].casefold()) != "python":
        return None, "missing_or_weak_python_tests"
    code = blocks[0][2]
    # Seeding random cannot control the clock or OS entropy in a program or its assertions.
    if _UNSEEDED_INPUT.search(code) or any(_UNSEEDED_INPUT.search(test) for test in tests):
        return None, "missing_or_weak_python_tests"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            targets = _tested_functions(code, tests)
            if not targets:
                return None, "missing_or_weak_python_tests"
            prompt = conv.turns[-2].content
            extra = _sample_assertions(prompt, targets[0]) if len(targets) == 1 else ()
            if has_oversized_literal_expansion(code, (*tests, *extra)):
                return None, "python_oversized_literal_expansion"
            return (code, extra), None
    except (SyntaxError, ValueError, RecursionError):
        return None, "missing_or_weak_python_tests"


def python_test_plan(conv: ChatConversation, tests: Sequence[str]) -> tuple[str, tuple[str, ...]] | None:
    """Require two distinct function cases, at least one check beyond a null result, and bounded literal expansions."""
    return python_test_plan_with_reason(conv, tests)[0]


_SANDBOX_INFRA_EXIT = 99

_BATCH_TEST_RUNNER_SRC = """
import contextlib, ctypes, errno, json, os, platform, pwd, random, resource, select, signal, struct, sys, time

seed = int(os.environ.pop("PYTHONHASHSEED"))

TEST_FAIL_EXIT = 1
PASS_EXIT = 42
SANDBOX_BLOCKED_EXIT = 43
INFRA_EXIT = 99
WORK_BUDGET_EXIT = 120
MEMORY_LIMIT_EXIT = 121
CPU_LIMIT_EXIT = 122
WALL_TIMEOUT = 124
PER_ITEM_TIMEOUT_S = 1.0
MAX_WORKERS = 4
AS_LIMIT_BYTES = 512 * 1024 * 1024
NOFILE_LIMIT = 32

out_fd = os.dup(1)
devnull_fd = os.open(os.devnull, os.O_RDWR)
raw_in = sys.stdin.read()
with contextlib.suppress(Exception):
    sys.stdin.close()
items = json.loads(raw_in)
results = [{"reason": "test_fail", "exit_code": TEST_FAIL_EXIT, "signal": None} for _ in items]

nobody_uid = None
nobody_gid = None
with contextlib.suppress(KeyError):
    pw = pwd.getpwnam("nobody")
    nobody_uid = pw.pw_uid
    nobody_gid = pw.pw_gid

drop_to_nobody = hasattr(os, "geteuid") and os.geteuid() == 0
if drop_to_nobody and (nobody_uid is None or nobody_gid is None):
    os._exit(INFRA_EXIT)

def _ro_stdlib_dirs():
    dirs = []
    for p in (
        sys.base_prefix,
        sys.base_exec_prefix,
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/usr/share/zoneinfo",
    ):
        if p and os.path.isdir(p):
            rp = os.path.realpath(p)
            if rp not in dirs:
                dirs.append(rp)
    return tuple(dirs)

_ALLOWED_RO_DIRS = _ro_stdlib_dirs()
_BLOCKED_AUDIT_EVENTS = frozenset({
    "ctypes.dlopen",
    "ctypes.dlsym",
    "os.chmod",
    "os.chown",
    "os.fork",
    "os.forkpty",
    "os.kill",
    "os.link",
    "os.mkdir",
    "os.posix_spawn",
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.symlink",
    "os.system",
    "os.truncate",
    "shutil.chown",
    "shutil.copyfile",
    "shutil.copytree",
    "shutil.move",
    "shutil.rmtree",
    "socket.__new__",
    "socket.bind",
    "socket.connect",
    "subprocess.Popen",
})

def _path_in_allowed_ro(raw_path):
    if not isinstance(raw_path, (str, bytes)):
        return False
    try:
        path = os.fsdecode(raw_path)
        rp = os.path.realpath(path)
    except (OSError, ValueError):
        return False
    if rp in ("/etc/ld.so.cache", "/dev/null"):
        return True
    return any(rp == d or rp.startswith(d + "/") for d in _ALLOWED_RO_DIRS)

def _audit_hook(event, args):
    if event in _BLOCKED_AUDIT_EVENTS:
        raise PermissionError(f"Sandbox blocked audit event: {event}")
    if event in ("os.listdir", "os.scandir"):
        target = args[0] if args else None
        if not _path_in_allowed_ro(target):
            raise PermissionError(f"Sandbox blocked directory listing: {event}")
    elif event == "open":
        path = args[0] if len(args) > 0 else None
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
            raise PermissionError("Sandbox blocked write open()")
        o_tmp = getattr(os, "O_TMPFILE", 0) & ~getattr(os, "O_DIRECTORY", 0)
        wflags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | o_tmp
        if isinstance(flags, int) and (flags & wflags):
            raise PermissionError("Sandbox blocked write flags in open()")
        if not isinstance(path, int) and not _path_in_allowed_ro(path):
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)

def _install_kernel_sandbox():
    if sys.platform != "linux":
        os._exit(INFRA_EXIT)
    arch = platform.machine().lower()
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    syscall = libc.syscall
    syscall.restype = ctypes.c_long

    # PR_SET_NO_NEW_PRIVS = 38 (mandatory for unprivileged Landlock & Seccomp)
    if prctl(38, 1, 0, 0, 0) != 0:
        os._exit(INFRA_EXIT)

    # Landlock LSM: read-only strictly to Python stdlib & shared libs (blocks reading/mutating /home, /tmp, etc.)
    is_nobody = nobody_uid is not None and hasattr(os, "geteuid") and os.geteuid() == nobody_uid
    require_landlock = not (is_nobody and "--isolated-container" in sys.argv)
    abi = syscall(ctypes.c_long(444), ctypes.c_void_p(0), ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        if require_landlock:
            os._exit(INFRA_EXIT)
    else:
        fs_all = 0x1FFF
        if abi >= 2:
            fs_all |= 1 << 13
        if abi >= 3:
            fs_all |= 1 << 14
        if abi >= 5:
            fs_all |= 1 << 15
        ro_file = (1 << 0) | (1 << 2)
        ro_dir = (1 << 0) | (1 << 2) | (1 << 3)
        attr = struct.pack("=QQ", fs_all, 0x3) if abi >= 4 else struct.pack("=Q", fs_all)
        rs_fd = syscall(ctypes.c_long(444), ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
        if rs_fd < 0:
            os._exit(INFRA_EXIT)
        try:
            for d in _ALLOWED_RO_DIRS:
                fd = os.open(d, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = struct.pack("=Qi", ro_dir, fd)
                    if syscall(ctypes.c_long(445), ctypes.c_int(rs_fd), ctypes.c_int(1), ctypes.c_char_p(rule), ctypes.c_uint32(0)) != 0:
                        os._exit(INFRA_EXIT)
                finally:
                    os.close(fd)
            for fpath in ("/etc/ld.so.cache", "/dev/null"):
                if os.path.exists(fpath):
                    fd = os.open(fpath, os.O_PATH | os.O_CLOEXEC)
                    try:
                        rule = struct.pack("=Qi", ro_file, fd)
                        if syscall(ctypes.c_long(445), ctypes.c_int(rs_fd), ctypes.c_int(1), ctypes.c_char_p(rule), ctypes.c_uint32(0)) != 0:
                            os._exit(INFRA_EXIT)
                    finally:
                        os.close(fd)
            if syscall(ctypes.c_long(446), ctypes.c_int(rs_fd), ctypes.c_uint32(0)) != 0:
                os._exit(INFRA_EXIT)
        finally:
            os.close(rs_fd)

    # Default-deny Seccomp-BPF allowlist: blocks unlink, rmdir, rename, mkdir, write-open, sockets, fork/execve, kill, setitimer
    if arch in ("x86_64", "amd64"):
        audit_arch = 0xC000003E
        nr_open = 2
        nr_openat = 257
        allowed = (
            0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 17, 19, 20, 21,
            24, 25, 28, 32, 33, 35, 39, 60, 72, 79, 89, 96, 102, 104, 107, 108,
            131, 186, 201, 202, 204, 217, 228, 229, 230, 231, 262, 267, 269,
            273, 292, 318, 332, 334, 436, 439,
        )
    elif arch in ("aarch64", "arm64"):
        audit_arch = 0xC00000B7
        nr_open = None
        nr_openat = 56
        allowed = (
            17, 23, 24, 25, 48, 57, 61, 62, 63, 64, 65, 66, 67, 78, 79, 80,
            93, 94, 98, 99, 101, 113, 114, 115, 123, 124, 132, 135, 139, 169,
            172, 174, 175, 176, 177, 178, 214, 215, 216, 222, 226, 233, 278,
            291, 293, 436, 439,
        )
    else:
        os._exit(INFRA_EXIT)

    o_tmp = getattr(os, "O_TMPFILE", 0) & ~getattr(os, "O_DIRECTORY", 0)
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | o_tmp
    ret_allow = 0x7FFF0000
    ret_kill = 0x80000000
    ret_eperm = 0x00050000 | errno.EPERM
    insns = [
        struct.pack("=HBBI", 0x20, 0, 0, 4),
        struct.pack("=HBBI", 0x15, 1, 0, audit_arch),
        struct.pack("=HBBI", 0x06, 0, 0, ret_kill),
        struct.pack("=HBBI", 0x20, 0, 0, 0),
        struct.pack("=HBBI", 0x15, 0, 4, nr_openat),
        struct.pack("=HBBI", 0x20, 0, 0, 32),
        struct.pack("=HBBI", 0x45, 1, 0, write_flags),
        struct.pack("=HBBI", 0x06, 0, 0, ret_allow),
        struct.pack("=HBBI", 0x06, 0, 0, ret_eperm),
    ]
    if nr_open is not None:
        insns.extend([
            struct.pack("=HBBI", 0x15, 0, 4, nr_open),
            struct.pack("=HBBI", 0x20, 0, 0, 24),
            struct.pack("=HBBI", 0x45, 1, 0, write_flags),
            struct.pack("=HBBI", 0x06, 0, 0, ret_allow),
            struct.pack("=HBBI", 0x06, 0, 0, ret_eperm),
        ])
    n_allow = len(allowed)
    for idx, nr in enumerate(allowed):
        insns.append(struct.pack("=HBBI", 0x15, n_allow - idx, 0, nr))
    insns.append(struct.pack("=HBBI", 0x06, 0, 0, ret_eperm))
    insns.append(struct.pack("=HBBI", 0x06, 0, 0, ret_allow))

    buf = ctypes.create_string_buffer(b"".join(insns))
    class _SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    prog = _SockFprog(len(insns), ctypes.addressof(buf))
    # PR_SET_SECCOMP = 22, SECCOMP_MODE_FILTER = 2
    if prctl(22, 2, ctypes.addressof(prog), 0, 0) != 0:
        os._exit(INFRA_EXIT)
    sys.addaudithook(_audit_hook)

def _run_child(code, tests, close_fds):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with contextlib.suppress(OSError):
        os.setpgrp()
    os.dup2(devnull_fd, 0)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    for fd in close_fds:
        with contextlib.suppress(OSError):
            os.close(fd)
    os.environ.clear()
    random.seed(seed)
    if drop_to_nobody:
        try:
            os.setgroups([])
            os.setgid(nobody_gid)
            os.setuid(nobody_uid)
        except OSError:
            os._exit(INFRA_EXIT)
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    # Soft 1s triggers our tamper-proof SIGXCPU handler -> CPU_LIMIT_EXIT; hard 2s is kernel backstop.
    def _on_xcpu(_sig, _frame):
        os._exit(CPU_LIMIT_EXIT)
    signal.signal(signal.SIGXCPU, _on_xcpu)
    resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
    soft_as, hard_as = resource.getrlimit(resource.RLIMIT_AS)
    cap_as = AS_LIMIT_BYTES if hard_as == resource.RLIM_INFINITY else min(AS_LIMIT_BYTES, hard_as)
    if soft_as == resource.RLIM_INFINITY or soft_as > cap_as:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_AS, (cap_as, cap_as))
    soft_nf, hard_nf = resource.getrlimit(resource.RLIMIT_NOFILE)
    cap_nf = NOFILE_LIMIT if hard_nf == resource.RLIM_INFINITY else min(NOFILE_LIMIT, hard_nf)
    if soft_nf == resource.RLIM_INFINITY or soft_nf > cap_nf:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (cap_nf, cap_nf))
    def _on_alarm(_sig, _frame):
        os._exit(WALL_TIMEOUT)
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, PER_ITEM_TIMEOUT_S)
    try:
        _install_kernel_sandbox()
    except BaseException:
        os._exit(INFRA_EXIT)
    # Reject large Python workloads by work done, before host load can
    # decide whether they happen to fit the wall-clock deadline.
    remaining = 1_000_000
    def count_line(_code, _line):
        nonlocal remaining
        remaining -= 1
        if remaining == 0:
            os._exit(WORK_BUDGET_EXIT)
    def count_back_edge(_code, offset, destination):
        # LINE does not fire again when a one-line loop jumps to the same source line.
        if destination <= offset:
            count_line(_code, None)
    monitor = sys.monitoring
    monitor.use_tool_id(monitor.PROFILER_ID, "test budget")
    monitor.register_callback(monitor.PROFILER_ID, monitor.events.LINE, count_line)
    event_mask = monitor.events.LINE
    for event in (monitor.events.JUMP, monitor.events.BRANCH_LEFT, monitor.events.BRANCH_RIGHT):
        monitor.register_callback(monitor.PROFILER_ID, event, count_back_edge)
        event_mask |= event
    monitor.set_events(monitor.PROFILER_ID, event_mask)
    exit_code = TEST_FAIL_EXIT
    try:
        ns = {"__name__": "__aro_test__"}
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        for test_src in tests:
            exec(compile(test_src, "<test>", "exec"), ns, ns)
        exit_code = PASS_EXIT
    except MemoryError:
        exit_code = MEMORY_LIMIT_EXIT
    except PermissionError:
        exit_code = SANDBOX_BLOCKED_EXIT
    except OSError as exc:
        exit_code = SANDBOX_BLOCKED_EXIT if exc.errno == errno.EPERM else TEST_FAIL_EXIT
    except BaseException:
        exit_code = TEST_FAIL_EXIT
    os._exit(exit_code)

has_pidfd = hasattr(os, "pidfd_open")
active = {}
next_idx = 0
n_items = len(items)

def _kill_all_active():
    for child_pid in list(active):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(child_pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(child_pid, signal.SIGKILL)

def _on_coordinator_term(_sig, _frame):
    _kill_all_active()
    os._exit(143)

signal.signal(signal.SIGTERM, _on_coordinator_term)

def _reap_pid(pid, status, timed_out=False):
    idx, _dl, pfd = active.pop(pid)
    if pfd is not None:
        with contextlib.suppress(OSError):
            os.close(pfd)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)
    if os.WIFEXITED(status):
        ec = os.WEXITSTATUS(status)
        if ec == INFRA_EXIT:
            _kill_all_active()
            os._exit(INFRA_EXIT)
        if timed_out or ec == WALL_TIMEOUT:
            results[idx] = {"reason": "wall_timeout", "exit_code": ec, "signal": None}
        elif ec == PASS_EXIT:
            results[idx] = {"reason": "pass", "exit_code": ec, "signal": None}
        elif ec == WORK_BUDGET_EXIT:
            results[idx] = {"reason": "work_budget", "exit_code": ec, "signal": None}
        elif ec == MEMORY_LIMIT_EXIT:
            results[idx] = {"reason": "memory_limit", "exit_code": ec, "signal": None}
        elif ec == CPU_LIMIT_EXIT:
            results[idx] = {"reason": "cpu_limit", "exit_code": ec, "signal": None}
        elif ec == SANDBOX_BLOCKED_EXIT:
            results[idx] = {"reason": "sandbox_blocked", "exit_code": ec, "signal": None}
        else:
            results[idx] = {"reason": "test_fail", "exit_code": ec, "signal": None}
    elif os.WIFSIGNALED(status):
        sig = os.WTERMSIG(status)
        if timed_out:
            results[idx] = {"reason": "wall_timeout", "exit_code": None, "signal": sig}
        elif sig == signal.SIGXCPU:
            results[idx] = {"reason": "cpu_limit", "exit_code": None, "signal": sig}
        else:
            results[idx] = {"reason": "signal_killed", "exit_code": None, "signal": sig}
    elif timed_out:
        results[idx] = {"reason": "wall_timeout", "exit_code": None, "signal": None}
    else:
        results[idx] = {"reason": "test_fail", "exit_code": None, "signal": None}

while next_idx < n_items or active:
    while next_idx < n_items and len(active) < MAX_WORKERS:
        item = items[next_idx]
        code = item.get("code", "")
        tests = item.get("tests", [])
        cur_idx = next_idx
        next_idx += 1
        if not code or not tests:
            results[cur_idx] = {"reason": "empty_input", "exit_code": None, "signal": None}
            continue
        extra_fds = [devnull_fd, out_fd]
        for _i, _dl, pfd in active.values():
            if pfd is not None:
                extra_fds.append(pfd)
        pid = os.fork()
        if pid == 0:
            _run_child(code, tests, extra_fds)
        pfd = None
        if has_pidfd:
            with contextlib.suppress(OSError):
                pfd = os.pidfd_open(pid, 0)
        active[pid] = (cur_idx, time.monotonic() + PER_ITEM_TIMEOUT_S + 0.15, pfd)

    reaped_any = False
    while active:
        try:
            r_pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if r_pid == 0:
            break
        if r_pid in active:
            _reap_pid(r_pid, status)
            reaped_any = True

    now = time.monotonic()
    for pid in list(active):
        _idx, dl, _pfd = active[pid]
        if now >= dl:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)
            try:
                _, st = os.waitpid(pid, 0)
            except ChildProcessError:
                st = 1
            if pid in active:
                _reap_pid(pid, st, timed_out=True)
            reaped_any = True

    if active and not reaped_any:
        min_rem = max(0.001, min(dl - time.monotonic() for _i, dl, _p in active.values()))
        pfds = [pfd for _i, _dl, pfd in active.values() if pfd is not None]
        if len(pfds) == len(active):
            select.select(pfds, [], [], min_rem)
        else:
            time.sleep(min(0.002, min_rem))

os.close(devnull_fd)
with os.fdopen(out_fd, "wb") as out_fh:
    out_fh.write(json.dumps(results).encode("utf-8"))
    out_fh.flush()
"""


def _reason_to_verdict(reason: PythonExitReason) -> bool | None:
    if reason == "pass":
        return True
    if reason in UNRESOLVED_PYTHON_EXIT_REASONS:
        return None
    return False


def verify_python_code_tests_batch_detailed(
    items: Sequence[tuple[str, Sequence[str]]],
    *,
    timeout_s: float = 30.0,
    seed: int = 42,
    isolated_container: bool = False,
) -> list[PythonTestResult]:
    """Return structured per-program verification results, treating all resource-limit exits as unresolved."""
    if not items:
        return []
    payload = json.dumps(
        [{"code": code, "tests": list(tests)} for code, tests in items],
        separators=(",", ":"),
    ).encode("utf-8")
    work_dir = tempfile.mkdtemp(prefix="aro_code_verify_")
    try:
        os.chmod(work_dir, 0o555)
        # -I would ignore PYTHONHASHSEED. Keep the safe path, omit site packages
        # and pass only the seed to make string-set iteration repeatable.
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-P", "-s", "-S", "-c", _BATCH_TEST_RUNNER_SRC, *(["--isolated-container"] if isolated_container else [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=work_dir,
            env={"PYTHONHASHSEED": str(seed)},
            start_new_session=True,
            close_fds=True,
        )
        try:
            stdout, _ = proc.communicate(input=payload, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                _ = proc.communicate(timeout=0.5)
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    _ = proc.communicate(timeout=2)
            raise TimeoutError(f"Python verification batch exceeded {timeout_s}s") from exc
    finally:
        with contextlib.suppress(OSError):
            os.chmod(work_dir, 0o700)
        shutil.rmtree(work_dir, ignore_errors=True)

    if proc.returncode == _SANDBOX_INFRA_EXIT:
        raise RuntimeError(
            "Python verification sandbox kernel lockdown failed (refusing unisolated execution)"
        )
    if proc.returncode:
        raise RuntimeError(f"Python verification batch failed with status {proc.returncode}")
    raw_outcomes = cast("list[object]", json.loads(stdout))
    if len(raw_outcomes) != len(items):
        raise ValueError("Expected one verdict per Python program")
    detailed: list[PythonTestResult] = []
    for (code, tests), raw in zip(items, raw_outcomes, strict=True):
        if not isinstance(raw, dict):
            raise ValueError("Expected structured outcome object per Python program")
        rec = cast("dict[str, object]", raw)
        reason_raw = rec.get("reason")
        if not isinstance(reason_raw, str) or reason_raw not in _VALID_PYTHON_EXIT_REASONS:
            raise ValueError(f"Unexpected Python verifier exit reason: {reason_raw!r}")
        reason = cast("PythonExitReason", reason_raw)
        ec_raw = rec.get("exit_code")
        sig_raw = rec.get("signal")
        detailed.append(
            PythonTestResult(
                program_sha256=python_program_sha256(code),
                tests_sha256=python_tests_sha256(tests),
                seed=seed,
                verdict=_reason_to_verdict(reason),
                reason=reason,
                exit_code=ec_raw if isinstance(ec_raw, int) and not isinstance(ec_raw, bool) else None,
                signal_num=sig_raw if isinstance(sig_raw, int) and not isinstance(sig_raw, bool) else None,
            )
        )
    return detailed


def verify_python_code_tests_batch(
    items: Sequence[tuple[str, Sequence[str]]],
    *,
    timeout_s: float = 30.0,
    seed: int = 42,
    isolated_container: bool = False,
) -> list[bool | None]:
    """Return per-program verdicts, using None for unresolved resource-limit exits. Local execution requires Landlock."""
    return [
        res.verdict
        for res in verify_python_code_tests_batch_detailed(
            items,
            timeout_s=timeout_s,
            seed=seed,
            isolated_container=isolated_container,
        )
    ]


def adapt_code(  # noqa: PLR0911
    row: Mapping[str, object],
    *,
    source_name: str = "",
    counter: QuarantineCounter | None = None,
) -> tuple[ChatConversation, str] | None:
    """Adapt a Magicoder OSS (`problem`/`solution`) or OpenCodeInstruct (`input`/`output`) row."""
    prompt = row.get("problem") if "problem" in row else row.get("input")
    solution = row.get("solution") if "solution" in row else row.get("output")
    hint_raw = row.get("lang")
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
    if source_name == "opencodeinstruct":
        if lang != "python":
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


def build_validated_preference_pair(  # noqa: PLR0913
    prompt_turns: tuple[ChatTurn, ...],
    chosen_turn: ChatTurn,
    rejected_turn: ChatTurn,
    *,
    source: str,
    score_gap: float | None = None,
    max_length_ratio: float = 2.0,
    tok: Tokenizer | None = None,
    max_slot_len: int | None = None,
    counter: QuarantineCounter | None = None,
) -> PreferencePair | None:
    """Validate and optionally pre-render a preference pair once (length ratio + optional slot-length cap)."""
    if chosen_turn == rejected_turn or chosen_turn.tool_calls or rejected_turn.tool_calls:
        _reject(counter, "identical_or_tool_pair")
        return None
    if (chosen_turn.think is None) != (rejected_turn.think is None):
        _reject(counter, "think_mode_mismatch")
        return None
    c_conv = ChatConversation(turns=(*prompt_turns, chosen_turn))
    r_conv = ChatConversation(turns=(*prompt_turns, rejected_turn))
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
        c_len = c_span[1] - c_span[0]
        r_len = r_span[1] - r_span[0]
    else:
        c_len = len(chosen_turn.content) + len(chosen_turn.think or "")
        r_len = len(rejected_turn.content) + len(rejected_turn.think or "")
    if max(c_len / r_len, r_len / c_len) > max_length_ratio:
        _reject(counter, "length_ratio_exceeded")
        return None
    _accept(counter)
    return PreferencePair(
        pair_id=_stable_pair_id(source, c_conv, r_conv),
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
    counter: QuarantineCounter | None = None,
) -> PreferencePair | None:
    """Adapt UltraFeedback/Orca preference rows with strict score, think, and token-length checks."""
    score_c = row.get("score_chosen")
    score_r = row.get("score_rejected")
    has_scores = (
        isinstance(score_c, (int, float))
        and not isinstance(score_c, bool)
        and isinstance(score_r, (int, float))
        and not isinstance(score_r, bool)
    )
    if source == "ultrafeedback" and not has_scores:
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

    c_conv = adapt_smoltalk2_row({"messages": row.get("chosen")})
    r_conv = adapt_smoltalk2_row({"messages": row.get("rejected")})
    if c_conv is None or r_conv is None:
        _reject(counter, "invalid_pair_schema")
        return None
    if c_conv.turns[:-1] != r_conv.turns[:-1]:
        _reject(counter, "prompt_mismatch")
        return None
    return build_validated_preference_pair(
        c_conv.turns[:-1],
        c_conv.turns[-1],
        r_conv.turns[-1],
        source=source,
        score_gap=score_gap,
        max_length_ratio=max_length_ratio,
        tok=tok,
        max_slot_len=max_slot_len,
        counter=counter,
    )


__all__ = [
    "EXPLICIT_THINK_CUE",
    "POSTTRAIN_SOURCES",
    "MathProblemSourceKind",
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
    "extract_row_unit_tests",
    "has_competing_duplicate_defs",
    "has_inexact_division",
    "has_unused_python_fixture",
    "extract_terminal_math",
    "has_unrequested_repetition",
    "is_concise_code_conversation",
    "is_long_form_chat_request",
    "make_concise_python_conversation",
    "math_problem_source_kind",
    "passes_python_source_review",
    "prepare_explicit_think_conversation",
    "python_test_plan",
    "strip_outer_math_delims",
    "verify_python_code_tests_batch",
]
