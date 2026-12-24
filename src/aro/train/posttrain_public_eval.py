"""Offline-cached public post-training benchmark suite (IFEval, GSM8K, HumanEval, MBPP).

Strictly separates dataset mirroring (CPU-only cache builder writing SHA-256 verified JSON files)
from GPU evaluation (read-only offline cache loading, compiled batched FP32 greedy decoding,
deterministic verifiers, and isolated sandbox execution for code benchmarks).
"""

from __future__ import annotations

import ast
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, cast

import torch

from aro.data.benchmark_registry import (
    POSTTRAIN_BENCHMARK_SPECS_BY_TASK,
    posttrain_benchmark_registry_sha256,
)
from aro.data.chat_format import (
    EOD_ID,
    THINK_OPEN_ID,
    ChatTurn,
    parse_assistant_turn_ids,
    render_generation_prefix,
)
from aro.data.scaling_corpus import atomic_write_json, token_id_byte_table
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.kernels import aro_runtime_mode
from aro.nn_utils import highest_precision_scope, module_device
from aro.train.posttrain_sandbox import (
    WALL_TIMEOUT_SECONDS,
    SandboxInfraError,
    execute_python_script,
)
from aro.train.public_eval import stable_digest

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from tokenizers import Tokenizer

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_sandbox import SandboxBackend

type JsonObject = dict[str, object]

POSTTRAIN_PUBLIC_TASKS: tuple[str, ...] = (
    "ifeval",
    "gsm8k",
    "openai_humaneval",
    "mbpp",
)
DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH = f"eval_cache/posttrain_v1_{posttrain_benchmark_registry_sha256()[:12]}"

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_HIGHLIGHT_RE = re.compile(r"\*{1,2}[^*\n]+\*{1,2}")
_PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
_TITLE_RE = re.compile(r"<<[^\n<>]+>>")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_ASCII_WORD_RE = re.compile(r"[A-Za-z]+")

# Unicode script ranges + Latin-script function words covering all 21 IFEval non-English languages plus English.
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "ar": ((0x0600, 0x06FF), (0x0750, 0x077F)),
    "fa": ((0x0600, 0x06FF),),
    "ur": ((0x0600, 0x06FF),),
    "bn": ((0x0980, 0x09FF),),
    "gu": ((0x0A80, 0x0AFF),),
    "hi": ((0x0900, 0x097F),),
    "mr": ((0x0900, 0x097F),),
    "ne": ((0x0900, 0x097F),),
    "kn": ((0x0C80, 0x0CFF),),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "pa": ((0x0A00, 0x0A7F),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "th": ((0x0E00, 0x0E7F),),
    "bg": ((0x0400, 0x04FF),),
    "ru": ((0x0400, 0x04FF),),
}
_LATIN_LANG_MARKERS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "that", "with", "for", "this", "from", "have", "are", "was"}),
    "de": frozenset({"und", "der", "die", "das", "ist", "nicht", "mit", "ein", "eine", "auch", "sich", "für"}),
    "fi": frozenset({"ja", "on", "ei", "että", "oli", "kun", "se", "hän", "ovat", "myös", "tai", "mutta"}),
    "it": frozenset({"che", "non", "per", "una", "con", "sono", "della", "anche", "come", "nel", "gli", "alla"}),
    "pt": frozenset({"que", "não", "para", "uma", "com", "por", "mais", "como", "dos", "das", "são", "também"}),
    "sw": frozenset({"na", "ya", "wa", "kwa", "ni", "katika", "za", "la", "au", "kama", "lakini", "pia"}),
    "vi": frozenset({"của", "và", "là", "trong", "có", "được", "không", "cho", "với", "một", "các", "những"}),
}
_ARABIC_PERSIAN_CHARS = frozenset("پچژگکی")
_URDU_CHARS = frozenset("ٹڈڑںےہھ")
_BG_MARKERS = frozenset({"че", "от", "за", "на", "се", "със", "или", "това", "като", "ще"})  # noqa: RUF001
_RU_MARKERS = frozenset({"что", "это", "как", "для", "или", "все", "при", "его", "она", "они", "быть"})  # noqa: RUF001


def write_verified_suite_json(cache_dir: Path, task: str, items: Sequence[JsonObject]) -> tuple[Path, str]:
    """Write one SHA-256 verified post-training benchmark cache JSON atomically."""
    spec = POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task]
    item_list = list(items)
    sha = stable_digest(item_list)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{task}.json"
    _ = atomic_write_json(
        out_path,
        {
            "task": task,
            "hf_repo": spec.hf_repo,
            "hf_config": spec.hf_config,
            "hf_split": spec.hf_split,
            "hf_revision": spec.hf_revision,
            "count": len(item_list),
            "sha256": sha,
            "items": item_list,
        },
    )
    return out_path, sha


def load_verified_posttrain_suite(cache_dir: Path, task: str) -> tuple[list[JsonObject], str]:
    """Load and SHA-256 verify one offline cached post-training benchmark JSON (never hits network)."""
    spec = POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task]
    path = cache_dir / f"{task}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing offline post-training eval cache for {task!r} at {path}; run cache builder first"
        )
    raw = cast("JsonObject", json.loads(path.read_text(encoding="utf-8")))
    items = cast("list[JsonObject]", raw.get("items", []))
    actual_sha = stable_digest(items)
    if (
        raw.get("task") != task
        or raw.get("hf_revision") != spec.hf_revision
        or not items
        or actual_sha != str(raw.get("sha256", ""))
    ):
        raise ValueError(f"Corrupt or mismatched offline eval cache for {task!r} at {path}")
    return items, actual_sha


# ---------------------------------------------------------------------------
# IFEval deterministic verifier (all 25 official instruction types + loose)
# ---------------------------------------------------------------------------


def _check_relation(count: int, target: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if rel == "less than":
        return count < target
    return count >= target


def _count_sentences(text: str) -> int:
    cleaned = _ABBREV_RE.sub("abbr", text.strip())
    if not cleaned:
        return 0
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if p.strip()]
    return max(1, len(parts))


def _detect_language_match(text: str, lang: str) -> bool:  # noqa: PLR0911
    """Deterministic script + function-word language matcher for all 21 IFEval non-English languages + English."""
    target = lang.strip().lower()
    stripped = text.strip()
    if not stripped:
        return False
    if target in _SCRIPT_RANGES:
        ranges = _SCRIPT_RANGES[target]
        alpha_chars = [ch for ch in stripped if ch.isalpha()]
        if not alpha_chars:
            return False
        in_script = sum(1 for ch in alpha_chars if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        if (in_script / float(len(alpha_chars))) < 0.50:
            return False
        if target == "fa" and not (set(stripped) & _ARABIC_PERSIAN_CHARS):
            return False
        if target == "ur" and not (set(stripped) & _URDU_CHARS):
            return False
        if target == "bg":
            words = set(_WORD_RE.findall(stripped.lower()))
            return len(words & _BG_MARKERS) >= len(words & _RU_MARKERS)
        if target == "ru":
            words = set(_WORD_RE.findall(stripped.lower()))
            return len(words & _RU_MARKERS) >= len(words & _BG_MARKERS)
        return True

    words = [m.group(0).lower() for m in _WORD_RE.finditer(stripped)]
    if not words:
        return False
    if target == "vi":
        has_vi_diacritics = any(ord(ch) > 0x0100 for ch in stripped if ch.isalpha())
        hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS["vi"])
        return has_vi_diacritics or hits >= 2
    if target in _LATIN_LANG_MARKERS:
        target_hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS[target])
        en_hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS["en"])
        if target == "en":
            return target_hits >= 1
        return target_hits >= 2 and target_hits >= en_hits
    return False


def check_ifeval_instruction(  # noqa: PLR0911, PLR0912, PLR0914, PLR0915
    response: str, instruction_id: str, kwargs: Mapping[str, object]
) -> bool:
    """Verify one official Google IFEval instruction deterministically."""
    text = response.strip()

    if instruction_id == "punctuation:no_comma":
        return "," not in response

    if instruction_id == "change_case:english_capital":
        return bool(_ASCII_WORD_RE.search(text)) and response == response.upper()

    if instruction_id == "change_case:english_lowercase":
        return bool(_ASCII_WORD_RE.search(text)) and response == response.lower()

    if instruction_id == "change_case:capital_word_frequency":
        words = [m.group(0) for m in _ASCII_WORD_RE.finditer(response)]
        cap_count = sum(1 for w in words if w.isupper())
        return _check_relation(
            cap_count,
            int(str(kwargs.get("capital_frequency", 0))),
            str(kwargs.get("capital_relation", "at least")),
        )

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kwargs.get("prompt_to_repeat", "")).strip()
        return bool(prompt_to_repeat) and text.lower().startswith(prompt_to_repeat.lower())

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in response.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "detectable_content:number_placeholders":
        return len(_PLACEHOLDER_RE.findall(response)) >= int(str(kwargs.get("num_placeholders", 1)))

    if instruction_id == "detectable_content:postscript":
        marker = str(kwargs.get("postscript_marker", "P.S.")).strip()
        low_m = marker.lower()
        if low_m == "p.p.s":
            pat = r"\s*p\.\s?p\.\s?s\."
        elif low_m in {"p.s.", "p.s"}:
            pat = r"\s*p\.\s?s\."
        else:
            pat = re.escape(marker)
        return re.search(pat, response, re.IGNORECASE) is not None

    if instruction_id == "detectable_format:constrained_response":
        return any(opt in text for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if instruction_id == "detectable_format:json_format":
        cand = text
        if cand.startswith("```"):
            cand = re.sub(r"^```(?:json)?\s*\n?", "", cand, flags=re.IGNORECASE)
            cand = re.sub(r"\n?```\s*$", "", cand)
        try:
            _ = cast("object", json.loads(cand.strip()))
        except json.JSONDecodeError:
            return False
        return True

    if instruction_id == "detectable_format:multiple_sections":
        spliter = str(kwargs.get("section_spliter", "Section")).strip()
        num_sec = int(str(kwargs.get("num_sections", 1)))
        matches = re.findall(rf"\s?{re.escape(spliter)}\s?\d+\s?", response)
        return len(matches) >= num_sec

    if instruction_id == "detectable_format:number_bullet_lists":
        num_b = int(str(kwargs.get("num_bullets", 1)))
        bullets = re.findall(r"^\s*\*[^\*].*$", response, re.MULTILINE) + re.findall(
            r"^\s*-.*$", response, re.MULTILINE
        )
        return len(bullets) == num_b

    if instruction_id == "detectable_format:number_highlighted_sections":
        return len(_HIGHLIGHT_RE.findall(response)) >= int(str(kwargs.get("num_highlights", 1)))

    if instruction_id == "detectable_format:title":
        return any(m.group(0)[2:-2].strip() for m in _TITLE_RE.finditer(response))

    if instruction_id == "keywords:existence":
        kws = [str(x) for x in cast("Sequence[object]", kwargs.get("keywords", []))]
        return all(re.search(re.escape(k), response, re.IGNORECASE) is not None for k in kws)

    if instruction_id == "keywords:forbidden_words":
        forb = [str(x) for x in cast("Sequence[object]", kwargs.get("forbidden_words", []))]
        return all(re.search(rf"\b{re.escape(w)}\b", response, re.IGNORECASE) is None for w in forb)

    if instruction_id == "keywords:frequency":
        keyword = str(kwargs.get("keyword", ""))
        cnt = len(re.findall(re.escape(keyword), response, re.IGNORECASE)) if keyword else 0
        return _check_relation(cnt, int(str(kwargs.get("frequency", 1))), str(kwargs.get("relation", "at least")))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kwargs.get("letter", "")).lower()
        cnt = response.lower().count(letter) if letter else 0
        return _check_relation(
            cnt, int(str(kwargs.get("let_frequency", 1))), str(kwargs.get("let_relation", "at least"))
        )

    if instruction_id == "language:response_language":
        return _detect_language_match(response, str(kwargs.get("language", "en")))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(str(kwargs.get("num_paragraphs", 1)))
        nth = int(str(kwargs.get("nth_paragraph", 1)))
        first_w = str(kwargs.get("first_word", "")).strip().lower()
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != num_p or not (1 <= nth <= len(paras)):
            return False
        first_tok = paras[nth - 1].split()[0].strip(".,!?;:\"'()[]{}").lower() if paras[nth - 1].split() else ""
        return first_tok == first_w

    if instruction_id == "length_constraints:number_paragraphs":
        num_p = int(str(kwargs.get("num_paragraphs", 1)))
        parts = re.split(r"\s?\*\*\*\s?", text)
        non_empty = [p for p in parts if p.strip()]
        return len(parts) == num_p and len(non_empty) == num_p

    if instruction_id == "length_constraints:number_sentences":
        return _check_relation(
            _count_sentences(response),
            int(str(kwargs.get("num_sentences", 1))),
            str(kwargs.get("relation", "at least")),
        )

    if instruction_id == "length_constraints:number_words":
        words = _WORD_RE.findall(response)
        return _check_relation(
            len(words), int(str(kwargs.get("num_words", 1))), str(kwargs.get("relation", "at least"))
        )

    if instruction_id == "startend:end_checker":
        end_phrase = str(kwargs.get("end_phrase", "")).strip().lower()
        cleaned = text.strip().strip('"').strip().lower()
        return bool(end_phrase) and cleaned.endswith(end_phrase)

    if instruction_id == "startend:quotation":
        return len(text) > 1 and text[0] == '"' and text[-1] == '"'

    raise ValueError(f"Unsupported IFEval instruction_id: {instruction_id!r}")


def _ifeval_loose_variants(response: str) -> tuple[str, ...]:
    lines = response.split("\n")
    trimmed = (
        "\n".join(lines[1:]).strip() if len(lines) > 1 else "",
        "\n".join(lines[:-1]).strip() if len(lines) > 1 else "",
        "\n".join(lines[1:-1]).strip() if len(lines) > 2 else "",
    )
    out: list[str] = [response.replace("*", "")]
    for v in trimmed:
        out.extend((v, v.replace("*", "")))
    return tuple(out)


def score_ifeval_item(
    response: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Mapping[str, object]],
) -> tuple[bool, list[bool], bool, list[bool]]:
    """Score one IFEval response returning `(strict_prompt, strict_insts, loose_prompt, loose_insts)`."""
    strict_insts = [
        check_ifeval_instruction(response, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list, strict=True)
    ]
    variants = _ifeval_loose_variants(response)
    loose_insts = [
        ok or any(check_ifeval_instruction(v, iid, kw) for v in variants)
        for ok, iid, kw in zip(strict_insts, instruction_id_list, kwargs_list, strict=True)
    ]
    return all(strict_insts), strict_insts, all(loose_insts), loose_insts


# ---------------------------------------------------------------------------
# GSM8K deterministic numeric extraction & comparison
# ---------------------------------------------------------------------------


def _parse_decimal(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def parse_gsm8k_gold(answer_field: str) -> Decimal:
    """Extract the exact canonical numeric target after `####` in a GSM8K gold answer."""
    m = _HASH_ANS_RE.search(answer_field)
    if m is None:
        raise ValueError(f"GSM8K gold answer missing '####': {answer_field!r}")
    val = _parse_decimal(m.group(1))
    if val is None:
        raise ValueError(f"Unparseable GSM8K gold value: {m.group(1)!r}")
    return val


def extract_gsm8k_answer(response: str) -> Decimal | None:
    r"""Extract numeric answer preferring `\boxed{...}`, then `#### <num>`, then final number."""
    boxed = [m.group(1) for m in _BOXED_RE.finditer(response)]
    if boxed:
        nums = [m.group(0) for m in _NUM_RE.finditer(boxed[-1])]
        if nums:
            return _parse_decimal(nums[-1])
    hash_m = [m.group(1) for m in _HASH_ANS_RE.finditer(response)]
    if hash_m:
        nums = [m.group(0) for m in _NUM_RE.finditer(hash_m[-1])]
        if nums:
            return _parse_decimal(nums[-1])
    nums = [m.group(0) for m in _NUM_RE.finditer(response)]
    if nums:
        return _parse_decimal(nums[-1])
    return None


# ---------------------------------------------------------------------------
# HumanEval & MBPP code extraction + sandboxed execution
# ---------------------------------------------------------------------------


def extract_python_candidate(response: str) -> str:
    """Extract the Python snippet from fenced markdown or fall back to raw response text."""
    fences = [m.group(1) for m in _CODE_FENCE_RE.finditer(response)]
    if fences:
        return fences[0]
    return response


def assemble_humaneval_script(prompt: str, entry_point: str, response: str, test_src: str) -> tuple[str | None, str | None]:
    """Assemble an executable HumanEval test script, handling full function or indented body completions."""
    cand = extract_python_candidate(response)
    if not cand.strip():
        return None, "extraction_error"
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", cand, re.MULTILINE):
        # Include any typing/helper imports from prompt header before the `def <entry_point>` line.
        def_match = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, re.MULTILINE)
        header = prompt[: def_match.start()] if def_match is not None else ""
        full_code = f"{header}\n{cand}\n"
    else:
        body_lines = cand.splitlines()
        if body_lines and not body_lines[0].startswith((" ", "\t")):
            cand = "\n".join(f"    {ln}" if ln.strip() else "" for ln in body_lines)
        full_code = f"{prompt}\n{cand}\n"
    script = f"{full_code}\n{test_src}\ncheck({entry_point})\n"
    try:
        _ = ast.parse(script)
    except SyntaxError:
        return None, "syntax_error"
    return script, None


def assemble_mbpp_script(test_setup_code: str, response: str, test_list: Sequence[str]) -> tuple[str | None, str | None]:
    """Assemble an executable MBPP test script with AST syntax pre-check."""
    cand = extract_python_candidate(response)
    if not cand.strip():
        return None, "extraction_error"
    setup = f"{test_setup_code}\n" if test_setup_code.strip() else ""
    tests = "\n".join(str(t) for t in test_list)
    script = f"{setup}{cand}\n\n{tests}\n"
    try:
        _ = ast.parse(script)
    except SyntaxError:
        return None, "syntax_error"
    return script, None


def _run_code_scripts(
    scripts: Sequence[tuple[int, str | None, str | None]],
    *,
    backend: SandboxBackend,
    max_workers: int = 8,
    timeout_s: float = WALL_TIMEOUT_SECONDS,
) -> dict[int, tuple[bool, str | None]]:
    outcomes: dict[int, tuple[bool, str | None]] = {}
    runnable: list[tuple[int, str]] = []
    for idx, script, pre_err in scripts:
        if script is None:
            outcomes[idx] = (False, pre_err or "extraction_error")
        else:
            runnable.append((idx, script))
    if not runnable:
        return outcomes

    def _exec_one(item: tuple[int, str]) -> tuple[int, bool, str | None]:
        idx, src = item
        res = execute_python_script(src, backend=backend, timeout_s=timeout_s)
        if res.infra_error:
            raise SandboxInfraError(f"Code eval sandbox infra error on item {idx}: {res.error}")
        if res.ok:
            return idx, True, None
        err = (res.error or "runtime_error").lower()
        if "timeout" in err or "timed_out" in err:
            return idx, False, "timeout"
        return idx, False, "runtime_or_assertion_error"

    workers = min(max_workers, len(runnable))
    if workers <= 1:
        for item in runnable:
            idx, ok, err = _exec_one(item)
            outcomes[idx] = (ok, err)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, ok, err in pool.map(_exec_one, runnable):
                outcomes[idx] = (ok, err)
    return outcomes


# ---------------------------------------------------------------------------
# Fast compiled batched greedy FP32 generation
# ---------------------------------------------------------------------------


def _batched_greedy_generate(
    session: StaticInferenceSession,
    prompts: Sequence[tuple[int, ...]],
    *,
    max_new_tokens: int,
    max_seq_len: int,
    batch_size: int = 32,
) -> tuple[list[tuple[int, ...]], list[str]]:
    """Generate greedy responses in length-sorted batches (zero padding waste, strict FP32)."""
    n = len(prompts)
    out_ids: list[tuple[int, ...]] = [() for _ in range(n)]
    out_stops: list[str] = ["overlength" for _ in range(n)]
    indexed: list[tuple[int, tuple[int, ...], int]] = []
    for idx, pref in enumerate(prompts):
        avail = max_seq_len - len(pref) - 1
        if avail < 1:
            continue
        indexed.append((idx, pref, min(max_new_tokens, avail)))
    indexed.sort(key=lambda item: len(item[1]))

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        prefs = [item[1] for item in chunk]
        budgets = [item[2] for item in chunk]
        cap = max(budgets)
        per_prompt = budgets if len(set(budgets)) > 1 else None
        batch_out = session.sample_actions(
            prefs,
            max_new_tokens=cap,
            max_new_tokens_per_prompt=per_prompt,
            temperature=0.0,
        )
        for (orig_idx, _, _), act_ids, stop_r in zip(
            chunk, batch_out.action_ids, batch_out.stop_reasons, strict=True
        ):
            out_ids[orig_idx] = act_ids
            out_stops[orig_idx] = stop_r
    return out_ids, out_stops


# ---------------------------------------------------------------------------
# Public post-training suite evaluators
# ---------------------------------------------------------------------------


def _gsm8k_fail_reason(
    *, started_think: bool, completed_think: bool, parsed_stop: str, has_tool_calls: bool
) -> str:
    if started_think and not completed_think:
        return "unclosed_think"
    if parsed_stop == "im_end":
        return "tool_call" if has_tool_calls else "no_visible_number"
    return parsed_stop


def evaluate_posttrain_public_suite(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    tok: Tokenizer,
    *,
    cache_dir: Path,
    tasks: Sequence[str] = POSTTRAIN_PUBLIC_TASKS,
    sandbox_backend: SandboxBackend | None = None,
    max_examples: int = 0,
    max_new_tokens: int = 512,
    batch_size: int = 32,
    use_compile: bool | None = None,
    save_predictions: bool = False,
    progress_fn: Callable[[str], None] | None = None,
) -> tuple[dict[str, JsonObject], dict[str, str], list[JsonObject] | None]:
    """Evaluate an ARO checkpoint on offline-cached public post-training benchmarks (IFEval/GSM8K/HumanEval/MBPP)."""
    dev = module_device(model)
    bt = token_id_byte_table(tok)
    max_seq_len = model.cfg.max_seq_len
    do_compile = (dev.type == "cuda") if use_compile is None else use_compile
    compiled = compile_decode_layers(model) if do_compile else None
    session = StaticInferenceSession(model, compiled_decode_layers=compiled)

    results: dict[str, JsonObject] = {}
    task_shas: dict[str, str] = {}
    preds_all: list[JsonObject] | None = [] if save_predictions else None

    with highest_precision_scope(enabled=True), aro_runtime_mode("reference"), torch.no_grad():
        for task in tasks:
            t0 = time.monotonic()
            items, sha = load_verified_posttrain_suite(cache_dir, task)
            task_shas[task] = sha
            subset = items[:max_examples] if max_examples > 0 else items
            n_items = len(subset)

            if task == "ifeval":
                prefs = [
                    (EOD_ID, *render_generation_prefix(tok, (ChatTurn(role="user", content=str(r["prompt"])),)))
                    for r in subset
                ]
                gen_ids, stops = _batched_greedy_generate(
                    session, prefs, max_new_tokens=max_new_tokens, max_seq_len=max_seq_len, batch_size=batch_size
                )
                s_prompt_ok = 0
                l_prompt_ok = 0
                s_inst_ok = 0
                l_inst_ok = 0
                inst_total = 0
                valid_stops = 0
                think_started = 0
                think_completed = 0
                invalid_ctrl = 0
                spurious_tool = 0
                tot_toks = 0
                for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
                    tot_toks += len(gids)
                    if stop_r == "im_end":
                        valid_stops += 1
                    parsed = parse_assistant_turn_ids(gids, bt)
                    started_think = bool(gids) and gids[0] == THINK_OPEN_ID
                    completed_think = parsed.think is not None
                    think_started += int(started_think)
                    think_completed += int(completed_think)
                    invalid_ctrl += int(parsed.stop_reason in {"invalid_control", "eod_error"})
                    spurious_tool += int(bool(parsed.tool_calls))
                    iids = [str(x) for x in cast("Sequence[object]", row["instruction_id_list"])]
                    kws = [cast("Mapping[str, object]", x) for x in cast("Sequence[object]", row["kwargs"])]
                    sp, si, lp, li = score_ifeval_item(parsed.content, iids, kws)
                    s_prompt_ok += int(sp)
                    l_prompt_ok += int(lp)
                    s_inst_ok += sum(int(x) for x in si)
                    l_inst_ok += sum(int(x) for x in li)
                    inst_total += len(iids)
                    if preds_all is not None:
                        preds_all.append(
                            {
                                "task": task,
                                "index": idx,
                                "key": row.get("key"),
                                "strict_prompt": sp,
                                "loose_prompt": lp,
                                "stop_reason": stop_r,
                                "parsed_stop_reason": parsed.stop_reason,
                                "used_think": started_think,
                                "completed_think": completed_think,
                                "spurious_tool_calls": len(parsed.tool_calls),
                                "output_tokens": len(gids),
                                "response": parsed.content,
                            }
                        )
                results[task] = {
                    "n": n_items,
                    "n_instructions": inst_total,
                    "prompt_level_strict_acc": s_prompt_ok / float(n_items),
                    "inst_level_strict_acc": s_inst_ok / float(max(1, inst_total)),
                    "prompt_level_loose_acc": l_prompt_ok / float(n_items),
                    "inst_level_loose_acc": l_inst_ok / float(max(1, inst_total)),
                    "valid_stop_rate": valid_stops / float(n_items),
                    "think_used_rate": think_started / float(n_items),
                    "think_completed_rate": think_completed / float(n_items),
                    "invalid_control_rate": invalid_ctrl / float(n_items),
                    "spurious_tool_call_rate": spurious_tool / float(n_items),
                    "mean_output_tokens": tot_toks / float(n_items),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }

            elif task == "gsm8k":
                prefs = [
                    (
                        EOD_ID,
                        *render_generation_prefix(
                            tok,
                            (
                                ChatTurn(
                                    role="user",
                                    content=(
                                        f"{row['question']}\n\n"
                                        r"Solve this step by step and write the final numeric answer inside \boxed{...}."
                                    ),
                                ),
                            ),
                        ),
                    )
                    for row in subset
                ]
                gen_ids, stops = _batched_greedy_generate(
                    session, prefs, max_new_tokens=max_new_tokens, max_seq_len=max_seq_len, batch_size=batch_size
                )
                correct = 0
                extract_fail = 0
                failed_by_reason: dict[str, int] = {}
                truncated = 0
                valid_stops = 0
                think_started = 0
                think_completed = 0
                invalid_ctrl = 0
                spurious_tool = 0
                tot_toks = 0
                for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
                    tot_toks += len(gids)
                    if stop_r == "im_end":
                        valid_stops += 1
                    else:
                        truncated += 1
                    parsed = parse_assistant_turn_ids(gids, bt)
                    started_think = bool(gids) and gids[0] == THINK_OPEN_ID
                    completed_think = parsed.think is not None
                    think_started += int(started_think)
                    think_completed += int(completed_think)
                    invalid_ctrl += int(parsed.stop_reason in {"invalid_control", "eod_error"})
                    spurious_tool += int(bool(parsed.tool_calls))
                    gold = parse_gsm8k_gold(str(row["answer"]))
                    pred = extract_gsm8k_answer(parsed.content)
                    if pred is None:
                        extract_fail += 1
                        reason = _gsm8k_fail_reason(
                            started_think=started_think,
                            completed_think=completed_think,
                            parsed_stop=parsed.stop_reason,
                            has_tool_calls=bool(parsed.tool_calls),
                        )
                        key = f"{stop_r}/{reason}"
                        failed_by_reason[key] = failed_by_reason.get(key, 0) + 1
                        ok = False
                    else:
                        ok = pred == gold
                    correct += int(ok)
                    if preds_all is not None:
                        preds_all.append(
                            {
                                "task": task,
                                "index": idx,
                                "passed": ok,
                                "gold": str(gold),
                                "pred": None if pred is None else str(pred),
                                "stop_reason": stop_r,
                                "parsed_stop_reason": parsed.stop_reason,
                                "used_think": started_think,
                                "completed_think": completed_think,
                                "spurious_tool_calls": len(parsed.tool_calls),
                                "output_tokens": len(gids),
                                "response": parsed.content,
                            }
                        )
                results[task] = {
                    "n": n_items,
                    "passed": correct,
                    "acc": correct / float(n_items),
                    "extraction_fail_counts": failed_by_reason,
                    "extraction_fail_rate": extract_fail / float(n_items),
                    "truncation_rate": truncated / float(n_items),
                    "valid_stop_rate": valid_stops / float(n_items),
                    "think_used_rate": think_started / float(n_items),
                    "think_completed_rate": think_completed / float(n_items),
                    "invalid_control_rate": invalid_ctrl / float(n_items),
                    "spurious_tool_call_rate": spurious_tool / float(n_items),
                    "mean_output_tokens": tot_toks / float(n_items),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }

            elif task in {"openai_humaneval", "mbpp"}:
                if sandbox_backend is None:
                    raise ValueError(f"Evaluating {task!r} requires a SandboxBackend")
                prefs: list[tuple[int, ...]] = []
                for row in subset:
                    if task == "openai_humaneval":
                        user_msg = (
                            "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
                            f"```python\n{row['prompt']}```"
                        )
                    else:
                        tests_preview = "\n".join(str(t) for t in cast("Sequence[object]", row["test_list"]))
                        user_msg = (
                            f"{row['text']}\n\nYour code should pass these tests:\n"
                            f"```python\n{tests_preview}\n```\n\n"
                            "Return only the Python solution inside a ```python``` block."
                        )
                    prefs.append((EOD_ID, *render_generation_prefix(tok, (ChatTurn(role="user", content=user_msg),))))

                gen_ids, stops = _batched_greedy_generate(
                    session, prefs, max_new_tokens=max_new_tokens, max_seq_len=max_seq_len, batch_size=batch_size
                )
                scripts: list[tuple[int, str | None, str | None]] = []
                parsed_texts: list[str] = []
                valid_stops = 0
                tot_toks = 0
                for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
                    tot_toks += len(gids)
                    if stop_r == "im_end":
                        valid_stops += 1
                    parsed = parse_assistant_turn_ids(gids, bt)
                    parsed_texts.append(parsed.content)
                    if task == "openai_humaneval":
                        sc, pre_err = assemble_humaneval_script(
                            str(row["prompt"]),
                            str(row["entry_point"]),
                            parsed.content,
                            str(row["test"]),
                        )
                    else:
                        sc, pre_err = assemble_mbpp_script(
                            str(row.get("test_setup_code", "")),
                            parsed.content,
                            cast("Sequence[str]", row["test_list"]),
                        )
                    scripts.append((idx, sc, pre_err))

                outcomes = _run_code_scripts(scripts, backend=sandbox_backend)
                passed = 0
                err_counts: dict[str, int] = {
                    "syntax_error": 0,
                    "runtime_or_assertion_error": 0,
                    "timeout": 0,
                    "extraction_error": 0,
                }
                for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
                    ok, err_cat = outcomes[idx]
                    passed += int(ok)
                    if not ok and err_cat is not None:
                        err_counts[err_cat] = err_counts.get(err_cat, 0) + 1
                    if preds_all is not None:
                        preds_all.append(
                            {
                                "task": task,
                                "index": idx,
                                "task_id": row.get("task_id"),
                                "passed": ok,
                                "failure_reason": err_cat,
                                "stop_reason": stop_r,
                                "output_tokens": len(gids),
                                "response": parsed_texts[idx],
                            }
                        )
                results[task] = {
                    "n": n_items,
                    "passed": passed,
                    "pass_at_1": passed / float(n_items),
                    "error_counts": err_counts,
                    "valid_stop_rate": valid_stops / float(n_items),
                    "mean_output_tokens": tot_toks / float(n_items),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }
            else:
                raise ValueError(f"Unsupported post-training public task: {task!r}")

            if progress_fn is not None:
                progress_fn(f"[posttrain_public_eval] finished {task}: {results[task]}")

    return results, task_shas, preds_all
