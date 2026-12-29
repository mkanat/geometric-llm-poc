"""Offline-cached public post-training benchmark suite (IFEval, GSM8K, HumanEval, MBPP).

Strictly separates dataset mirroring (CPU-only cache builder writing SHA-256 verified JSON files)
from GPU evaluation (read-only offline cache loading, compiled batched FP32 greedy decoding,
deterministic verifiers, and isolated sandbox execution for code benchmarks).
"""

from __future__ import annotations

import ast
import builtins
import math
import operator
import re
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from aro.data.benchmark_registry import (
    POSTTRAIN_PUBLIC_TASKS,
    load_verified_posttrain_suite,
    posttrain_benchmark_registry_sha256,
    stable_json_sha256,
)
from aro.data.chat_format import (
    EOD_ID,
    THINK_OPEN_ID,
    ChatTurn,
    parse_assistant_turn_ids,
    render_generation_prefix,
)
from aro.data.ifeval_verifier import check_ifeval_instruction
from aro.data.scaling_corpus import sha256_file, token_id_byte_table
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.kernels import aro_runtime_mode
from aro.nn_utils import highest_precision_scope, module_device
from aro.train.posttrain_rollouts import chunk_by_capacity
from aro.train.posttrain_sandbox import (
    SandboxInfraError,
    execute_python_script,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future

    from tokenizers import Tokenizer

    from aro.data.chat_format import ParsedAssistantTurn
    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_sandbox import SandboxBackend

type JsonObject = dict[str, object]
type Gsm8kExtractionSource = Literal["boxed", "hashes", "fallback", "none"]

PUBLIC_EVAL_SCORER_VERSION = "v5"
PUBLIC_GATE_EXPECTED_COUNTS: dict[str, int] = {
    "ifeval": 541,
    "gsm8k": 1319,
    "openai_humaneval": 164,
    "mbpp": 500,
}
PUBLIC_GATE_TOKENIZER = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
PUBLIC_GATE_TASK_SHAS = {
    "gsm8k": "13ee343c128dbc3cee820f744d547416974a23f2ea356a454d4aa3376a35bd37",
    "ifeval": "da0e63904bc5a28aa0a917e1b8ab3f175ba49894190085ea97898f8193fa7e7f",
    "openai_humaneval": "62eeaa082ca375405caa318234d2eadb3536c69ab5a5cbf7a70138aac686645c",
    "mbpp": "fae0b8302df11925d4e45d71caa9738da5a0702fd6796826c2bed7ebf293596a",
}
PUBLIC_GATE_MIN_IFEVAL_STRICT = 0.39
PUBLIC_GATE_MAX_IFEVAL_THINK_RATE = 0.01
PUBLIC_GATE_MIN_IFEVAL_VALID_STOP = 0.80
PUBLIC_GATE_MIN_GSM8K_ACC = 0.03
PUBLIC_GATE_MIN_GSM8K_VALID_STOP = 0.88
PUBLIC_GATE_MIN_HUMANEVAL_PASSED = 12
PUBLIC_GATE_MIN_MBPP_PASS_AT_1 = 0.06
PUBLIC_GATE_MAX_COMBINED_CODE_CAPS = 24

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_CODE_FENCE_RE = re.compile(r"```(?:python|py)?[ \t\r]*(?:\n(.*))?$", re.DOTALL | re.IGNORECASE)
_EXC_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::|$)")
_ARITY_MISMATCH_RE = re.compile(
    r"(?:positional argument|required positional argument|unexpected keyword argument"
    + r"|required keyword-only argument|multiple values for argument)",
    re.IGNORECASE,
)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_STRICT_DECIMAL_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
_VALID_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")


# ---------------------------------------------------------------------------
# IFEval loose scoring (instruction verification lives in aro.data.ifeval_verifier)
# ---------------------------------------------------------------------------


def _ifeval_loose_variants(response: str) -> tuple[str, ...]:
    out: list[str] = []
    no_stars = response.replace("*", "")
    if no_stars.strip():
        out.append(no_stars)
    lines = response.split("\n")
    if len(lines) > 1:
        trimmed = [
            "\n".join(lines[1:]).strip(),
            "\n".join(lines[:-1]).strip(),
        ]
        if len(lines) > 2:
            trimmed.append("\n".join(lines[1:-1]).strip())
        for v in trimmed:
            if not v:
                continue
            out.append(v)
            v_no_stars = v.replace("*", "")
            if v_no_stars.strip():
                out.append(v_no_stars)
    return tuple(out)


def score_ifeval_item(
    response: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Mapping[str, object]],
) -> tuple[bool, list[bool], bool, list[bool]]:
    """Score one IFEval response returning `(strict_prompt, strict_insts, loose_prompt, loose_insts)`."""
    has_text = bool(response.strip())
    strict_insts = [
        has_text and check_ifeval_instruction(response, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list, strict=True)
    ]
    variants = _ifeval_loose_variants(response) if has_text else ()
    loose_insts = [
        ok or any(check_ifeval_instruction(v, iid, kw) for v in variants)
        for ok, iid, kw in zip(strict_insts, instruction_id_list, kwargs_list, strict=True)
    ]
    return has_text and all(strict_insts), strict_insts, has_text and all(loose_insts), loose_insts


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


def extract_gsm8k_answer_with_source(
    response: str,
) -> tuple[Decimal | None, Gsm8kExtractionSource]:
    r"""Extract numeric answer and provenance (`boxed`, `hashes`, `fallback`, or `none`)."""
    # An explicit answer is authoritative. Never rescue a malformed one with a
    # number from the reasoning, an earlier box, or a fraction denominator.
    if r"\boxed" in response:
        value = extract_gsm8k_strict_boxed(response)
        return (value, "boxed") if value is not None else (None, "none")
    if "####" in response:
        payload = response.rpartition("####")[2].strip().partition("\n")[0]
        value = _parse_full_decimal(payload)
        return (value, "hashes") if value is not None else (None, "none")
    numbers = list(_NUM_RE.finditer(response))
    if not numbers:
        return None, "none"
    last = numbers[-1]
    prefix = response[: last.start()].rstrip()
    if prefix.endswith("/") or re.search(r"\\[dt]?frac\s*\{[^{}]*\}\s*\{$", prefix):
        return None, "none"
    return _parse_decimal(last.group()), "fallback"


def extract_gsm8k_strict_boxed(response: str) -> Decimal | None:
    r"""Extract a full signed decimal from the last `\boxed{...}` payload, rejecting partial parses."""
    start = response.rfind(r"\boxed")
    match = _BOXED_RE.match(response, start) if start >= 0 else None
    return _parse_full_decimal(match.group(1)) if match else None


def _parse_full_decimal(payload: str) -> Decimal | None:
    cleaned = payload.strip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].strip()
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()
    if cleaned.endswith("$"):
        cleaned = cleaned[:-1].strip()
    sign = ""
    if cleaned.startswith(("+", "-")):
        sign = cleaned[0]
        cleaned = cleaned[1:].removeprefix("$")
    if "," in cleaned:
        int_part, dot, frac_part = cleaned.partition(".")
        if not _VALID_THOUSANDS_RE.match(int_part):
            return None
        cleaned = f"{int_part.replace(',', '')}{dot}{frac_part}"
    cleaned = f"{sign}{cleaned}"
    if not _STRICT_DECIMAL_RE.match(cleaned):
        return None
    return Decimal(cleaned)


# ---------------------------------------------------------------------------
# HumanEval & MBPP code extraction + sandboxed execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ParsedCode:
    tree: ast.Module
    cand_start_line: int
    tests_start_line: int
    cand_mode: Literal["top_level", "reindented_body", "indented_body"] = "top_level"


def _parse_ast_or_none(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def extract_python_candidate(response: str) -> tuple[str, bool]:
    """Return the fenced Python snippet and `True`, or the raw response text and `False`."""
    m = _CODE_FENCE_RE.search(response)
    if m is not None:
        return m.group(1), True
    return response, False


def assemble_humaneval_script(
    prompt: str, entry_point: str, cand: str, test_src: str
) -> tuple[str | None, str | None, _ParsedCode | None]:
    """Assemble an executable HumanEval test script, handling full function or indented body completions."""
    if not cand.strip():
        return None, "extraction_error", None
    def_match = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, re.MULTILINE)
    header = prompt[: def_match.start()] if def_match is not None else ""
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", cand, re.MULTILINE):
        # Include any typing/helper imports from prompt header before the `def <entry_point>` line.
        prefix = f"{header}\n"
        cand_src = f"{prefix}{cand}\n"
        cand_mode: Literal["top_level", "reindented_body", "indented_body"] = "top_level"
    else:
        body_lines = cand.splitlines()
        first_nonempty = next((ln for ln in body_lines if ln.strip()), "")
        if not first_nonempty.startswith((" ", "\t")):
            cand = "\n".join(f"    {ln}" if ln.strip() else "" for ln in body_lines)
            cand_mode = "reindented_body"
        else:
            cand_mode = "indented_body"
        prefix = f"{prompt}\n"
        cand_src = f"{prefix}{cand}\n"
    test_ns_src = f"{header}\n{test_src}\n"
    cand_tree = _parse_ast_or_none(cand_src)
    if cand_tree is None or _parse_ast_or_none(test_ns_src) is None:
        return None, "syntax_error", None
    # Execute candidate and test suite in separate namespaces so candidate code cannot overwrite
    # prompt helpers (e.g. HumanEval/38 encode_cyclic, HumanEval/50 encode_shift, HumanEval/32 poly)
    # or `check`; bind only `entry_point` into the test namespace (needed by HumanEval/33 sort_third).
    script = (
        "_aro_cand_ns: dict[str, object] = {'__name__': '__aro_candidate__'}\n"
        f"exec(compile({cand_src!r}, '<candidate>', 'exec'), _aro_cand_ns)\n"
        f"if {entry_point!r} not in _aro_cand_ns or not callable(_aro_cand_ns[{entry_point!r}]):\n"
        f"    raise NameError('name ' + {entry_point!r} + ' is not defined')\n"
        f"_aro_candidate = _aro_cand_ns[{entry_point!r}]\n"
        "_aro_test_ns: dict[str, object] = {'__name__': '__aro_test__'}\n"
        f"exec(compile({test_ns_src!r}, '<test>', 'exec'), _aro_test_ns)\n"
        f"_aro_test_ns[{entry_point!r}] = _aro_candidate\n"
        "_aro_test_ns['check'](_aro_candidate)\n"
    )
    return (
        script,
        None,
        _ParsedCode(
            tree=cand_tree,
            cand_start_line=prefix.count("\n") + 1,
            tests_start_line=cand_src.count("\n") + 2,
            cand_mode=cand_mode,
        ),
    )


def assemble_mbpp_script(
    test_setup_code: str, cand: str, test_list: Sequence[str]
) -> tuple[str | None, str | None, _ParsedCode | None]:
    """Assemble an executable MBPP test script with AST syntax pre-check."""
    if not cand.strip():
        return None, "extraction_error", None
    setup = f"{test_setup_code}\n" if test_setup_code.strip() else ""
    prefix = f"{setup}{cand}\n\n"
    tests = "\n".join(str(t) for t in test_list)
    script = f"{prefix}{tests}\n"
    tree = _parse_ast_or_none(script)
    if tree is None:
        return None, "syntax_error", None
    return (
        script,
        None,
        _ParsedCode(
            tree=tree,
            cand_start_line=1,
            tests_start_line=prefix.count("\n") + 1,
        ),
    )


def _has_tail_hit(text: str) -> bool:
    return len(text) > 100 and text[-40:] in text[:-40]


def _has_repeated_line(text: str) -> bool:
    counts: dict[str, int] = {}
    for raw_line in text.splitlines():
        norm = " ".join(raw_line.split()).lower()
        if len(norm) < 4 or not any(ch.isalnum() for ch in norm):
            continue
        cnt = counts.get(norm, 0) + 1
        if cnt >= 3:
            return True
        counts[norm] = cnt
    return False


def _extract_unclosed_fence_body(response: str) -> str | None:
    if response.count("```") % 2 == 0:
        return None
    m = _OPEN_CODE_FENCE_RE.match(response, response.rfind("```"))
    return None if m is None else (m.group(1) or "")


def _extract_exception_name(raw_error: str) -> str:
    m = _EXC_NAME_RE.match(raw_error.strip())
    return m.group(1) if m is not None else "RuntimeError"


def _is_arity_mismatch(exc_name: str, raw_error: str) -> bool:
    return exc_name == "TypeError" and _ARITY_MISMATCH_RE.search(raw_error) is not None


def _defined_names(stmts: Sequence[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".", maxsplit=1)[0] for alias in node.names)
    return names


def _expected_entry_point_from_stmts(stmts: Sequence[ast.stmt]) -> str | None:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in _BUILTIN_NAMES:
                return node.func.id
    return None


def _is_missing_entry(  # noqa: PLR0911
    *,
    task: str,
    parsed_code: _ParsedCode,
    entry_point: str | None,
) -> bool:
    if task == "openai_humaneval":
        if not entry_point or parsed_code.cand_mode == "indented_body":
            return False
        if parsed_code.cand_mode == "reindented_body":
            entry_def = next(
                (
                    n
                    for n in parsed_code.tree.body
                    if n.lineno < parsed_code.cand_start_line
                    and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == entry_point
                ),
                None,
            )
            if entry_def is None:
                return False
            cand_stmts = [n for n in entry_def.body if n.lineno >= parsed_code.cand_start_line]
            if any(isinstance(n, ast.Return) for n in cand_stmts):
                return False
        else:
            cand_stmts = [
                n
                for n in parsed_code.tree.body
                if parsed_code.cand_start_line <= n.lineno < parsed_code.tests_start_line
            ]
        if entry_point in _defined_names(cand_stmts):
            return False
        return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in cand_stmts)
    solution_stmts = [n for n in parsed_code.tree.body if n.lineno < parsed_code.tests_start_line]
    test_stmts = [n for n in parsed_code.tree.body if n.lineno >= parsed_code.tests_start_line]
    mbpp_entry = entry_point or _expected_entry_point_from_stmts(test_stmts)
    if not mbpp_entry:
        return False
    return mbpp_entry not in _defined_names(solution_stmts)


def _run_code_scripts(
    scripts: Sequence[tuple[int, str | None, str | None]],
    *,
    backend: SandboxBackend,
) -> dict[int, tuple[bool, str | None, str | None]]:
    outcomes: dict[int, tuple[bool, str | None, str | None]] = {}
    runnable: list[tuple[int, str]] = []
    for idx, script, pre_err in scripts:
        if script is None:
            outcomes[idx] = (False, pre_err, None)
        else:
            runnable.append((idx, script))

    def _exec_one(item: tuple[int, str]) -> tuple[int, bool, str | None, str | None]:
        idx, src = item
        res = execute_python_script(src, backend=backend, require_completion=True)
        if res.infra_error:
            raise SandboxInfraError(f"Code eval sandbox infra error on item {idx}: {res.error}")
        if res.ok:
            return idx, True, None, None
        raw_err = res.error or "RuntimeError"
        err = raw_err.lower()
        if "timeout" in err or "timed_out" in err:
            return idx, False, "timeout", raw_err
        return idx, False, "runtime_or_assertion_error", raw_err

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, ok, err, raw_err in pool.map(_exec_one, runnable):
            outcomes[idx] = (ok, err, raw_err)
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

    for chunk in chunk_by_capacity(
        indexed,
        prompt_len_fn=lambda item: len(item[1]),
        budget_fn=operator.itemgetter(2),
        rows_per_item=1,
        max_seq_len=max_seq_len,
        max_rows=batch_size,
    ):
        prefs = [item[1] for item in chunk]
        budgets = [item[2] for item in chunk]
        batch_out = session.sample_actions(
            prefs,
            max_new_tokens=max(budgets),
            max_new_tokens_per_prompt=budgets,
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


@dataclass(slots=True)
class _TurnTelemetry:
    """Shared per-turn assistant parsing and telemetry accumulator for public eval tasks."""

    valid_stops: int = 0
    tail_hits: int = 0
    think_started: int = 0
    think_completed: int = 0
    invalid_ctrl: int = 0
    spurious_tool: int = 0
    tot_toks: int = 0
    tot_hidden_toks: int = 0
    tot_visible_toks: int = 0

    def record(
        self,
        gids: Sequence[int],
        stop_r: str,
        bt: Sequence[bytes],
    ) -> tuple[ParsedAssistantTurn, bool, bool, JsonObject]:
        parsed = parse_assistant_turn_ids(gids, bt)
        started_think = bool(gids) and gids[0] == THINK_OPEN_ID
        completed_think = parsed.think is not None
        tail_hit = _has_tail_hit(parsed.content)
        self.tot_toks += len(gids)
        self.tot_hidden_toks += parsed.hidden_tokens
        self.tot_visible_toks += parsed.visible_tokens
        self.valid_stops += int(stop_r == "im_end")
        self.think_started += int(started_think)
        self.think_completed += int(completed_think)
        self.invalid_ctrl += int(parsed.stop_reason in {"invalid_control", "eod_error"})
        self.spurious_tool += int(bool(parsed.tool_calls))
        self.tail_hits += int(tail_hit)
        pred_fields: JsonObject = {
            "stop_reason": stop_r,
            "action_ids": list(gids),
            "parsed_stop_reason": parsed.stop_reason,
            "used_think": started_think,
            "completed_think": completed_think,
            "spurious_tool_calls": len(parsed.tool_calls),
            "output_tokens": len(gids),
            "hidden_tokens": parsed.hidden_tokens,
            "visible_tokens": parsed.visible_tokens,
            "tail_hit": tail_hit,
            "response": parsed.content,
        }
        return parsed, started_think, completed_think, pred_fields

    def summary(self, n_items: int) -> JsonObject:
        denom = float(n_items)
        return {
            "tail_hit_rate": self.tail_hits / denom,
            "valid_stop_rate": self.valid_stops / denom,
            "think_used_rate": self.think_started / denom,
            "think_completed_rate": self.think_completed / denom,
            "invalid_control_rate": self.invalid_ctrl / denom,
            "spurious_tool_call_rate": self.spurious_tool / denom,
            "mean_output_tokens": self.tot_toks / denom,
            "mean_hidden_tokens": self.tot_hidden_toks / denom,
            "mean_visible_tokens": self.tot_visible_toks / denom,
        }


def _gsm8k_fail_reason(
    *, started_think: bool, completed_think: bool, parsed_stop: str, has_tool_calls: bool
) -> str:
    if started_think and not completed_think:
        return "unclosed_think"
    if parsed_stop == "im_end":
        return "tool_call" if has_tool_calls else "no_visible_number"
    return parsed_stop


def _eval_ifeval_task(  # noqa: PLR0913, PLR0914
    session: StaticInferenceSession,
    tok: Tokenizer,
    bt: Sequence[bytes],
    subset: Sequence[JsonObject],
    *,
    max_new_tokens: int,
    max_seq_len: int,
    batch_size: int,
    preds_all: list[JsonObject] | None,
    t0: float,
) -> JsonObject:
    n_items = len(subset)
    prefs = [
        (EOD_ID, *render_generation_prefix(tok, (ChatTurn(role="user", content=str(r["prompt"])),)))
        for r in subset
    ]
    gen_ids, stops = _batched_greedy_generate(
        session, prefs, max_new_tokens=max_new_tokens, max_seq_len=max_seq_len, batch_size=batch_size
    )
    telemetry = _TurnTelemetry()
    s_prompt_ok = 0
    l_prompt_ok = 0
    s_inst_ok = 0
    l_inst_ok = 0
    inst_total = 0
    clean_stop_strict_ok = 0
    empty_responses = 0
    repeated_lines = 0
    inst_passed_by_id: dict[str, int] = {}
    inst_total_by_id: dict[str, int] = {}

    for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
        parsed, _, _, shared_pred = telemetry.record(gids, stop_r, bt)
        has_text = bool(parsed.content.strip())
        empty_responses += int(not has_text)
        repeated_lines += int(_has_repeated_line(parsed.content))
        iids = [str(x) for x in cast("Sequence[object]", row["instruction_id_list"])]
        kws = [cast("Mapping[str, object]", x) for x in cast("Sequence[object]", row["kwargs"])]
        sp, si, lp, li = score_ifeval_item(parsed.content, iids, kws)
        s_prompt_ok += int(sp)
        l_prompt_ok += int(lp)
        clean_stop_strict_ok += int(sp and stop_r == "im_end")
        s_inst_ok += sum(int(x) for x in si)
        l_inst_ok += sum(int(x) for x in li)
        inst_total += len(iids)
        for iid, passed_i in zip(iids, si, strict=True):
            inst_total_by_id[iid] = inst_total_by_id.get(iid, 0) + 1
            inst_passed_by_id[iid] = inst_passed_by_id.get(iid, 0) + int(passed_i)
        if preds_all is not None:
            preds_all.append(
                {
                    "task": "ifeval",
                    "index": idx,
                    "key": row.get("key"),
                    "strict_prompt": sp,
                    "loose_prompt": lp,
                    "strict_insts": si,
                    **shared_pred,
                }
            )
    per_instruction_acc: dict[str, dict[str, int | float]] = {
        iid: {
            "passed": inst_passed_by_id[iid],
            "total": inst_total_by_id[iid],
            "acc": inst_passed_by_id[iid] / float(inst_total_by_id[iid]),
        }
        for iid in sorted(inst_total_by_id)
    }
    return {
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "n": n_items,
        "n_instructions": inst_total,
        "prompt_level_strict_acc": s_prompt_ok / float(n_items),
        "inst_level_strict_acc": s_inst_ok / float(max(1, inst_total)),
        "prompt_level_loose_acc": l_prompt_ok / float(n_items),
        "inst_level_loose_acc": l_inst_ok / float(max(1, inst_total)),
        "clean_stop_strict_acc": clean_stop_strict_ok / float(n_items),
        "empty_response_rate": empty_responses / float(n_items),
        "repeated_line_rate": repeated_lines / float(n_items),
        **telemetry.summary(n_items),
        "per_instruction_acc": per_instruction_acc,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _eval_gsm8k_task(  # noqa: PLR0913, PLR0914
    session: StaticInferenceSession,
    tok: Tokenizer,
    bt: Sequence[bytes],
    subset: Sequence[JsonObject],
    *,
    max_new_tokens: int,
    max_seq_len: int,
    batch_size: int,
    preds_all: list[JsonObject] | None,
    t0: float,
) -> JsonObject:
    n_items = len(subset)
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
    telemetry = _TurnTelemetry()
    correct = 0
    clean_stop_boxed_ok = 0
    extract_fail = 0
    failed_by_reason: dict[str, int] = {}
    src_counts: dict[str, int] = {"boxed": 0, "hashes": 0, "fallback": 0, "none": 0}

    for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
        parsed, started_think, completed_think, shared_pred = telemetry.record(gids, stop_r, bt)
        gold = parse_gsm8k_gold(str(row["answer"]))
        pred, pred_src = extract_gsm8k_answer_with_source(parsed.content)
        src_counts[pred_src] += 1
        if pred is None:
            extract_fail += 1
            reason = _gsm8k_fail_reason(
                started_think=started_think,
                completed_think=completed_think,
                parsed_stop=parsed.stop_reason,
                has_tool_calls=bool(parsed.tool_calls),
            )
            if reason == "no_visible_number" and _NUM_RE.search(parsed.content):
                reason = "invalid_numeric_answer"
            key = f"{stop_r}/{reason}"
            failed_by_reason[key] = failed_by_reason.get(key, 0) + 1
            ok = False
        else:
            ok = pred == gold
        correct += int(ok)
        boxed = pred_src == "boxed"
        clean_boxed_ok = ok and boxed and stop_r == "im_end"
        clean_stop_boxed_ok += int(clean_boxed_ok)
        if preds_all is not None:
            preds_all.append(
                {
                    "task": "gsm8k",
                    "index": idx,
                    "passed": ok,
                    "clean_stop_boxed": clean_boxed_ok,
                    "gold": str(gold),
                    "pred": None if pred is None else str(pred),
                    "strict_boxed_pred": str(pred) if boxed else None,
                    "extraction_source": pred_src,
                    **shared_pred,
                }
            )
    return {
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "n": n_items,
        "passed": correct,
        "acc": correct / float(n_items),
        "clean_stop_boxed_acc": clean_stop_boxed_ok / float(n_items),
        "extraction_source_counts": src_counts,
        "extraction_fail_counts": failed_by_reason,
        "extraction_fail_rate": extract_fail / float(n_items),
        "truncation_rate": (n_items - telemetry.valid_stops) / float(n_items),
        **telemetry.summary(n_items),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _classify_code_failure(  # noqa: PLR0911, PLR0913
    *,
    task: str,
    row: JsonObject,
    response: str,
    has_closed_fence: bool,
    parsed_code: _ParsedCode | None,
    stop_r: str,
    err_cat: str,
    raw_err: str | None,
) -> tuple[str, str | None, bool]:
    """Classify one non-passing code output into `(detailed_cat, exc_name, unclosed_prefix_compiles)`."""
    if stop_r == "overlength":
        return "prompt_overflow", None, False
    if err_cat == "extraction_error":
        return "extraction_error", None, False
    if err_cat == "syntax_error":
        unclosed_body = None if has_closed_fence else _extract_unclosed_fence_body(response)
        if unclosed_body is not None:
            if task == "openai_humaneval":
                compiles = (
                    assemble_humaneval_script(
                        str(row["prompt"]), str(row["entry_point"]), unclosed_body, str(row["test"])
                    )[0]
                    is not None
                )
            else:
                compiles = (
                    assemble_mbpp_script(
                        str(row.get("test_setup_code", "")),
                        unclosed_body,
                        cast("Sequence[str]", row["test_list"]),
                    )[0]
                    is not None
                )
            return "unclosed_fence", None, compiles
        return "invalid_python", None, False
    if err_cat == "timeout":
        return "timeout", None, False
    exc_name = _extract_exception_name(raw_err or "")
    entry_point = str(row["entry_point"]) if task == "openai_humaneval" else None
    if parsed_code is not None and _is_missing_entry(
        task=task,
        parsed_code=parsed_code,
        entry_point=entry_point,
    ):
        return "missing_entry", exc_name, False
    if exc_name == "AssertionError":
        return "assertion_error", exc_name, False
    if _is_arity_mismatch(exc_name, raw_err or ""):
        return "arity_mismatch", exc_name, False
    return "runtime_error", exc_name, False


def _generate_code(  # noqa: PLR0913
    task: str, session: StaticInferenceSession, tok: Tokenizer, subset: Sequence[JsonObject],
    *, max_new_tokens: int, max_seq_len: int, batch_size: int,
) -> tuple[list[tuple[int, ...]], list[str]]:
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

    return _batched_greedy_generate(
        session, prefs, max_new_tokens=max_new_tokens, max_seq_len=max_seq_len, batch_size=batch_size
    )


def _score_code(  # noqa: PLR0913, PLR0914
    task: str, bt: Sequence[bytes], subset: Sequence[JsonObject],
    gen_ids: list[tuple[int, ...]], stops: list[str], *,
    sandbox_backend: SandboxBackend, repeat_code: bool, preds_all: list[JsonObject] | None, t0: float,
) -> JsonObject:
    n_items = len(subset)
    scripts: list[tuple[int, str | None, str | None]] = []
    assembled: list[tuple[str, bool, _ParsedCode | None]] = []
    valid_stops = 0
    tot_toks = 0
    for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
        tot_toks += len(gids)
        valid_stops += int(stop_r == "im_end")
        resp_text = parse_assistant_turn_ids(gids, bt).content
        cand, has_closed = extract_python_candidate(resp_text)
        if task == "openai_humaneval":
            sc, pre_err, pcode = assemble_humaneval_script(
                str(row["prompt"]),
                str(row["entry_point"]),
                cand,
                str(row["test"]),
            )
        else:
            sc, pre_err, pcode = assemble_mbpp_script(
                str(row.get("test_setup_code", "")),
                cand,
                cast("Sequence[str]", row["test_list"]),
            )
        scripts.append((idx, sc, pre_err))
        assembled.append((resp_text, has_closed, pcode))

    outcomes = _run_code_scripts(scripts, backend=sandbox_backend)
    if repeat_code:
        # Re-run identical assembled scripts in fresh sandboxes. Exception text can contain addresses.
        second = _run_code_scripts(scripts, backend=sandbox_backend)
        if any(first[:2] != second[idx][:2] for idx, first in outcomes.items()):
            raise SandboxInfraError(f"Unstable isolated code verdicts for {task}")
    passed = 0
    tail_hits = 0
    unclosed_fence_prefix_compiles = 0
    err_counts: dict[str, int] = {
        "syntax_error": 0,
        "runtime_or_assertion_error": 0,
        "timeout": 0,
        "extraction_error": 0,
    }
    detailed_err_counts: dict[str, int] = {
        "prompt_overflow": 0,
        "unclosed_fence": 0,
        "invalid_python": 0,
        "extraction_error": 0,
        "missing_entry": 0,
        "arity_mismatch": 0,
        "assertion_error": 0,
        "runtime_error": 0,
        "timeout": 0,
    }
    exception_counts: dict[str, int] = {}
    for idx, (row, gids, stop_r) in enumerate(zip(subset, gen_ids, stops, strict=True)):
        ok, err_cat, raw_err = outcomes[idx]
        resp_text, has_closed, pcode = assembled[idx]
        tail_hit = _has_tail_hit(resp_text)
        tail_hits += int(tail_hit)
        passed += int(ok)
        detailed_cat: str | None = None
        exc_name: str | None = None
        if not ok and err_cat is not None:
            err_counts[err_cat] += 1
            detailed_cat, exc_name, prefix_compiles = _classify_code_failure(
                task=task,
                row=row,
                response=resp_text,
                has_closed_fence=has_closed,
                parsed_code=pcode,
                stop_r=stop_r,
                err_cat=err_cat,
                raw_err=raw_err,
            )
            detailed_err_counts[detailed_cat] += 1
            if exc_name is not None:
                exception_counts[exc_name] = exception_counts.get(exc_name, 0) + 1
            unclosed_fence_prefix_compiles += int(prefix_compiles)
        if preds_all is not None:
            preds_all.append(
                {
                    "task": task,
                    "index": idx,
                    "task_id": row.get("task_id"),
                    "passed": ok,
                    "failure_reason": err_cat,
                    "detailed_failure_reason": detailed_cat,
                    "exception": exc_name,
                    "stop_reason": stop_r,
                    "output_tokens": len(gids),
                    "action_ids": list(gids),
                    "tail_hit": tail_hit,
                    "response": resp_text,
                }
            )
    return {
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "n": n_items,
        "verification_rounds": 2 if repeat_code else 1,
        "verified_scripts_sha256": stable_json_sha256(scripts),
        "verdicts_sha256": stable_json_sha256([outcomes[i][:2] for i in range(n_items)]),
        "passed": passed,
        "pass_at_1": passed / float(n_items),
        "error_counts": err_counts,
        "detailed_error_counts": detailed_err_counts,
        "exception_counts": dict(sorted(exception_counts.items())),
        "unclosed_fence_prefix_compiles": unclosed_fence_prefix_compiles,
        "tail_hit_rate": tail_hits / float(n_items),
        "valid_stop_rate": valid_stops / float(n_items),
        "mean_output_tokens": tot_toks / float(n_items),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


PUBLIC_ROWS = 64


def generate_dialogues(
    session: StaticInferenceSession, tok: Tokenizer, questions: Sequence[JsonObject], *, max_seq_len: int,
) -> list[JsonObject]:
    """Generate both turns in batches, carrying each model's own first reply."""
    table = token_id_byte_table(tok)
    histories: list[list[ChatTurn]] = [[] for _ in questions]
    replies: list[list[str]] = [[] for _ in questions]
    reasons: list[list[str]] = [[] for _ in questions]
    for turn in range(2):
        prefixes: list[tuple[int, ...]] = []
        for row, history in zip(questions, histories, strict=True):
            history.append(ChatTurn(role="user", content=cast("list[str]", row["turns"])[turn]))
            prefixes.append((EOD_ID, *render_generation_prefix(tok, history)))
        generated, stops = _batched_greedy_generate(
            session, prefixes, max_new_tokens=512, max_seq_len=max_seq_len, batch_size=PUBLIC_ROWS
        )
        for idx, (ids, stop) in enumerate(zip(generated, stops, strict=True)):
            text = parse_assistant_turn_ids(ids, table).content if ids else ""
            replies[idx].append(text)
            reasons[idx].append(stop)
            histories[idx].append(ChatTurn(role="assistant", content=text))
    return [
        {"question_id": row["question_id"], "turns": replies[i], "stops": reasons[i]}
        for i, row in enumerate(questions)
    ]


def evaluate_posttrain_public_suite(  # noqa: PLR0912, PLR0913, PLR0914
    model: AROLanguageModel,
    tok: Tokenizer,
    *,
    cache_dir: Path,
    tasks: Sequence[str] = POSTTRAIN_PUBLIC_TASKS,
    sandbox_backend: SandboxBackend | None = None,
    max_examples: int = 0,
    max_new_tokens: int = 512,
    batch_size: int = PUBLIC_ROWS,
    use_compile: bool | None = None,
    graph_decode: bool | None = None,
    save_predictions: bool = True,
    repeat_code: bool = True,
    progress_fn: Callable[[str], None] | None = None,
    extra_inference: Callable[[StaticInferenceSession], None] | None = None,
) -> tuple[dict[str, JsonObject], dict[str, str], list[JsonObject] | None]:
    """Evaluate an ARO checkpoint on offline-cached public post-training benchmarks (IFEval/GSM8K/HumanEval/MBPP)."""
    dev = module_device(model)
    bt = token_id_byte_table(tok)
    max_seq_len = model.cfg.max_seq_len
    do_compile = dev.type == "cuda"
    if do_compile and (  # noqa: PLR0916
        use_compile is False or graph_decode is False or batch_size != PUBLIC_ROWS
        or model.cfg.readout_gap_version != 2 or not repeat_code or not save_predictions or max_new_tokens != 512
    ):
        raise ValueError("Public CUDA evaluation requires compiled 64-row graph decode, readout v2 and verified archives")
    compiled = compile_decode_layers(model) if do_compile else None
    session = StaticInferenceSession(model, compiled_decode_layers=compiled, graph_decode=do_compile)

    results: dict[str, JsonObject] = {}
    task_shas: dict[str, str] = {}
    preds_all: list[JsonObject] | None = [] if save_predictions else None

    # Start the code suites first so isolated verification overlaps subsequent GPU work.
    pending: dict[str, Future[JsonObject]] = {}
    predictions: dict[str, list[JsonObject]] = {task: [] for task in tasks}
    with (
        highest_precision_scope(enabled=True), aro_runtime_mode("reference"), torch.no_grad(),
        ThreadPoolExecutor(max_workers=1) as verifier,
    ):
        for task in sorted(tasks, key=lambda name: name not in {"openai_humaneval", "mbpp"}):
            for future in pending.values():
                if future.done():
                    _ = future.result()
            output = predictions[task] if save_predictions else None
            t0 = time.monotonic()
            items, sha = load_verified_posttrain_suite(cache_dir, task)
            task_shas[task] = sha
            subset = items[:max_examples] if max_examples > 0 else items

            if task == "ifeval":
                results[task] = _eval_ifeval_task(
                    session,
                    tok,
                    bt,
                    subset,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                    batch_size=batch_size,
                    preds_all=output,
                    t0=t0,
                )
            elif task == "gsm8k":
                results[task] = _eval_gsm8k_task(
                    session,
                    tok,
                    bt,
                    subset,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                    batch_size=batch_size,
                    preds_all=output,
                    t0=t0,
                )
            elif task in {"openai_humaneval", "mbpp"}:
                if sandbox_backend is None:
                    raise ValueError(f"Evaluating {task!r} requires a SandboxBackend")
                ids, stops = _generate_code(
                    task, session, tok, subset, max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len, batch_size=batch_size,
                )
                pending[task] = verifier.submit(
                    _score_code, task, bt, subset, ids, stops, sandbox_backend=sandbox_backend,
                    repeat_code=repeat_code, preds_all=output, t0=t0,
                )
                continue
            else:
                raise ValueError(f"Unsupported post-training public task: {task!r}")

            if progress_fn is not None:
                progress_fn(f"[posttrain_public_eval] finished {task}: {results[task]}")

        if extra_inference is not None:
            extra_inference(session)
        for task, future in pending.items():
            results[task] = future.result()
            if progress_fn is not None:
                progress_fn(f"[posttrain_public_eval] finished {task}: {results[task]}")
    if preds_all is not None:
        for task in tasks:
            preds_all.extend(predictions[task])
    return {task: results[task] for task in tasks}, task_shas, preds_all


# ---------------------------------------------------------------------------
# Independent checkpoint-bound 4-suite public release gate
# ---------------------------------------------------------------------------


def _finite_number(mapping: Mapping[str, object], key: str) -> float | None:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _check_gate_min(
    suite: Mapping[str, object], suite_name: str, key: str, threshold: float, reasons: list[str]
) -> None:
    val = _finite_number(suite, key)
    if val is None:
        reasons.append(f"{suite_name} missing numeric {key!r}")
    elif not 0.0 <= val <= 1.0:
        reasons.append(f"{suite_name}.{key} outside [0, 1]")
    elif val + 1e-12 < threshold:
        reasons.append(f"{suite_name}.{key} {val:.4f} < required {threshold:.4f}")


def _check_gate_max(
    suite: Mapping[str, object], suite_name: str, key: str, threshold: float, reasons: list[str]
) -> None:
    val = _finite_number(suite, key)
    if val is None:
        reasons.append(f"{suite_name} missing numeric {key!r}")
    elif not 0.0 <= val <= 1.0:
        reasons.append(f"{suite_name}.{key} outside [0, 1]")
    elif val - 1e-12 > threshold:
        reasons.append(f"{suite_name}.{key} {val:.4f} > allowed {threshold:.4f}")


def _suite_code_caps(suite: Mapping[str, object]) -> float | None:
    n_val = _finite_number(suite, "n")
    vsr = _finite_number(suite, "valid_stop_rate")
    if n_val is None or n_val <= 0.0 or vsr is None or not (0.0 <= vsr <= 1.0):
        return None
    return (1.0 - vsr) * n_val


def _pass_count_error(suite: Mapping[str, object], name: str) -> str | None:
    """Cross-check the reported accuracy against the exact count of successful generations."""
    n = PUBLIC_GATE_EXPECTED_COUNTS[name]
    passed = suite.get("passed")
    if not isinstance(passed, int) or isinstance(passed, bool):
        return f"{name} missing integer 'passed'"
    if not 0 <= passed <= n:
        return f"{name}.passed outside [0, {n}]"
    metric = "acc" if name == "gsm8k" else "pass_at_1"
    rate = _finite_number(suite, metric)
    if rate is None:
        return f"{name} missing numeric {metric!r}"
    if abs(rate - passed / n) > 1e-12:
        return f"{name}.{metric} disagrees with {passed} passes out of {n}"
    if name == "gsm8k":
        clean = _finite_number(suite, "clean_stop_boxed_acc")
        stops = _finite_number(suite, "valid_stop_rate")
        if clean is not None and (clean > rate + 1e-12 or (stops is not None and clean > stops + 1e-12)):
            return "gsm8k.clean_stop_boxed_acc exceeds correct answers or valid stops"
    return None


def _require_suite(
    results: Mapping[str, object], suite_name: str, reasons: list[str]
) -> Mapping[str, object] | None:
    raw = results.get(suite_name)
    if not isinstance(raw, Mapping):
        reasons.append(f"missing required suite {suite_name!r}")
        return None
    suite = cast("Mapping[str, object]", raw)
    if suite.get("scorer_version") != PUBLIC_EVAL_SCORER_VERSION:
        reasons.append(
            f"{suite_name} scorer_version {suite.get('scorer_version')!r} != {PUBLIC_EVAL_SCORER_VERSION!r}"
        )
    expected_n = PUBLIC_GATE_EXPECTED_COUNTS[suite_name]
    actual_n = suite.get("n")
    if isinstance(actual_n, bool) or not isinstance(actual_n, int) or actual_n != expected_n:
        reasons.append(f"{suite_name}.n {actual_n!r} != required full suite count {expected_n}")
    elif suite_name != "ifeval" and (error := _pass_count_error(suite, suite_name)):
        reasons.append(error)
        return None
    return suite


def _check_public_suite_gates(
    results: Mapping[str, object],
    reasons: list[str],
    *,
    baseline_gsm8k_clean_boxed_acc: float | None,
) -> None:
    ifeval = _require_suite(results, "ifeval", reasons)
    if ifeval is not None:
        _check_gate_min(ifeval, "ifeval", "prompt_level_strict_acc", PUBLIC_GATE_MIN_IFEVAL_STRICT, reasons)
        _check_gate_max(ifeval, "ifeval", "think_used_rate", PUBLIC_GATE_MAX_IFEVAL_THINK_RATE, reasons)
        _check_gate_min(ifeval, "ifeval", "valid_stop_rate", PUBLIC_GATE_MIN_IFEVAL_VALID_STOP, reasons)

    gsm8k = _require_suite(results, "gsm8k", reasons)
    if gsm8k is not None:
        _check_gate_min(gsm8k, "gsm8k", "acc", PUBLIC_GATE_MIN_GSM8K_ACC, reasons)
        _check_gate_min(gsm8k, "gsm8k", "valid_stop_rate", PUBLIC_GATE_MIN_GSM8K_VALID_STOP, reasons)
        clean_boxed = _finite_number(gsm8k, "clean_stop_boxed_acc")
        if clean_boxed is None:
            reasons.append("gsm8k missing numeric 'clean_stop_boxed_acc'")
        elif not 0 <= clean_boxed <= 1:
            reasons.append("gsm8k.clean_stop_boxed_acc outside [0, 1]")
        elif baseline_gsm8k_clean_boxed_acc is not None and clean_boxed <= baseline_gsm8k_clean_boxed_acc + 1e-12:
            reasons.append(
                f"gsm8k.clean_stop_boxed_acc {clean_boxed:.4f} did not improve over baseline "
                + f"{baseline_gsm8k_clean_boxed_acc:.4f}"
            )

    he_suite = _require_suite(results, "openai_humaneval", reasons)
    if he_suite is not None:
        he_passed = _finite_number(he_suite, "passed")
        if he_passed is not None and he_passed + 1e-12 < PUBLIC_GATE_MIN_HUMANEVAL_PASSED:
            reasons.append(
                f"openai_humaneval.passed {he_passed:.0f} < required {PUBLIC_GATE_MIN_HUMANEVAL_PASSED}"
            )

    mbpp_suite = _require_suite(results, "mbpp", reasons)
    if mbpp_suite is not None:
        _check_gate_min(mbpp_suite, "mbpp", "pass_at_1", PUBLIC_GATE_MIN_MBPP_PASS_AT_1, reasons)

    if he_suite is not None and mbpp_suite is not None:
        he_caps = _suite_code_caps(he_suite)
        mb_caps = _suite_code_caps(mbpp_suite)
        if he_caps is None or mb_caps is None:
            reasons.append("code suites missing valid 'n' or 'valid_stop_rate' for combined cap check")
        elif he_caps + mb_caps > PUBLIC_GATE_MAX_COMBINED_CODE_CAPS + 1e-9:
            reasons.append(
                f"combined code caps {he_caps + mb_caps:.2f} > allowed {PUBLIC_GATE_MAX_COMBINED_CODE_CAPS}"
            )


def public_release_protocol() -> JsonObject:
    """Identity of the strict 512-token release comparison, including the isolated verifier."""
    base = Path(__file__).parent.parent
    files = (
        "train/posttrain_public_eval.py", "train/posttrain_sandbox.py", "train/posttrain_child.py",
        "train/posttrain_rollouts.py", "data/chat_format.py", "data/ifeval_verifier.py",
        "inference.py", "geometry.py", "layers.py", "kernels.py", "models/aro_lm.py",
    )
    return {
        "runtime_sha256": stable_json_sha256({f: sha256_file(base / f) for f in files}),
        "decode": "greedy_unconstrained", "precision": "strict_fp32", "readout_gap_version": 2,
        "sandbox": "modal-python3.15-nobody-no-network-1cpu-512mib", "verification_rounds": 2,
    }


def _is_hash(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{64}", value))


def _release_inputs(  # noqa: PLR0912
    report: Mapping[str, object], expected_sha: str, reasons: list[str]
) -> tuple[str, Mapping[str, object] | None]:
    if not _is_hash(expected_sha):
        reasons.append("expected_checkpoint_sha256 must be non-empty and a valid SHA-256")
    if report.get("ok") is not True:
        reasons.append("public eval report marked ok=False or incomplete")
    if report.get("scorer_version") != PUBLIC_EVAL_SCORER_VERSION:
        reasons.append(f"report scorer_version {report.get('scorer_version')!r} != {PUBLIC_EVAL_SCORER_VERSION!r}")
    max_ex = report.get("max_examples")
    if isinstance(max_ex, bool) or not isinstance(max_ex, int) or max_ex != 0:
        reasons.append(f"public eval report truncated with max_examples={max_ex!r} (must be 0)")
    for name, value in (
        ("tokenizer_sha256", PUBLIC_GATE_TOKENIZER),
        ("task_shas", PUBLIC_GATE_TASK_SHAS),
        ("posttrain_registry_sha256", posttrain_benchmark_registry_sha256()),
        ("max_new_tokens", 512), ("protocol", public_release_protocol()), ("sandbox_qualified", True),
    ):
        if type(report.get(name)) is not type(value) or report.get(name) != value:
            reasons.append(f"missing or mismatched {name}")
    batch = report.get("batch_size")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        reasons.append("missing or invalid batch_size")
    if not _is_hash(report.get("predictions_sha256")):
        reasons.append("missing prediction archive digest")
    actual_sha = ""
    model_raw = report.get("model")
    if not isinstance(model_raw, Mapping):
        reasons.append("report missing 'model' metadata")
    else:
        model_meta = cast("Mapping[str, object]", model_raw)
        actual_sha = str(model_meta.get("checkpoint_sha256") or "").strip().lower()
        if not actual_sha or actual_sha != expected_sha:
            reasons.append(f"checkpoint_sha256 mismatch: got {actual_sha!r}, expected {expected_sha!r}")
        if model_meta.get("checkpoint_sha256_verified") is not True:
            reasons.append("model.checkpoint_sha256_verified is not True")
        if model_meta.get("checkpoint_tokenizer_sha256") != PUBLIC_GATE_TOKENIZER:
            reasons.append("checkpoint tokenizer mismatch")
    results_raw = report.get("results")
    if not isinstance(results_raw, Mapping):
        reasons.append("report missing 'results' mapping")
        return actual_sha, None
    results = cast("Mapping[str, object]", results_raw)
    for name in ("openai_humaneval", "mbpp"):
        suite = results.get(name)
        if isinstance(suite, Mapping):
            code = cast("Mapping[str, object]", suite)
            if (
                code.get("verification_rounds") != 2
                or not _is_hash(code.get("verified_scripts_sha256")) or not _is_hash(code.get("verdicts_sha256"))
            ):
                reasons.append(f"missing repeated code evidence for {name}")
    return actual_sha, results


def _matched_baseline(
    report: Mapping[str, object], baseline: Mapping[str, object] | None, expected_sha: str, reasons: list[str]
) -> float | None:
    if baseline is None or not expected_sha:
        reasons.append("a matched baseline report and its expected checkpoint SHA-256 are required")
        return None
    failures: list[str] = []
    _, results = _release_inputs(baseline, expected_sha, failures)
    if baseline.get("batch_size") != report.get("batch_size"):
        failures.append("different batch_size")
    metric = None
    if results is not None:
        for name in PUBLIC_GATE_EXPECTED_COUNTS:
            suite = _require_suite(results, name, failures)
            if name == "gsm8k" and suite is not None:
                metric = _finite_number(suite, "clean_stop_boxed_acc")
        if metric is None or not 0 <= metric <= 1:
            failures.append("missing or invalid gsm8k.clean_stop_boxed_acc")
    reasons.extend(f"baseline {x}" for x in failures)
    return metric if not failures else None


def evaluate_public_release_gate(
    report: Mapping[str, object],
    *,
    expected_checkpoint_sha256: str,
    baseline_report: Mapping[str, object] | None = None,
    expected_baseline_sha256: str = "",
) -> dict[str, object]:
    """Apply absolute floors and compare GSM8K against a distinct, fully matched checkpoint."""
    reasons: list[str] = []
    expected_sha = expected_checkpoint_sha256.strip().lower()
    baseline_sha = expected_baseline_sha256.strip().lower()
    actual_sha, results = _release_inputs(report, expected_sha, reasons)
    if actual_sha and baseline_sha == actual_sha:
        reasons.append("baseline and candidate must be distinct checkpoints")
    metric = _matched_baseline(report, baseline_report, baseline_sha, reasons)
    if results is not None:
        _check_public_suite_gates(results, reasons, baseline_gsm8k_clean_boxed_acc=metric)
    return {
        "release": not reasons, "checkpoint_sha256": actual_sha, "baseline_sha256": baseline_sha,
        "baseline_clean_stop_boxed_acc": metric, "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "reasons": reasons,
    }
