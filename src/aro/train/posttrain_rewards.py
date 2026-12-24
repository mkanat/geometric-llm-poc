"""Deterministic verifiable rewards for Math, Tools, Grounding, and hidden Code cases (`POST_TRAINING.md` §4).

Uses a strictly bounded exact recursive-descent parser for math (integers, rationals, decimals,
finite sets, univariate polynomials — zero `eval`/`sympify`), strict type-preserving JSON comparison
(`bool` != `int`), strict v5 ID-level tool parsing, and exact evidence-set grounding verification.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, cast

from aro.data.chat_format import parse_assistant_turn_ids
from aro.data.posttrain_sources import extract_terminal_math, strip_outer_math_delims

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.data.chat_format import JsonValue, ParsedAssistantTurn, ToolDeclaration

_MAX_EXPR_CHARS = 256
_MAX_INT_DIGITS = 30
_MAX_EXPONENT = 8
_MAX_POLY_DEGREE = 8
_MAX_TOKENS = 64
_MAX_COEFF_BITS = 256

_COMMA_NUM_RE = re.compile(r"\d+(?:,\d+)+")
_VALID_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|([a-zA-Z])|([+\-*/^()]))")
_SOLVED_INT_RE = re.compile(r"^[+-]?\d+$")
_SOLVED_FRAC_RE = re.compile(r"^([+-]?\d+)\s*/\s*(\d+)$")


@dataclass(frozen=True, slots=True)
class RewardOutcome:
    """Typed verification result for one candidate completion."""

    passed: bool
    reward: float
    failure_reason: str | None = None
    diagnostics: dict[str, bool] | None = None


# ---------------------------------------------------------------------------
# Bounded exact math parser (rationals + univariate polynomials + finite sets)
# ---------------------------------------------------------------------------

type _Poly = dict[int, Fraction]


def _check_coeff_bounds(c: Fraction) -> Fraction:
    if c.numerator.bit_length() > _MAX_COEFF_BITS or c.denominator.bit_length() > _MAX_COEFF_BITS:
        raise ValueError("rational_magnitude_exceeded")
    return c


def _poly_clean(p: _Poly) -> _Poly:
    return {deg: _check_coeff_bounds(coeff) for deg, coeff in p.items() if coeff != 0}


def _poly_add(a: _Poly, b: _Poly, sign: int = 1) -> _Poly:
    out = dict(a)
    for deg, coeff in b.items():
        out[deg] = _check_coeff_bounds(out.get(deg, Fraction(0)) + sign * coeff)
    return _poly_clean(out)


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    out: _Poly = {}
    for d1, c1 in a.items():
        for d2, c2 in b.items():
            deg = d1 + d2
            if deg > _MAX_POLY_DEGREE:
                raise ValueError("polynomial_degree_exceeded")
            out[deg] = _check_coeff_bounds(out.get(deg, Fraction(0)) + c1 * c2)
    return _poly_clean(out)


def _poly_pow(base: _Poly, exp_int: int) -> _Poly:
    if exp_int < 0 or exp_int > _MAX_EXPONENT:
        raise ValueError("exponent_out_of_bounds")
    res: _Poly = {0: Fraction(1)}
    for _ in range(exp_int):
        res = _poly_mul(res, base)
    return res


def _poly_as_const(p: _Poly) -> Fraction | None:
    if not p:
        return Fraction(0)
    if set(p.keys()) == {0}:
        return p[0]
    return None


def _extract_brace_group(text: str, open_idx: int) -> tuple[str, int]:
    if open_idx >= len(text) or text[open_idx] != "{":
        raise ValueError("malformed_frac")
    depth = 1
    pos = open_idx + 1
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise ValueError("malformed_frac")
    return text[open_idx + 1 : pos - 1], pos


def _rewrite_latex_fracs(expr: str) -> str:
    r"""Structurally rewrite `\frac{A}{B}` into `((A)/(B))` preserving full operator precedence."""
    out = expr
    marker = "\\frac"
    for _ in range(16):
        idx = out.find(marker)
        if idx == -1:
            return out
        num_start = idx + len(marker)
        while num_start < len(out) and out[num_start].isspace():
            num_start += 1
        num_s, after_num = _extract_brace_group(out, num_start)
        den_start = after_num
        while den_start < len(out) and out[den_start].isspace():
            den_start += 1
        den_s, after_den = _extract_brace_group(out, den_start)
        out = f"{out[:idx]}(({num_s})/({den_s})){out[after_den:]}"
    raise ValueError("frac_nesting_exceeded")


def _strip_valid_thousands_commas(expr: str) -> str:
    if "," not in expr:
        return expr

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if not _VALID_THOUSANDS_RE.match(tok):
            raise ValueError("invalid_numeric_grouping")
        return tok.replace(",", "")

    cleaned = _COMMA_NUM_RE.sub(_repl, expr)
    if "," in cleaned:
        raise ValueError("invalid_numeric_grouping")
    return cleaned


def _tokenize_math(expr: str) -> list[tuple[str, str]]:  # noqa: PLR0912
    s = strip_outer_math_delims(expr)
    if any(tok in s for tok in ("$", "\\(", "\\)", "\\[", "\\]")):
        raise ValueError("invalid_embedded_math_delimiter")
    s = _strip_valid_thousands_commas(_rewrite_latex_fracs(s))
    if not s.strip() or len(s) > _MAX_EXPR_CHARS:
        raise ValueError("expr_length_invalid")
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(s)
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _TOKEN_RE.match(s, pos)
        if m is None:
            raise ValueError("invalid_math_token")
        pos = m.end()
        if m.group(1) is not None:
            num_s = m.group(1)
            if len(num_s.replace(".", "")) > _MAX_INT_DIGITS:
                raise ValueError("integer_magnitude_exceeded")
            # Reject adjacent separated digits (`1 2` must NOT silently merge into `12`!).
            if tokens and tokens[-1][0] == "NUM":
                raise ValueError("adjacent_numbers_without_operator")
            tokens.append(("NUM", num_s))
        elif m.group(2) is not None:
            tokens.append(("VAR", m.group(2)))
        else:
            tokens.append(("OP", m.group(3)))
        if len(tokens) > _MAX_TOKENS:
            raise ValueError("expr_token_cap_exceeded")
    # Insert implicit multiplication (e.g. `2x`, `2(x+1)`, `)x`, `)(`).
    out: list[tuple[str, str]] = []
    for tok in tokens:
        if out:
            pk, pv = out[-1]
            ck, cv = tok
            prev_val = pk in {"NUM", "VAR"} or pv == ")"
            cur_val = ck == "VAR" or cv == "("
            if prev_val and cur_val:
                out.append(("OP", "*"))
        out.append(tok)
    return out


class _MathParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._toks: list[tuple[str, str]] = tokens
        self._pos: int = 0
        self._var: str | None = None

    def _peek(self) -> tuple[str, str] | None:
        return self._toks[self._pos] if self._pos < len(self._toks) else None

    def _consume(self) -> tuple[str, str]:
        tok = self._toks[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> tuple[str | None, _Poly]:
        val = self._parse_add()
        if self._pos != len(self._toks):
            raise ValueError("trailing_math_tokens")
        var = self._var if any(d > 0 for d in val) else None
        return var, val

    def _parse_add(self) -> _Poly:
        left = self._parse_mul()
        while (tok := self._peek()) is not None and tok in {("OP", "+"), ("OP", "-")}:
            _, op = self._consume()
            right = self._parse_mul()
            left = _poly_add(left, right, 1 if op == "+" else -1)
        return left

    def _parse_mul(self) -> _Poly:
        left = self._parse_unary()
        while (tok := self._peek()) is not None and tok in {("OP", "*"), ("OP", "/")}:
            _, op = self._consume()
            right = self._parse_unary()
            if op == "*":
                left = _poly_mul(left, right)
            else:
                denom = _poly_as_const(right)
                if denom is None or denom == 0:
                    raise ValueError("invalid_division")
                left = _poly_clean({d: c / denom for d, c in left.items()})
        return left

    def _parse_unary(self) -> _Poly:
        tok = self._peek()
        if tok == ("OP", "+"):
            _ = self._consume()
            return self._parse_unary()
        if tok == ("OP", "-"):
            _ = self._consume()
            inner = self._parse_unary()
            return _poly_clean({d: -c for d, c in inner.items()})
        return self._parse_pow()

    def _parse_pow(self) -> _Poly:
        base = self._parse_atom()
        if self._peek() == ("OP", "^"):
            _ = self._consume()
            exp_p = self._parse_unary()
            exp_c = _poly_as_const(exp_p)
            if exp_c is None or exp_c.denominator != 1:
                raise ValueError("non_integer_exponent")
            return _poly_pow(base, int(exp_c.numerator))
        return base

    def _parse_atom(self) -> _Poly:
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected_eof")
        kind, val = self._consume()
        if kind == "NUM":
            return _poly_clean({0: Fraction(val)})
        if kind == "VAR":
            if self._var is not None and self._var != val:
                raise ValueError("multivariate_unsupported")
            self._var = val
            return {1: Fraction(1)}
        if val == "(":
            inner = self._parse_add()
            if self._peek() != ("OP", ")"):
                raise ValueError("unclosed_paren")
            _ = self._consume()
            return inner
        raise ValueError("unexpected_math_atom")


def _parse_math_value(raw: str) -> tuple[str, object]:
    stripped = raw.strip().rstrip(".")
    if stripped.startswith("{") and stripped.endswith("}"):
        inner = stripped[1:-1].strip()
        if not inner:
            empty_set: frozenset[tuple[str | None, tuple[tuple[int, Fraction], ...]]] = frozenset()
            return "set", empty_set
        items = [_parse_single_poly(part) for part in inner.split(",")]
        return "set", frozenset((v, tuple(sorted(p.items()))) for v, p in items)
    return "poly", _parse_single_poly(stripped)


def _parse_single_poly(expr: str) -> tuple[str | None, _Poly]:
    return _MathParser(_tokenize_math(expr)).parse()


def _check_required_answer_format(  # noqa: PLR0911, PLR0912
    extracted: str,
    answer_format: Literal["expression", "integer", "reduced_rational"],
) -> tuple[tuple[str | None, _Poly] | None, str | None, tuple[int, int] | None, bool]:
    """Validate required answer syntax, returning `(poly_val, syntax_err, raw_num_den, is_reduced)`."""
    if answer_format == "expression":
        return None, None, None, True
    s = strip_outer_math_delims(extracted).rstrip(".")
    if any(tok in s for tok in ("$", "\\(", "\\)", "\\[", "\\]")):
        return None, "invalid_embedded_math_delimiter", None, False
    try:
        s = _strip_valid_thousands_commas(s)
    except ValueError as exc:
        return None, str(exc), None, False
    if _SOLVED_INT_RE.match(s):
        if len(s.lstrip("+-")) > _MAX_INT_DIGITS:
            return None, "integer_magnitude_exceeded", None, False
        n_int = int(s)
        return (None, _poly_clean({0: Fraction(n_int)})), None, (n_int, 1), True
    if answer_format == "integer":
        return None, "unsolved_integer_answer", None, False
    # Rational: either `p/q` or `\\frac{p}{q}` (optional leading sign); check reduction after value equivalence.
    frac_s = s
    sign_prefix = ""
    if frac_s.startswith(("+", "-")):
        sign_prefix = frac_s[0]
        frac_s = frac_s[1:].strip()
    if frac_s.startswith("\\frac"):
        rest = frac_s[len("\\frac") :].lstrip()
        try:
            num_s, after_num = _extract_brace_group(rest, 0)
            den_rest = rest[after_num:].lstrip()
            den_s, after_den = _extract_brace_group(den_rest, 0)
        except ValueError:
            return None, "unsolved_rational_answer", None, False
        if den_rest[after_den:].strip():
            return None, "unsolved_rational_answer", None, False
        num_s = sign_prefix + num_s.strip()
        den_s = den_s.strip()
        if not (_SOLVED_INT_RE.match(num_s) and _SOLVED_INT_RE.match(den_s)):
            return None, "unsolved_rational_answer", None, False
    else:
        m = _SOLVED_FRAC_RE.match(s)
        if m is None:
            return None, "unsolved_rational_answer", None, False
        num_s, den_s = m.group(1), m.group(2)
    if len(num_s.lstrip("+-")) > _MAX_INT_DIGITS or len(den_s.lstrip("+-")) > _MAX_INT_DIGITS:
        return None, "integer_magnitude_exceeded", None, False
    num_i = int(num_s)
    den_i = int(den_s)
    if den_i <= 0:
        return None, "unsolved_rational_answer", None, False
    is_reduced = den_i > 1 and math.gcd(abs(num_i), den_i) == 1
    return (None, _poly_clean({0: Fraction(num_i, den_i)})), None, (num_i, den_i), is_reduced


def verify_math(  # noqa: PLR0911, PLR0913, PLR0914
    text: str,
    expected_answer: str,
    *,
    require_think: bool = False,
    valid_think: bool = False,
    abs_tol: float | None = None,
    answer_format: Literal["expression", "integer", "reduced_rational"] = "expression",
) -> RewardOutcome:
    """Deterministically verify a terminal math answer via bounded exact rational/polynomial/set parsing."""
    extracted, err = extract_terminal_math(text)
    if err is not None or extracted is None:
        return RewardOutcome(passed=False, reward=0.0, failure_reason=err)
    parsed_fmt, fmt_err, raw_nd, is_reduced = _check_required_answer_format(extracted, answer_format)
    if fmt_err is not None:
        return RewardOutcome(passed=False, reward=0.0, failure_reason=fmt_err)
    try:
        got_kind, got_val = (
            ("poly", cast("object", parsed_fmt))
            if parsed_fmt is not None
            else _parse_math_value(extracted)
        )
        exp_kind, exp_val = _parse_math_value(expected_answer)
    except ValueError as exc:
        return RewardOutcome(passed=False, reward=0.0, failure_reason=str(exc))
    if got_kind != exp_kind:
        return RewardOutcome(passed=False, reward=0.0, failure_reason="answer_kind_mismatch")

    matched = got_val == exp_val
    if not matched and abs_tol is not None and got_kind == "poly":
        g_var, g_poly = cast("tuple[str | None, _Poly]", got_val)
        e_var, e_poly = cast("tuple[str | None, _Poly]", exp_val)
        g_const = _poly_as_const(g_poly) if g_var is None else None
        e_const = _poly_as_const(e_poly) if e_var is None else None
        if g_const is not None and e_const is not None:
            matched = math.isclose(float(g_const), float(e_const), rel_tol=0.0, abs_tol=abs_tol)

    diags: dict[str, bool] | None = None
    if answer_format == "reduced_rational" and got_kind == "poly":
        _, e_poly_r = cast("tuple[str | None, _Poly]", exp_val)
        e_const_r = _poly_as_const(e_poly_r)
        exact_nd = (
            raw_nd is not None
            and e_const_r is not None
            and raw_nd == (e_const_r.numerator, e_const_r.denominator)
        )
        diags = {
            "value_correct": matched,
            "reduced_form": is_reduced,
            "exact_num_den": exact_nd,
            "final_correct": matched and is_reduced,
        }
    if not matched:
        return RewardOutcome(passed=False, reward=0.0, failure_reason="wrong_answer", diagnostics=diags)
    if answer_format == "reduced_rational" and not is_reduced:
        return RewardOutcome(
            passed=False, reward=0.0, failure_reason="unreduced_rational_answer", diagnostics=diags
        )
    return RewardOutcome(
        passed=True,
        reward=(0.95 + (0.05 if valid_think else 0.0)) if require_think else 1.0,
        diagnostics=diags,
    )


# ---------------------------------------------------------------------------
# Strict type-preserving JSON equality (`bool` != `int`) & schema checking
# ---------------------------------------------------------------------------


def strict_json_equal(a: object, b: object) -> bool:
    """Compare JSON values recursively distinguishing booleans from integers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        la = cast("list[object]", a)
        lb = cast("list[object]", b)
        return len(la) == len(lb) and all(map(strict_json_equal, la, lb, strict=True))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        da = cast("Mapping[object, object]", a)
        db = cast("Mapping[object, object]", b)
        return da.keys() == db.keys() and all(strict_json_equal(da[k], db[k]) for k in da)
    return a == b


def _check_json_schema_value(val: JsonValue, schema: Mapping[str, object]) -> bool:  # noqa: PLR0911
    expected_type = schema.get("type")
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def _validate_tool_call_schema(
    args: Mapping[str, JsonValue],
    decl: ToolDeclaration,
) -> str | None:
    params = decl.parameters
    props_raw = params.get("properties")
    props: Mapping[str, Mapping[str, object]] = (
        cast("Mapping[str, Mapping[str, object]]", props_raw) if isinstance(props_raw, dict) else {}
    )
    req_raw = params.get("required")
    required = [str(x) for x in cast("list[object]", req_raw)] if isinstance(req_raw, list) else []
    for req in required:
        if req not in args:
            return f"missing_required_arg:{req}"
    for key, val in args.items():
        if key not in props:
            return f"extra_arg:{key}"
        if not _check_json_schema_value(val, props[key]):
            return f"wrong_arg_type:{key}"
    return None


def _check_depth_and_utf8(val: object, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("json_depth_exceeded")
    if isinstance(val, str):
        try:
            _ = val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("invalid_utf8_surrogate") from exc
    elif isinstance(val, list):
        for item in cast("list[object]", val):
            _check_depth_and_utf8(item, depth + 1)
    elif isinstance(val, dict):
        for k, v in cast("dict[object, object]", val).items():
            _check_depth_and_utf8(k, depth + 1)
            _check_depth_and_utf8(v, depth + 1)


def _parse_unique_json_object(raw: str) -> dict[str, JsonValue] | None:
    def _no_dup(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate_json_key")
            out[k] = v
        return out

    try:
        parsed = cast("object", json.loads(raw.strip(), object_pairs_hook=_no_dup))
        _check_depth_and_utf8(parsed)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    return cast("dict[str, JsonValue]", parsed)


def verify_tool_turn(  # noqa: PLR0911, PLR0912, PLR0913
    generated_ids: Sequence[int],
    byte_table: Sequence[bytes],
    declared_tools: Sequence[ToolDeclaration],
    *,
    prior_call_ids: frozenset[str] | None = None,
    expected_calls: Sequence[tuple[str, Mapping[str, JsonValue]]] | None = None,
    expected_final_json: Mapping[str, JsonValue] | None = None,
    required_transitions: Sequence[str] = (),
    completed_transitions: Sequence[str] = (),
    parsed: ParsedAssistantTurn | None = None,
) -> RewardOutcome:
    """Strictly verify one generated assistant tool or terminal turn from exact integer IDs."""
    if parsed is None:
        parsed = parse_assistant_turn_ids(generated_ids, byte_table)
    if parsed.stop_reason != "im_end":
        return RewardOutcome(passed=False, reward=0.0, failure_reason=f"bad_stop:{parsed.stop_reason}")

    if expected_calls is not None:
        if len(parsed.tool_calls) != len(expected_calls):
            return RewardOutcome(passed=False, reward=0.0, failure_reason="wrong_call_count")
        by_name = {d.name: d for d in declared_tools}
        seen: set[str] = set() if prior_call_ids is None else set(prior_call_ids)
        for call, (exp_name, exp_args) in zip(parsed.tool_calls, expected_calls, strict=True):
            if call.id in seen:
                return RewardOutcome(passed=False, reward=0.0, failure_reason="reused_call_id")
            seen.add(call.id)
            decl = by_name.get(call.name)
            if decl is None:
                return RewardOutcome(passed=False, reward=0.0, failure_reason=f"undeclared_tool:{call.name}")
            schema_err = _validate_tool_call_schema(call.arguments, decl)
            if schema_err is not None:
                return RewardOutcome(passed=False, reward=0.0, failure_reason=schema_err)
            if call.name != exp_name or not strict_json_equal(call.arguments, exp_args):
                return RewardOutcome(passed=False, reward=0.0, failure_reason="call_mismatch")
        return RewardOutcome(passed=True, reward=1.0)

    if parsed.tool_calls:
        return RewardOutcome(passed=False, reward=0.0, failure_reason="expected_final_answer")
    if required_transitions and list(completed_transitions) != list(required_transitions):
        return RewardOutcome(
            passed=False,
            reward=0.0,
            failure_reason=f"transition_sequence_mismatch:{list(completed_transitions)}",
        )
    if expected_final_json is not None:
        obj = _parse_unique_json_object(parsed.content)
        if obj is None:
            return RewardOutcome(passed=False, reward=0.0, failure_reason="invalid_final_json")
        if not strict_json_equal(obj, expected_final_json):
            return RewardOutcome(passed=False, reward=0.0, failure_reason="final_json_mismatch")
    return RewardOutcome(passed=True, reward=1.0)


# ---------------------------------------------------------------------------
# Grounding & hidden code-case comparison
# ---------------------------------------------------------------------------


def verify_grounded(  # noqa: PLR0911
    text: str,
    *,
    expected_answer: JsonValue,
    expected_evidence_ids: Sequence[str],
    insufficient: bool = False,
) -> RewardOutcome:
    """Verify exact grounded JSON answer + minimal unique supporting document IDs (or abstention)."""
    obj = _parse_unique_json_object(text)
    if obj is None:
        return RewardOutcome(passed=False, reward=0.0, failure_reason="invalid_grounded_json")
    if set(obj.keys()) != {"answer", "evidence_ids"}:
        return RewardOutcome(passed=False, reward=0.0, failure_reason="invalid_grounded_keys")
    ans = obj["answer"]
    ev_raw = obj["evidence_ids"]
    if not isinstance(ev_raw, list) or not all(isinstance(x, str) for x in ev_raw):
        return RewardOutcome(passed=False, reward=0.0, failure_reason="invalid_evidence_ids_type")
    ev_set = set(cast("list[str]", ev_raw))
    if len(ev_raw) != len(ev_set):
        return RewardOutcome(passed=False, reward=0.0, failure_reason="duplicate_evidence_ids")
    if insufficient:
        if ans != "INSUFFICIENT_EVIDENCE" or ev_set:
            return RewardOutcome(passed=False, reward=0.0, failure_reason="failed_abstention")
        return RewardOutcome(passed=True, reward=1.0)
    if not strict_json_equal(ans, expected_answer):
        return RewardOutcome(passed=False, reward=0.0, failure_reason="wrong_grounded_answer")
    if ev_set != set(expected_evidence_ids):
        return RewardOutcome(passed=False, reward=0.0, failure_reason="wrong_evidence_set")
    return RewardOutcome(passed=True, reward=1.0)


def compare_cases(
    expected_outputs: Sequence[JsonValue],
    actual_outputs: Sequence[JsonValue],
) -> RewardOutcome:
    """Compare sandbox candidate outputs against private hidden expectations with strict typing."""
    if len(actual_outputs) != len(expected_outputs):
        return RewardOutcome(passed=False, reward=0.0, failure_reason="case_count_mismatch")
    for idx, (exp, got) in enumerate(zip(expected_outputs, actual_outputs, strict=True)):
        if not strict_json_equal(got, exp):
            return RewardOutcome(passed=False, reward=0.0, failure_reason=f"case_mismatch:{idx}")
    return RewardOutcome(passed=True, reward=1.0)
