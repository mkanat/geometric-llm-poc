"""Static screening for isolated-tested OpenCodeInstruct rows.

All dataset code and tests are inert strings. The only accepted example
expressions are Python literals, decoded into bounded built-in data.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import warnings

from aro.data import posttrain_quality as quality
from aro.data import posttrain_sources as sources

ROOT = Path("tmp/sft10/code")
VIEW = Path("/tmp/sft_v8_audit_run1/packed/views/train.jsonl")
V9 = Path("tmp/sft9")
SOURCE = "opencodeinstruct"
FENCE = quality._PYTHON_FENCE
EXPLICIT_NAME = re.compile(
    r"\b(?:write|create|implement|define|develop|complete|provide)\s+(?:a |the )?(?:python )?"
    r"function\s+(?:called\s+|named\s+)?`([A-Za-z_]\w*)\s*(?:[ (`])",
    re.I,
)
MISSING_SOURCE = re.compile(
    r"\b(?:refactor|debug|fix|modify|rewrite) (?:the |this |a )?(?:provided |given |above |following |existing )"
    r"(?:python )?(?:function|code|script|snippet|method|class)\b", re.I,
)
SIDE_EFFECT_CONTRACT = re.compile(
    r"\b(?:must|should|do not|don't|never)\b[^.\n]{0,50}\b(?:mutate|modify|modifies|mutates|change|alter)\b"
    r"[^.\n]{0,45}\b(?:in[ -]place|original|input)\b", re.I,
)
ALPHABET = re.compile(r"\b(?:ASCII|English (?:letters|alphabet|characters)|[aA]-[zZ])\b", re.I)
EXPLICIT_UNICODE = re.compile(r"\b(?:Unicode|non[- ]ASCII|international characters|accented)\b", re.I)
QUALIFIED_ALPHABET = re.compile(r"\b(?:Latin|Roman) (?:letters|alphabet|characters)\b", re.I)
STATEFUL_CONTEXT = re.compile(
    r"\b(?:global (?:variable|state)|consecutive calls|previous calls|"
    r"already been used|previously (?:called|entered|created|stored|used))\b", re.I,
)
CASE_INSENSITIVE = re.compile(
    r"case[-\s]*(?:insensitiv)|ignor\w*\s+(?:the\s+)?case|"
    r"regardless of (?:the |letter )?case|irrespective of (?:the )?case", re.I,
)
FLOAT_ROOT = re.compile(r"(?<!\w)sqrt\s*\(|\*\*\s*\(?\s*0?\.5\b")
INT_TASK = re.compile(r"\b(?:int|integers?|primes?|squares?)\b", re.I)
INT_CAP = re.compile(
    r"(?:≤|<=|at most|up to|not exceed|less than or equal to|between \d+ and|"
    r"range\s*[\[(]|maximum value of)\s*[\[(]?\s*(?:10|\d{2,})", re.I,
)
REGEX_EXPLICIT_WHOLE = re.compile(
    r"\b(?:entire|whole|full) (?:input|(?:input )?string|value)\b|"
    r"\b(?:only|exclusively) (?:accept|allow|contain|include|consist of)\b", re.I,
)
SECURITY_EXCLUSION = re.compile(
    r"\b(?:shellcode|ransomware|keyloggers?|remote code execution|buffer overflow exploit|"
    r"privilege escalation exploit|DDOS attack|(?:sql|command) injection attack|"
    r"crack (?:the |an? )?(?:password|encryption|cipher)|"
    r"brute[- ]?forc\w* (?:the |an? )?(?:password|cipher|encryption key|private key)|"
    r"exploit (?:a|the) (?:target|vulnerability)|"
    r"recover (?:the |an? )?(?:private key|secret key) from (?:the |an? )?public key)\b", re.I,
)
EXPLICIT_LITERAL = re.compile(
    r"(?m)^\s*(?:[-*]\s+)?(?:\*\*)?(?:Example(?:\s+\d+)?:\s*)?(?:\*\*)?"
    r"\s*`(?P<call>[A-Za-z_]\w*\([^\n`]{0,1000}\))`\s*"
    r"(?:=>|->|→|(?:should )?returns?)\s*`(?P<value>[^\n`]{1,1000})`",
    re.I,
)
SOFT_QUALITY = frozenset({
    "python_bool_as_integer", "python_regex_dollar_newline", "python_quadratic_string_concat",
    "python_missing_print", "python_missing_input", "python_ascii_punctuation", "python_empty_key",
    "python_word_character_scope", "python_json_equality", "python_frequency_ties",
})
WARNINGS = (ValueError, SyntaxError, RecursionError, OverflowError, TypeError)
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def json_lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(raw):
    return sha256(raw.encode("utf-8")).hexdigest()


def literal(node):
    """Decode literal data and canonicalize dictionary order for input keys."""
    if sum(1 for _ in ast.walk(node)) > 128:
        raise ValueError("Large literal")
    value = ast.literal_eval(node)
    return value


def literal_key(value):
    if isinstance(value, dict):
        return ("dict", tuple(sorted((literal_key(k), literal_key(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(map(literal_key, value)))
    if isinstance(value, set):
        return ("set", tuple(sorted(map(literal_key, value))))
    return (type(value).__name__, repr(value))


def asserted_result(expr):
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.left, ast.Call):
        return None
    call = expr.left
    if not isinstance(call.func, ast.Name) or any(keyword.arg is None for keyword in call.keywords):
        return None
    if not isinstance(expr.ops[0], (ast.Eq, ast.Is)):
        return None
    try:
        args = tuple(literal_key(literal(arg)) for arg in call.args)
        # Keyword order may be observable through **kwargs.
        kwargs = tuple((kw.arg, literal_key(literal(kw.value))) for kw in call.keywords)
        result = literal(expr.comparators[0])
    except WARNINGS:
        return None
    return (call.func.id, args, kwargs), result, isinstance(expr.ops[0], ast.Is)


def outputs_conflict(prior, newer):
    left, left_identity = prior
    right, right_identity = newer
    if left_identity and right_identity:
        return type(left) is not type(right) or left != right
    return left != right


def direct_examples(prompt, functions):
    if sources._VARIABLE_RESULT.search(prompt) or STATEFUL_CONTEXT.search(prompt):
        return
    for match in EXPLICIT_LITERAL.finditer(prompt):
        try:
            check = ast.parse(match["call"] + " == " + match["value"], mode="eval").body
        except WARNINGS:
            continue
        if (result := asserted_result(check)) and result[0][0] in functions:
            yield result
    if len(functions) != 1:
        return
    fn = next(iter(functions.values()))
    for statement in sources._sample_assertions(prompt, fn):
        try:
            result = asserted_result(ast.parse(statement).body[0].test)
        except WARNINGS:
            continue
        if result is not None:
            yield result


def analyze(prompt, answer, tests=None):
    """Return unconditional fail reasons, heuristic flags and program evidence."""
    if SECURITY_EXCLUSION.search(prompt) or SECURITY_EXCLUSION.search(answer):
        return ["unsafe_code_scope"], [], None, 0, 0
    blocks = list(FENCE.finditer(answer.strip()))
    if len(blocks) != 1:
        return ["python_missing_single_parseable_block"], [], None, 0, 0
    code = blocks[0][1].strip()
    try:
        tree = ast.parse(code)
    except WARNINGS:
        return ["python_syntax"], [], None, 0, 0
    program = digest(code)
    hard, soft = [], []
    recurring = quality._python_issue(prompt, answer, allow_prose=True)
    if recurring:
        if recurring == "python_utf8_ascii_strip" and QUALIFIED_ALPHABET.search(prompt):
            soft.append("python_ambiguous_latin_alphabet")
        else:
            (soft if recurring in SOFT_QUALITY else hard).append(recurring)
    functions = {
        node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if (match := EXPLICIT_NAME.search(prompt)) and match[1] not in functions:
        if not any(isinstance(node, (ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom))
                   for node in tree.body):
            if len(match[1]) == 1 and not re.search(r"\b(?:called|named)\b", match[0], re.I):
                soft.append("python_ambiguous_single_letter_function")
            else:
                hard.append("python_missing_explicit_function")
    if MISSING_SOURCE.search(prompt) and not re.search(r"```|\bdef \w+\s*\(|\bclass \w+\s*[:(]", prompt):
        if re.search(r"\b(?:provided|given|above|following)\b", MISSING_SOURCE.search(prompt)[0], re.I):
            hard.append("python_missing_referenced_source")
        else:
            soft.append("python_unspecified_edit_source")
    if CASE_INSENSITIVE.search(prompt) and not ALPHABET.search(prompt) and re.search(r"\.(?:lower|upper)\s*\(", code):
        if EXPLICIT_UNICODE.search(prompt):
            hard.append("python_casefold_explicit_unicode")
        else:
            soft.append("python_casefold_possible_unicode")
    if FLOAT_ROOT.search(code) and INT_TASK.search(prompt) and not INT_CAP.search(prompt):
        soft.append("python_unbounded_integer_float_root")
    if REGEX_EXPLICIT_WHOLE.search(prompt) and re.search(r"\bre\.(?:match|search)\s*\(", code):
        if not re.search(r"\b(?:fullmatch|\Z)\b|\$['\"]|\\[Zz]['\"]", code):
            soft.append("python_regex_prefix_match")
    if SIDE_EFFECT_CONTRACT.search(prompt) and re.search(r"\.(?:sort|reverse|pop|clear|remove|update)\(", code):
        soft.append("python_review_in_place_mutation")
    if blocks[0].group() != answer.strip():
        soft.append("python_explanatory_wrapper")
    if len(functions) > 1 and any(node.name.startswith("test_") for node in functions.values()):
        soft.append("python_embedded_test_functions")
    if any(isinstance(node, ast.Assert) or (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    ) for node in tree.body):
        soft.append("python_top_level_call_or_assertion")
    expected = {}
    if re.search(r"(?i)sample (?:input|output)|`\s*(?:should )?returns?\s*`|`\s*(?:->|=>|→)\s*`", prompt):
        for key, output, identity in direct_examples(prompt, functions):
            if key in expected and outputs_conflict(expected[key], (output, identity)):
                hard.append("python_conflicting_displayed_examples")
            expected[key] = (output, identity)
    candidates = defaultdict(set)
    witnesses = set()
    if tests is not None:
        for test in tests:
            if not test.lstrip().startswith("assert") and "\nassert " not in test:
                continue
            try:
                suite = ast.parse(test)
            except WARNINGS:
                continue
            for statement in suite.body:
                if not isinstance(statement, ast.Assert):
                    continue
                call = sources._tested_function_call(statement.test)
                if call and isinstance(call.func, ast.Name) and call.func.id in functions:
                    candidates[call.func.id].add(ast.dump(call))
                witness = asserted_result(statement.test) if expected else None
                if witness and witness[0] in expected:
                    witnesses.add(witness[0])
                    if outputs_conflict(expected[witness[0]], witness[1:]):
                        hard.append("python_upstream_tests_conflict_with_prompt")
        if candidates and max(map(len, candidates.values())) == 2:
            soft.append("python_only_two_distinct_test_calls")
        if expected and not witnesses:
            soft.append("python_no_upstream_literal_witness")
    return sorted(set(hard)), sorted(set(soft)), program, len(expected), len(witnesses)


def assess_prior():
    audit = Path("/tmp/sft_v8_audit_run1")
    cohorts = {
        "v8_random": [audit / "reviews/sample.jsonl", audit / "supplemental_top3_reviewed.jsonl"],
        "v8_targeted": [audit / "reviews/targeted.jsonl"],
        **{
            f"v9_{stage}": [V9 / "reviews" / stage / "pre/reviews/sample.jsonl"]
            for stage in ("r01", "r02", "r03", "r04")
        },
    }
    report = {}
    details = []
    for cohort, files in cohorts.items():
        totals = Counter()
        issues = defaultdict(Counter)
        for file in files:
            for judged in json_lines(file):
                row = judged["row"]
                if row["source"] != SOURCE:
                    continue
                prompt, answer = [msg["content"] for msg in row["messages"][-2:]]
                hard, soft, _, _, _ = analyze(prompt, answer)
                verdict = judged["verdict"]
                totals[verdict] += 1
                if hard:
                    issues["ANY_HARD"][verdict] += 1
                if soft:
                    issues["ANY_SOFT"][verdict] += 1
                for issue in hard + soft:
                    issues[issue][verdict] += 1
                details.append({"cohort": cohort, "ref": judged["ref"], "id": row["id"],
                                "verdict": verdict, "hard": hard, "soft": soft})
        report[cohort] = {"totals": dict(totals), "issues": issues}
    (ROOT / "prior_screen.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    with (ROOT / "prior_screen_details.jsonl").open("w") as output:
        for row in details:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(assess_prior(), indent=2, sort_keys=True))
