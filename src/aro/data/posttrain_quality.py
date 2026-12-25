"""Source-specific quarantine rules for the exact assistant demonstrations shown to SFT.

These checks screen known failure modes. They do not run supplied code, SQL or tools.
Unknown schema features and prompts without a recognized contract are left for review.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
import warnings
from typing import TYPE_CHECKING, cast

from aro.data.ifeval_verifier import count_sentences

if TYPE_CHECKING:
    from aro.data.chat_format import ChatConversation, JsonValue

_PYTHON_FENCE = re.compile(r"\x60{3}(?:python3?|py)[ \t]*\r?\n(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)
_PRONOUN = re.compile(
    r"\b(?:you|your|yours|yourself|yourselves|he|him|his|himself|she|her|hers|herself|"
    + r"it|its|itself|they|them|their|theirs|themselves|themself)\b",
    re.IGNORECASE,
)
_BARE_AGGREGATE = re.compile(r"^\s*SELECT\s+(?:AVG|SUM|COUNT|MIN|MAX)\s+\x60[^\x60]+\x60(?:\s|$)", re.IGNORECASE)
_UNQUOTED_RELATION = re.compile(r"\bFROM\s+table(?:\s|$)", re.IGNORECASE)
_TEN_WORDS = "always respond in exactly 10 words"
_NO_PUNCTUATION = "never include punctuation marks in the response"
_PLAIN_PARAGRAPHS = "no complex formatting or use of special characters"

# Content-only exclusions from the v5 review, keyed to the full example, never a
# row offset or prompt. Changes to an answer or its context get a fresh review.
_REVIEWED: dict[str, str] = {
    "6f99b5a2d19756801816ce701889aacce44f20df13b5b65800aa33705c8d0476": "reviewed_complexity",
    "bfa1da8a0c318f6d5fefd2d9c4e46687e61fdb6b4a8c0f2845e5fae0f2385275": "reviewed_contradictory_example",
    "d690a6e63c915e0d77d83dc9bc14b291363f2ae55c4ea1459a25a1478cb908d0": "reviewed_contradictory_example",
    "36db29b08f8b910016af5731f7a9cd5c3df37f0fb5547c933f67592296d52613": "reviewed_error_handling",
    "d2ba4a9b88fc8eebfdb798d5f3f7d07f68b797ffc4f00e50505dbc4cbfe6bb8f": "reviewed_error_handling",
    "5e1ea504f1573c142f9fde4ca6b3ead3e3fcdc2e4bfbae729977080f86239dc1": "reviewed_exact_format",
    "f47d050bf29abd23fff475a2bd207442d475814d78e0434016e4f21f0232ab9a": "reviewed_exact_format",
    "b194ff73b4d260765427f6f6b8a73cada2d3409e2fab02f37f11b313f9e8e3e8": "reviewed_incomplete_contract",
    "4710ebac50903669acf89b757d16bffba6aa977dcd774d703d75bedf90ba4e5a": "reviewed_inconsistent_count",
    "a9881da7ca1d8ba405dece457d55f339f56acad2b076d011d94d54638ee57295": "reviewed_inconsistent_count",
    "d6173956e4bfcf5b3c40f9ed6b999a08cd9bbb55ce518b571b3360c63c0c9210": "reviewed_invalid_input",
    "5d239b82a8ce96241d6b176325037e95c5be81bc20789c70ab5d6f6cda11eea6": "reviewed_invented_arguments",
    "8048d9f37f08a6b1b731fdc48ecd927d24c82c479656f659c14495fc74f1048c": "reviewed_invented_arguments",
    "06850b97a31ad06adb9ee2cfb19a358a3897b2b8897dfbd6c382e2bfa016f840": "reviewed_markdown",
    "de0f5147cf06d4fefa48ee5a2ad67f70f8dc816be1a0dbe222735bfe0e98f4ff": "reviewed_missing_units",
    "b8a58ea6869d4860f1c38d6e6afa35e0038641df1accf80c0dc977cae00483eb": "reviewed_omission",
    "821691195c32777ba07dcf9f60b8a9c54406479d86ab6988fee532b2f3c27f76": "reviewed_overflow",
    "87dd45d63a4ee0fe0a8d55d56ea927730205806f9d817eeef09212afc23a6ffc": "reviewed_sentence_count",
    "c12e43de7de1c90982c21c12d00da7000d1fb8b0489295cefc3b6619d207b503": "reviewed_undefined_name",
    "9c324c2e1068a8ecb6cb24baacca51f31c753bdbfe238039d2f28160c8d48bab": "reviewed_ungrounded_time",
    "ac2b389ba3864b7bdaddf13ed81367ce8aeeba5a5e2a18c094c010bfb478d7e5": "reviewed_unsupported_capability",
    "0c3ce0651778316f5f0162a9726a4794cbc782d86f6a9fd67c995278a1fb4568": "reviewed_wrong_explanation",
    "243309fe7ced070ff4df327f0f9d46f7981cdab3c8d6aa1ae2f4f6de9199e3ab": "reviewed_wrong_explanation",
    "4626292c3f99f2a0d264623391e173c6837ce3650581ee323353c64c0e275212": "reviewed_wrong_explanation",
    "46be073d33b286bb0fc5823cc74a9af4c46b37231bfa0566e9e918b98b392ffc": "reviewed_wrong_explanation",
    "5695bc605827f6f98c32bf0171a362ac1b7e01974c9139035a5c9bef0cf2f9ea": "reviewed_wrong_explanation",
    "5a0e38e099dae4f11529836366684c8934a446b9d764e690e2f0bd29eeba0ca9": "reviewed_wrong_explanation",
    "885ce675abb435e7b5b98aac7a9e7fefb06592d83eb21bca6223991e9762a783": "reviewed_wrong_explanation",
    "944265ee4947389cbebb59a52d9bb22be3a0096aa13ae9a4af3b25b82ea1078f": "reviewed_wrong_explanation",
    "b22572388b5d8a734b7ad1716e70df485424caea24b0b44b860a541e969532ec": "reviewed_wrong_explanation",
    "f500ab6189c4da975a702630ba06b70ff812d59fcd3b9713c1b150298a266f9a": "reviewed_wrong_explanation",
    "c61623591b46d9260c2aa4449fa6f0ef7754e404f2481153eefe271ab925fb63": "reviewed_wrong_fact",
    "3b52a8be2ecedb0dbcb269b797158c5dbf89beb2795e5c1a407053611879121e": "reviewed_wrong_observation",
    "570125c1b4a0046617da4cf739c8166dcb5e281405b17a4c556093a363d163de": "reviewed_wrong_predicate",
    "592c9fa3cc2aa96a51ff561641c32f8981a7b8d5e1d23183d50c5b0609a16fd4": "reviewed_wrong_predicate",
    "bc1748ab60f845a0c672e3909298f6dd797d66356065b8f9d3f03310a94a5e7f": "reviewed_wrong_predicate",
    "7a02d7d983eb4f49a7a6ce91eb9706dc12b3c998b629513728260a2524ea0641": "reviewed_wrong_step",
    "bd365c5d022c1119d88ba7bc257a3159c4106114b8baceb515f08143cfb39fc5": "reviewed_wrong_update",
    "03bf57813c52493c28ee3b5d862a5a3e1ae1db66679bb062a384a924eb9508f4": "reviewed_wrong_value",
}


def content_sha256(conv: ChatConversation) -> str:
    """Fingerprint the ordered role, text, reasoning, schema and tool payloads of a complete example."""
    payload = [
        (
            turn.role,
            turn.content,
            turn.think,
            [d.to_wire_dict() for d in turn.tools],
            [c.to_wire_dict() for c in turn.tool_calls],
            [r.to_wire_dict() for r in turn.tool_responses],
        )
        for turn in conv.turns
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _matches_type(value: JsonValue, kind: JsonValue) -> bool:
    """Only enforce explicit JSON types. An unrecognized union member may permit the value."""
    if isinstance(kind, list):
        return any(_matches_type(value, member) for member in kind) if kind else True
    if not isinstance(kind, str):
        return True
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "null": value is None,
        "boolean": isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, float) and value.is_integer()),
    }.get(kind, True)


def _tool_issue(value: JsonValue, schema: JsonValue) -> str | None:  # noqa: PLR0911, PLR0912
    if not isinstance(schema, dict) or (value is None and schema.get("nullable") is True):
        return None
    if not _matches_type(value, schema.get("type")):
        return "tool_argument_type"
    allowed = schema.get("enum")
    if isinstance(allowed, list) and allowed and not any(
        value == item and isinstance(value, bool) == isinstance(item, bool) for item in allowed
    ):
        return "tool_argument_enum"
    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list) and any(isinstance(k, str) and k not in value for k in required):
            return "tool_missing_required"
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, member in value.items():
                if issue := _tool_issue(member, properties.get(key)):
                    return issue
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for member in value:
            if issue := _tool_issue(member, schema["items"]):
                return issue
    return None


def _summary_issue(system: str, answer: str) -> str | None:
    if "up to three sentences" in system and count_sentences(answer) > 3:
        return "summary_sentence_limit"
    if "in one very short sentence" in system and count_sentences(answer) > 1:
        return "summary_sentence_limit"
    if "without using second or third person pronouns" in system and any(
        not m.group().isupper() for m in _PRONOUN.finditer(answer)
    ):
        # Skip acronyms like IT. Ambiguous names and quotations are quarantined, not relabelled.
        return "summary_pronoun"
    return None


def _system_issue(system: str, answer: str) -> str | None:
    if system == _TEN_WORDS and len(answer.split()) != 10:
        return "system_word_limit"
    if system == _NO_PUNCTUATION and any(unicodedata.category(c).startswith("P") for c in answer):
        return "system_punctuation"
    if _PLAIN_PARAGRAPHS in system and re.search(r"\*\*[^*\n]+\*\*|^#{1,6} ", answer, re.MULTILINE):
        return "system_format"
    return None


def _sql_issue(answer: str) -> str | None:
    """Quarantine the Table-GPT template that emits the keyword TABLE as a bare relation."""
    try:
        value = cast("object", json.loads(answer))
    except (ValueError, RecursionError):
        return "sql_invalid_json"
    sql = cast("dict[str, object]", value).get("SQL") if isinstance(value, dict) else None
    if not isinstance(sql, str) or not sql.strip():
        return "sql_missing_query"
    if _BARE_AGGREGATE.search(sql):
        return "sql_bare_aggregate"
    if _UNQUOTED_RELATION.search(re.sub(r"""'[^']*'|"[^"]*"|`[^`]*`""", "?", sql)):
        return "sql_unquoted_table"
    return None


def _answer_issue(source: str, system: str, prompt: str, answer: str) -> str | None:
    if source == "smoltalk2_summarize":
        return _summary_issue(system, answer)
    if source in {"smoltalk2_systemchats_nothink", "smoltalk2_system_think"}:
        return _system_issue(system, answer)
    if source == "smoltalk2_table_gpt" and '"SQL": "<SQL code>"' in prompt:
        return _sql_issue(answer)
    if source in {"magicoder_oss", "opencodeinstruct", "codefeedback"}:
        match = _PYTHON_FENCE.fullmatch(answer.strip())
        if match and "\x60\x60\x60" not in match[1]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    _ = ast.parse(match[1])
            except (ValueError, SyntaxError, RecursionError):
                return "python_syntax"
    return None


def sft_rejection(source: str, conv: ChatConversation) -> str | None:
    """Return a quarantine reason for an imported example, checking every supervised action."""
    first = conv.turns[0]
    system = first.content.strip().casefold().rstrip(".") if first.role == "system" else ""
    schemas = {decl.name: decl.parameters for decl in first.tools}
    prompt = ""
    for turn in conv.turns:
        if turn.role == "user":
            prompt = turn.content
        if turn.role != "assistant":
            continue
        for call in turn.tool_calls:
            if issue := _tool_issue(call.arguments, schemas[call.name]):
                return issue
        if issue := _answer_issue(source, system, prompt, turn.content):
            return issue
    return _REVIEWED.get(content_sha256(conv))
