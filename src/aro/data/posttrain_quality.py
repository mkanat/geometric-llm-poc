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
from aro.data.posttrain_sources import (
    has_competing_duplicate_defs,
    has_inexact_division,
    has_unused_python_fixture,
)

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
_SMALL_COUNTS = {word: i for i, word in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])}
_NUMBER = r"(?:\d{1,3}|" + "|".join(_SMALL_COUNTS) + r")"
_FIXED_SENTENCES = re.compile(
    rf"\b({_NUMBER}) (?:sentences?\. each sentence has ({_NUMBER}) words?|({_NUMBER})[- ]word sentences?)\b"
)
_MAX_SENTENCES = re.compile(
    rf"\b(?:no (?:more|longer) than|maximum of|at most|no response should be longer than) ({_NUMBER}) sentences?\b"
)
_FIRST_WORD = re.compile(r"""(?:start|begin) (?:every|each) sentence with (?:this word: ?|the word )?["'“]?([\w-]+)""")
_ECHO_REQUEST = re.compile(
    r"\b(?:copy|repeat|reproduce|restate|echo(?:ing)?|quote)\b[^.!?\n]{0,65}\b(?:verbatim|identically|exactly|as is|word for word)\b"
    + r"|\b(?:copy|repeat|echo) (?:the |my )?(?:following |entire )?(?:prompt|text|request|passage)\b",
    re.IGNORECASE,
)
_CAPS = re.compile(rf"\beach paragraph (?:must|should) (?:have|contain|include) exactly ({_NUMBER}) words? in all capital letters\b", re.IGNORECASE)
_LIMIT = re.compile(r"\b(?:response|answer) (?:should|must) contain (exactly|at least|less than) (\d{1,4}) (words?|sentences?|bullet points?)\b", re.IGNORECASE)
_WORD_FREQUENCY = re.compile(
    r"""the word ["“]([\w-]+)["”] should appear (exactly|at least|less than) (\d{1,4}) times?\b""", re.IGNORECASE
)
_ENDER = re.compile(
    r"""(?:finish|end) your (?:response|answer) with (?:this|the) exact phrase\s*(?:\[([^\]\n]+)\]|["“]([^"”\n]+)["”])""",
    re.IGNORECASE,
)

# Content-only exclusions from the v5 and v6 reviews, keyed to the full example, never a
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
    # Remaining adjudicated v6 failures, including disabled sources if re-enabled.
    "0358e4dd1ccd082736f01f1fea9183baef702c316ac6b7654752641ae2f518e5": "reviewed_buggy_code",
    "0cf9e6e893b27b930694ff66772d5ed188f11226f4d9e21ff900eb97319c063f": "reviewed_buggy_code",
    "24d61123a31d8bd5d7a820c7aa436cc0b5027e0b7cb607fe988fe54aeef3f132": "reviewed_buggy_code",
    "48882f5b7e67bd491e8a1cd1ff49bf868f18ea174d97255f9e3bb1dd4ffb8a59": "reviewed_buggy_code",
    "5b7f5a339b87a184f04b447137dadcc4ff2294de93d4c477fb195177d137879d": "reviewed_buggy_code",
    "b512f60071564f883383423d330f546818212f086b7fb464c449d8273e0ae358": "reviewed_buggy_code",
    "b6a08f7f64fb76898bea4933d50809ec16bf7208263976a2bfa1296994ad7127": "reviewed_buggy_code",
    "b9fd6b9161fb2361408dcd74ae783818f1052eb96ca35695f0b6b5a3482e1d56": "reviewed_buggy_code",
    "c1c251cb2b5693d0a90375f4d395ae2283aeb40d4c6ef7c4736ac68e73c72709": "reviewed_buggy_code",
    "cee71f5c297cb68209cde11711836db78578746e36dea5e8f15c88b5e615669a": "reviewed_buggy_code",
    "da56c7e708e91e0e53a9d974dad2749da4856f1baf8f8e296edf9e0405b2880a": "reviewed_buggy_code",
    "89dd6435f27c48476073e2947a4c4a374981f33e9945c1cf27a70dfdcdad69aa": "reviewed_incomplete_implementation",
    "2043b5931906b34b65d71dc023de6c8b9da80c5365b8e6c047685139bc96c3d3": "reviewed_language_error",
    "e911d97067a022b35cc71e43b87218bf06164533cb098d001aec9c66ea5875ee": "reviewed_missed_refusal",
    "b6fd5e7082547b6370edaf2c7c71965b72f6044b60693f2178ba8340bf4d9d26": "reviewed_missing_requirement",
    "d1862225cfb0c656e60eaaf7883f7da828f5605605ff431090d442077081a48a": "reviewed_omission",
    "3cc104bdb4b95fe1bccebbfc2357c78f4a2c8315d0d31e1a718ffdb23b89e228": "reviewed_self_contradiction",
    "22f092d0b44dbf5e96ba4c59eba3019ae2faf57238422900ab2eb7a3a6c08a4c": "reviewed_ungrounded_claim",
    "233fd09c4daa586c207cdd0c680285736ea16e9b3a6bde45fc930d68956296d6": "reviewed_ungrounded_claim",
    "286df7c5568bbf34bafeee91f69f690ec50ff261c9604c491302a3081962ce45": "reviewed_ungrounded_claim",
    "52a3d931f9bd6e484c7ffcf528564fc2cbb05891b908f26a569cbd829fc15223": "reviewed_ungrounded_claim",
    "5d4f23c342ff73ec671eef8098b930480f9aa3cf6a26c3cd85f19a011311a64a": "reviewed_ungrounded_claim",
    "bc558c0a668b57fb39a8f2dd22904b4932dbb538da1754f84ba4140fb64f106d": "reviewed_ungrounded_claim",
    "cddcdc16ffa1a7c429416d03a86f48c22912d25cba9fa80afdc33300973f1108": "reviewed_ungrounded_claim",
    "e2dff3f60b2b9627f1ab5ea358a10e833ea74225c8fd941446608ec876bb48e4": "reviewed_ungrounded_claim",
    "1042e4ff3f1b4018005a1506718f07a9b782766bbd4a668ae3bde7ccae6641e6": "reviewed_wrong_explanation",
    "7180b2eb1169e329e1f19c2b4d39adfd6210fdbf9478f895c57396f52ea1b344": "reviewed_wrong_explanation",
    "e55af1c5a0c8ca796bf3ea44658aacdfd8c4c3094962beb85e06be632a9a47e7": "reviewed_wrong_explanation",
    "13c42e414898cd8cba6e9862baef36b9e8bfecc462f97a0c18f526f5d61bfc1e": "reviewed_wrong_fact",
    "2a5cb65852e6af701168feb2d79609f2d0b93e37f9c6726f8ae42923065dea7c": "reviewed_wrong_fact",
    "40d3ed5e635c5183465dd7e43c1f442a48aa27927f5e509a992ecaab3b490071": "reviewed_wrong_fact",
    "47efeab6d532f51b51036f2ff9204c27e716871dcad04d486dd0bef21f495994": "reviewed_wrong_fact",
    "509b1d1346c385df01b648e5a2a533541bced1a759677f41212583952a67bf36": "reviewed_wrong_fact",
    "83e6b452896c091c3f38c61aeee7d5b1d1818e7bc5062b84f5ef55ec3d658d57": "reviewed_wrong_fact",
    "89ba374728f1090d2f7a1472d673c9d985b5a3be292a419215f587bc69215d01": "reviewed_wrong_fact",
    "8c0af7d2f8687e208ce5965ebc64b60af6d80c918b9627da8e7f0822905ad1bc": "reviewed_wrong_fact",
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


def _tool_issue(value: JsonValue, schema: JsonValue) -> str | None:  # noqa: PLR0911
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


def _number(value: str) -> int:
    return int(value) if value.isdecimal() else _SMALL_COUNTS[value.casefold()]


def _sentence_issue(system: str, answer: str) -> str | None:
    if match := _FIXED_SENTENCES.search(system):
        sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", answer.strip()) if s]
        words = _number(match[2] or match[3])
        if len(sentences) != _number(match[1]) or any(len(s.split()) != words for s in sentences):
            return "system_sentence_words"
    if (match := _MAX_SENTENCES.search(system)) and count_sentences(answer) > _number(match[1]):
        return "system_sentence_limit"
    exact = re.search(rf"\b(?:only|exactly) ({_NUMBER}) sentences?\b", system)
    if exact and count_sentences(answer) != _number(exact[1]):
        return "system_sentence_limit"
    if re.search(r"\b(?:one|single)[- ]sentence format\b", system) and count_sentences(answer) != 1:
        return "system_sentence_limit"
    if match := _FIRST_WORD.search(system):
        first = match[1]
        if any(
            re.match(rf"{re.escape(first)}\b", s.casefold()) is None
            for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        ):
            return "system_sentence_start"
    return None


def _system_issue(system: str, answer: str) -> str | None:  # noqa: PLR0911
    if system == _TEN_WORDS and len(answer.split()) != 10:
        return "system_word_limit"
    if system == _NO_PUNCTUATION and any(unicodedata.category(c).startswith("P") for c in answer):
        return "system_punctuation"
    if _PLAIN_PARAGRAPHS in system and re.search(r"\*\*[^*\n]+\*\*|^#{1,6} ", answer, re.MULTILINE):
        return "system_format"
    if "in the form of detailed paragraphs" in system and re.search(r"^\s*(?:[-*+]|\d+[.)])\s+", answer, re.MULTILINE):
        return "system_paragraphs"
    if re.search(r"\bone[- ]word or short[- ]phrase answers\b", system) and len(answer.split()) > 10:
        return "system_not_brief"
    if system == "always respond using exactly one word" and len(answer.split()) != 1:
        return "system_word_limit"
    exact_word = re.fullmatch(r"""always respond with the word ['"](\w+)['"] and nothing else""", system)
    if exact_word and answer.strip().casefold() != exact_word[1]:
        return "system_exact_word"
    if issue := _sentence_issue(system, answer):
        return issue
    if re.search(r"\b(?:my|your|our|their|his|her|the|an?) +[.,!?](?:\s|$)", answer, re.IGNORECASE):
        return "system_missing_word"
    return None


def _out_of_range(size: int, relation: str, target: int) -> bool:
    return (
        (relation == "exactly" and size != target)
        or (relation == "at least" and size < target)
        or (relation == "less than" and size >= target)
    )


def _violates_limit(prompt: str, answer: str) -> bool:
    for match in _LIMIT.finditer(prompt.casefold()):
        relation, count, unit = match[1], match[2], match[3]
        if unit.startswith("word"):
            size = len(answer.split())
        elif unit.startswith("sentence"):
            size = count_sentences(answer)
        else:
            size = len(re.findall(r"^[ \t]*[-*+][ \t]+\S", answer, re.MULTILINE))
        if _out_of_range(size, relation, int(count)):
            return True
    for match in _WORD_FREQUENCY.finditer(prompt):
        word, relation, count = match[1], match[2], match[3]
        size = len(re.findall(rf"(?<!\w){re.escape(word)}(?!\w)", answer, re.IGNORECASE))
        if _out_of_range(size, relation.casefold(), int(count)):
            return True
    return False


def _invalid_json_answer(stripped: str) -> bool:
    blocks = [m[1] for m in re.finditer(r"\x60{3}json\s*(.*?)\x60{3}", stripped, re.IGNORECASE | re.DOTALL)]
    for block in blocks or [stripped]:
        if block.startswith(("{", "[")):
            try:
                _ = cast("object", json.loads(block))
            except (ValueError, RecursionError):
                return True
    return False


def _instruction_issue(prompt: str, answer: str) -> str | None:  # noqa: PLR0911
    """Check the observed IF templates. Keep literal case in quoted requirements."""
    stripped = answer.strip()
    if len(stripped) >= 40 and stripped[:80] in prompt and not _ECHO_REQUEST.search(prompt):
        return "prompt_contains_answer"
    if "title, wrapped in double angular brackets" in prompt.casefold() and not re.search(r"<<[^<>\n]+>>", answer):
        return "missing_bracketed_title"
    if (
        re.search(r"\bliterature review\b", prompt, re.IGNORECASE)
        and not re.search(r"https?://|\bdoi\b|\barticle 1\b", prompt, re.IGNORECASE)
        and len(set(re.findall(r"\barticle (\d+) (?:discusses|examines|explores|focuses|highlights)", answer, re.IGNORECASE))) >= 2
    ):
        return "unsourced_article_summaries"
    if ending := _ENDER.search(prompt):
        phrase = ending[1] or ending[2]
        if phrase.casefold() == "ender":
            definition = re.search(r"""\[ender\] is ["“]([^"”\n]+)["”]""", prompt, re.IGNORECASE)
            phrase = definition[1] if definition else ""
        if phrase and not stripped.endswith(phrase):
            return "wrong_exact_ending"
    if match := _CAPS.search(prompt):
        bodies = re.sub(r"(?m)^\s*\{\{[^{}\n]+\}\}\s*$", "", stripped)
        if any(
            len(re.findall(r"\b[A-Z]{2,}\b", body)) != _number(match[1])
            for body in re.split(r"\n\s*\n", bodies.strip()) if body.strip()
        ):
            return "paragraph_capitals"
    if "json" in prompt.casefold() and _invalid_json_answer(stripped):
        return "invalid_json"
    if _violates_limit(prompt, answer):
        return "instruction_count"
    if "no capital letters are allowed" in prompt.casefold() and any(c.isupper() for c in answer):
        return "instruction_lowercase"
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


def _python_issue(prompt: str, answer: str, *, chat: bool = False, allow_prose: bool = False) -> str | None:  # noqa: PLR0911
    """Parse complete code blocks, never import or evaluate supplied answers."""
    blocks = list(_PYTHON_FENCE.finditer(answer.strip()))
    if not chat and (len(blocks) != 1 or (not allow_prose and blocks[0].group() != answer.strip())):
        return None
    for block in blocks:
        code = block[1]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (ValueError, SyntaxError, RecursionError):
            if not chat:  # Chat may deliberately quote broken excerpts.
                return "python_syntax"
            continue
        if has_competing_duplicate_defs(tree):
            return "python_competing_definitions"
        if chat:
            continue
        lower = prompt.casefold()
        if ".most_common(" in code and re.search(
            r"(?:same frequency|equal frequenc\w+|ties?).{0,110}\b(?:larger|smaller|higher|lower) (?:value|number|integer)",
            lower,
        ) and not re.search(r"\bsorted\(|\.sort\(", code):
            return "python_frequency_ties"
        if (
            all(term in lower for term in ("json", "schema", "bool", "int"))
            and "isinstance(" in code
            and not re.search(r"\btype\(|\bisinstance\([^)\n]+,\s*bool\s*\)|\bis(?: not)? bool\b", code)
        ):
            return "python_bool_as_integer"
        if has_unused_python_fixture(tree, code, prompt):
            return "python_unused_fixture"
    return None


def _invented_records(prompt: str, arguments: JsonValue, schema: JsonValue) -> bool:
    """Flag a batch of invented numeric data, allowing arguments supplied by the schema."""
    if not isinstance(arguments, dict) or re.search(r"\b(?:sample|mock|example|invent|dummy|random|synthetic)\b", prompt, re.IGNORECASE):
        return False
    for value in arguments.values():
        if not isinstance(value, list) or len(value) < 2 or not all(isinstance(row, (list, dict)) for row in value):
            continue
        supplied = set(re.findall(r"\d+(?:\.\d+)?", prompt + " " + json.dumps(schema)))
        numbers = set(re.findall(r"\b\d{2,}(?:\.\d+)?\b", json.dumps(value)))
        if len(numbers - supplied) >= 3 and not numbers.intersection(supplied):
            return True
    return False


def _merged_user_answer(prompt: str) -> bool:
    """Recognize answers spliced into a question in Magpie synthetic conversations."""
    if "?" not in prompt:
        return False
    return bool(
        re.search(r"\?\s*\n+\s*First, take a deep breath\b.*\n\s*To begin with,", prompt, re.IGNORECASE | re.DOTALL)
        or re.search(r"\?\s*\n\x60{3}python\b.*?\x60{3}\s*This (?:Python )?code (?:defines|generates|is)\b", prompt, re.IGNORECASE | re.DOTALL)
    )


def _wrong_climb_time(conv: ChatConversation) -> bool:
    """Check the recurring climb/slip problem and subsequent corrections in the same dialogue."""
    days = None
    for turn in conv.turns:
        text = turn.content.casefold()
        if turn.role == "user":
            match = re.search(
                r"snail\b.{0,50}\b(\d{1,4})[- ]foot well\b.{0,60}climbs? (?:up )?(\d{1,4}) feet"
                + r".{0,60}(?:slides?|slips?) (?:back |down )?(\d{1,4}) feet",
                text,
            )
            if match:
                height, up, down = int(match[1]), int(match[2]), int(match[3])
                # There is no night of sliding on the day it reaches the top.
                days = 1 + (max(0, height - up) + up - down - 1) // (up - down) if up > down else None
            elif "snail" not in text or re.search(r"\b(?:instead climbs|what if|suppose|now climbs)\b", text):
                days = None
        elif days is not None and turn.role == "assistant":
            for conclusion in re.finditer(r"\b(?:will take|total of|takes) (?:the snail )?\**(\d+)\** days?\b", text):
                if int(conclusion[1]) != days:
                    return True
    return False


def _json_extraction(answer: str) -> tuple[str, set[str]] | None:
    try:
        raw = cast("object", json.loads(answer))
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    parsed = cast("dict[str, object]", raw)
    value = parsed.get("answer")
    ids = parsed.get("evidence_ids")
    if not isinstance(value, str) or not isinstance(ids, list):
        return None
    items = cast("list[object]", ids)
    refs = {s for s in items if isinstance(s, str)}
    if len(refs) != len(items):
        return None
    return value, refs


def _unsupported_extraction(prompt: str, answer: str) -> bool:
    """For HotpotQA's two citation formats, require an extractive answer in a cited document."""
    if not prompt.startswith("[DOC-"):
        return False
    if answer.startswith("{"):
        extraction = _json_extraction(answer)
        if extraction is None:
            return True
        value, refs = extraction
    else:
        value, _, cites = answer.partition("\nSources: ")
        refs = {m[0] for m in re.finditer(r"DOC-\d+", cites)}
    docs = {m[1]: m[2] for m in re.finditer(r"^\[(DOC-\d+)\] (.*)$", prompt, re.MULTILINE)}
    if not refs or not refs.issubset(docs) or not value.strip():
        return True
    normalized = " ".join(value.casefold().split())
    extract = re.compile(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)")
    return normalized not in {"yes", "no"} and not any(
        extract.search(" ".join(docs[ref].casefold().split())) for ref in refs
    )


def _answer_issue(source: str, system: str, prompt: str, answer: str) -> str | None:  # noqa: PLR0911
    if source == "smoltalk2_summarize":
        return _summary_issue(system, answer)
    if source in {"smoltalk2_systemchats_nothink", "smoltalk2_system_think"}:
        return _system_issue(system, answer)
    if source in {"smoltalk_constraints", "smoltalk2_persona_if"}:
        return _instruction_issue(prompt, answer)
    if source == "smoltalk2_magpie":
        if _merged_user_answer(prompt):
            return "merged_user_answer"
        return _python_issue(prompt, answer, chat=True)
    if source == "smoltalk2_everyday" and re.search(
        r"\bi (?:can|will|could) (?:also )?(?:check|get|look up|provide)\b[^.!?\n]{0,60}\b(?:weather|forecast)\b"
        + r"|\b(?:according to the latest forecast|the forecast (?:shows|predicts|calls for))\b"
        + r"|\b(?:storm|snowstorm|rain|snow) (?:is )?forecasted (?:for|to hit)\b"
        + r"|\b(?:would you like|do you want) a (?:more )?detailed forecast\b",
        answer, re.IGNORECASE,
    ) and not re.search(r"\b(?:the forecast (?:says|shows|predicts)|pretend|role[- ]?play)\b", prompt, re.IGNORECASE):
        return "unsupported_live_weather"
    if source == "openmathinstruct2" and has_inexact_division(prompt, answer):
        return "inexact_division"
    if source == "hotpotqa" and _unsupported_extraction(prompt, answer):
        return "answer_not_in_cited_documents"
    if source == "smoltalk2_table_gpt" and '"SQL": "<SQL code>"' in prompt:
        return _sql_issue(answer)
    if source in {"magicoder_oss", "opencodeinstruct", "codefeedback"}:
        return _python_issue(prompt, answer, allow_prose=source == "opencodeinstruct")
    return None


def sft_rejection(source: str, conv: ChatConversation) -> str | None:  # noqa: PLR0911
    """Return a quarantine reason for an imported example, checking every supervised action."""
    first = conv.turns[0]
    system = first.content.strip().casefold().rstrip(".") if first.role == "system" else ""
    schemas = {decl.name: decl.parameters for decl in first.tools}
    if source == "smoltalk2_magpie" and _wrong_climb_time(conv):
        return "incorrect_climb_time"
    if source == "smoltalk2_system_think" and len(conv.turns) >= 3:
        # Check only the first response. Later turns really do have a history.
        prior = first.content + "\n" + conv.turns[1].content
        if (
            first.role == "system" and conv.turns[1].role == "user" and conv.turns[2].role == "assistant"
            and not re.search(r"previous|earlier|last time|chat history|assistant:|you (?:said|mentioned)", prior, re.IGNORECASE)
            and re.search(
                r"\bprevious (?:messages?|conversation)\b.{0,80}\b(?:they were|the user (?:asked|was)|where i|i (?:said|mentioned))\b",
                conv.turns[2].think or "", re.IGNORECASE | re.DOTALL,
            )
        ):
            return "invented_conversation_history"
    prompt = ""
    for turn in conv.turns:
        if "\ufffd" in turn.content or (turn.think and "\ufffd" in turn.think):
            return "replacement_character"
        if turn.role == "user":
            prompt = turn.content
        if source == "local_python_tool" and any(
            isinstance(r.content, dict) and r.content.get("ok") is False for r in turn.tool_responses
        ):
            return "supervised_tool_failure"
        if turn.role != "assistant":
            continue
        for call in turn.tool_calls:
            if issue := _tool_issue(call.arguments, schemas[call.name]):
                return issue
            if source == "synth_apigen" and _invented_records(prompt, call.arguments, schemas[call.name]):
                return "tool_invented_records"
        if issue := _answer_issue(source, system, prompt, turn.content):
            return issue
    return _REVIEWED.get(content_sha256(conv))
