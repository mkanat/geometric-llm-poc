"""Regression tests for SFT corpus issues, including adjacent valid examples."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.chat_format import ChatConversation, ChatTurn, ToolCall, ToolDeclaration
from aro.data.posttrain_quality import content_sha256, sft_rejection
from aro.data.posttrain_tasks import (
    make_compositional_chat,
    make_contract_code,
    make_verified_if,
    verify_compositional_chat,
)

if TYPE_CHECKING:
    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import TaskSplit, VerifiedIFCategory


def _chat(prompt: str, answer: str, *, system: str = "") -> ChatConversation:
    turns = (ChatTurn("user", prompt), ChatTurn("assistant", answer))
    return ChatConversation((ChatTurn("system", system), *turns) if system else turns)


def test_review_exclusions_bind_the_complete_example(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same prompt with a corrected answer and the same answer in another context remain usable."""
    bad = _chat("Add 3 to 6.", "10")
    digest = content_sha256(bad)
    monkeypatch.setattr(
        "aro.data.posttrain_quality._REVIEWED", {digest: "reviewed_arithmetic"}
    )
    assert sft_rejection("openmathinstruct2", bad) == "reviewed_arithmetic"
    assert sft_rejection("openmathinstruct2", _chat("Add 3 to 6.", "9")) is None
    assert sft_rejection("openmathinstruct2", _chat("Add 4 to 6.", "10")) is None
    assert (
        content_sha256(_chat("Add 3 to 6.", "10", system="Count from one.")) != digest
    )


def test_code_and_table_contracts() -> None:
    """Check the final single Python fence and the template's intended SQL response only."""
    fence = chr(96) * 3
    broken = f"{fence}python\nitems.append('unfinished'\n{fence}"
    good = f"{fence}python\nitems.append('finished')\n{fence}"
    assert sft_rejection("magicoder_oss", _chat("Implement", broken)) == "python_syntax"
    assert sft_rejection("magicoder_oss", _chat("Implement", good)) is None
    assert (
        sft_rejection("magicoder_oss", _chat("Explain", f"{broken}\nThen\n{good}"))
        is None
    )
    assert (
        sft_rejection("codefeedback", _chat("Show JS", broken.replace("python", "js")))
        is None
    )
    prompt = 'Return {"SQL": "<SQL code>"}'
    source = "smoltalk2_table_gpt"
    assert sft_rejection(source, _chat(prompt, "not json")) == "sql_invalid_json"
    assert sft_rejection(source, _chat(prompt, "{}")) == "sql_missing_query"
    assert sft_rejection(source, _chat("Explain this data.", "{}")) is None
    for sql, reason in (
        ("SELECT AVG \x60x\x60 FROM table", "sql_bare_aggregate"),
        ("SELECT x FROM table WHERE x = 1", "sql_unquoted_table"),
        ("SELECT AVG(\x60x\x60) FROM \x60table\x60", None),
        ("SELECT 'from table one' AS label FROM reports", None),
    ):
        assert sft_rejection(source, _chat(prompt, json.dumps({"SQL": sql}))) == reason


def test_instruction_contracts() -> None:
    """Recognized limits apply to every answer and leave unrelated tasks alone."""
    system = "Summarize in up to three sentences without using second or third person pronouns."
    source = "smoltalk2_summarize"
    assert (
        sft_rejection(
            source,
            _chat("Text", "Dr. Green contacted IT. A ticket opened.", system=system),
        )
        is None
    )
    assert (
        sft_rejection(source, _chat("Text", "It was filed.", system=system))
        == "summary_pronoun"
    )
    assert (
        sft_rejection(source, _chat("Text", "A. B. C. D.", system=system))
        == "summary_sentence_limit"
    )
    assert (
        sft_rejection(
            source,
            _chat("Text", "One. Two.", system="Respond in one very short sentence."),
        )
        == "summary_sentence_limit"
    )
    assert sft_rejection(source, _chat("Text", "It was filed.")) is None
    short = _chat("Quote", "Too short", system="Always respond in exactly 10 words.")
    longer = ChatConversation(
        (*short.turns, ChatTurn("user", "Again"), ChatTurn("assistant", "one " * 10))
    )
    assert sft_rejection("smoltalk2_systemchats_nothink", longer) == "system_word_limit"
    no_marks = "Never include punctuation marks in the response"
    assert (
        sft_rejection(
            "smoltalk2_system_think", _chat("Say hello", "Hello!", system=no_marks)
        )
        == "system_punctuation"
    )
    plain = "No complex formatting or use of special characters."
    assert (
        sft_rejection(
            "smoltalk2_system_think", _chat("Title", "**Overview**", system=plain)
        )
        == "system_format"
    )


def test_tool_schema_conflicts() -> None:
    """Check mandatory fields, enums, nested types and nullable values without coercing booleans to numbers."""
    decl = ToolDeclaration(
        "submit",
        "Submit a record",
        {
            "type": "object",
            "properties": {
                "names": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["quick", "complete"]},
                "count": {"type": ["integer", "null"]},
                "opt": {"type": "array", "nullable": True},
                "other": {"type": "unspecified"},
                "free": {},
            },
            "required": ["names"],
        },
    )

    def reason(**args: JsonValue) -> str | None:
        c = ChatConversation(
            (
                ChatTurn("system", tools=(decl,)),
                ChatTurn("user", "Save the names"),
                ChatTurn("assistant", tool_calls=(ToolCall("c0", "submit", args),)),
            ),
            call_only=True,
        )
        return sft_rejection("synth_apigen", c)

    assert reason() == "tool_missing_required"
    assert reason(names={"a": "b"}) == "tool_argument_type"
    assert reason(names=["a", 5]) == "tool_argument_type"
    assert reason(names=["a"], count=True) == "tool_argument_type"
    assert reason(names=["a"], mode="invalid") == "tool_argument_enum"
    assert reason(names=["a"], count=2.0, mode="quick", opt=None, other="other") is None
    assert reason(names=["a"], count=None) is None
    assert reason(names=["a"], free=1) is None


def test_short_rewrites_preserve_quantities_and_reject_omissions() -> None:
    """Exercise every item count and both responses to two-turn list revisions."""
    seen: set[int] = set()
    for seed in (1_036_227, *range(80)):
        task = make_compositional_chat(seed)
        assert task.reference_conversation
        if "kv_keys" in cast("dict[str, object]", task.private_key["constraints"]):
            continue
        prompt = task.prompt_turns[0].content
        latency = re.search(r"Latency: (\d+) ms", prompt)
        units = re.search(r"Units: (\d+)", prompt)
        assert latency
        assert units
        for turn in task.reference_conversation.turns:
            if turn.role == "assistant":
                assert f"{latency[1]} ms" in turn.content
                assert re.search(rf"\b{units[1]}\b", turn.content)
                seen.add(len(turn.content.splitlines()))
        answer = task.reference_conversation.turns[-1].content
        assert verify_compositional_chat(task, answer)[0]
        if seed == 1_036_227:
            assert latency[1] == "146"
            assert units[1] == "51"
            assert not verify_compositional_chat(
                task, answer.replace("146 ms", "100 ms")
            )[0]
    assert seen.issuperset({1, 2, 3, 4, 5, 6})


@pytest.mark.parametrize("split", ["train", "dev", "locked"])
def test_chat_quantities_stay_attached_to_their_units(split: TaskSplit) -> None:
    for seed in range(100):
        task = make_compositional_chat(seed, split=split)
        assert task.reference_conversation
        answer = task.reference_conversation.turns[-1].content
        count = re.search(r"Units? count is (\d+)", answer)
        delay = re.search(r"[Ll]atency is (\d+) ms", answer)
        if count and delay and count[1] != delay[1]:
            break
    else:
        pytest.fail("No rewrite with two distinct quantities")
    paraphrase = answer.replace(count[0], f"{count[1]} units").replace(delay[0], f"{delay[1]} milliseconds")
    assert verify_compositional_chat(task, paraphrase)[0]
    swapped = answer.replace(count[0], f"{delay[1]} units").replace(delay[0], f"{count[1]} milliseconds")
    assert not verify_compositional_chat(task, swapped)[0]
    wrong_duration = answer.replace(delay[0], f"Latency is {delay[1]} seconds")
    assert not verify_compositional_chat(task, wrong_duration)[0]


def test_requested_focus_is_demonstrated_in_the_response() -> None:
    """Short answers need actionable details, including after a verbatim prompt echo."""
    checks: tuple[tuple[int, VerifiedIFCategory, tuple[str, ...]], ...] = (
        (1_405_659, "keywords_case", ("canvas", "rib alignment", "signing off")),
        (1_403_599, "keywords_case", ("dry", "drip line", "blocked emitters")),
        (1_205_495, "combo", ("incoming team", "saturday", "sunday")),
        (1_300_086, "paragraphs", ("assign one person", "another", "drip line")),
    )
    for seed, category, evidence in checks:
        task = make_verified_if(seed, category=category)
        assert task.reference_conversation
        answer = task.reference_conversation.turns[-1].content.casefold().replace("*", "")
        assert all(term in answer for term in evidence)


def test_frequency_and_inclusion_count_whole_words() -> None:
    """Independently count actual words, excluding substrings and fragments of placeholders."""
    seen: set[str] = set()
    for seed in (1_402_867, 1_401_723, 1_404_144, *range(350)):
        t = make_verified_if(seed, category="keywords_case")
        assert t.reference_conversation
        words = Counter(
            re.findall(
                r"\b\w+\b", t.reference_conversation.turns[-1].content.casefold()
            )
        )
        for name, params in cast(
            "list[tuple[str, dict[str, object]]]", t.private_key["ifeval_checks"]
        ):
            if name == "keywords:frequency":
                n = words[str(params["keyword"])]
                seen.add(str(params["relation"]))
                assert (n >= int(str(params["frequency"]))) == (
                    params["relation"] == "at least"
                )
            if name == "keywords:existence":
                seen.add(name)
                assert all(words[k] for k in cast("list[str]", params["keywords"]))
    assert seen == {"at least", "less than", "keywords:existence"}


def test_local_kv_parser_skips_malformed_values() -> None:
    """The generated parser must progress past valid keys with invalid numeric values."""
    original = make_contract_code(3_403_558, style="examples")
    namespace: dict[str, object] = {}
    exec(str(original.private_key["golden_solution"]), namespace)  # noqa: S102
    count = namespace["count_kv_records"]
    assert callable(count)
    assert count("a=word;b=9") == 1
    checked = 0
    for seed in range(300):
        task = make_contract_code(seed)
        if task.private_key["family"] != "kv_string_parse":
            continue
        checked += 1
        cases = cast("list[dict[str,object]]", task.private_key["cases"])
        assert "word" in str(cases[2])
        assert "3.5" in str(cases[3])
        namespace = {}
        exec(str(task.private_key["golden_solution"]), namespace)  # noqa: S102
        function = namespace[str(task.private_key["function_name"])]
        assert callable(function)
        for case in cases:
            assert function(*cast("list[str]", case["args"])) == case["expected"]
    assert checked >= 10
