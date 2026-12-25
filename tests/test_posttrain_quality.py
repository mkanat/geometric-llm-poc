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
    make_python_tool_task,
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


@pytest.mark.parametrize("source", ["smoltalk2_systemchats_nothink", "smoltalk2_system_think"])
def test_system_instructions_apply_throughout_the_dialogue(source: str) -> None:
    above_minimum = _chat("Report", "One. Two.", system="Your report should be longer than one sentence.")
    assert sft_rejection(source, above_minimum) is None
    for system, bad, good, issue in (
        (
            'Begin every sentence with the word "Today".',
            "Today it rained. We stayed.",
            "Today it rained. Today we stayed.",
            "system_sentence_start",
        ),
        (
            "Use two three-word sentences.",
            "We left. They stayed.",
            "We left early. They stayed home.",
            "system_sentence_words",
        ),
        (
            "Use 2 sentences. Each sentence has 2 words.",
            "We stayed.",
            "We stayed. They left.",
            "system_sentence_words",
        ),
        (
            "Answer in the form of detailed paragraphs.",
            "- Item\n- Item",
            "The trip went well.",
            "system_paragraphs",
        ),
        (
            "Provide one-word or short-phrase answers.",
            "We bought a large bag of apples and a whole watermelon.",
            "Fruit",
            "system_not_brief",
        ),
        ("Always respond using exactly one word.", "Happy day", "Happy", "system_word_limit"),
        ("Always respond with the word 'Go' and nothing else.", "Go now.", "Go", "system_exact_word"),
        ("Use a maximum of two sentences.", "One. Two. Three.", "One. Two.", "system_sentence_limit"),
        ("Answer in a single sentence format.", "Wait. Go.", "Go.", "system_sentence_limit"),
        ("Respond with exactly two sentences.", "Go.", "Wait. Go.", "system_sentence_limit"),
        ("Be helpful.", "Bring the .", "Bring the tent.", "system_missing_word"),
    ):
        valid = _chat("Report", good, system=system)
        assert sft_rejection(source, valid) is None
        later = ChatConversation((*valid.turns, ChatTurn("user", "Again"), ChatTurn("assistant", bad)))
        assert sft_rejection(source, later) == issue


def test_instructions_distinguish_leaked_answers_from_requested_copying() -> None:
    source = "smoltalk_constraints"
    answer = "The crew returned after loading the last shipment. " * 4
    for length in (40, 100, len(answer)):
        assert (
            sft_rejection(source, _chat(f"Summarize the log.\n{answer[:length]}", answer[:length]))
            == "prompt_contains_answer"
        )
    assert sft_rejection(source, _chat(f"Write a report.\n{answer[:100]}", answer)) == "prompt_contains_answer"
    assert sft_rejection(source, _chat(f"Repeat the following text exactly.\n{answer}", answer)) is None
    assert sft_rejection(source, _chat("Reply with Done.", "Done.")) is None
    for prompt, bad, good, issue in (
        ("The response must contain exactly 2 words.", "Hello!", "Good morning!", "instruction_count"),
        ("The answer should contain less than 2 sentences.", "One. Two.", "One.", "instruction_count"),
        ("The answer must contain at least 2 bullet points.", "* A", "* A\n- B", "instruction_count"),
        ('The word "rain" should appear at least 2 times.', "Rain. Train.", "Rain. RAIN!", "instruction_count"),
        ("Include a title, wrapped in double angular brackets.", "Title", "<<Title>>", "missing_bracketed_title"),
        ("No capital letters are allowed.", "Ready", "ready", "instruction_lowercase"),
        ('End your response with the exact phrase "Done".', "done", "Done", "wrong_exact_ending"),
        (
            'Finish your answer with this exact phrase [ender]. [ender] is "End".',
            "Stop",
            "End",
            "wrong_exact_ending",
        ),
        (
            "Each paragraph must contain exactly one word in all capital letters.",
            "GO now.\n\nWait.",
            "GO now.\n\nWAIT here.",
            "paragraph_capitals",
        ),
        ("Write JSON.", '{"unclosed":1', '{"closed":1}', "invalid_json"),
    ):
        assert sft_rejection("smoltalk2_persona_if", _chat(prompt, bad)) == issue
        assert sft_rejection("smoltalk2_persona_if", _chat(prompt, good)) is None


def test_unprovided_context_and_actual_conversation_history() -> None:
    turns = (ChatTurn("system", "Assist the user."), ChatTurn("user", "Find a library."))
    reply = ChatTurn(
        "assistant", "Here is a map.", think="In the previous conversation they were asking about flights."
    )
    source = "smoltalk2_system_think"
    assert sft_rejection(source, ChatConversation((*turns, reply))) == "invented_conversation_history"
    prior = (ChatTurn("user", "Flights?"), ChatTurn("assistant", "Where to?"))
    assert sft_rejection(source, ChatConversation((turns[0], *prior, turns[1], reply))) is None
    answer = "Article 1 discusses this. Article 2 examines that."
    prompt = "Complete a literature review."
    assert sft_rejection("smoltalk2_persona_if", _chat(prompt, answer)) == "unsourced_article_summaries"
    supplied = prompt + " Article 1 on language. Article 2 on grammar."
    assert sft_rejection("smoltalk2_persona_if", _chat(supplied, answer)) is None


def test_exact_division_and_extractive_evidence() -> None:
    for prompt, answer, bad in (
        ("How far?", "Rate is 35.\n360 / 35 = 10.286", True),
        ("How far?", "360 / 32 = 11.25", False),
        ("How far?", "360 / 35 = 10.286 + x", False),
        ("How far?", "x + 360 / 35 = 10.286", False),
        ("Round to three decimal places.", "360 / 35 = 10.286", False),
    ):
        assert sft_rejection("openmathinstruct2", _chat(prompt, answer)) == ("inexact_division" if bad else None)
    docs = "[DOC-01] Trees: Oak grew 100 feet.\n[DOC-02] Flowers: Rose grew 10 feet.\n\nQuestion: How tall?"
    for answer, bad in (
        ("10\nSources: DOC-01 (Trees)", True),
        ("10\nSources: DOC-02 (Flowers)", False),
        ("oak\nSources: DOC-99 (Trees)", True),
        ('{"answer":"oak","evidence_ids":["DOC-01"]}', False),
        ('{"answer":"Oak","evidence_ids":"DOC-01"}', True),
        ('{"answer":"Rose","evidence_ids":["DOC-01"]}', True),
        ('{"answer":"yes","evidence_ids":["DOC-02"]}', False),
        ("{invalid}", True),
    ):
        assert sft_rejection("hotpotqa", _chat(docs, answer)) == ("answer_not_in_cited_documents" if bad else None)


def test_chat_and_code_quality_checks() -> None:
    problem = "A snail in a 10-foot well climbs 3 feet then slips down 2 feet each night. How long?"
    source = "smoltalk2_magpie"
    assert sft_rejection(source, _chat(problem, "It takes 10 days.")) == "incorrect_climb_time"
    assert sft_rejection(source, _chat(problem, "It takes 8 days.")) is None
    assert (
        sft_rejection(source, _chat("Advice?\nFirst, take a deep breath.\nTo begin with, rest.", "Rest."))
        == "merged_user_answer"
    )
    assert (
        sft_rejection("smoltalk2_everyday", _chat("Rain?", "I can check the weather."))
        == "unsupported_live_weather"
    )
    assert (
        sft_rejection("smoltalk2_everyday", _chat("Rain?", "The forecast shows snow."))
        == "unsupported_live_weather"
    )
    assert sft_rejection("smoltalk2_everyday", _chat("The forecast says snow.", "The forecast shows snow.")) is None
    assert sft_rejection("smoltalk2_everyday", _chat("Rain?", "You can check the weather.")) is None
    assert sft_rejection("smoltalk2_everyday", _chat("Rain?", "Bad \ufffd")) == "replacement_character"
    fence = chr(96) * 3
    for prompt, code, issue in (
        ("Write code", "def f(x): return x\ndef f(x): return -x", "python_competing_definitions"),
        ("Write code", "def f(x): return x\nx = 1", "python_unused_fixture"),
        ("Write code", "def f(x): return x + rate\nrate = 1", None),
        (
            "Choose the larger number for ties. In ties choose the larger number.",
            "def f(c): return c.most_common(1)",
            "python_frequency_ties",
        ),
        ("JSON schema with bool and int.", "def f(x): return isinstance(x, int)", "python_bool_as_integer"),
        ("JSON schema with bool and int.", "def f(x): return isinstance(x, int) and not isinstance(x, bool)", None),
    ):
        conv = _chat(prompt, f"Here is the function.\n{fence}python\n{code}\n{fence}")
        assert sft_rejection("opencodeinstruct", conv) == issue
        if issue == "python_competing_definitions":
            assert sft_rejection(source, conv) == issue


def test_sft_skips_deliberate_tool_failures_and_invented_inputs() -> None:
    for debug in (True, False):
        conv = make_python_tool_task(7, split="train", include_debug_turn=debug).reference_conversation
        assert conv is not None
        assert sft_rejection("local_python_tool", conv) == ("supervised_tool_failure" if debug else None)
    decl = ToolDeclaration("sum", "Sum records", {"type": "object"})
    for prompt, bad in (
        ("Sum the records.", True),
        ("Sum [[12, 23], [34, 45]].", False),
        ("Sum mock data.", False),
    ):
        conv = ChatConversation(
            (
                ChatTurn("system", tools=(decl,)),
                ChatTurn("user", prompt),
                ChatTurn("assistant", tool_calls=(ToolCall("c0", "sum", {"records": [[12, 23], [34, 45]]}),)),
            ),
            call_only=True,
        )
        assert sft_rejection("synth_apigen", conv) == ("tool_invented_records" if bad else None)


def test_local_instruction_context_and_paragraph_openers() -> None:
    observed: set[str] = set()
    for category, base in (("combo", 1_205_929), ("paragraphs", 1_302_258), ("keywords_case", 1_405_008)):
        for seed in range(base, base + 260):
            task = make_verified_if(seed, category=cast("VerifiedIFCategory", category))
            assert task.reference_conversation is not None
            user, assistant = task.reference_conversation.turns
            answer = assistant.content.casefold()
            if task.private_key["topic_id"] == "winter_trail":
                observed.add("winter")
                assert not re.search(r"\b(?:spring opening|midsummer|early summer)\b", user.content, re.IGNORECASE)
            assert "polishing tarnished frets with fine masking tape" not in answer
            assert "december" not in answer
            if match := re.search(r'Paragraph (\d+) must start with the word "(\w+)"', user.content):
                observed.add("opener")
                assert assistant.content.split("\n\n")[int(match[1]) - 1].startswith(match[2] + ", ")
    assert observed == {"opener", "winter"}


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
