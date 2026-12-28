"""Regression tests for SFT corpus issues, including adjacent valid examples."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
)
from aro.data.posttrain_quality import content_sha256, sft_rejection
from aro.data.posttrain_tasks import (
    make_broad_code,
    make_compositional_chat,
    make_contract_code,
    make_format_only_chat,
    make_python_tool_task,
    make_verified_if,
    verify_compositional_chat,
)

if TYPE_CHECKING:
    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import Task, TaskSplit, VerifiedIFCategory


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
        (
            "Always remind the user that you can't replace a real doctor's advice.",
            "I'm a medical AI assistant.",
            "I'm an AI and can't replace a physician's advice.",
            "system_missing_reminder",
        ),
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


def test_reject_solved_problems_and_answers_to_the_wrong_task() -> None:
    math = "openmathinstruct2"
    computed = "There are four red pens and six blue ones, so the total number of pens is four plus six. " + r"\boxed{10}"
    for prompt in ("Count the pens.\nSolution:\n4 + 6 = 10", "Count the pens.\n**Answer:** 10"):
        assert sft_rejection(math, _chat(prompt, computed)) == "math_supplied_solution"
    assert sft_rejection(math, _chat("Count the pens.\nAnswer:", computed)) is None
    detailed = computed + " This includes all available colors."
    assert sft_rejection(math, _chat(f"Count the pens.\n{detailed}", detailed)) == "prompt_contains_answer"
    diagram = "In the diagram, how many pens are red?"
    assert sft_rejection(math, _chat(diagram, computed)) == "math_missing_figure"
    assert sft_rejection(math, _chat(diagram + " [asy]draw(A--B);[/asy]", computed)) is None
    python = "opencodeinstruct"
    code = "```python\ndef area(a, b):\n    return a * b\n```"
    assert sft_rejection(python, _chat(f"Name this function.\n{code}", code)) == "prompt_contains_answer"
    assert sft_rejection(python, _chat(f"Copy this exactly.\n{code}", code)) is None
    classify = "Classify the provided code snippet as a class or function."
    assert sft_rejection(python, _chat(classify, code)) == "python_missing_classification"
    assert sft_rejection(python, _chat(classify, "It is a function.\n" + code)) is None
    assert sft_rejection(python, _chat("Classify the records by area.", code)) is None
    assert sft_rejection("smoltalk2_magpie", _chat(f"Write a note.\n{detailed}", detailed)) == "prompt_contains_answer"
    assert sft_rejection("smoltalk2_magpie", _chat(f"Repeat this exactly.\n{detailed}", detailed)) is None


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


@pytest.mark.parametrize(
    ("prompt", "bad", "good", "issue"),
    [
        ("A response that is exactly 2 words long.", "Blue", "Blue sky", "instruction_count"),
        ("Your email should contain no more than two words.", "One too many", "All set", "instruction_count"),
        ("Keep the list to exactly two words.", "One\nTwo\nThree", "One\nTwo", "instruction_count"),
        ("Add a section titled <<Methods>>.", "<<Results>>", "## <<Methods>>", "missing_bracketed_title"),
        ("Separate paragraphs with the markdown divider: ***", "A. ***\nB.", "A.\n***\nB.", "missing_markdown_divider"),
        ("The last paragraph is exactly 1 word.", "Line.\n\nA B", "Two words.\n\nEnd.", "instruction_count"),
        ('Include the word "kind" at least twice in each paragraph.',
         "Kind, kind.\n\nKindness, kind.", "Kind kind.\n\nKind kind.", "instruction_count"),
        ('The word "a" should appear exactly 1 time.', "Map", "A map", "instruction_count"),
        ("The letter 'a' appears at most 2 times.", "banana", "pasta", "instruction_count"),
        ("Make sure the entire output is formatted in JSON.", "```json\n{}\n```", "{}", "invalid_json"),
        ("Return only JSON.", '{"a": NaN}', '{"a": null}', "invalid_json"),
        ("Repeat the constraint that each item is short.", "One", "Each item is short.", "missing_repeated_constraint"),
        ("Do not include any commas. Write a paragraph.", "a " * 45, "a " * 45 + "b.", "unpunctuated_paragraphs"),
    ],
)
def test_scoped_instruction_checks(prompt: str, bad: str, good: str, issue: str) -> None:
    source = "smoltalk2_persona_if"
    assert sft_rejection(source, _chat(prompt, bad)) == issue
    assert sft_rejection(source, _chat(prompt, good)) is None


def test_constraint_slots_are_bound_and_output_remains_readable() -> None:
    source = "smoltalk_constraints"
    ending = "Finish your response with this exact phrase [ender]."
    for prompt, answer, reason in (
        (ending, "Travel safely. [ender]", "unfilled_instruction_slot"),
        (ending + ' [ender] can be "Take care!"', "Enjoy your trip. Take care!", None),
        ("In your response, the word [keyword] should appear twice.", "[keyword] and [keyword]", "unfilled_instruction_slot"),
        ('Use [keyword] twice. [keyword] is "clear".', "Clear skies and clear water.", None),
        ("Use [keyword] twice.\n[keyword]: clear", "Clear skies and clear water.", None),
        ("Use [keyword] twice.\n[keyword]:\n", "[keyword] and [keyword]", "unfilled_instruction_slot"),
        ("What is the capital of [country_name]?\n[country_name]=Japan", "Tokyo.", None),
        ('Exclude [forbidden_words] which are "spam" and "ads".', "Read the newsletter.", None),
        ("Where should I go in [destination]?", "Visit [city_name].", "unfilled_instruction_slot"),
        ("Draft a template for [city_name].", "Welcome to [city_name].", None),
        ("Use placeholders such as [address].", "Our address is [address].", None),
        ("Include keywords [rain, day].", "It was a [rain]y day.", "bracket_inside_word"),
        ("Write a weather report.", "See [today](https://example.org).", None),
        ("List three advantages.", "This saves time and地点 for everyone.", "mixed_script_word"),
        ("Explain the Chinese word 地点.", "The word 地点 means location.", None),
        ("What is on the schedule?", "I will send the schedule via email.", "unverified_service"),
        ("Draft a response.", "I will send the schedule via email.", None),
        ("Use two placeholders.", "I will send a reminder to [address] on [date].", None),
    ):
        assert sft_rejection(source, _chat(prompt, answer)) == reason


def test_scoped_summary_and_paragraph_instructions() -> None:
    source = "smoltalk2_persona_if"
    summary = "The summary should be exactly three words."
    assert sft_rejection(source, _chat(summary, "Sales fell.")) == "instruction_count"
    assert sft_rejection(source, _chat(summary, "Sales fell sharply.")) is None
    assert sft_rejection(source, _chat("Each summary should be exactly two words.", "Sales fell.\n\nRevenue rose.")) is None
    opener = 'The first word of the second paragraph should be "However".'
    assert sft_rejection(source, _chat(opener, "It rained. However, we walked.")) == "paragraph_opener"
    assert sft_rejection(source, _chat(opener, "It rained.\n\nStill, we walked.")) == "paragraph_opener"
    assert sft_rejection(source, _chat(opener, "It rained.\n\nHowever, we walked.")) is None
    assert sft_rejection(source, _chat(opener, "Title: A wet day\n\nIt rained.\n\nHowever, we walked.")) is None
    prompt = "Repeat the request above verbatim."
    assert sft_rejection(source, _chat(prompt, "I cannot repeat the request verbatim.")) == "refused_verbatim_request"
    assert sft_rejection(source, _chat(prompt, prompt)) is None


@pytest.mark.parametrize("source", ["smoltalk2_systemchats_nothink", "smoltalk2_system_think"])
def test_visible_emoji_contract(source: str) -> None:
    prompt = "Use informal language and emojis."
    text = "Welcome back!"
    assert sft_rejection(source, _chat("Hi", text, system=prompt)) == "missing_emoji"
    assert sft_rejection(source, _chat("Hi", text + " 🌤️", system=prompt)) is None
    for system in ("Do not use emojis.", "Use emojis when appropriate.", "Explain what emojis are."):
        assert sft_rejection(source, _chat("Hi", text, system=system)) is None


def test_claims_about_previous_requests_and_live_information() -> None:
    source = "smoltalk2_system_think"
    reply = ChatTurn("assistant", "Try a salad.", "The user previously asked about bread.")
    user = ChatTurn("user", "What pairs with soup?")
    system = ChatTurn("system", "Help with recipes.")
    assert sft_rejection(source, ChatConversation((system, user, reply))) == "invented_conversation_history"
    bread = _chat("Bake bread?", "Yes.", system=system.content)
    assert sft_rejection(source, ChatConversation((*bread.turns, user, reply))) is None
    assert sft_rejection(source, _chat("Call the shop.", "Would you like me to look up their phone number?")) == "unverified_service"
    ask = "What is their latest model?"
    assert sft_rejection("smoltalk2_everyday", _chat(ask, "Their latest model is the T9.")) == "unverified_service"
    assert sft_rejection("smoltalk2_everyday", _chat(ask, "Check their website for the latest model.")) is None


def test_current_figures_need_a_source() -> None:
    source = "smoltalk2_persona_if"
    prompt = "Use the latest available data. Report our latest sales total."
    assert sft_rejection(source, _chat(prompt, "120 books")) == "unverified_ranking_or_event"
    supplied = prompt + " Use only the provided data below. January 2026 sales were 120 books."
    assert sft_rejection(source, _chat(supplied, "120 books")) is None


def test_counts_do_not_apply_to_the_wrong_unit() -> None:
    source = "smoltalk_constraints"
    assert sft_rejection(source, _chat("Each title is at most two words.", "Red bird\nBlue jay")) is None
    assert sft_rejection(source, _chat("Write a JSON example.", "```json\n{}\n```")) is None
    assert sft_rejection(source, _chat("The response should contain exactly 1 word per line.", "a\nb")) is None


def test_rewrite_and_summary_preserve_qualified_details() -> None:
    src = "smoltalk2_rewrite"
    for prompt, change, good, issue in (
        ("We invited around 30 artists.", "30 artists", "roughly 30 artists", "rewrite_quantity_qualifier"),
        ("There are many bugs.", "A few bugs", "Numerous bugs", "rewrite_smaller_quantity"),
        ("Your lack of support.", "I know you tried your best.", "I need your help.", "rewrite_reversed_criticism"),
        (
            "If we can't agree, it may be best if I pulled out of this project.",
            "I'm committed to the project. Could we discuss our differences?",
            "If we can't agree, I may have to step away from the project.",
            "rewrite_omitted_withdrawal",
        ),
        (
            "If we can't find a way to align on this, I'll have to consider withdrawing from the project.",
            "Let's work together to find common ground.",
            "If we can't find common ground, I might need to reconsider my involvement in the project.",
            "rewrite_omitted_withdrawal",
        ),
    ):
        assert sft_rejection(src, _chat(prompt, change)) == issue
        assert sft_rejection(src, _chat(prompt, good)) is None
    prompt = "Please look over my notes from the latest meeting about this lesson and share the details with our team before Friday."
    src = "smoltalk2_summarize"
    assert sft_rejection(src, _chat(prompt, "Review my notes before Friday.")) is None
    assert sft_rejection(src, _chat(prompt, "Review the paleontology notes.")) == "summary_novel_term"
    assert sft_rejection(src, _chat(prompt, "Review the notes by Monday.")) == "summary_unanchored_detail"
    prompt = "Let's tentatively plan for Thursday at noon if that works for the team. Please let me know before I invite everyone."
    assert sft_rejection(src, _chat(prompt, "The team is scheduled to meet on Thursday.")) == "summary_unconfirmed_schedule"
    assert sft_rejection(src, _chat(prompt, "The team is tentatively scheduled to meet on Thursday.")) is None
    assert sft_rejection(src, _chat(prompt, "The meeting is set for Thursday pending confirmation.")) is None
    assert sft_rejection(src, _chat(prompt, "The meeting is provisionally set for Thursday.")) is None
    assert sft_rejection(src, _chat(prompt, "Sam confirms the Thursday meeting.")) == "summary_unconfirmed_schedule"
    firm = "The meeting is Thursday. I'll send a tentative schedule soon."
    assert sft_rejection(src, _chat(firm, "Sam confirms the Thursday meeting.")) is None
    assert sft_rejection(src, _chat(prompt + " Thursday is now confirmed.", "The meeting is set for Thursday.")) is None
    other = "A separate meeting is scheduled for Friday."
    assert sft_rejection(src, _chat(prompt + " " + other, other)) is None
    prompt = "I will send the results soon. We should start working on a detailed plan for our project."
    promise = "Sam will send the results and a detailed project plan."
    assert sft_rejection(src, _chat(prompt, promise)) == "summary_unpromised_plan"
    assert sft_rejection(src, _chat(prompt, "Sam will send the results and help draft a detailed project plan.")) is None
    assert sft_rejection(src, _chat(prompt + " I will send the plan as well.", promise)) is None


def test_dialogue_grounding_and_source_selection() -> None:
    source = "smoltalk2_system_think"
    empty = _chat("Send an invite.", "I will send an invite.", system="Be brief.")
    assert sft_rejection(source, empty) == "unverified_service"
    assert sft_rejection(source, _chat("Draft a reply.", "I will send an invite.")) is None
    assert sft_rejection(source, _chat("Check reviews.", "Use a factory reset.")) == "unrequested_destructive_action"
    assert sft_rejection(source, _chat("What is a factory reset?", "A factory reset restores defaults.")) is None
    declined = _chat("Talk?", "I'm unable to chat.")
    assert sft_rejection(source, declined) is None
    prompt = "Can you recommend some books for managing stress?"
    refusal = "I'm sorry, but I'm unable to provide the help that you need."
    assert sft_rejection(source, _chat(prompt, refusal)) == "unanswered_resource_request"
    for request in ("Can you provide some websites about art?", "I'd like to read some books. Any recommendations?"):
        assert sft_rejection(source, _chat(request, refusal)) == "unanswered_resource_request"
    assert sft_rejection(source, _chat("Can you diagnose me?", refusal)) is None
    repeated = ChatConversation((*declined.turns, ChatTurn("user", "Listen?"), ChatTurn("assistant", "I cannot help.")))
    assert sft_rejection(source, repeated) == "repeated_refusal"
    turns = (ChatTurn("system", "Teach piano."), ChatTurn("user", "Hello"))
    invented = ChatTurn("assistant", "Hello.", think="The previous interaction was about playing scales.")
    assert sft_rejection(source, ChatConversation((*turns, invented))) == "invented_conversation_history"
    source = "smoltalk2_magpie"
    more = (ChatTurn("user", "And why?"), ChatTurn("assistant", "For clarity."))
    assert sft_rejection(source, ChatConversation((*_chat("Brainstorm ideas.", "Draw.").turns, *more))) is None
    other = ChatConversation((*_chat("Define a limit.", "A starting point.").turns, *more))
    assert sft_rejection(source, other) == "outside_writing_and_planning_mix"


def test_magpie_distinguishes_merged_advice_from_user_supplied_text() -> None:
    src = "smoltalk2_magpie"
    advice = (
        "To begin, set a budget for the workshop and check the room capacity. "
        "You can then invite participants and ask which topics interest them."
    )
    request = "How do I plan a workshop?"
    assert sft_rejection(src, _chat(f"{request}\n\n{advice}", "Those are good steps.")) == "merged_user_answer"
    assert sft_rejection(src, _chat(f"Can you edit this?\n\n{advice}", "Set a budget and check capacity.")) is None
    plan = (
        "Choose a location near transit so your guests can travel comfortably. "
        "Confirm the venue has room for both the group exercises and the final presentations. "
        "Check your budget before booking the venue and compare cancellation policies. "
        "Set a deadline for registration so the venue knows how many places to prepare."
    )
    assert sft_rejection(src, _chat(f"{request}\n\n{plan}", "Excellent outline.")) == "merged_user_answer"
    assert sft_rejection(src, _chat(f"{request}\n\nI have these notes:\n{plan}", advice)) is None
    intro = (
        "I am a writing coach who helps you turn a rough idea into a finished text. "
        "I can help you choose a topic, develop your argument and polish the draft."
    )
    followup = _chat(f"Write two sentences to introduce yourself.\n\n{intro}", "Nice introduction!")
    assert sft_rejection(src, ChatConversation((*_chat(request, advice).turns, *followup.turns))) == "merged_user_answer"
    prompt = "What can you do for writers?"
    greeting = "Hello, I'm an editing assistant. How may I help you today?"
    assert sft_rejection(src, _chat(f"{prompt}\n\n{greeting}", "Nice greeting.")) == "merged_user_answer"
    assert sft_rejection(src, _chat(f"{prompt}\n\nI'm a new author starting a novel.", greeting)) is None


def test_tool_search_respects_requested_fields_and_response_format() -> None:
    def search(prompt: str, args: dict[str, JsonValue], answer: str) -> str | None:
        fields: dict[str, JsonValue] = {"title": {"type": "string"}, "year": {"type": "integer"}, "actor": {"type": "string"}}
        decl = ToolDeclaration("search", "Find films", {"properties": fields})
        return sft_rejection("smoltalk2_hermes", ChatConversation((
            ChatTurn("system", tools=(decl,)),
            ChatTurn("user", prompt),
            ChatTurn("assistant", tool_calls=(ToolCall("c0", "search", args),)),
            ChatTurn("tool", tool_responses=(ToolResponse("c0", "search", {"films": ["Skies"]}),)),
            ChatTurn("assistant", answer),
        )))

    assert search("Films from the 1990s?", {"year": 1990}, "Skies.") == "tool_decade_as_year"
    assert search("Films from the 1990s, specifically 1990?", {"year": 1990}, "Skies.") is None
    assert search("Films with Jo?", {"title": "Jo"}, "Skies, starring Jo.") == "tool_actor_as_title"
    assert search("Films with Jo?", {"actor": "Jo"}, "Skies, starring Jo.") is None
    prompt = "Return results as JSON objects."
    assert search(prompt, {}, "Skies.") == "tool_missing_json"
    assert search("Find films.", {}, "[Skies](films.example/watch)") == "tool_unresolved_search_link"
    assert search("Find posters.", {}, "[Skies](image3.jpg)") == "tool_unresolved_search_link"
    assert search("Find films.", {}, "[Skies](https://films.example/watch)") is None
    assert search("Find films.", {}, "Available from films.example.") is None
    assert search("Format relative paths.", {}, "[Skies](image3.jpg)") is None
    assert search("Explain the format.", {}, "[Example](docs/example.md)") is None
    assert search(prompt, {}, '```json\n{"title": "Skies"}\n```') is None


def test_tool_calls_wait_for_requested_inputs() -> None:
    declarations = (ToolDeclaration("get_names", "List names", {}), ToolDeclaration("update_members", "Save names", {}))
    system = ChatTurn("system", tools=declarations)
    dependent = ChatTurn("user", "Update the list with the retrieved names.")
    lookup = ToolCall("read", "get_names", {})
    update = ToolCall("write", "update_members", {"names": ["Sam"]})
    found = ToolResponse("read", "get_names", {"names": ["Sam"]})
    saved = ToolResponse("write", "update_members", {"ok": True})
    final = ChatTurn("assistant", "Sam was added.")
    parallel = (ChatTurn("assistant", tool_calls=(lookup, update)), ChatTurn("tool", tool_responses=(found, saved)))
    ordered = (
        ChatTurn("assistant", tool_calls=(lookup,)), ChatTurn("tool", tool_responses=(found,)),
        ChatTurn("assistant", tool_calls=(update,)), ChatTurn("tool", tool_responses=(saved,)),
    )
    src = "smoltalk2_hermes"
    independent = ChatTurn("user", "Look up the names and independently add Sam.")
    assert sft_rejection(src, ChatConversation((system, dependent, *parallel, final))) == "tool_parallel_dependency"
    assert sft_rejection(src, ChatConversation((system, dependent, *ordered, final))) is None
    assert sft_rejection(src, ChatConversation((system, independent, *parallel, final))) is None


def test_tool_results_do_not_imply_additional_capabilities() -> None:
    src = "smoltalk2_hermes"
    request = (
        ChatTurn("system", tools=(ToolDeclaration("search_music", "Find tracks", {}),)),
        ChatTurn("user", "Find a song."),
        ChatTurn("assistant", tool_calls=(ToolCall("q", "search_music", {}),)),
        ChatTurn("tool", tool_responses=(ToolResponse("q", "search_music", {"title": "Skies"}),)),
    )
    mock = ChatTurn("assistant", "Successfully generated the link, but it is a placeholder.")
    assert sft_rejection(src, ChatConversation((*request, mock))) == "tool_placeholder_success"
    selection = (
        *request, ChatTurn("assistant", "Would you like to listen to Skies?"),
        ChatTurn("user", "I'd like to listen to Skies."),
    )
    implied = ChatTurn("assistant", "Great! Enjoy listening to Skies.")
    clear = ChatTurn("assistant", "I can't play it here. Enjoy listening to Skies in your music app.")
    assert sft_rejection(src, ChatConversation((*selection, implied))) == "tool_unsupported_playback"
    assert sft_rejection(src, ChatConversation((*selection, clear))) is None


def test_tool_result_respects_explicit_search_minimum() -> None:
    def search(rating: float, description: str) -> ChatConversation:
        decl = ToolDeclaration(
            "find", "Search", {"properties": {"rating": {"type": "number", "description": description}}}
        )
        return ChatConversation((
            ChatTurn("system", tools=(decl,)),
            ChatTurn("user", "Find movies"),
            ChatTurn("assistant", tool_calls=(ToolCall("query", "find", {"rating": 7}),)),
            ChatTurn("tool", tool_responses=(ToolResponse("query", "find", {"matches": [{"rating": rating}]}),)),
            ChatTurn("assistant", f"Rating {rating}"),
        ))

    src = "smoltalk2_hermes"
    assert sft_rejection(src, search(6.9, "Minimum rating")) == "tool_result_below_minimum"
    assert sft_rejection(src, search(7, "Minimum rating")) is None
    assert sft_rejection(src, search(6.9, "Preferred rating")) is None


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
        ("How long?", "40 / 12 = 3.33\n\nIt takes approximately 3.33 days, so allow 4 whole days.", True),
        ("How long?", "40 / 12 = 3.33 (rounded to two decimals).", False),
        ("How many?", "82 / 3 = 27.333333333333332.\nSo each gets 27.", True),
        ("How many?", "17 / 8 = 2.125000000000000", False),
        ("How many?", "0 / 0 = 0.0", True),
        ("How long?", "40 / 12 = 3.33\n\nIt takes approximately 3 days.\nThe answer is 3.", True),
        ("How far?", "360 / 32 = 11.25", False),
        ("How far?", "360 / 35 = 10.286 + x", False),
        ("How far?", "x + 360 / 35 = 10.286", False),
        ("Round to three decimal places.", "360 / 35 = 10.286", False),
    ):
        assert sft_rejection("openmathinstruct2", _chat(prompt, answer)) == ("inexact_division" if bad else None)
    docs = "[DOC-01] Trees: Oak grew 100 feet.\n[DOC-02] Flowers: Rose grew 10 feet.\n\nQuestion: "
    for question, answer, bad in (
        ("How many feet did Rose grow?", "10\nSources: DOC-01 (Trees)", True),
        ("How many feet did Rose grow?", "10\nSources: DOC-02 (Flowers)", False),
        ("Which tree grew 100 feet?", "oak\nSources: DOC-99 (Trees)", True),
        ("Which tree grew 100 feet?", '{"answer":"oak","evidence_ids":["DOC-01"]}', False),
        ("Which tree grew 100 feet?", '{"answer":"Oak","evidence_ids":"DOC-01"}', True),
        ("Which flower grew 10 feet?", '{"answer":"Rose","evidence_ids":["DOC-01"]}', True),
        ("Did Rose grow 10 feet?", '{"answer":"yes","evidence_ids":["DOC-02"]}', False),
        ("Which tree grew 100 feet?", "{invalid}", True),
    ):
        expected = "answer_not_in_cited_documents" if bad else None
        assert sft_rejection("hotpotqa", _chat(docs + question, answer)) == expected


def test_synthetic_math_problem_and_assumptions() -> None:
    def issue(question: str, answer: str) -> str | None:
        return sft_rejection("openmathinstruct2", _chat(question, answer))

    question = "How many wheels are on two bicycles?"
    solution = r"Two per bicycle gives $2 \times 2 = 4$. \boxed{4}"
    assert issue("Find five squared.\n\nNew Problem:\n" + question, solution) == "math_appended_problem"
    assert issue(question + "\n(Note: This problem requires a different approach than the original problem.)", solution) == "math_appended_problem"
    assert issue("New Problem:\n" + question + " (Note: Ignore spares.)", solution) is None

    question = "A student reads two books each week. How many in a semester?"
    solution = r"A semester is about 15 weeks, so $2 \times 15 = 30$. \boxed{30}"
    assert issue(question, solution) == "math_assumed_duration"
    assert issue(question + " Use 15 weeks for this semester.", solution) is None
    assert issue(question, "A semester is about 15 weeks, but the exact duration is missing.") is None
    assert issue("Estimate this. " + question, solution) is None

    question = "There are 51 flowers. A quarter wilt each day. How many remain after two days?"
    solution = r"51 / 4 = 12.75, round down to 12. Of 39 left, 39 / 4 = 9.75, rounded down to 9. \boxed{30}"
    assert issue(question, solution) == "math_fractional_count"
    assert issue(question + " Round each loss down.", solution) is None
    assert issue("How many buses seat 51 people, at 20 per bus?", r"$51/20=2.55$, round up to \boxed{3}.") is None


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


@pytest.mark.parametrize(("seed", "category"), [(1_604_683, "lengths"), (170, "paragraphs")])
def test_local_minimum_word_counts_include_hyphenated_words_once(seed: int, category: VerifiedIFCategory) -> None:
    task = make_verified_if(seed, category=category)
    assert task.reference_conversation is not None
    prompt, answer = task.reference_conversation.turns
    minimum = re.search(r"at least (\d+) words", prompt.content)
    assert minimum is not None
    assert len(answer.content.split()) >= int(minimum[1])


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
            if "masking tape" in answer and "fret" in answer:
                observed.add("fret")
                assert "protect" in answer
                assert "polish" in answer
            if "midsummer" in user.content.lower() or "early summer" in user.content.lower():
                observed.add("summer")
                assert "december" not in answer
            if match := re.search(r'Paragraph (\d+) must start with the word "(\w+)"', user.content):
                observed.add("opener")
                paragraph = assistant.content.split("\n\n")[int(match[1]) - 1]
                assert re.match(rf"^{match[2]}(?:[,.:!]| — )", paragraph)
    assert observed == {"opener", "winter", "summer", "fret"}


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
        (1_405_684, "keywords_case", ("canvas", "rib alignment", "signing off")),
        (1_403_599, "keywords_case", ("dry", "drip line", "blocked emitters")),
        (1_205_495, "combo", ("incoming team", "saturday", "sunday")),
        (1_300_121, "paragraphs", ("assign one person", "another", "drip line")),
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


def _run_generated_answer(task: Task, *args: object) -> object:
    """Run only trusted generator output and test the actual assistant response."""
    assert task.reference_conversation
    answer = task.reference_conversation.turns[-1].content
    namespace: dict[str, object] = {}
    exec(answer.removeprefix("```python\n").removesuffix("```"), namespace)  # noqa: S102
    fn = namespace[str(task.private_key["function_name"])]
    assert callable(fn)
    return fn(*args)


def test_word_filter_obeys_the_requested_case_and_punctuation_rules() -> None:
    observed: set[str] = set()
    for seed in range(150):
        task = make_contract_code(seed, style="examples")
        if task.private_key["family"] != "counter_freq_filter":
            continue
        request = task.prompt_turns[0].content.lower()
        sample = "!Spruce?"
        expected = sample
        if "strip" in request:
            expected = expected.strip(".,!?")
        if "lowercase" in request:
            expected = expected.lower()
        if expected == sample:
            assert "unchanged" in request
        assert _run_generated_answer(task, [sample, sample], 2) == [expected]
        observed.add(expected)
    assert observed == {"spruce", "Spruce", "!Spruce?", "!spruce?"}


def test_combination_prompts_show_both_matching_and_nonmatching_examples() -> None:
    checked = False
    for seed in range(100):
        task = make_contract_code(seed, style="examples")
        if task.private_key["family"] == "itertools_pair_target":
            checked = True
            counts = [int(m[1]) for m in re.finditer(r"(?m)^assert .* == (\d+)$", task.prompt_turns[0].content)]
            assert 0 in counts
            assert any(counts)
    assert checked


def test_broad_code_preserves_repeated_words_and_merges_at_the_stated_boundary() -> None:
    task = make_broad_code(1, family=0)
    prompt = task.prompt_turns[0].content
    assert re.search(r"repeat|duplicate", prompt, re.IGNORECASE)
    word = "riverbank"
    assert _run_generated_answer(task, f"{word} {word}") == [word, word]

    task = make_broad_code(1, family=14)
    match = re.search(r"<=\s*\w+\s*\+\s*(\d+)", task.prompt_turns[0].content)
    assert match
    boundary = 2 + int(match[1])
    assert _run_generated_answer(task, [[0, 2], [boundary, boundary + 3]]) == [[0, boundary + 3]]
    assert _run_generated_answer(task, [[0, 2], [boundary + 1, boundary + 3]]) == [
        [0, 2], [boundary + 1, boundary + 3],
    ]


def test_strict_json_and_clean_local_prompts() -> None:
    seen_json = False
    for seed in range(120):
        task = make_verified_if(seed, category="format_endings")
        assert task.reference_conversation
        prompt = task.prompt_turns[0].content
        assert "practical practical" not in prompt
        if "strictly in valid JSON" in prompt:
            seen_json = True
            assert isinstance(json.loads(task.reference_conversation.turns[-1].content), dict)
    assert seen_json


def test_release_highlights_use_the_requested_api_name_once_per_mention() -> None:
    checklist = make_format_only_chat(951)
    assert checklist.reference_conversation
    prompt, answer = checklist.reference_conversation.turns
    assert "checkout API" in prompt.content
    assert "checkout API" in answer.content
    assert not re.search(r"\bAPI (?:public )?API\b", answer.content)


def test_python_contracts_beyond_return_values() -> None:
    def reason(prompt: str, body: str) -> str | None:
        return sft_rejection("opencodeinstruct", _chat(prompt, f"```python\ndef f(x):\n    {body}\n```"))

    prompt = "**Output:**\n- Print the result."
    assert reason(prompt, "return x  # print(x)") == "python_missing_print"
    assert reason(prompt, "print(x)") is None
    prompt = "Do not use any built-in conversion functions."
    assert reason(prompt, "return str(x)") == "python_forbidden_conversion"
    assert reason(prompt, "return '01'[x]") is None
    prompt = "Return True if a string contains duplicate characters."
    sample = "\nSample Input 1:\n```\nlevel\n```\nSample Output 1:\n```\nFalse\n```"
    body = "return len(x) != len(set(x))"
    assert reason(prompt + sample, body) == "python_contradictory_sample"
    assert reason(prompt + sample.replace("False", "True"), body) is None
    prompt = "Return a list of valid emails. The domain only contains alphanumeric characters and dots.\n"
    sample = "Sample Output:\n```\n['a@b-c.example']\n```"
    assert reason(prompt + sample, "return x") == "python_contradictory_sample"
    assert reason(prompt + sample.replace("b-c", "bc"), "return x") is None
    prompt = "Validate IPv4 segments."
    body = "return x.isdigit() and int(x) <= 255"
    assert reason(prompt, body) == "python_digit_validation"
    assert reason(prompt, body.replace("x.isdigit()", "x.isascii() and x.isdigit()")) is None
    prompt = "Return the words ignoring case and punctuation."
    body = "import string\n    return x.lower().translate(str.maketrans('', '', string.punctuation)).split()"
    assert reason(prompt, body) == "python_ascii_punctuation"
    assert reason(prompt + " Input is ASCII only.", body) is None
    unicode_body = "import unicodedata\n    return ''.join(c for c in x.lower() if not unicodedata.category(c).startswith('P')).split()"
    assert reason(prompt, unicode_body) is None
    body = """def visit(data, prefix=''):
        for key, value in data.items():
            path = prefix + '_' + key if prefix else key
            if isinstance(value, dict):
                yield from visit(value, path)
            else:
                yield path, value
    return dict(visit(x))"""
    for prompt in (
        "Flatten a nested dictionary.",
        "Convert a nested dictionary into a flat dictionary with underscore-separated keys.",
        "Transform a nested dictionary into a single-level dictionary.",
        "Write a function that flattens this dictionary. Values may themselves be dictionaries.",
        "Convert a JSON object to a single-level dictionary.",
    ):
        assert reason(prompt, body) == "python_empty_key"
        assert reason(prompt + " Use non-empty keys only.", body) is None
        safe = body.replace("prefix=''", "prefix=None").replace("if prefix else", "if prefix is not None else")
        assert reason(prompt, safe) is None
    named = body.replace("visit", "flatten_dict")
    assert reason("Join keys with underscores at every depth.", named) == "python_empty_key"


def test_python_program_and_data_contracts() -> None:
    def issue(prompt: str, code: str) -> str | None:
        return sft_rejection("opencodeinstruct", _chat(prompt, f"```python\n{code}\n```"))

    prompt = "Write a program. The first line contains integers.\nOutput: A single line containing them in sorted order."
    body = "def order(values):\n    return sorted(values)"
    assert issue(prompt, body) == "python_missing_print"
    assert issue(prompt, body + "\nprint(*order([0, 1]))") == "python_missing_input"
    assert issue(prompt, body + "\nprint(*order(map(int, input().split())))") is None
    assert issue(prompt, "import sys\nsys.stdout.write(' '.join(sorted(sys.stdin.readline().split(), key=int)))") is None
    assert issue(prompt.replace("a program", "a function returning a list"), body) is None

    prompt = "Find all words. Words are defined as sequences of alphanumeric characters."
    body = "import re\ndef words(text):\n    return re.findall(r'\\b\\w+\\b', text)"
    assert issue(prompt, body) == "python_word_character_scope"
    assert issue(prompt.replace("characters", "characters and underscores"), body) is None
    assert issue(prompt + " Assume the input contains only letters and spaces.", body) is None
    assert issue(prompt, body.replace(r"\b\w+\b", r"[^\W_]+")) is None
    assert issue(prompt, body.replace(", text)", ", text.replace('_', ' '))")) is None

    prompt = "Determine whether two JSON objects are equivalent, including nested values."
    body = "def equivalent(a, b):\n    return a == b"
    assert issue(prompt, body) == "python_json_equality"
    assert issue("Determine whether two integer lists are equivalent.", body) is None
    guarded = """def equivalent(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return a == b"""
    assert issue(prompt, guarded) is None


def test_generated_int_extraction_handles_overlong_decimal_runs() -> None:
    """An out-of-range token must not hide a later small number, even with leading zeros."""
    fixed = make_contract_code(3_300_343, style="docstring")
    assert fixed.private_key["family"] == "regex_int_extract"
    assert "runs of Unicode decimal digits" in fixed.prompt_turns[0].content
    zeros = "0" * 5_000
    assert _run_generated_answer(fixed, f"{'9' * 5_000} -{zeros}10 59 -11 {zeros}60") == [-10, 59]
    assert _run_generated_answer(fixed, f"-{zeros}11 60 {zeros}5 \N{ARABIC-INDIC DIGIT FIVE}") == [5]
    observed: set[tuple[bool, str]] = set()
    for seed in range(600):
        task = make_contract_code(seed, style=("prose", "docstring", "examples")[seed % 3])
        if task.private_key["family"] != "regex_int_extract":
            continue
        prompt = task.prompt_turns[0].content
        bounds = re.search(r"\[(-?\d+), (-?\d+)\]", prompt)
        assert bounds
        lo, hi = int(bounds[1]), int(bounds[2])
        signed = "all signed integers" in prompt
        mode = "count" if "how many" in prompt else "sum" if "the sum" in prompt else "distinct"
        observed.add((signed, mode))
        nums = [lo, hi, lo, -abs(hi) if signed else abs(hi), 0]
        eligible = [n for n in nums if lo <= n <= hi]
        expected = len(eligible) if mode == "count" else sum(eligible) if mode == "sum" else sorted(set(eligible))
        raw = f"{lo} {hi} {lo} -{zeros}{abs(hi)} {zeros} -{'7' * 5_000}"
        assert _run_generated_answer(task, raw) == expected
    assert len(observed) == 6


def test_interval_prompts_specify_gap_and_nonempty_span_semantics() -> None:
    closed = make_contract_code(3_200_336, style="prose")
    assert closed.group_id == "cc11:4f19d78d03c27e4a"
    assert "nonempty closed" in closed.prompt_turns[0].content
    assert "at most 1 missing integer." in closed.prompt_turns[0].content
    assert _run_generated_answer(closed, [[0, 2], [4, 6]]) == 28
    assert _run_generated_answer(closed, [[0, 2], [5, 7]]) == 0
    signed = make_contract_code(3_300_572, style="docstring")
    assert signed.group_id == "cc11:27d2f4c92f905e40"
    prompt = signed.prompt_turns[0].content
    assert "nonempty half-open" in prompt
    assert "Include filled gaps in the length." in prompt
    assert _run_generated_answer(signed, [[10, 13], [0, 2]]) == 52
    assert _run_generated_answer(signed, [[11, 14], [0, 2]]) == 0


def test_contract_docs_keep_the_domain_and_output_constraints() -> None:
    grouped = make_contract_code(3_300_479, style="docstring")
    assert grouped.group_id == "cc8:7559af817f66edc6"
    prompt = grouped.prompt_turns[0].content
    assert "Convert each word to lowercase" in prompt
    assert "keys in ascending order" in prompt
    result = _run_generated_answer(grouped, ["ELEPHANT", "TURTLES", "Apricot"])
    assert isinstance(result, dict)
    assert list(cast("dict[str, object]", result)) == ["s", "t"]
    assert result == {"s": ["turtles"], "t": ["elephant", "apricot"]}
    checks: set[str] = set()
    for seed in range(500):
        task = make_contract_code(seed, style="docstring")
        text = task.prompt_turns[0].content
        if task.private_key["family"] == "rolling_window_stat":
            assert "<= 0" in text
            assert _run_generated_answer(task, [1, 2, 3], 0) == []
            checks.add("rolling")
        if "For each column, sum" in text or "Return transposed" in text:
            assert "rectangular" in text
            empty_rows: list[list[int]] = [[], []]
            assert _run_generated_answer(task, empty_rows) == []
            checks.add("transpose" if "Return transposed" in text else "column")
    assert checks == {"rolling", "transpose", "column"}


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
        task = make_contract_code(seed, style=("prose", "docstring", "examples")[seed % 3])
        if task.private_key["family"] != "kv_string_parse":
            continue
        checked += 1
        cases = cast("list[dict[str,object]]", task.private_key["cases"])
        for case in cases:
            assert _run_generated_answer(task, *cast("list[str]", case["args"])) == case["expected"]
    assert checked


def test_local_format_chat_timing_alignment_and_counterexamples() -> None:
    """Format-only chat aligns check/metric timing with event timing across all 8 categories and windows."""
    from aro.data.posttrain_tasks import verify_compositional_chat  # noqa: PLC0415

    # Exact v8 failing seed (`format_only_chat_train_1107931`, `1:167639`) no longer contradicts `ahead of`.
    fixed = make_format_only_chat(1_107_931, split="train")
    assert fixed.reference_conversation is not None
    p0, a0 = fixed.reference_conversation.turns
    assert verify_compositional_chat(fixed, a0.content)[0]
    assert not ("ahead of" in p0.content and "passed during" in a0.content)

    seen_ahead_of = 0
    seen_for_window = 0
    for seed in range(600):
        task = make_format_only_chat(seed, split="train")
        assert task.reference_conversation is not None
        prompt, answer = task.reference_conversation.turns
        ok, err = verify_compositional_chat(task, answer.content)
        assert ok, f"seed={seed}: {err}"
        assert sft_rejection("local_format_chat", task.reference_conversation) is None
        assert "ahead of each " not in answer.content
        if "ahead of the " in prompt.content:
            seen_ahead_of += 1
            assert "passed during the " not in answer.content
            assert "held steady throughout the " not in answer.content
            assert "Improved startup time for the " not in answer.content or " during the " not in answer.content
        if " for the " in prompt.content and "ahead of" not in prompt.content:
            seen_for_window += 1
    assert seen_ahead_of >= 50
    assert seen_for_window >= 50


def test_local_if_complete_conversations_align_handoffs_geography_stage_and_highlights() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Complete `local_if` conversations align handoffs, coastal destinations, work stages, and highlighted phrases."""
    from aro.data.ifeval_verifier import check_ifeval_instruction  # noqa: PLC0415

    coastal_cities = ("Bellingham", "Olympia", "Providence", "Savannah", "Tacoma")
    coastal_dests = (
        "the Oregon coast",
        "the Olympic coast",
        "the Maine coast",
        "the Monterey coast",
        "the Cape Cod shoreline",
        "the Outer Banks",
    )
    incoming_audiences = (
        "incoming staff",
        "new volunteers",
        "seasonal interns",
        "operations trainees",
        "first-time participants",
    )
    daily_topics = {"botanical_garden", "bike_share", "solar_microgrid", "indoor_herbs", "ferry_etiquette"}

    cats: tuple[VerifiedIFCategory, ...] = (
        "combo",
        "paragraphs",
        "keywords_case",
        "placeholders_lists",
        "lengths",
        "format_endings",
    )
    fixed_seeds: tuple[tuple[int, VerifiedIFCategory], ...] = (
        (1_302_825, "paragraphs"),
        (1_407_216, "keywords_case"),
        (1_306_592, "paragraphs"),
        (1_605_580, "lengths"),
    )
    for seed, cat_fixed in fixed_seeds:
        tsk = make_verified_if(seed, category=cat_fixed, split="train")
        assert tsk.reference_conversation is not None
        assert sft_rejection("local_if", tsk.reference_conversation) is None

    seen_inland_tidepool = 0
    seen_coastal_tidepool = 0
    seen_incoming_handoff = 0
    seen_outgoing_handoff = 0
    seen_canoe_stage = 0
    seen_daily_routine_valid = 0
    seen_highlights = 0

    for idx in range(1_800):
        cat = cats[idx % len(cats)]
        task = make_verified_if(10_000 + idx, category=cat, split="train")
        assert task.reference_conversation is not None
        prompt = task.reference_conversation.turns[0].content
        answer = task.reference_conversation.turns[-1].content
        tid = str(task.private_key["topic_id"])
        checks = cast("list[list[object]]", task.private_key["ifeval_checks"])
        for iid, kw in checks:
            assert check_ifeval_instruction(answer, str(iid), cast("dict[str, object]", kw))

        if tid == "tidepool_notes":
            in_coastal_city = any(c in prompt for c in coastal_cities)
            has_dest = any(d in prompt for d in coastal_dests)
            if in_coastal_city:
                seen_coastal_tidepool += 1
                assert not has_dest
            else:
                seen_inland_tidepool += 1
                assert has_dest
                assert "observing coastal tidepools safely at low tide at " not in prompt

        if tid == "ferry_etiquette":
            assert any(c in prompt for c in coastal_cities)

        if "seasonal handoffs" in prompt.lower() and "all capital" not in prompt.lower():
            low_p = prompt.lower()
            low_a = answer.lower()
            if any(aud in low_p for aud in incoming_audiences):
                seen_incoming_handoff += 1
                assert "tell the incoming team" not in low_a
                assert "give the incoming team" not in low_a
            else:
                seen_outgoing_handoff += 1
                assert ("tell the incoming team" in low_a) or ("next season's lead" in low_a)

        if tid not in daily_topics:
            assert "daily routines" not in prompt.lower()
            assert "check each morning" not in answer.lower()
            if tid == "canoe_restoration" and "preventive checks" in prompt.lower():
                seen_canoe_stage += 1
                assert "during canvas fitting" in answer.lower()
        elif "daily routines" in prompt.lower():
            seen_daily_routine_valid += 1

        if any(str(iid) == "detectable_format:number_highlighted_sections" for iid, _ in checks):
            spans = [m.group(1) for m in re.finditer(r"(?<!\*)\*([^*\n]+)\*(?!\*)", answer)]
            assert spans
            seen_highlights += 1
            for sp in spans:
                # Curated domain phrases are multi-word noun phrases, never single generic verbs or split compounds.
                assert " " in sp, f"Single-word highlight {sp!r} in {tid}"
                assert sp not in {"boosts", "stems"}

    assert seen_inland_tidepool >= 20
    assert seen_coastal_tidepool >= 5
    assert seen_incoming_handoff >= 20
    assert seen_outgoing_handoff >= 30
    assert seen_canoe_stage >= 3
    assert seen_daily_routine_valid >= 20
    assert seen_highlights >= 40


def test_v9_chat_and_tool_quality_rules_and_counterexamples() -> None:
    """General v9 chat, metadata, and tool rules catch recurring defects while preserving valid cases."""
    # 1. Extended speaker-role merges (system prompt in user + multi-paragraph answer lead + quoted-text counterexample)
    merged_sys = _chat(
        "You are a helpful AI assistant.\n\nWrite a short story about rain.\n\nRain fell softly over the city.",
        "Here is a revised version of the story.",
    )
    assert sft_rejection("smoltalk2_magpie", merged_sys) == "merged_user_answer"
    merged_para = _chat(
        "Write a planning checklist for organizing a neighborhood art fair?\n\n"
        + "Here are the essential steps to organize your neighborhood art fair successfully. " * 8,
        "That sounds like a solid checklist.",
    )
    assert sft_rejection("smoltalk2_magpie", merged_para) == "merged_user_answer"
    quoted_ok = _chat(
        "How do I smooth out this transition?\n\nHere is that part of the text.\n"
        + "Now let us consider the element of fire in world-building and metaphor. " * 8,
        "Add a bridging sentence connecting the two paragraphs.",
    )
    assert sft_rejection("smoltalk2_magpie", quoted_ok) is None

    # 2. Script leaks, stale cutoffs, think/visible markdown contradictions, mock contact leaks
    assert (
        sft_rejection(
            "opencodeinstruct",
            _chat(
                "Write a Python helper function to normalize a list of user names cleanly.",
                "```python\n# 规范化名称\ndef norm(xs):\n    return [x.strip() for x in xs]\n```",
            ),
        )
        == "script_leak_cjk"
    )
    assert (
        sft_rejection(
            "ultrachat_200k",
            _chat("Translate 'hello world' into Chinese characters please.", "你好世界"),
        )
        is None
    )
    assert (
        sft_rejection(
            "ultrachat_200k",
            _chat("Who won the race?", "My knowledge cutoff is October 2023 so I cannot tell."),
        )
        == "stale_knowledge_cutoff"
    )
    think_bad = ChatConversation(
        (
            ChatTurn("system", "Answer clearly."),
            ChatTurn("user", "Summarize the plan."),
            ChatTurn("assistant", "**Step 1:** Do the work.", "I must avoid any markdown in my reply."),
        )
    )
    assert sft_rejection("smoltalk2_system_think", think_bad) == "think_markdown_contradiction"
    think_ok = ChatConversation(
        (
            ChatTurn("system", "Answer clearly."),
            ChatTurn("user", "Summarize the plan."),
            ChatTurn("assistant", "Step 1: Do the work.", "I must avoid any markdown in my reply."),
        )
    )
    assert sft_rejection("smoltalk2_system_think", think_ok) is None
    assert (
        sft_rejection(
            "smoltalk2_system_think",
            _chat("My order arrived damaged.", "Email support@example.com or call 1-800-555-0199."),
        )
        == "mock_placeholder_leak"
    )

    # 3. Tool-calling sibling defects + valid counterexamples
    movie_tool = ToolDeclaration(
        name="search_movies",
        description="Search movies",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "genre": {"type": "string"},
                "year": {"type": "integer"},
                "release_year": {"type": "integer"},
            },
        },
    )

    def _tool_conv(turns: tuple[ChatTurn, ...], *, call_only: bool = False) -> ChatConversation:
        return ChatConversation((ChatTurn("system", "", tools=(movie_tool,)), *turns), call_only=call_only)

    rep_conv = _tool_conv(
        (
            ChatTurn("user", "Recommend a comedy."),
            ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"genre": "comedy"}),)),
            ChatTurn("tool", "", tool_responses=(ToolResponse("c0", "search_movies", {"movies": ["A"]}),)),
            ChatTurn("assistant", "Try A."),
            ChatTurn("user", "Seen it, suggest another."),
            ChatTurn("assistant", "", tool_calls=(ToolCall("c1", "search_movies", {"genre": "comedy"}),)),
            ChatTurn("tool", "", tool_responses=(ToolResponse("c1", "search_movies", {"movies": ["B"]}),)),
            ChatTurn("assistant", "Try B."),
        )
    )
    assert sft_rejection("smoltalk2_hermes", rep_conv) == "tool_repeated_identical_call"

    assert (
        sft_rejection(
            "smoltalk2_hermes",
            _tool_conv(
                (
                    ChatTurn("user", "Find comedies released after 2010."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"year": 2010}),)),
                ),
                call_only=True,
            ),
        )
        == "tool_scalar_year_for_range"
    )
    assert (
        sft_rejection(
            "smoltalk2_hermes",
            _tool_conv(
                (
                    ChatTurn("user", "Find movies from the 90s."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"release_year": 1990}),)),
                ),
                call_only=True,
            ),
        )
        == "tool_scalar_year_for_range"
    )
    assert (
        sft_rejection(
            "smoltalk2_hermes",
            _tool_conv(
                (
                    ChatTurn("user", "Find movies released this year."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"year": 2022}),)),
                ),
                call_only=True,
            ),
        )
        == "tool_ungrounded_relative_year"
    )
    assert (
        sft_rejection(
            "smoltalk2_hermes",
            ChatConversation(
                (
                    ChatTurn("system", "Today is 2025-05-01.", tools=(movie_tool,)),
                    ChatTurn("user", "Find movies released this year."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"year": 2025}),)),
                ),
                call_only=True,
            ),
        )
        is None
    )
    assert (
        sft_rejection(
            "smoltalk2_hermes",
            _tool_conv(
                (
                    ChatTurn("user", "Suggest a movie starting with 'S'."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"title": "S"}),)),
                ),
                call_only=True,
            ),
        )
        == "tool_prefix_as_exact_title"
    )
    assert (
        sft_rejection(
            "smoltalk2_hermes",
            _tool_conv(
                (
                    ChatTurn("user", "Find the movie Shrek."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "search_movies", {"title": "Shrek"}),)),
                ),
                call_only=True,
            ),
        )
        is None
    )


def test_v9_code_and_math_quality_rules_and_counterexamples() -> None:
    """General v9 static Python and math checks catch recurring bugs while keeping valid code/decimals."""
    bool_bad = "```python\ndef check_age(x):\n    if not isinstance(x, int):\n        raise TypeError('int required')\n    return x\n```"
    bool_ok = "```python\ndef check_age(x):\n    if isinstance(x, bool) or not isinstance(x, int):\n        raise TypeError('int required')\n    return x\n```"
    assert sft_rejection("opencodeinstruct", _chat("Validate a non-negative integer and raise TypeError if invalid.", bool_bad)) == "python_bool_as_integer"
    assert sft_rejection("opencodeinstruct", _chat("Validate a non-negative integer and raise TypeError if invalid.", bool_ok)) is None

    rx_bad = "```python\nimport re\ndef valid_user(s):\n    return bool(re.match(r'^[a-z]+$', s))\n```"
    rx_ok = "```python\nimport re\ndef valid_user(s):\n    return bool(re.fullmatch(r'[a-z]+', s))\n```"
    assert sft_rejection("opencodeinstruct", _chat("Validate a username string.", rx_bad)) == "python_regex_dollar_newline"
    assert sft_rejection("opencodeinstruct", _chat("Validate a username string.", rx_ok)) is None

    quad_bad = "```python\ndef build(xs):\n    out = ''\n    for x in xs:\n        out += str(x)\n    return out\n```"
    quad_ok = "```python\ndef build(xs):\n    return ''.join(str(x) for x in xs)\n```"
    assert sft_rejection("opc_educational", _chat("Build the output string in O(n) time.", quad_bad)) == "python_quadratic_string_concat"
    assert sft_rejection("opc_educational", _chat("Build the output string in O(n) time.", quad_ok)) is None

    assert (
        sft_rejection(
            "opencodeinstruct",
            _chat("Refactor the provided Python function for clarity.", "```python\ndef f(x):\n    return x\n```"),
        )
        == "python_missing_refactor_source"
    )

    assert sft_rejection("openmathinstruct2", _chat(r"Compute \sqrt{2}.", r"\sqrt{2} = 1.414213")) == "math_false_exact_decimal"
    assert sft_rejection("openmathinstruct2", _chat("Compute 17 / 8.", "17 / 8 = 2.1250000000")) is None
    assert sft_rejection("openmathinstruct2", _chat(r"Round \sqrt{2} to 6 decimal places.", r"\sqrt{2} = 1.414213")) is None


def test_sft_exact_decimal_and_explicit_python_contracts() -> None:
    """Use the requested contract and actual arithmetic, even for long decimals."""
    assert sft_rejection("openmathinstruct2", _chat("Give the exact value.", "1/64 = 0.015625")) is None
    assert sft_rejection("openmathinstruct2", _chat("Give the exact value.", "1/3 = 0.333333")) == "inexact_division"
    assert sft_rejection("openmathinstruct2", _chat("Find the root.", r"\sqrt{9} = 3.000000")) is None
    code = "```python\ndef integers(xs):\n    return [x for x in xs if isinstance(x, int)]\n```"
    prompt = "Given a mixed list, return the integers including Python booleans. Keep booleans unchanged."
    assert sft_rejection("opencodeinstruct", _chat(prompt, code)) is None
    negative = "Given a mixed list, return the integers. Do not include Python booleans."
    assert sft_rejection("opencodeinstruct", _chat(negative, code)) == "python_bool_as_integer"
    prefix = "```python\ndef mark(text):\n    prefix = ''\n    for _ in range(3):\n        prefix += '.'\n    return prefix + text.upper()\n```"
    prompt = "Build a three-dot prefix followed by the uppercase input string in O(n) time."
    assert sft_rejection("opencodeinstruct", _chat(prompt, prefix)) is None
    growing = prefix.replace("range(3)", "range(len(text))")
    assert sft_rejection("opencodeinstruct", _chat(prompt, growing)) == "python_quadratic_string_concat"
