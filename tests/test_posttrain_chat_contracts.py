"""Test the independent rendered chat checks with valid and deliberately corrupted conversations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from aro.data.posttrain_tasks import (
    make_compositional_chat,
    make_format_from_notes,
    make_verified_if,
)
from tests.sft_chat import check_chat_conversation, quoted_labels

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task


def _messages(task: Task) -> list[dict[str, object]]:
    assert task.reference_conversation is not None
    return [
        {"role": turn.role, "content": turn.content}
        for turn in task.reference_conversation.turns
    ]


def test_generated_chat_covers_live_fact_families() -> None:
    families = {
        check_chat_conversation(_messages(make_compositional_chat(seed)))
        for seed in range(160)
    }
    assert families == {
        "headed_bullets",
        "headed_numbered",
        "kv",
        "bare_bullets",
        "paragraph",
        "revision",
    }


def test_generated_chat_covers_note_lengths_and_markers() -> None:
    formats: set[tuple[str, int]] = set()
    for seed in range(400):
        messages = _messages(make_format_from_notes(seed))
        assert check_chat_conversation(messages) == "notes"
        prompt = str(messages[0]["content"])
        directions, notes = prompt.split("\n\n")
        (marker,) = (
            ["numbered"]
            if "numbered" in directions
            else [label for label in quoted_labels(directions) if label.endswith(" ")]
        )
        formats.add((marker, len(notes.split(" / "))))
    assert formats == {
        (marker, count)
        for marker in ("- ", "* ", "+ ", "• ", "numbered")
        for count in range(1, 6)
    }


def test_generated_chat_covers_workshop_styles_and_details() -> None:
    cells: set[tuple[str, str]] = set()
    for seed in range(400):
        task = make_verified_if(seed, category="brief")
        detail = task.private_key["detail"]
        assert isinstance(detail, str)
        cells.add((check_chat_conversation(_messages(task)), detail))
    genres = {
        "checklist",
        "newsletter",
        "bulletin",
        "group_chat",
        "email",
        "spoken",
        "faq",
        "alert_lower",
        "alert_upper",
    }
    assert cells == {
        (f"brief_{genre}", detail)
        for genre in genres
        for detail in ("bring", "change", "signup", "full")
    }


def test_generated_chat_rejects_wrong_kv_units() -> None:
    for seed in range(160):
        messages = _messages(make_compositional_chat(seed))
        answer = str(messages[1]["content"])
        if check_chat_conversation(messages) == "kv" and " ms" in answer:
            messages[1]["content"] = answer.replace(" ms", " seconds", 1)
            with pytest.raises(AssertionError, match="Incorrect key-value relation"):
                _ = check_chat_conversation(messages)
            return
    pytest.fail("No KV example with latency")


@pytest.mark.parametrize("reply_index", [1, 3])
def test_generated_chat_rejects_changed_facts_in_either_reply(reply_index: int) -> None:
    for seed in range(160):
        messages = _messages(make_compositional_chat(seed))
        if check_chat_conversation(messages) == "revision":
            answer = str(messages[reply_index]["content"])
            messages[reply_index]["content"] = answer.replace(
                "has status", "cannot have status", 1
            )
            with pytest.raises(
                AssertionError,
                match=r"ungrounded fact clause|Incorrect fact relation|Revision changed facts",
            ):
                _ = check_chat_conversation(messages)
            return
    pytest.fail("No revised list example")


def test_generated_chat_rejects_orphaned_notes_even_if_copied_correctly() -> None:
    messages = [
        {
            "role": "user",
            "content": (
                "Give a short update as ONLY a single bullet starting with `- ` (no header). Avoid the word `draft`. "
                "Use one line per note in the order given. Capitalize the first letter and add a period to each note. "
                "Keep the wording.\n\nthe review took 43 minutes"
            ),
        },
        {"role": "assistant", "content": "- The review took 43 minutes."},
    ]
    with pytest.raises(AssertionError, match="Review mentioned before"):
        _ = check_chat_conversation(messages)


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ("starts at", "does not start at"),
        ("instead of the Gallery", "after meeting in the Gallery"),
        ("Email Kim to reserve", "Do not email Kim to reserve"),
    ],
)
def test_generated_chat_rejects_contradictory_brief(
    original: str, changed: str
) -> None:
    prompt = (
        "Turn my notes into a short entry for the community newsletter. "
        "Include all the information and address the participants directly.\n\n"
        "Event — map workshop\nAudience — new members\nWhen — Monday at 11:45 am for 45 minutes\n"
        "Venue — Cedar Hall, Blue Room\nParticipants bring a local map\nFirst activity — mark a route\n"
        "Final activity — compare routes\nRoom change — previously the Gallery, moved because the Gallery is being painted\n"
        "Capacity — 6 people\nReserve a place by emailing Kim\n\n"
        "Give the start and calculated end times instead of the duration. Keep the activities in order. "
        'Use exactly two paragraphs separated by a line containing only ***. Use the word "bring" at least once.'
    )
    answer = (
        "The map workshop for new members starts at 11:45 am on Monday and ends at 12:30 pm. "
        "The meeting place has changed because the Gallery is being painted. Meet in the Blue Room at Cedar Hall instead of the Gallery.\n"
        "***\nPlease bring a local map. We will mark a route and then compare routes. There are 6 places. Email Kim to reserve a place."
    )
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    assert check_chat_conversation(messages) == "brief_newsletter"
    messages[-1]["content"] = answer.replace(original, changed)
    with pytest.raises(AssertionError, match="Brief changed"):
        _ = check_chat_conversation(messages)
