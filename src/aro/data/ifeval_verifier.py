"""Deterministic pure-Python verifier for all 25 official Google IFEval instructions.

Shared between synthetic verified instruction-following generation (`posttrain_tasks.py`)
and offline public IFEval scoring (`posttrain_public_eval.py`) so training targets and
evaluation verifiers never drift.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_HIGHLIGHT_RE = re.compile(r"\*{1,2}[^*\n]+\*{1,2}")
_PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
_TITLE_RE = re.compile(r"<<[^\n<>]+>>")
WORD_RE = re.compile(r"\w+", re.UNICODE)
ASCII_WORD_RE = re.compile(r"[A-Za-z]+")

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


def _check_relation(count: int, target: int, relation: str) -> bool:
    if relation.strip().lower() == "less than":
        return count < target
    return count >= target


def count_sentences(text: str) -> int:
    """Count sentences using IFEval-compatible abbreviation handling."""
    cleaned = _ABBREV_RE.sub("abbr", text.strip())
    if not cleaned:
        return 0
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if p.strip()]
    return max(1, len(parts))


def _detect_language_match(text: str, lang: str, *, historical: bool = False) -> bool:  # noqa: PLR0911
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
            words = set(WORD_RE.findall(stripped.lower()))
            return len(words & _BG_MARKERS) >= len(words & _RU_MARKERS)
        if target == "ru":
            words = set(WORD_RE.findall(stripped.lower()))
            return len(words & _RU_MARKERS) >= len(words & _BG_MARKERS)
        return True

    if target == "vi" and not historical:
        stripped = unicodedata.normalize("NFC", stripped)
    words = [m.group(0).lower() for m in WORD_RE.finditer(stripped)]
    if not words:
        return False
    if target == "vi":
        hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS["vi"])
        if historical:
            return hits >= 2 or any(ord(ch) > 0x0100 for ch in stripped if ch.isalpha())
        # U+1EA0 through U+1EF9 are Vietnamese vowels with tone marks.
        letters = [ch for ch in stripped.lower() if ch.isalpha()]
        if not letters or any(not unicodedata.name(ch, "").startswith("LATIN ") for ch in letters):
            return False
        hits += sum(1 for w in words if w in {"xin", "chào", "cảm", "ơn"})
        if sum(1 for w in words if w in _LATIN_LANG_MARKERS["en"]) > hits:
            return False
        return hits >= 2 or any(ch in "ăđơư" or "\u1ea0" <= ch <= "\u1ef9" for ch in letters)
    if target in _LATIN_LANG_MARKERS:
        target_hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS[target])
        en_hits = sum(1 for w in words if w in _LATIN_LANG_MARKERS["en"])
        if target == "en":
            return target_hits >= 1
        return target_hits >= 2 and target_hits >= en_hits
    return False


def check_ifeval_instruction(  # noqa: PLR0911, PLR0912, PLR0914, PLR0915
    response: str, instruction_id: str, kwargs: Mapping[str, object], *, historical: bool = False
) -> bool:
    """Verify one official Google IFEval instruction deterministically."""
    text = response.strip()

    if instruction_id == "punctuation:no_comma":
        return "," not in response

    if instruction_id == "change_case:english_capital":
        return bool(ASCII_WORD_RE.search(text)) and response == response.upper()

    if instruction_id == "change_case:english_lowercase":
        return bool(ASCII_WORD_RE.search(text)) and response == response.lower()

    if instruction_id == "change_case:capital_word_frequency":
        words = [m.group(0) for m in ASCII_WORD_RE.finditer(response)]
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
        return _detect_language_match(response, str(kwargs.get("language", "en")), historical=historical)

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
            count_sentences(response),
            int(str(kwargs.get("num_sentences", 1))),
            str(kwargs.get("relation", "at least")),
        )

    if instruction_id == "length_constraints:number_words":
        words = WORD_RE.findall(response)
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


__all__ = [
    "ASCII_WORD_RE",
    "WORD_RE",
    "check_ifeval_instruction",
    "count_sentences",
]
