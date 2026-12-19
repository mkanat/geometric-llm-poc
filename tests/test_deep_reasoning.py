"""Tests for certified lexical manifests, BPE verification, and all 6 rendered Deep Reasoning families."""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.deep_reasoning_background import extract_val_documents
from aro.data.deep_reasoning_templates import (
    DEV_ADJS,
    DEV_ANIMALS,
    DEV_CONTAINERS,
    DEV_LOCATIONS,
    DEV_OBJECTS,
    DEV_PEOPLE,
    DEV_VERBS,
    STEP23_ALL_SEEN_WORDS,
    TEST_ADJS,
    TEST_ANIMALS,
    TEST_CONTAINERS,
    TEST_LOCATIONS,
    TEST_OBJECTS,
    TEST_PEOPLE,
    TEST_VERBS,
    single_space_token_id,
    token_frequencies_in_corpus,
    verify_candidate_tokenization,
)

if TYPE_CHECKING:
    from aro.data.deep_reasoning_oracle import RenderedExample

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _load_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TOKENIZER_PATH))


def test_manifests_strictly_disjoint_and_single_bpe_token() -> None:
    tok = _load_tok()
    dev_all = set(
        DEV_ANIMALS
        + DEV_PEOPLE
        + DEV_OBJECTS
        + DEV_CONTAINERS
        + DEV_LOCATIONS
        + DEV_VERBS
        + DEV_ADJS
    )
    test_all = set(
        TEST_ANIMALS
        + TEST_PEOPLE
        + TEST_OBJECTS
        + TEST_CONTAINERS
        + TEST_LOCATIONS
        + TEST_VERBS
        + TEST_ADJS
    )
    assert dev_all.isdisjoint(STEP23_ALL_SEEN_WORDS)
    assert test_all.isdisjoint(STEP23_ALL_SEEN_WORDS)
    assert dev_all.isdisjoint(test_all)
    assert set(DEV_OBJECTS).isdisjoint(set(DEV_CONTAINERS))
    assert set(TEST_OBJECTS).isdisjoint(set(TEST_CONTAINERS))
    for w in sorted(dev_all | test_all):
        assert single_space_token_id(tok, w) >= 0

    corpus = torch.tensor(
        tok.encode(" The coin and the coin sat near the hall.").ids, dtype=torch.long
    )
    freqs = token_frequencies_in_corpus(tok, ("coin", "hall"), corpus)
    assert freqs == {"coin": 2, "hall": 1}


def test_candidate_tokenization_error_branches() -> None:
    tok = _load_tok()
    with pytest.raises(ValueError, match="fragmented"):
        _ = single_space_token_id(tok, "supercalifragilistic")
    with pytest.raises(ValueError, match="Duplicate candidate token IDs"):
        _ = verify_candidate_tokenization(tok, "The item was", ("coin", "coin"))
    # Custom BPE tokenizer where appending `" b"` merges across the prompt boundary `"a"` -> `"a b"`
    bpe_tok = Tokenizer(
        BPE(
            vocab={"a": 0, " ": 1, "b": 2, " b": 3, "a b": 4},
            merges=[(" ", "b"), ("a", " b")],
        )
    )
    with pytest.raises(ValueError, match="altered prompt BPE boundary"):
        _ = verify_candidate_tokenization(bpe_tok, "a", ("b",))


def test_all_six_families_render_validate_and_cover_placements() -> None:
    tok = _load_tok()
    story = "Warm wind moved across the hillside slowly. Gentle light shimmered over the silent lawn. Clear clouds floated high above the valley. Soft music drifted gently into the evening. Morning dew sparkled along the open lane. Quiet waves rolled steadily toward the cove."
    s_ids = tok.encode(story).ids
    val_ids = torch.tensor([*s_ids, 0, *s_ids, 0, *s_ids, 0, *s_ids], dtype=torch.long)
    val_docs = extract_val_documents(
        val_ids, tok, eod_token_id=0, pool_split="test", max_docs=10
    )

    cfgs = [
        DeepSuiteConfig(
            "atomic", split="id_regression", num_groups=2, difficulty=1, num_paths=2
        ),
        DeepSuiteConfig(
            "atomic", split="template_transfer", num_groups=5, difficulty=1, num_paths=2
        ),
        DeepSuiteConfig(
            "long_retrieval",
            split="lexical_transfer",
            num_groups=2,
            difficulty=1,
            num_paths=2,
            target_length=96,
            distractor_mode="none",
        ),
        DeepSuiteConfig(
            "long_retrieval",
            split="lexical_transfer",
            num_groups=2,
            difficulty=1,
            num_paths=2,
            target_length=96,
            distractor_mode="unrelated_narrative",
            background_source="tinystories_val",
            relevant_pos_frac=0.5,
        ),
        DeepSuiteConfig(
            "long_retrieval",
            split="lexical_transfer",
            num_groups=2,
            difficulty=1,
            num_paths=2,
            target_length=10,
            background_source="neutral_synthetic",
        ),
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=2,
            difficulty=1,
            num_paths=2,
            variant="mixed_relation",
        ),
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            variant="mixed_relation",
        ),
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            variant="same_relation",
        ),
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            variant="mixed_direction",
        ),
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            variant="mixed_direction",
        ),
        DeepSuiteConfig(
            "state_updates",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            variant="explicit_reassignment",
        ),
        DeepSuiteConfig(
            "state_updates",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            variant="ownership_transfer",
        ),
        DeepSuiteConfig(
            "state_updates",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            variant="pronoun_transfer",
        ),
        DeepSuiteConfig(
            "state_updates",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            variant="composed_state",
        ),
        DeepSuiteConfig(
            "recursive_syntax",
            split="structural_extrapolation",
            num_groups=2,
            difficulty=0,
            variant="center_embedded",
        ),
        DeepSuiteConfig(
            "recursive_syntax",
            split="structural_extrapolation",
            num_groups=2,
            difficulty=2,
            variant="center_embedded",
        ),
        DeepSuiteConfig(
            "recursive_syntax",
            split="structural_extrapolation",
            num_groups=2,
            difficulty=1,
            variant="pp_control",
        ),
        DeepSuiteConfig(
            "recursive_syntax",
            split="structural_extrapolation",
            num_groups=2,
            difficulty=2,
            variant="flat_control",
        ),
        DeepSuiteConfig(
            "recursive_syntax",
            split="structural_extrapolation",
            num_groups=2,
            difficulty=2,
            variant="right_branching",
        ),
        DeepSuiteConfig(
            "distributed_composition",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            target_length=140,
            background_source="tinystories_val",
            fact_placement="distributed",
        ),
        DeepSuiteConfig(
            "distributed_composition",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            target_length=140,
            background_source="tinystories_val",
            fact_placement="reverse_ordered",
        ),
        DeepSuiteConfig(
            "distributed_composition",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            num_paths=2,
            target_length=140,
            background_source="tinystories_val",
            fact_placement="clustered",
        ),
    ]
    for c in cfgs:
        suite = build_deep_reasoning_suite(c, tok, val_docs=val_docs)
        assert len(suite.groups) == c.num_groups
        assert suite.heuristics.first_candidate == pytest.approx(0.5)
        assert suite.heuristics.last_candidate == pytest.approx(0.5)
        assert suite.heuristics.most_frequent_candidate == pytest.approx(0.5)


def test_distractor_modes_change_prompt_and_suite_name() -> None:
    tok = _load_tok()
    base = DeepSuiteConfig(
        "long_retrieval",
        split="lexical_transfer",
        num_groups=2,
        difficulty=1,
        num_paths=2,
        target_length=96,
    )
    bare = build_deep_reasoning_suite(replace(base, distractor_mode="none"), tok)
    narr = build_deep_reasoning_suite(
        replace(base, distractor_mode="unrelated_narrative"), tok
    )
    assert bare.suite_name.endswith("_none")
    assert narr.suite_name.endswith("_unrelated_narrative")
    for g_bare, g_narr in zip(bare.groups, narr.groups, strict=True):
        for ex_bare, ex_narr in zip(g_bare.examples, g_narr.examples, strict=True):
            assert ex_bare.background is None
            assert ex_narr.background is not None
            assert ex_narr.background.text
            for sent in ex_narr.background.text.split(". "):
                assert sent.rstrip(".") in ex_narr.prompt
            assert ex_narr.total_tokens > ex_bare.total_tokens
            # The bare facts and question appear verbatim inside the narrative prompt.
            facts = ex_bare.prompt.removesuffix(ex_bare.question_text).strip()
            for fact in facts.split(". "):
                assert fact.rstrip(".") in ex_narr.prompt


def test_fact_placement_without_room_for_background_raises() -> None:
    tok = _load_tok()
    base = DeepSuiteConfig(
        "distributed_composition",
        split="template_transfer",
        num_groups=1,
        difficulty=3,
        num_paths=2,
        fact_placement="distributed",
    )
    with pytest.raises(ValueError, match="background sentences"):
        _ = build_deep_reasoning_suite(replace(base, target_length=10), tok)
    with pytest.raises(ValueError, match="needs background"):
        _ = build_deep_reasoning_suite(replace(base, distractor_mode="none"), tok)
    ok = build_deep_reasoning_suite(replace(base, target_length=200), tok)
    assert ok.suite_name.endswith("_unrelated_narrative_distributed")
    ex = ok.groups[0].examples[0]
    # Distributed placement puts background between every pair of consecutive fact clauses.
    spans = sorted((*ex.supporting_token_spans, *ex.distractor_token_spans))
    assert all(a[1] < b[0] for a, b in itertools.pairwise(spans))


def _score_shortcut_pred(pred: str, ans: str, foil: str) -> float:
    return 1.0 if pred == ans else (0.0 if pred == foil else 0.5)


def test_balanced_transfer_shortcuts_under_55_pct() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    for n_upd in (2, 4):
        suite = build_deep_reasoning_suite(
            DeepSuiteConfig(
                "state_updates",
                split="template_transfer",
                pool_split="dev",
                num_groups=64,
                difficulty=n_upd,
                num_paths=2,
                seed=700 + n_upd,
                variant="balanced_transfer",
            ),
            tok,
        )
        scores = [0.0, 0.0, 0.0, 0.0]
        n_tot = 0
        for g in suite.groups:
            for ex in g.examples:
                evs = ex.world.ordered_events
                transfers = [e for e in evs if e.event_kind == "transfer"]
                assert all(e.actor != e.target for e in transfers)
                q_it, ans, foil = (
                    ex.world.query.start_entity,
                    ex.world.correct_answer,
                    ex.world.foil_answer,
                )
                init_p = next(
                    e.target for e in evs if e.event_kind == "assign" and e.item == q_it
                )
                scores[0] += _score_shortcut_pred(init_p, ans, foil)
                scores[1] += _score_shortcut_pred(
                    transfers[-2 + (0 if evs[0].item == q_it else 1)].target, ans, foil
                )
                scores[2] += _score_shortcut_pred(
                    [e for e in evs if e.item == q_it][-1].actor, ans, foil
                )
                ca = sum((e.actor == ans) + (e.target == ans) for e in evs)
                cf = sum((e.actor == foil) + (e.target == foil) for e in evs)
                scores[3] += 1.0 if ca > cf else (0.0 if cf > ca else 0.5)
                n_tot += 1
        assert all(s / float(n_tot) <= 0.55 for s in scores)


def _score_v2_shortcuts(ex: RenderedExample) -> tuple[float, ...]:
    evs = ex.world.ordered_events
    transfers = [e for e in evs if e.event_kind == "transfer"]
    assert all(e.actor != e.target for e in transfers)
    q_it, ans, foil = (
        ex.world.query.start_entity,
        ex.world.correct_answer,
        ex.world.foil_answer,
    )
    init_p = next(e.target for e in evs if e.event_kind == "assign" and e.item == q_it)
    last_t = transfers[-1]
    elim = (
        last_t.target
        if last_t.item == q_it
        else (foil if last_t.target == ans else (ans if last_t.target == foil else ""))
    )
    ca = sum((e.actor == ans) + (e.target == ans) for e in evs)
    cf = sum((e.actor == foil) + (e.target == foil) for e in evs)
    return (
        _score_shortcut_pred(init_p, ans, foil),
        _score_shortcut_pred(last_t.target, ans, foil),
        _score_shortcut_pred(elim, ans, foil),
        _score_shortcut_pred([e for e in evs if e.item == q_it][-1].actor, ans, foil),
        1.0 if ca > cf else (0.0 if cf > ca else 0.5),
        _score_shortcut_pred(transfers[-2].target, ans, foil),
    )


def test_balanced_transfer_v2_blocks_final_transfer_elimination() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    for n_upd in (3, 5):
        suite = build_deep_reasoning_suite(
            DeepSuiteConfig(
                "state_updates",
                split="template_transfer",
                pool_split="dev",
                num_groups=64,
                difficulty=n_upd,
                num_paths=3,
                seed=720 + n_upd,
                variant="balanced_transfer_v2",
            ),
            tok,
        )
        scores = [0.0] * 6
        n_tot = 0
        for g in suite.groups:
            t0 = [
                e
                for e in g.examples[0].world.ordered_events
                if e.event_kind == "transfer"
            ][-1]
            t2 = [
                e
                for e in g.examples[2].world.ordered_events
                if e.event_kind == "transfer"
            ][-1]
            assert (t0.actor, t0.item, t0.target) == (t2.actor, t2.item, t2.target)
            for ex in g.examples:
                for i, v in enumerate(_score_v2_shortcuts(ex)):
                    scores[i] += v
                n_tot += 1
        assert all(s / float(n_tot) <= 0.55 for s in scores), [
            s / float(n_tot) for s in scores
        ]


def test_order_overwrite_v3_blocks_unordered_shortcuts() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    for n_upd in (4, 6):
        suite = build_deep_reasoning_suite(
            DeepSuiteConfig(
                "state_updates",
                split="template_transfer",
                pool_split="dev",
                num_groups=64,
                difficulty=n_upd,
                num_paths=3,
                seed=740 + n_upd,
                variant="order_overwrite",
            ),
            tok,
        )
        unordered_hits = 0.0
        n_tot = 0
        for g in suite.groups:
            # Twins must share the EXACT SAME unordered sentence multiset and identical final distractor
            s0 = [
                s.strip()
                for s in g.examples[0].prompt.split("In the end")[0].split(".")
                if s.strip()
            ]
            s2 = [
                s.strip()
                for s in g.examples[2].prompt.split("In the end")[0].split(".")
                if s.strip()
            ]
            assert sorted(s0) == sorted(s2)
            assert s0[-2:] == s2[-2:]
            for ex in g.examples:
                assert len(ex.world.candidate_answers) == 5
                q_it, ans, foil = (
                    ex.world.query.start_entity,
                    ex.world.correct_answer,
                    ex.world.foil_answer,
                )
                sa = int(f"The {q_it} was given to {ans}." in ex.prompt)
                sf = int(f"The {q_it} was given to {foil}." in ex.prompt)
                unordered_hits += 1.0 if sa > sf else (0.0 if sf > sa else 0.5)
                n_tot += 1
        assert unordered_hits / float(n_tot) == pytest.approx(0.5)
