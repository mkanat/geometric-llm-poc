"""Tests for certified lexical manifests, BPE verification, and all 6 rendered Deep Reasoning families."""

from __future__ import annotations

from pathlib import Path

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

_TOKENIZER_PATH = Path("/home/mkanat/projects/ai/data/tokenizer.json")


def _load_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TOKENIZER_PATH))


def test_manifests_strictly_disjoint_and_single_bpe_token() -> None:
    tok = _load_tok()
    dev_all = set(DEV_ANIMALS + DEV_PEOPLE + DEV_OBJECTS + DEV_CONTAINERS + DEV_LOCATIONS + DEV_VERBS + DEV_ADJS)
    test_all = set(TEST_ANIMALS + TEST_PEOPLE + TEST_OBJECTS + TEST_CONTAINERS + TEST_LOCATIONS + TEST_VERBS + TEST_ADJS)
    assert dev_all.isdisjoint(STEP23_ALL_SEEN_WORDS)
    assert test_all.isdisjoint(STEP23_ALL_SEEN_WORDS)
    assert dev_all.isdisjoint(test_all)
    assert set(DEV_OBJECTS).isdisjoint(set(DEV_CONTAINERS))
    assert set(TEST_OBJECTS).isdisjoint(set(TEST_CONTAINERS))
    for w in sorted(dev_all | test_all):
        assert single_space_token_id(tok, w) >= 0

    corpus = torch.tensor(tok.encode(" The coin and the coin sat near the hall.").ids, dtype=torch.long)
    freqs = token_frequencies_in_corpus(tok, ("coin", "hall"), corpus)
    assert freqs == {"coin": 2, "hall": 1}


def test_candidate_tokenization_error_branches() -> None:
    tok = _load_tok()
    with pytest.raises(ValueError, match="fragmented"):
        _ = single_space_token_id(tok, "supercalifragilistic")
    with pytest.raises(ValueError, match="Duplicate candidate token IDs"):
        _ = verify_candidate_tokenization(tok, "The item was", ("coin", "coin"))
    # Custom BPE tokenizer where appending `" b"` merges across the prompt boundary `"a"` -> `"a b"`
    bpe_tok = Tokenizer(BPE(vocab={"a": 0, " ": 1, "b": 2, " b": 3, "a b": 4}, merges=[(" ", "b"), ("a", " b")]))
    with pytest.raises(ValueError, match="altered prompt BPE boundary"):
        _ = verify_candidate_tokenization(bpe_tok, "a", ("b",))


def test_all_six_families_render_validate_and_cover_placements() -> None:
    tok = _load_tok()
    story = "Warm wind moved across the hillside slowly. Gentle light shimmered over the silent lawn. Clear clouds floated high above the valley. Soft music drifted gently into the evening. Morning dew sparkled along the open lane. Quiet waves rolled steadily toward the cove."
    s_ids = tok.encode(story).ids
    val_ids = torch.tensor([*s_ids, 0, *s_ids, 0, *s_ids, 0, *s_ids], dtype=torch.long)
    val_docs = extract_val_documents(val_ids, tok, pool_split="test", max_docs=10)

    cfgs = [
        DeepSuiteConfig("atomic", split="id_regression", num_groups=2, difficulty=1, num_paths=2),
        DeepSuiteConfig("atomic", split="template_transfer", num_groups=5, difficulty=1, num_paths=2),
        DeepSuiteConfig("long_retrieval", split="lexical_transfer", num_groups=2, difficulty=1, num_paths=2, target_length=96, distractor_mode="none"),
        DeepSuiteConfig("long_retrieval", split="lexical_transfer", num_groups=2, difficulty=1, num_paths=2, target_length=96, distractor_mode="balanced_candidate_mentions", background_source="tinystories_val", relevant_pos_frac=0.5),
        DeepSuiteConfig("long_retrieval", split="lexical_transfer", num_groups=2, difficulty=1, num_paths=2, target_length=10, background_source="neutral_synthetic"),
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=2, difficulty=1, num_paths=2, variant="mixed_relation"),
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, variant="mixed_relation"),
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, variant="same_relation"),
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, variant="mixed_direction"),
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=2, difficulty=2, num_paths=2, variant="mixed_direction"),
        DeepSuiteConfig("state_updates", split="template_transfer", num_groups=2, difficulty=2, num_paths=2, variant="explicit_reassignment"),
        DeepSuiteConfig("state_updates", split="template_transfer", num_groups=2, difficulty=2, num_paths=2, variant="ownership_transfer"),
        DeepSuiteConfig("state_updates", split="template_transfer", num_groups=2, difficulty=2, num_paths=2, variant="pronoun_transfer"),
        DeepSuiteConfig("state_updates", split="template_transfer", num_groups=2, difficulty=2, num_paths=2, variant="composed_state"),
        DeepSuiteConfig("recursive_syntax", split="structural_extrapolation", num_groups=2, difficulty=0, variant="center_embedded"),
        DeepSuiteConfig("recursive_syntax", split="structural_extrapolation", num_groups=2, difficulty=2, variant="center_embedded"),
        DeepSuiteConfig("recursive_syntax", split="structural_extrapolation", num_groups=2, difficulty=1, variant="pp_control"),
        DeepSuiteConfig("recursive_syntax", split="structural_extrapolation", num_groups=2, difficulty=2, variant="flat_control"),
        DeepSuiteConfig("recursive_syntax", split="structural_extrapolation", num_groups=2, difficulty=2, variant="right_branching"),
        DeepSuiteConfig("distributed_composition", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, target_length=140, background_source="tinystories_val", fact_placement="distributed"),
        DeepSuiteConfig("distributed_composition", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, target_length=140, background_source="tinystories_val", fact_placement="reverse_ordered"),
        DeepSuiteConfig("distributed_composition", split="template_transfer", num_groups=2, difficulty=3, num_paths=2, target_length=140, background_source="tinystories_val", fact_placement="clustered"),
    ]
    for c in cfgs:
        suite = build_deep_reasoning_suite(c, tok, val_docs=val_docs)
        assert len(suite.groups) == c.num_groups
        assert suite.heuristics.first_candidate == pytest.approx(0.5)
        assert suite.heuristics.last_candidate == pytest.approx(0.5)
        assert suite.heuristics.most_frequent_candidate == pytest.approx(0.5)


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
                q_it, ans, foil = ex.world.query.start_entity, ex.world.correct_answer, ex.world.foil_answer
                init_p = next(e.target for e in evs if e.event_kind == "assign" and e.item == q_it)
                scores[0] += _score_shortcut_pred(init_p, ans, foil)
                scores[1] += _score_shortcut_pred(transfers[-2 + (0 if evs[0].item == q_it else 1)].target, ans, foil)
                scores[2] += _score_shortcut_pred([e for e in evs if e.item == q_it][-1].actor, ans, foil)
                ca = sum((e.actor == ans) + (e.target == ans) for e in evs)
                cf = sum((e.actor == foil) + (e.target == foil) for e in evs)
                scores[3] += 1.0 if ca > cf else (0.0 if cf > ca else 0.5)
                n_tot += 1
        assert all(s / float(n_tot) <= 0.55 for s in scores)
