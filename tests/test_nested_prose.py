from __future__ import annotations

from collections import Counter

import pytest
import torch

from aro.data.nested_prose import (
    HELDOUT_ENTITIES,
    TRAIN_ENTITIES,
    NestedProseVocab,
    build_balanced_four_clause_suite,
    build_center_embedded_suite,
    build_hop_prose_suite,
    build_identical_multiset_nested_suite,
    build_multi_query_training_batch,
    build_nested_prose_training_batch,
    build_repeated_center_verb_swap_suite,
    build_shared_phrase_reuse_suite,
    build_simple_prose_suite,
)


def test_nested_prose_vocab_and_training_batches() -> None:
    vocab = NestedProseVocab.build()
    assert vocab.size == 66
    assert vocab.pad_id == 0
    assert set(TRAIN_ENTITIES).isdisjoint(set(HELDOUT_ENTITIES))
    sample = ["<bos>", "the", "dog", "chased", "the", "cat", ".", "who", "chased", "the", "cat", "?"]
    assert vocab.decode(vocab.encode(sample)) == sample

    gen = torch.Generator().manual_seed(11)
    xb, yb, mask, oracles = build_nested_prose_training_batch(
        vocab, 25, max_depth=2, max_adjs=2, max_pps=1, gen=gen
    )
    assert xb.shape == yb.shape == mask.shape
    assert int(mask.sum().item()) == 25
    assert len(oracles) == 25
    # Exercise zero-modifier branch (`max_adjs=0, max_pps=0`)
    xb0, _, m0, _ = build_nested_prose_training_batch(
        vocab, 10, max_depth=1, max_adjs=0, max_pps=0, gen=gen
    )
    assert xb0.shape[0] == 10
    assert int(m0.sum().item()) == 10


def test_nested_prose_counterfactual_suites_and_oracle_causality() -> None:
    vocab = NestedProseVocab.build()
    suites = [
        build_simple_prose_suite(vocab, num_pairs=4, held_out_entities=False, num_adjs=1, num_pps=0, num_distractors=0),
        build_simple_prose_suite(vocab, num_pairs=4, held_out_entities=True, num_adjs=4, num_pps=2, num_distractors=1),
        build_identical_multiset_nested_suite(vocab, depth=1, num_pairs=4, held_out_entities=False, same_verb=True),
        build_identical_multiset_nested_suite(
            vocab, depth=3, num_pairs=4, held_out_entities=True, same_verb=False, num_adjs=1, num_distractors=1, num_prefix_distractors=1, prefix_with_that=True
        ),
        build_center_embedded_suite(vocab, depth=2, num_pairs=6, held_out_entities=False),
        build_center_embedded_suite(vocab, depth=4, num_pairs=10, held_out_entities=True, num_adjs=1),
        build_hop_prose_suite(vocab, hops=2, num_pairs=4, held_out_entities=False),
        build_hop_prose_suite(vocab, hops=3, num_pairs=4, held_out_entities=True),
        build_shared_phrase_reuse_suite(vocab, num_pairs=4, held_out_entities=False),
        build_shared_phrase_reuse_suite(vocab, num_pairs=4, held_out_entities=True),
    ]
    for suite in suites:
        for pair in suite:
            assert pair.twin_a.target_id != pair.twin_b.target_id
            for ex in (pair.twin_a, pair.twin_b):
                q_pos = ex.oracle.query_pos
                assert q_pos == len(ex.prompt_ids) - 1
                assert 0 <= ex.oracle.query_ent_pos < q_pos
                assert 0 <= ex.oracle.query_rel_pos < q_pos
                assert 0 <= ex.oracle.query_wh_pos < q_pos
                for triple in ex.oracle.triples:
                    assert 0 <= triple.subj_pos <= triple.end_pos < q_pos
                    assert 0 <= triple.rel_pos <= triple.end_pos < q_pos
                    assert 0 <= triple.obj_pos <= triple.end_pos < q_pos

    # Identical token multiset property on same-verb nested RC twins
    for pair in suites[2]:
        assert Counter(pair.twin_a.prompt_ids) == Counter(pair.twin_b.prompt_ids)


def test_codex_balanced_four_clause_repeated_center_and_multi_query() -> None:
    vocab = NestedProseVocab.build()
    assert len(vocab.entity_ids()) == 24
    assert len(vocab.content_noun_ids()) > 24
    assert len(vocab.pos_struct_groups()) == 6
    assert len(vocab.wh_ids()) == 2

    b4 = build_balanced_four_clause_suite(vocab, num_pairs=8, held_out_entities=True, num_adjs=1, num_pps=1)
    b4_seen = build_balanced_four_clause_suite(vocab, num_pairs=4, held_out_entities=False, num_adjs=0, num_pps=0)
    for pair in (*b4, *b4_seen):
        assert pair.twin_a.target_id != pair.twin_b.target_id
        assert Counter(pair.twin_a.prompt_ids) == Counter(pair.twin_b.prompt_ids)

    for depth in (2, 3):
        rc = build_repeated_center_verb_swap_suite(vocab, depth=depth, num_pairs=6, held_out_entities=True)
        rc_seen = build_repeated_center_verb_swap_suite(vocab, depth=depth, num_pairs=4, held_out_entities=False)
        for pair in (*rc, *rc_seen):
            assert pair.twin_a.target_id != pair.twin_b.target_id
            assert Counter(pair.twin_a.prompt_ids) == Counter(pair.twin_b.prompt_ids)
            q_a = pair.twin_a.prompt_ids[pair.twin_a.oracle.query_wh_pos :]
            q_b = pair.twin_b.prompt_ids[pair.twin_b.oracle.query_wh_pos :]
            assert q_a == q_b

    with pytest.raises(ValueError, match="depth must be >= 2"):
        _ = build_repeated_center_verb_swap_suite(vocab, depth=1)

    gen = torch.Generator().manual_seed(23)
    for phase in ("balanced4", "balanced4_pp", "center_rep", "joint"):
        xb, yb, mask = build_multi_query_training_batch(
            vocab, 12, phase=phase, max_depth=3, max_adjs=1, max_pps=1, include_d2_lvl0=phase == "center_rep", gen=gen
        )
        assert xb.shape == yb.shape == mask.shape
        assert int(mask.sum().item()) >= 6
