from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
import torch

from aro.cli import load_lm_checkpoint
from aro.data.relational_curriculum import (
    ATTRIBUTES,
    ENTITIES,
    RelationalVocab,
    build_binding_training_batch,
    build_counterfactual_binding_suite,
    build_counterfactual_inverse_suite,
    build_counterfactual_transitivity_suite,
    build_counterfactual_update_suite,
)
from aro.geometry import random_orthogonal
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.witness import (
    GeometricWitnessConfig,
    GeometricWitnessLayer,
    WitnessAugmentedAROLM,
    WitnessLMConfig,
)

if TYPE_CHECKING:
    from pathlib import Path

    from aro.data.relational_curriculum import CounterfactualPair


def _pure_witness_lm_cfg(vocab_size: int = 32, *, dim: int = 6) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=dim,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        midpoint_refinement=False,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=6,
        witness_window=3,
    )


def _witness_layer(tiebreak: float = 0.04) -> GeometricWitnessLayer:
    return GeometricWitnessLayer(
        GeometricWitnessConfig(
            num_channels=8,
            n_heads=2,
            match_channels=6,
            local_window=3,
            recency_tiebreak=tiebreak,
        )
    ).double()


@pytest.mark.parametrize(
    ("tiebreak", "followup", "explicit_src"),
    [(0.04, False, False), (0.0, True, True)],
)
def test_witness_layer_sim_equivariance(
    *, tiebreak: float, followup: bool, explicit_src: bool
) -> None:
    """Exact Sim(8) equivariance T(f(X)) = f(T(X)), with match confidence invariant."""
    seed_all(23)
    dim = 8
    layer = _witness_layer(tiebreak)
    x = torch.randn((2, 7, 8, dim), dtype=torch.float64)
    src = torch.randn_like(x) if explicit_src else None
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    out, conf = layer.forward_with_match(
        x,
        vocab_centroid=mu,
        vocab_scale=scale,
        witness_source=src,
        is_followup_hop=followup,
    )

    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 1, dim), dtype=torch.float64) * 40.0
    out_t, conf_t = layer.forward_with_match(
        (x * 13.0) @ rot.T + shift,
        vocab_centroid=(mu * 13.0) @ rot.T + shift.squeeze(0).squeeze(0),
        vocab_scale=scale * 13.0,
        witness_source=None if src is None else (src * 13.0) @ rot.T + shift,
        is_followup_hop=followup,
    )
    torch.testing.assert_close(
        out_t, (out * 13.0) @ rot.T + shift, rtol=0.0, atol=1e-12
    )
    torch.testing.assert_close(conf_t, conf, rtol=0.0, atol=1e-12)


def test_witness_layer_entry_points_agree_and_diagnostics_are_distributions() -> None:
    seed_all(24)
    layer = _witness_layer()
    x = torch.randn((2, 7, 8, 8), dtype=torch.float64)
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    out = layer.forward(x, vocab_centroid=mu, vocab_scale=scale)
    out_m, conf = layer.forward_with_match(x, vocab_centroid=mu, vocab_scale=scale)
    out_d, diag = layer.forward_with_diagnostics(
        x, vocab_centroid=mu, vocab_scale=scale
    )
    out_md, conf_md, _ = layer.forward_with_match_and_diagnostics(
        x, vocab_centroid=mu, vocab_scale=scale
    )
    for other in (out_m, out_d, out_md):
        assert torch.equal(out, other)
    assert torch.equal(conf, conf_md)

    # The output gate is a convex combination over its candidates.
    gate = diag.gate_weights
    assert float(gate.min().item()) >= 0.0
    torch.testing.assert_close(
        gate.sum(dim=-1), torch.ones_like(gate[(..., 0)]), rtol=0.0, atol=1e-12
    )
    # Forward witness attention is a causal distribution over positions.
    alpha = diag.fwd_alpha
    future = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(alpha[(..., future)]) == 0
    torch.testing.assert_close(
        alpha.sum(dim=-1), torch.ones_like(alpha[(..., 0)]), rtol=0.0, atol=1e-12
    )


def test_witness_layer_causality() -> None:
    """Modifying tokens t >= 4 cannot affect positions < 4."""
    seed_all(25)
    layer = _witness_layer()
    x = torch.randn((2, 7, 8, 8), dtype=torch.float64)
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    base = layer.forward(x, vocab_centroid=mu, vocab_scale=scale)
    x_fut = x.clone()
    x_fut[:, 4:, :, :] += 100.0
    fut = layer.forward(x_fut, vocab_centroid=mu, vocab_scale=scale)
    assert torch.equal(fut[:, :4], base[:, :4])


def test_witness_augmented_model_sim_invariance_multihop_and_causality() -> None:
    seed_all(31)
    dim = 8
    model = WitnessAugmentedAROLM(
        WitnessLMConfig(
            vocab_size=24,
            num_channels=8,
            spatial_dim=dim,
            n_hops=2,
            n_heads=2,
            match_channels=6,
            local_window=3,
        )
    ).double()
    ids = torch.tensor([[1, 4, 9, 2, 11, 5, 7]], dtype=torch.long)

    probs_default = model.forward_pure_probs(ids)
    probs_3hop = model.forward_pure_probs(ids, n_hops=3)
    for probs in (probs_default, probs_3hop):
        assert float(probs.min().item()) >= 0.0
        torch.testing.assert_close(
            probs.sum(dim=-1),
            torch.ones((1, 7), dtype=torch.float64),
            rtol=0.0,
            atol=1e-14,
        )
    assert not torch.equal(probs_default, probs_3hop)

    # Exact Sim(8) invariance (including the 3-hop override)
    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, dim), dtype=torch.float64) * 50.0
    emb_t = (model.token_emb * 23.0) @ rot.T + shift
    probs_t = model.forward_pure_probs(ids, emb_override=emb_t, n_hops=3)
    torch.testing.assert_close(probs_t, probs_3hop, rtol=0.0, atol=1e-12)

    # Strict causality on prefix [0..4]
    ids_fut = ids.clone()
    ids_fut[(0, 5)] = 19
    ids_fut[(0, 6)] = 20
    probs_fut = model.forward_pure_probs(ids_fut)
    torch.testing.assert_close(
        probs_fut[:, :5], probs_default[:, :5], rtol=0.0, atol=1e-14
    )


@pytest.fixture(scope="module")
def witness_lm() -> AROLanguageModel:
    seed_all(41)
    return AROLanguageModel(_pure_witness_lm_cfg(32, dim=6)).double().eval()


def test_aro_lm_with_witness_branch_sim_invariance(
    witness_lm: AROLanguageModel,
) -> None:
    model = witness_lm
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)
    probs = model.forward_pure_probs(ids)
    ws = model.forward_with_workspace(ids, include_log_probs=False)
    torch.testing.assert_close(ws.probs, probs, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones((1, 6), dtype=torch.float64), rtol=0.0, atol=1e-13
    )

    seed_all(42)
    rot = random_orthogonal(6, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 6), dtype=torch.float64) * 35.0
    emb_t = (model.token_emb * 19.0) @ rot.T + shift
    torch.testing.assert_close(
        model.forward_pure_probs(ids, emb_override=emb_t), probs, rtol=0.0, atol=1e-11
    )


def test_aro_lm_with_witness_branch_causality(witness_lm: AROLanguageModel) -> None:
    """Both mutating future tokens and appending a suffix leave earlier positions unchanged."""
    model = witness_lm
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)
    probs = model.forward_pure_probs(ids)
    ids_fut = ids.clone()
    ids_fut[(0, 4)] = 22
    ids_fut[(0, 5)] = 23
    torch.testing.assert_close(
        model.forward_pure_probs(ids_fut)[:, :4], probs[:, :4], rtol=0.0, atol=1e-14
    )
    ids_ext = torch.cat(
        [ids, torch.tensor([[3, 8, 11, 15, 20]], dtype=torch.long)], dim=1
    )
    torch.testing.assert_close(
        model.forward_pure_probs(ids_ext)[:, : ids.shape[1]],
        probs,
        rtol=0.0,
        atol=1e-14,
    )


def test_aro_lm_witness_checkpoint_roundtrip(tmp_path: Path) -> None:
    seed_all(43)
    cfg = _pure_witness_lm_cfg(32, dim=6)
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    ckpt = tmp_path / "witness_aro.pt"
    torch.save(
        {
            "model_kind": "aro",
            "model_cfg": asdict(cfg),
            "state_dict": model.state_dict(),
        },
        ckpt,
    )
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg == cfg
    with torch.no_grad():
        assert torch.equal(
            loaded.forward_pure_probs(ids), model.forward_pure_probs(ids)
        )


# ---------------------------------------------------------------------------
# Relational curriculum: every generated answer must be the one the prompt's facts entail.
# ---------------------------------------------------------------------------


def _facts(toks: list[str]) -> list[tuple[str, str, str]]:
    """Parse the `subj rel obj .` fact triples of a decoded prompt, in order."""
    return [
        (toks[i], toks[i + 1], toks[i + 2])
        for i in range(len(toks) - 3)
        if toks[i + 3] == "."
    ]


_INVERSE = {
    "north": "south",
    "south": "north",
    "bigger": "smaller",
    "smaller": "bigger",
    "partner": "partner",
}


def _successors(facts: list[tuple[str, str, str]], subj: str, rel: str) -> list[str]:
    fwd = [o for s, r, o in facts if s == subj and r == rel]
    inv = [s for s, r, o in facts if o == subj and r == _INVERSE[rel]]
    return fwd + inv


def _solve(toks: list[str]) -> str:
    """Independent symbolic solver for a prompt ending in `subj rel ?`."""
    subj, rel, q_mark = toks[-3:]
    assert q_mark == "?"
    facts = _facts(toks)
    if rel == "has":
        return [o for s, r, o in facts if s == subj and r == "has"][-1]
    (cur,) = _successors(facts, subj, rel)
    if rel in {"bigger", "smaller"}:
        while nxt := _successors(facts, cur, rel):
            (cur,) = nxt
    return cur


@pytest.mark.parametrize(
    ("filler_len", "randomize", "inverse", "transitivity"),
    [(0, False, False, False), (4, True, True, True)],
)
def test_binding_training_batch_targets_are_entailed_by_prompt(
    *, filler_len: int, randomize: bool, inverse: bool, transitivity: bool
) -> None:
    vocab = RelationalVocab.build()
    batch = 16
    xb, yb, mask = build_binding_training_batch(
        vocab,
        batch,
        filler_len=filler_len,
        randomize_filler=randomize,
        include_inverse_anchors=inverse,
        include_transitivity=transitivity,
        gen=torch.Generator().manual_seed(7),
    )
    assert xb.shape == yb.shape == mask.shape
    # Exactly one scored answer per row; targets are next-token shifted inputs.
    assert torch.equal(mask.sum(dim=1), torch.ones(batch, dtype=torch.long))
    pad = vocab.pad_id
    real_next = xb[:, 1:] != pad
    assert torch.equal(yb[:, :-1][real_next], xb[:, 1:][real_next])
    held_out = set(ENTITIES[8:])
    relations_seen: set[str] = set()
    partner_directions: set[str] = set()
    for row in range(batch):
        pos = int(mask[row].nonzero().item())
        prompt = vocab.decode([int(v) for v in xb[row, : pos + 1]])
        answer = vocab.decode([int(yb[(row, pos)].item())])[0]
        assert answer == _solve(prompt), prompt
        assert not held_out & set(prompt), (
            "training batches must only use training entities"
        )
        rel = prompt[-2]
        relations_seen.add(rel)
        if rel == "partner":
            q_ent = prompt[-3]
            partner_directions.add("fwd" if q_ent == prompt[1] else "rev")
    assert ({"north", "south", "partner"} <= relations_seen) is inverse
    assert (partner_directions == {"fwd", "rev"}) is inverse
    assert ({"bigger", "smaller"} <= relations_seen) is transitivity


@pytest.mark.parametrize("batch", [8, 16])
def test_binding_inverse_anchors_query_both_directions_in_small_batches(
    batch: int,
) -> None:
    vocab = RelationalVocab.build()
    xb, _, mask = build_binding_training_batch(
        vocab,
        batch,
        filler_len=0,
        randomize_filler=False,
        include_inverse_anchors=True,
        include_transitivity=False,
        gen=torch.Generator().manual_seed(3),
    )
    anchors: set[tuple[str, str]] = set()
    for row in range(batch):
        pos = int(mask[row].nonzero().item())
        prompt = vocab.decode([int(v) for v in xb[row, : pos + 1]])
        rel = prompt[-2]
        if rel in {"north", "south", "partner"}:
            # Forward queries ask about the subject of the first fact.
            anchors.add((rel, "fwd" if prompt[-3] == prompt[1] else "rev"))
    assert {d for _, d in anchors} == {"fwd", "rev"}
    if batch >= 16:
        assert anchors == {
            ("north", "fwd"),
            ("south", "rev"),
            ("partner", "fwd"),
            ("partner", "rev"),
        }


def _check_suite(
    vocab: RelationalVocab,
    pairs: list[CounterfactualPair],
    *,
    n: int,
    entity_pool: tuple[str, ...],
) -> None:
    assert len(pairs) == n
    allowed_entities = set(entity_pool)
    for pair in pairs:
        for prompt, target, foil in (
            (pair.prompt_a, pair.target_a, pair.foil_a),
            (pair.prompt_b, pair.target_b, pair.foil_b),
        ):
            toks = vocab.decode(prompt)
            assert vocab.decode([target])[0] == _solve(toks), toks
            assert target != foil
            assert {target, foil} <= set(pair.candidate_ids)
            assert {t for t in toks if t in ENTITIES} <= allowed_entities
        # The counterfactual twin flips the answer.
        assert pair.target_a != pair.target_b


def test_counterfactual_suites_answers_flip_and_respect_entity_splits() -> None:
    vocab = RelationalVocab.build()
    train, held = ENTITIES[:8], ENTITIES[8:]
    _check_suite(
        vocab,
        build_counterfactual_binding_suite(
            vocab,
            num_pairs=4,
            num_entities=2,
            filler_len=0,
            held_out_entities=False,
            seed=1,
        ),
        n=4,
        entity_pool=train,
    )
    _check_suite(
        vocab,
        build_counterfactual_binding_suite(
            vocab,
            num_pairs=4,
            num_entities=4,
            filler_len=6,
            held_out_entities=True,
            seed=2,
        ),
        n=4,
        entity_pool=held,
    )
    for symmetric, held_out in ((False, True), (True, False)):
        _check_suite(
            vocab,
            build_counterfactual_inverse_suite(
                vocab,
                num_pairs=4,
                filler_len=2,
                symmetric=symmetric,
                held_out_entities=held_out,
                seed=3,
            ),
            n=4,
            entity_pool=held if held_out else train,
        )
    for reverse in (False, True):
        _check_suite(
            vocab,
            build_counterfactual_transitivity_suite(
                vocab, num_pairs=4, filler_len=2, reverse_query=reverse, seed=5
            ),
            n=4,
            entity_pool=held,
        )
    update = build_counterfactual_update_suite(vocab, num_pairs=4, filler_len=4, seed=7)
    _check_suite(vocab, update, n=4, entity_pool=held)
    # Update twins only reorder the same facts, so the foil is always the overwritten attribute.
    attr_ids = {vocab.tok_to_id[a] for a in ATTRIBUTES}
    assert all(
        {p.target_a, p.foil_a} <= attr_ids and p.target_a == p.foil_b for p in update
    )


def test_counterfactual_suites_are_deterministic_per_seed() -> None:
    vocab = RelationalVocab.build()
    assert build_counterfactual_update_suite(
        vocab, num_pairs=3, seed=9
    ) == build_counterfactual_update_suite(vocab, num_pairs=3, seed=9)
    assert build_counterfactual_update_suite(
        vocab, num_pairs=3, seed=9
    ) != build_counterfactual_update_suite(vocab, num_pairs=3, seed=10)


def test_relational_vocab_roundtrip() -> None:
    vocab = RelationalVocab.build()
    assert len(set(vocab.tokens)) == vocab.size
    assert vocab.decode(vocab.encode(list(vocab.tokens))) == list(vocab.tokens)
