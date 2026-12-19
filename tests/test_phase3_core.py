"""Tests for Phase 3 corpus/tokenizer hygiene, qualification gates, and strided training."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from aro.data.phase3_corpus import (
    Phase3RawDoc,
    byte_level_unicode_to_byte,
    cluster_near_duplicates,
    collect_exact_utf8_byte_prefix,
    decode_token_ids_to_bytes,
    load_phase3_tokenizer,
    normalized_content_sha256,
    require_eod_token_id,
    token_id_byte_table,
    token_utf8_byte_lengths,
    train_phase3_byte_bpe,
    verify_byte_roundtrip_cases,
    word_5shingles,
)
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    backward_loss,
    build_adamw,
    configure_highest_precision,
    seed_all,
)
from aro.qualify import (
    ParityExecutionPair,
    measure_sim_invariance_breakdown,
    verify_training_parity,
)
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.train_lm import (
    FINEWEB_BLOCK_ZERO,
    BlockManifest,
    CudaGraphStepRunner,
    StridedBlockReader,
    eager_accum_step,
    make_lm_loss_fn,
    next_strided_packed_batch,
)
from tests.invariant_checks import measure_causal_leakage

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from aro.train.train_lm import StridedBlock


def test_exact_utf8_byte_prefix_never_splits_characters() -> None:
    with pytest.raises(ValueError, match="positive"):
        _ = collect_exact_utf8_byte_prefix(["a"], 0)
    sel, used = collect_exact_utf8_byte_prefix(["", "ab\U0001f680", "more"], 4)
    assert sel == ["ab"]
    assert used == 2
    assert collect_exact_utf8_byte_prefix(["abcd", "efgh"], 4) == (["abcd"], 4)
    assert collect_exact_utf8_byte_prefix(["\U0001f680"], 2) == ([], 0)


def test_phase3_tokenizer_byte_exact_roundtrip_and_literal_eod(tmp_path: Path) -> None:
    """Verify byte-exact decoding, literal EOD text handling, and per-token UTF-8 byte counts."""
    with pytest.raises(ValueError, match="zero bytes"):
        _ = train_phase3_byte_bpe(["", ""], tmp_path / "empty.json", vocab_size=300)

    docs = [
        "  Leading spaces and trailing newline.\n",
        "Photosynthesis converts sunlight and water into glucose and oxygen.",
        "Caf\u00e9 na\u00efve \u03b1+\u03b2 \U0001f680 literal <|endoftext|> marker inside text.",
    ] * 10
    tok_path = tmp_path / "p3_bpe.json"
    rep, byte_lens = train_phase3_byte_bpe(
        docs,
        tok_path,
        vocab_size=320,
        max_utf8_bytes=4096,
        extra_roundtrip_texts=["  <|endoftext|>  "],
    )
    assert rep.missing_byte_symbols == 0
    assert rep.roundtrip_failures == ()
    assert rep.partial_multibyte_verified is True
    assert rep.eod_token_id == 0
    assert byte_lens[0] == 0
    assert sorted(byte_level_unicode_to_byte().values()) == list(range(256))

    tok = load_phase3_tokenizer(tok_path)
    btab = token_id_byte_table(tok)
    assert token_utf8_byte_lengths(tok) == byte_lens
    sample = "  literal <|endoftext|> \U0001f680  "
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert 0 not in ids
    assert decode_token_ids_to_bytes(ids, btab) == sample.encode("utf-8")
    assert sum(byte_lens[i] for i in ids) == len(sample.encode("utf-8"))
    assert (
        verify_byte_roundtrip_cases(
            tok, [sample], eod_id=0, byte_table=btab, byte_lengths=byte_lens
        )
        == ()
    )
    # Wrong per-token byte lengths are reported as a round-trip failure.
    assert (
        len(
            verify_byte_roundtrip_cases(
                tok,
                ["abc"],
                eod_id=0,
                byte_table=btab,
                byte_lengths=[0] * len(byte_lens),
            )
        )
        == 1
    )
    no_eod = Tokenizer(models.BPE())
    no_eod.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    no_eod.train_from_iterator(
        ["hello"],
        trainer=trainers.BpeTrainer(
            vocab_size=260, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    assert len(token_id_byte_table(no_eod)) == no_eod.get_vocab_size()
    with pytest.raises(ValueError, match="endoftext"):
        _ = require_eod_token_id(no_eod)


def test_phase3_near_duplicate_clustering() -> None:
    """Test exact + MinHash LSH Jaccard near-duplicate clustering."""
    assert word_5shingles("too short") == frozenset()
    with pytest.raises(ValueError, match="divisible"):
        _ = cluster_near_duplicates([], num_perm=10, num_bands=3)

    base = "The quick brown fox jumps over the lazy dog near the quiet river bank every morning."
    near = "The quick brown fox jumps over the lazy dog near the quiet river bank every evening."
    other = "Quantum mechanics describes wave functions and operators in complex Hilbert spaces."
    raw_docs = [
        Phase3RawDoc(
            "d0", "s0", "https://a.example/0", base, normalized_content_sha256(base)
        ),
        Phase3RawDoc(
            "d1", "s0", "", "diff same src", normalized_content_sha256("diff same src")
        ),
        Phase3RawDoc(
            "d2",
            "s2",
            "https://a.example/0",
            "diff same url",
            normalized_content_sha256("diff same url"),
        ),
        Phase3RawDoc(
            "d3",
            "s3",
            "https://a.example/3",
            "  " + base.upper(),
            normalized_content_sha256(base),
        ),
        Phase3RawDoc(
            "d4", "s4", "https://a.example/4", near, normalized_content_sha256(near)
        ),
        Phase3RawDoc(
            "d5", "s5", "https://a.example/5", other, normalized_content_sha256(other)
        ),
        Phase3RawDoc("d6", "", "", "tiny", normalized_content_sha256("tiny")),
        # Duplicate of d0 on source, URL and content at once: still one exact merge.
        Phase3RawDoc(
            "d7", "s0", "https://a.example/0", base, normalized_content_sha256(base)
        ),
    ]
    crep = cluster_near_duplicates(
        raw_docs, jaccard_threshold=0.75, num_perm=64, num_bands=16
    )
    assert crep.exact_merges == 4
    assert crep.cluster_ids[7] == crep.cluster_ids[0]
    assert crep.verified_jaccard_merges == 1
    assert len(set(crep.cluster_ids[:5])) == 1
    assert crep.cluster_ids[5] != crep.cluster_ids[0]


def _near_dup_docs() -> list[Phase3RawDoc]:
    base = [f"w{i}" for i in range(1000)]
    docs: list[Phase3RawDoc] = []
    for d_idx in range(100):
        words = list(base)
        words[10 * d_idx] = f"edit{d_idx}"
        text = " ".join(words)
        docs.append(
            Phase3RawDoc(
                f"near{d_idx}",
                f"src{d_idx}",
                f"https://n.example/{d_idx}",
                text,
                normalized_content_sha256(text),
            )
        )
    for d_idx in range(3):
        text = " ".join(f"other{d_idx}_{i}" for i in range(200))
        docs.append(
            Phase3RawDoc(
                f"other{d_idx}",
                f"osrc{d_idx}",
                f"https://o.example/{d_idx}",
                text,
                normalized_content_sha256(text),
            )
        )
    return docs


def test_near_duplicate_clustering_is_transitive_beyond_large_buckets() -> None:
    """100 docs with pairwise Jaccard ~0.98 form 1 cluster; distinct docs stay separate."""
    docs = _near_dup_docs()
    rep = cluster_near_duplicates(docs, jaccard_threshold=0.8)
    assert rep.exact_merges == 0
    assert len(set(rep.cluster_ids[:100])) == 1
    assert rep.verified_jaccard_merges == 99
    assert len(set(rep.cluster_ids[100:])) == 3
    assert rep.cluster_ids[0] not in rep.cluster_ids[100:]
    assert rep.num_clusters == 4
    assert cluster_near_duplicates(docs, jaccard_threshold=0.8) == rep

    # Cluster membership does not depend on input order.
    rev = cluster_near_duplicates(docs[::-1], jaccard_threshold=0.8)
    assert rev.num_clusters == 4
    assert len(set(rev.cluster_ids[3:])) == 1

    # Every merge is still gated by the verified Jaccard threshold (pairwise ~0.98 < 0.99).
    strict = cluster_near_duplicates(docs, jaccard_threshold=0.99)
    assert strict.num_clusters == len(docs)
    assert strict.verified_jaccard_merges == 0


def test_anchor_only_witness_matches_static_session() -> None:
    """Test anchor-only witness mask agreement (eager vs static session)."""
    seed_all(2)
    cfg = AROLMConfig.from_dict(
        {
            "vocab_size": 24,
            "max_seq_len": 32,
            "num_channels": 8,
            "spatial_dim": 4,
            "n_layers": 1,
            "n_heads": 2,
            "scalar_dim": 0,
            "use_witness": True,
            "witness_heads": 2,
            "witness_match_channels": 4,
            "witness_window": 8,
            "witness_anchor_only_window": True,
        },
    )
    model = AROLanguageModel(cfg)
    assert model.witness_layer is not None
    anc_w, rel_w, q_ent_w, q_rel_w = model.witness_layer.bank_weights()
    assert anc_w.shape == (2, 8)
    assert float(anc_w[:, 4:].sum().item()) > 0.0
    assert float(rel_w[:, 5:].abs().max().item()) < 1e-12
    assert float(q_ent_w[:, 5:].abs().max().item()) < 1e-12
    assert float(q_rel_w[:, 5:].abs().max().item()) < 1e-12

    ids = torch.randint(0, 24, (2, 12))
    _ = model.eval()
    sess = StaticInferenceSession(model)
    with torch.no_grad():
        p_eager = model.forward_pure_probs(ids)
        p_static = torch.exp(sess.forward_tail_log_probs(ids, n_tail=12))
        assert float((p_eager - p_static).abs().max().item()) < 1e-5


def test_recursive_2x2_ctx_center_and_rms_flags() -> None:
    """Verify 2x2 recursive_ctx_center x recursive_ctx_rms legacy parity and distinct off-diagonals."""
    base_d: dict[str, object] = {
        "vocab_size": 24,
        "max_seq_len": 16,
        "num_channels": 8,
        "spatial_dim": 4,
        "n_layers": 1,
        "n_heads": 2,
        "scalar_dim": 0,
        "use_witness": False,
        "use_recursive_mediator": True,
        "recursive_channels": 4,
        "recursive_rounds": 1,
        "recursive_hops": 1,
        "recursive_struct_heads": 2,
        "recursive_use_contextual_struct": True,
    }
    x_seq = torch.randint(0, 24, (1, 8))
    opt = RecursiveRunOptions(n_rounds=1, n_hops=1)

    def _run(extra: dict[str, object]) -> torch.Tensor:
        seed_all(7)
        m = AROLanguageModel(AROLMConfig.from_dict({**base_d, **extra}))
        with torch.no_grad():
            tr, _, _, _, _, _ = m.trace_recursive_branch(x_seq, recursive_options=opt)
            return tr.pred_pts

    out_lo = _run({"recursive_ctx_norm": False})
    out_oo = _run({"recursive_ctx_center": False, "recursive_ctx_rms": False})
    out_ln = _run({"recursive_ctx_norm": True})
    out_nn = _run({"recursive_ctx_center": True, "recursive_ctx_rms": True})
    out_co = _run({"recursive_ctx_center": True, "recursive_ctx_rms": False})
    out_ro = _run({"recursive_ctx_center": False, "recursive_ctx_rms": True})
    assert torch.equal(out_lo, out_oo)
    assert torch.equal(out_ln, out_nn)
    assert float((out_co - out_oo).abs().max().item()) > 1e-6
    assert float((out_ro - out_oo).abs().max().item()) > 1e-6


@pytest.mark.parametrize("recursive", [False, True])
def test_eager_mode_disables_compiled_regions_and_restores_state(
    *, recursive: bool
) -> None:
    """Nested and failing eager blocks restore the model and recursive branch flags."""
    m = AROLanguageModel(
        AROLMConfig(
            vocab_size=24,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            use_witness=False,
            use_recursive_mediator=recursive,
            recursive_channels=4,
            recursive_struct_heads=2,
        )
    )
    _ = m.train()
    rec = m.recursive_branch
    assert (rec is not None) == recursive

    def compiled() -> bool:
        return m._use_compiled_regions()  # pyright: ignore[reportPrivateUsage]

    def fail_inside() -> None:
        with m.eager_mode():
            with m.eager_mode():
                assert not compiled()
            assert not compiled()
            assert rec is None or rec.force_eager
            raise RuntimeError("boom")

    assert compiled()
    with pytest.raises(RuntimeError, match="boom"):
        fail_inside()
    assert compiled()
    assert rec is None or not rec.force_eager
    _ = m.eval()
    assert not compiled()


def test_verify_training_parity_enforces_all_steps() -> None:
    """Verify `verify_training_parity` catches post-step-0 loss errors and rejects empty eval_ids."""
    configure_highest_precision()
    seed_all(5)
    dev = torch.device("cpu")
    cfg = GPTConfig(vocab_size=16, max_seq_len=8, d_model=8, n_heads=2, n_layers=1)
    ref, cand = StandardGPTBaseline(cfg), StandardGPTBaseline(cfg)
    _ = cand.load_state_dict(ref.state_dict())
    ref_opt = build_adamw(ref.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False)
    cand_opt = build_adamw(
        cand.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False
    )
    ref_loss = make_lm_loss_fn(ref, ref.forward, use_direct_loss=False)
    cand_loss = make_lm_loss_fn(cand, cand.forward, use_direct_loss=False)
    step_counter = [0]

    def _cand_fb(mbs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        loss = eager_accum_step(cand_loss, cand_opt, mbs, dev)
        idx = step_counter[0]
        step_counter[0] += 1
        return loss + (1.0 if idx >= 1 else 0.0)

    mbs = [
        [(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(2)
    ]
    pair = ParityExecutionPair(
        ref_model=ref,
        cand_model=cand,
        ref_opt=ref_opt,
        cand_opt=cand_opt,
        ref_step_fb=lambda b: eager_accum_step(ref_loss, ref_opt, b, dev),
        cand_step_fb=_cand_fb,
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = verify_training_parity(
            pair, mbs, eval_ids=torch.empty((0, 4), dtype=torch.long)
        )
    rep = verify_training_parity(pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not rep.passed
    assert rep.loss_diff >= 0.99
    assert any("loss_diff" in f for f in rep.failures)


def _scale_pure_probs(
    monkeypatch: pytest.MonkeyPatch, model: AROLanguageModel, scale: float
) -> None:
    """Inject a faulty candidate whose (possibly transformed) pure probabilities are scaled by `scale`."""
    orig = model.forward_pure_probs

    def _scaled(
        token_ids: torch.Tensor,
        *,
        emb_override: torch.Tensor | None = None,
        output_emb_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return (
            orig(
                token_ids,
                emb_override=emb_override,
                output_emb_override=output_emb_override,
            )
            * scale
        )

    monkeypatch.setattr(model, "forward_pure_probs", _scaled)


@pytest.mark.parametrize("scale", [2.0, math.nan])
def test_verify_training_parity_rejects_unnormalized_probs(
    monkeypatch: pytest.MonkeyPatch, scale: float
) -> None:
    """A candidate whose post-step probabilities are unnormalized or non-finite fails parity."""
    configure_highest_precision()
    seed_all(6)
    dev = torch.device("cpu")
    aro_cfg = AROLMConfig(
        vocab_size=16,
        max_seq_len=8,
        num_channels=4,
        spatial_dim=4,
        n_layers=1,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_witness=False,
    )
    a_ref, a_cand = AROLanguageModel(aro_cfg), AROLanguageModel(aro_cfg)
    _ = a_cand.load_state_dict(a_ref.state_dict())
    _scale_pure_probs(monkeypatch, a_cand, scale)
    a_ref_opt = build_adamw(
        a_ref.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False
    )
    a_cand_opt = build_adamw(
        a_cand.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False
    )
    a_rl = make_lm_loss_fn(a_ref, a_ref.forward, use_direct_loss=True)
    a_cl = make_lm_loss_fn(a_cand, a_cand.forward, use_direct_loss=True)
    mbs = [[(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))]]
    a_pair = ParityExecutionPair(
        ref_model=a_ref,
        cand_model=a_cand,
        ref_opt=a_ref_opt,
        cand_opt=a_cand_opt,
        ref_step_fb=lambda b: eager_accum_step(a_rl, a_ref_opt, b, dev),
        cand_step_fb=lambda b: eager_accum_step(a_cl, a_cand_opt, b, dev),
    )
    a_rep = verify_training_parity(a_pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not a_rep.passed
    assert a_rep.nonfinite_count >= 1


def test_verify_training_parity_rejects_noop_missing_grads() -> None:
    """Verify no-op backward calls fail on both missing trainable grads and non-advancing step counters."""
    configure_highest_precision()
    seed_all(8)
    cfg = GPTConfig(vocab_size=16, max_seq_len=8, d_model=8, n_heads=2, n_layers=1)
    ref, cand = StandardGPTBaseline(cfg), StandardGPTBaseline(cfg)
    _ = cand.load_state_dict(ref.state_dict())
    # Freeze one parameter so both requires_grad=False (allowed None) and requires_grad=True (missing) run
    first_ref = next(ref.parameters())
    first_cand = next(cand.parameters())
    first_ref.requires_grad = False
    first_cand.requires_grad = False
    ref_opt = build_adamw(
        list(ref.parameters()), lr=1e-3, weight_decay=0.0, use_fused=False
    )
    cand_opt = build_adamw(
        list(cand.parameters()), lr=1e-3, weight_decay=0.0, use_fused=False
    )

    def _noop_fb(_mbs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return torch.tensor(1.0)

    mbs = [
        [(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(2)
    ]
    pair = ParityExecutionPair(
        ref_model=ref,
        cand_model=cand,
        ref_opt=ref_opt,
        cand_opt=cand_opt,
        ref_step_fb=_noop_fb,
        cand_step_fb=_noop_fb,
    )
    rep = verify_training_parity(pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not rep.passed
    assert any("Missing trainable gradients" in f for f in rep.failures)
    assert any("Optimizer step counter" in f for f in rep.failures)


_DELTA_RULE_CFG = AROLMConfig(
    vocab_size=64,
    max_seq_len=12,
    num_channels=4,
    spatial_dim=8,
    n_layers=1,
    n_heads=2,
    scalar_dim=4,
    readout_mode="alg_gap",
    use_witness=True,
    witness_heads=1,
    witness_match_channels=2,
    witness_window=4,
    witness_memory_mode="delta_rule",
)


def test_qualify_checks_preserve_training_mode_and_measure_sim_invariance() -> None:
    """Sim(N) and causality checks report an invariant model and restore its training flag."""
    configure_highest_precision()
    seed_all(9)
    m1 = AROLanguageModel(_DELTA_RULE_CFG)
    _ = m1.train(mode=True)
    ev = torch.randint(0, 64, (1, 6))
    sim_ok = measure_sim_invariance_breakdown(m1, ev)
    assert math.isfinite(sim_ok.max_error)
    assert sim_ok.max_error <= 1e-4
    assert m1.training is True
    _ = measure_causal_leakage(m1, ev)
    assert m1.training is True
    _ = m1.eval()
    _ = measure_sim_invariance_breakdown(m1, ev)
    assert m1.training is False


def test_sim_invariance_reports_nonfinite_transforms_as_infinite_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(9)
    model = AROLanguageModel(_DELTA_RULE_CFG)
    _scale_pure_probs(monkeypatch, model, math.nan)
    sim_nan = measure_sim_invariance_breakdown(model, torch.randint(0, 64, (1, 6)))
    assert math.isnan(sim_nan.reflection_error)
    assert math.isinf(sim_nan.max_error)


def test_qualify_delta_rule_cooldown_oracle_and_stalled_param() -> None:
    """Verify delta-rule parity, dynamic cooldown LR oracle sync, and per-param stalled counter failure."""
    configure_highest_precision()
    seed_all(10)
    dev = torch.device("cpu")
    aro_cfg = AROLMConfig(
        vocab_size=16,
        max_seq_len=12,
        num_channels=4,
        spatial_dim=4,
        n_layers=1,
        n_heads=2,
        scalar_dim=4,
        use_witness=True,
        witness_heads=1,
        witness_match_channels=2,
        witness_window=4,
        witness_memory_mode="delta_rule",
    )
    m1, m2 = AROLanguageModel(aro_cfg), AROLanguageModel(aro_cfg)
    _ = m2.load_state_dict(m1.state_dict())
    ev = torch.randint(0, 16, (1, 6))
    o1 = build_adamw(
        [p for p in m1.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=0.05,
        use_fused=False,
    )
    o2 = build_adamw(
        [p for p in m2.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=0.05,
        use_fused=False,
    )
    l1, l2 = (
        make_lm_loss_fn(m1, m1.forward, use_direct_loss=True),
        make_lm_loss_fn(m2, m2.forward, use_direct_loss=True),
    )
    ctrs = [0, 0]

    def _fb(
        loss_f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        opt_f: torch.optim.Optimizer,
        slot: int,
        b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        for pg in opt_f.param_groups:
            pg["lr"] = (1e-3, 8e-4, 6e-4)[ctrs[slot]]
        ctrs[slot] += 1
        return eager_accum_step(loss_f, opt_f, b, dev)

    mbs = [
        [(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(3)
    ]
    rep_cd = verify_training_parity(
        ParityExecutionPair(
            m1, m2, o1, o2, lambda b: _fb(l1, o1, 0, b), lambda b: _fb(l2, o2, 1, b)
        ),
        mbs,
        eval_ids=ev,
    )
    assert rep_cd.passed
    assert rep_cd.max_unexplained_param_diff is not None
    assert rep_cd.max_unexplained_param_diff <= 1e-7

    def _stall_fb(
        loss_f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        opt_f: torch.optim.Optimizer,
        mod: AROLanguageModel,
        b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        out_l = eager_accum_step(loss_f, opt_f, b, dev)
        next(p for p in mod.parameters() if p.requires_grad).grad = None
        return out_l

    rep_stall = verify_training_parity(
        ParityExecutionPair(
            m1,
            m2,
            o1,
            o2,
            lambda b: _stall_fb(l1, o1, m1, b),
            lambda b: _stall_fb(l2, o2, m2, b),
        ),
        [mbs[0]],
        eval_ids=ev,
    )
    assert not rep_stall.passed
    assert any("Optimizer step counter" in f for f in rep_stall.failures)


def test_strided_manifest_schedule() -> None:
    b = FINEWEB_BLOCK_ZERO
    assert b.usable_updates == 48_828
    assert (
        b.schedule_sha256(14_650)
        == "0497f008ec83f7f5ccbd1d55bdc9e4bc46800a552902aa132c70db0137344709"
    )
    assert (
        b.schedule_sha256(43_950)
        == "a60782e945ccde27897d04a75092ad008ed6f05460dbe5c9202e6f83f0912d29"
    )
    with pytest.raises(ValueError, match="wrap"):
        _ = b.schedule_sha256(48_829)


def _make_blocks(tmp_path: Path) -> tuple[list[StridedBlock], list[torch.Tensor]]:
    blocks: list[StridedBlock] = []
    data: list[torch.Tensor] = []
    for i, count in enumerate((99, 68)):
        tokens = (torch.arange(count) * (i + 1)).to(torch.uint16)
        data.append(tokens)
        raw = tokens.numpy().tobytes()
        name = f"train{i}.bin"
        _ = (tmp_path / name).write_bytes(raw)
        blocks.append(
            replace(
                FINEWEB_BLOCK_ZERO,
                block_id=i,
                filename=name,
                binary_sha256=hashlib.sha256(raw).hexdigest(),
                token_count=count,
                streams=4,
                seq_len=4,
                previous_manifest_sha256=None if i == 0 else blocks[0].manifest_sha256,
            )
        )
    return blocks, data


def test_strided_manifest_append(tmp_path: Path) -> None:
    blocks, data = _make_blocks(tmp_path)
    original = BlockManifest((blocks[0],))
    prefix = StridedBlockReader(tmp_path, original).checkpoint(5)
    extended = original.append(blocks[1])
    reader = StridedBlockReader(tmp_path, extended)
    assert reader.checkpoint(5) == prefix
    assert len(original.blocks) == 1
    for i in range(10):
        block_id, local = (0, i) if i < 6 else (1, i - 6)
        assert extended.locate(i) == (block_id, local)
        x, y, _ = next_strided_packed_batch(data[block_id], local, 4, 4)
        xb, yb = reader.batch(i)
        assert torch.equal(x, xb)
        assert torch.equal(y, yb)
    for invalid in (-1, 10):
        with pytest.raises(IndexError):
            _ = reader.batch(invalid)
    with pytest.raises(ValueError, match="chain"):
        _ = original.append(replace(blocks[1], previous_manifest_sha256=None))
    with pytest.raises(ValueError, match="tokenizer"):
        _ = original.append(replace(blocks[1], tokenizer_sha256="f" * 64))
    _ = (tmp_path / blocks[1].filename).write_bytes(bytes(136))
    with pytest.raises(ValueError, match="SHA-256"):
        _ = StridedBlockReader(tmp_path, extended).batch(6)
    invalid_boundary = b"\x01\x00" + bytes(134)
    _ = (tmp_path / blocks[1].filename).write_bytes(invalid_boundary)
    bad = replace(blocks[1], binary_sha256=hashlib.sha256(invalid_boundary).hexdigest())
    with pytest.raises(ValueError, match="EOD"):
        _ = StridedBlockReader(tmp_path, original.append(bad)).batch(6)


@pytest.mark.parametrize(
    ("start", "end", "factor"), [(0, 6, 1), (1, 5, 2), (2, 6, 4), (6, 10, 2)]
)
def test_long_context_preserves_original_streams(
    tmp_path: Path, start: int, end: int, factor: int
) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for base in range(start, end, factor):
        expected = [reader.batch(i) for i in range(base, base + factor)]
        actual = [
            reader.long_context_batch(
                i, start_update=start, end_update=end, seq_len=4 * factor
            )
            for i in reversed(range(base, base + factor))
        ]
        for x, y in actual:
            assert x.shape == y.shape == (4 // factor, 4 * factor)
            assert torch.equal(x[:, 1:], y[:, :-1])
        for col in (0, 1):
            original = torch.cat([pair[col] for pair in expected], dim=1)
            longer = torch.cat([pair[col] for pair in reversed(actual)])
            assert torch.equal(original, longer)


def test_long_context_rejects_partial_groups_and_cross_block_reads(
    tmp_path: Path,
) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for length in (0, 6, 12, 32):
        with pytest.raises(ValueError, match="complete groups"):
            _ = reader.long_context_batch(
                1, start_update=1, end_update=5, seq_len=length
            )
    with pytest.raises(ValueError, match="complete groups"):
        _ = reader.long_context_batch(1, start_update=1, end_update=4, seq_len=8)
    with pytest.raises(ValueError, match="block boundary"):
        _ = reader.long_context_batch(5, start_update=4, end_update=8, seq_len=8)
    with pytest.raises(IndexError, match="interval"):
        _ = reader.long_context_batch(5, start_update=1, end_update=5, seq_len=8)


def test_graph_step_runner_rejects_nonpositive_accumulation() -> None:
    p = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="grad_accum_steps must be positive"):
        _ = CudaGraphStepRunner(
            lambda x, _y: (p * x).sum(),
            torch.optim.AdamW([p]),
            (p, p),
            grad_accum_steps=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a GPU")
@pytest.mark.parametrize("steps", [1, 3])
def test_graph_step_runner_matches_eager_gradients(steps: int) -> None:
    """Replaying the captured graph on new inputs reproduces eager (accumulated) gradients."""
    dev = torch.device("cuda")
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], device=dev))
    unused = torch.nn.Parameter(torch.ones(1, device=dev))
    opt = torch.optim.AdamW([p, unused])

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return ((p * x) - y).square().sum()

    sample = torch.zeros(2, device=dev)
    runner = CudaGraphStepRunner(loss, opt, (sample, sample), grad_accum_steps=steps)
    gen = torch.Generator().manual_seed(0)
    mbs = [
        (torch.randn(2, generator=gen), torch.randn(2, generator=gen))
        for _ in range(steps)
    ]
    total = runner.forward_backward_accum(mbs)
    torch.cuda.synchronize()
    assert p.grad is not None
    graph_grad = p.grad.clone()
    assert unused.grad is None

    opt.zero_grad(set_to_none=True)
    eager_total = torch.zeros((), device=dev)
    for x, y in mbs:
        step_loss = loss(x.to(dev), y.to(dev)) / steps
        backward_loss(step_loss)
        eager_total += step_loss.detach()
    torch.testing.assert_close(graph_grad, p.grad)
    torch.testing.assert_close(total, eager_total)
    with pytest.raises(ValueError, match="microbatches"):
        _ = runner.forward_backward_accum(mbs + mbs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a GPU")
def test_graph_step_runner_accepts_non_contiguous_host_batches() -> None:
    dev = torch.device("cuda")
    p = torch.nn.Parameter(torch.ones(1, device=dev))

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return p.sum() * (x.float().sum() - y.float().sum())

    sample = torch.zeros((3, 8), dtype=torch.long, device=dev)
    runner = CudaGraphStepRunner(loss, torch.optim.AdamW([p]), (sample, sample))
    for step in (0, 1):
        xb, yb, _ = next_strided_packed_batch(torch.arange(100), step, 3, 8)
        assert not xb.is_contiguous()
        out = runner.forward_backward(xb, yb)
        expected = float(xb.sum() - yb.sum())
        assert float(out.item()) == pytest.approx(expected)
