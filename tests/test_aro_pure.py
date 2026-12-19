from __future__ import annotations

import math
from typing import TYPE_CHECKING

import httpx
import pytest
import torch
from tokenizers import Tokenizer

from aro.cli import load_lm_checkpoint
from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    inv_alg_positive,
    random_orthogonal,
)
from aro.layers import AROLayerConfig, MetricGapAttention
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.qualify import audit_pure_forward_ops
from aro.train.eval_lm_reasoning import (
    ReasoningEvalConfig,
    evaluate_model_reasoning,
    format_observation_report,
)
from aro.train.train_lm import LMTrainConfig, load_token_tensor, train_language_model

if TYPE_CHECKING:
    from pathlib import Path


def test_algebraic_primitives_exact_identities() -> None:
    z = torch.linspace(-8.0, 8.0, 33, dtype=torch.float64)
    th = alg_tanh(z)
    sg = alg_sigmoid(z)
    assert bool(((th > -1.0) & (th < 1.0)).all().item())
    assert bool(((sg > 0.0) & (sg < 1.0)).all().item())
    assert float((alg_tanh(-z) + th).abs().max().item()) < 1e-14
    assert math.isclose(float(alg_sigmoid(torch.tensor(0.0)).item()), 0.5)

    for target in (0.1, 0.5, 1.0, 4.0, 16.0):
        recovered = float(
            alg_positive(
                torch.tensor(inv_alg_positive(target), dtype=torch.float64)
            ).item()
        )
        assert abs(recovered - target) < 1e-12

    d2 = torch.tensor([[0.4, 1.2, 0.4, 2.7], [3.1, 1.0, 0.5, 2.0]], dtype=torch.float64)
    gamma = torch.tensor(6.0, dtype=torch.float64)
    w_base = alg_gap_weights(d2, gamma, log2_power=5)
    w_shifted = alg_gap_weights(d2 + 123.45, gamma, log2_power=5)
    assert float((w_base - w_shifted).abs().max().item()) < 1e-14
    assert float((w_base.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14

    lp = alg_gap_log_probs(d2, gamma, log2_power=5)
    assert float((lp - torch.log(w_base)).abs().max().item()) < 1e-12

    mask = torch.tensor([[True, True, False, False], [True, False, True, True]])
    w_masked = alg_gap_weights(d2, gamma, log2_power=4, mask=mask)
    assert float(w_masked[~mask].abs().max().item()) < 1e-15
    assert float((w_masked.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14


def test_aro_pure_sim_invariance_and_causality() -> None:
    seed_all(17)
    for midpoint_ref, bipolar, dim in (
        (False, True, 8),
        (True, True, 6),
        (True, False, 5),
    ):
        cfg = AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=dim,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=bipolar,
            use_spatial_frame=True,
            attn_kernel="algebraic",
            attn_log2_power=4,
            gate_mode="algebraic",
            readout_mode="alg_gap",
            readout_log2_power=5,
            midpoint_refinement=midpoint_ref,
            midpoint_eta=0.5,
        )
        model = AROLanguageModel(cfg).double()
        _ = model.eval()
        ids = torch.tensor([[1, 5, 9, 2, 14, 7]], dtype=torch.long)

        # 1. Exact Sim(N) invariance (scale * 37, random O(N) rotation/reflection, +50 shift)
        ws_base = model.forward_with_workspace(ids)
        rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
        shift = torch.randn((1, 1, dim), dtype=torch.float64) * 50.0
        emb_t = (model.token_emb * 37.0) @ rot.T + shift
        ws_trans = model.forward_with_workspace(ids, emb_override=emb_t)

        assert float((ws_base.logits - ws_trans.logits).abs().max().item()) < 1e-9
        assert float((ws_base.probs - ws_trans.probs).abs().max().item()) < 1e-10
        assert float((ws_base.probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
        if midpoint_ref:
            last_b = ws_base.layer_diagnostics[-1]
            last_t = ws_trans.layer_diagnostics[-1]
            assert last_b.midpoint_shift is not None
            assert last_t.midpoint_shift is not None
            assert (
                float(
                    (last_b.midpoint_shift - last_t.midpoint_shift).abs().max().item()
                )
                < 1e-10
            )

        # 2. Strict sec. 10 causality (modifying future token must leave prefix unchanged)
        ids_mod = ids.clone()
        ids_mod[(0, 4)] = 23
        out_a = model.forward(ids)
        out_b = model.forward(ids_mod)
        assert float((out_a[:, :4, :] - out_b[:, :4, :]).abs().max().item()) < 1e-12


def test_midpoint_refinement_requires_algebraic_kernel() -> None:
    with pytest.raises(
        ValueError, match="midpoint_refinement requires attn_kernel='algebraic'"
    ):
        _ = MetricGapAttention(
            AROLayerConfig(
                num_channels=8,
                n_heads=2,
                attn_kernel="exp_rbf",
                midpoint_refinement=True,
            )
        )


def test_midpoint_attention_dropout_acts_only_in_training() -> None:
    def _attn(dropout: float) -> MetricGapAttention:
        _ = torch.manual_seed(5)  # pyright: ignore[reportUnknownMemberType]
        return MetricGapAttention(
            AROLayerConfig(
                num_channels=8,
                n_heads=2,
                attn_kernel="algebraic",
                dropout=dropout,
                causal=True,
                use_time_ruler=True,
                time_ruler_mode="linear",
                midpoint_refinement=True,
            )
        )

    with_drop = _attn(0.5)
    no_drop = _attn(0.0)
    x = torch.randn(2, 6, 8, 4, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        _ = with_drop.eval()
        _ = no_drop.eval()
        assert torch.equal(with_drop.forward(x)[0], no_drop.forward(x)[0])
        _ = with_drop.train()
        _ = no_drop.train()
        _ = torch.manual_seed(7)  # pyright: ignore[reportUnknownMemberType]
        out_train, s_out = with_drop.forward(x)
        assert s_out is None
        assert not torch.allclose(out_train, no_drop.forward(x)[0])


def test_aro_pure_train_checkpoint_and_observation_report(tmp_path: Path) -> None:
    vocab_corpus = (
        "Lily Tom Sam Mia Ben Lucy Max Anna Tim Jack Emma Leo "
        + "red blue green yellow pink white black brown "
        + "dog cat bear bird fish frog duck rabbit lion mouse "
        + "ball hat cup box toy book car boat bag drum kite cake "
        + "happy sad big small tall short fast slow old young "
        + "bigger biggest smaller smallest taller tallest shorter shortest "
        + "faster fastest slower slowest older oldest younger youngest "
        + "food sleep tree sun bright sky chased helped gave made read found hid "
        + "is the best friend of was not felt very gave some animal ran away other kind "
        + "now belongs to ate listened looked played with had wanted thank you got nice "
        + "warm wind blew softly tall old trees park children laughed afternoon gentle "
        + "clouds moved slowly quiet hills walked path enjoyed sunny day under later back.\n"
    ) * 40
    payload = vocab_corpus.encode("utf-8")
    data_dir = tmp_path / "data"
    art = prepare_corpus(
        CorpusConfig(
            data_dir=data_dir,
            vocab_size=256,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload),
        ),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(206, content=payload)
        ),
    )
    pure_cfg = AROLMConfig(
        vocab_size=256,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=4,
        n_layers=1,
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
        midpoint_refinement=True,
        midpoint_eta=0.5,
    )
    model = AROLanguageModel(pure_cfg)
    ckpt = tmp_path / "aro_pure.pt"
    summary = train_language_model(
        model,
        "aro",
        LMTrainConfig(
            train_bin=art.train_bin,
            val_bin=art.val_bin,
            tokenizer_path=art.tokenizer_path,
            checkpoint_path=ckpt,
            seq_len=12,
            batch_size=2,
            steps=2,
            eval_every=1,
            eval_batches=1,
            warmup_steps=1,
            precision="fp64",
            device="cpu",
            num_threads=2,
        ),
    )
    assert summary.sim_invariance_error is not None
    assert summary.sim_invariance_error < 1e-4

    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.attn_kernel == "algebraic"
    assert loaded.cfg.readout_mode == "alg_gap"
    assert loaded.cfg.midpoint_refinement is True

    tok = Tokenizer.from_file(str(art.tokenizer_path))
    rep = evaluate_model_reasoning(
        loaded,
        "aro",
        load_token_tensor(art.val_bin),
        tok,
        ReasoningEvalConfig(
            seq_lengths=(8,),
            extrap_batches=1,
            extrap_batch_size=2,
            identical_context_lengths=(8, 12),
            identical_target_len=4,
            identical_num_windows=2,
            distant_in_range_repeats=1,
            distant_beyond_repeats=1,
            reversal_steps=2,
            num_threads=2,
        ),
    )
    obs_txt = format_observation_report(rep, max_per_bucket=1)
    assert "midpoint refine:" in obs_txt


def test_aro_wf_zero_transcendentals_and_exact_sim_invariance() -> None:
    seed_all(31)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=6,
        n_layers=2,
        n_heads=2,
        scalar_dim=24,
        scalar_mult=2,
        dropout=0.0,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=4,
        witness_window=2,
    )
    model = AROLanguageModel(cfg).double()
    _ = model.eval()
    ids = torch.tensor([[1, 5, 9, 2, 14, 7]], dtype=torch.long)

    # 1. Exact Sim(N) invariance & strict causality in fp64
    probs_base = model.forward_pure_probs(ids)
    rot = random_orthogonal(6, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 6), dtype=torch.float64) * 50.0
    emb_t = (model.token_emb * 29.0) @ rot.T + shift
    probs_trans = model.forward_pure_probs(ids, emb_override=emb_t)
    assert float((probs_base - probs_trans).abs().max().item()) < 1e-10
    assert float((probs_base.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12

    ids_mod = ids.clone()
    ids_mod[(0, 4)] = 23
    probs_mod = model.forward_pure_probs(ids_mod)
    assert (
        float((probs_base[:, :4, :] - probs_mod[:, :4, :]).abs().max().item()) < 1e-12
    )

    # 2. Zero transcendental ops at the dispatcher level on forward_pure_probs.
    probs_pure, audit = audit_pure_forward_ops(
        lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert audit.transcendental_ops == ()
    assert audit.unexpected_dtypes == ()
    assert torch.equal(probs_pure, probs_base)
