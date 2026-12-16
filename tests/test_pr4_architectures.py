"""Strict Sim(N), zero-transcendental, equivariance, and branch tests for PR 4 architectures."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Literal, cast, final, override

import pytest
import torch
import torch.nn.functional as fn
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC2701

from aro.cli import load_lm_checkpoint
from aro.data.scaling_corpus import EOD_MARKER, PackedCorpusConfig, pack_document_corpus
from aro.geometry import (
    alg_positive,
    alg_sigmoid,
    cached_eye_bool,
    clear_static_geometry_cache,
    inv_alg_positive,
    measure_embedding_geometry,
    measure_frame_conditioning,
    random_orthogonal,
)
from aro.inference import StaticInferenceSession
from aro.layers import (
    AlgebraicGapKernel,
    AROLayer,
    AROLayerConfig,
    CausalGramBlock,
    GeometricEquivariantBlock,
)
from aro.models.aro_lm import (
    AROLanguageModel,
    AROLMConfig,
    compute_lm_loss,
    to_lm_log_probs,
)
from aro.nn_utils import (
    ModelOptimizerConfig,
    PerPointRMSAdamW,
    adamw_is_fused,
    backward_loss,
    build_model_optimizer,
    ensure_adamw_fused_flag,
    seed_all,
    step_optimizer,
)
from aro.qualify import (
    audit_pure_forward_ops,
    measure_causal_leakage,
    measure_sim_invariance_breakdown,
)
from aro.train.modal_eval import build_eval_session
from aro.train.recursive_adapt import (
    RecursiveAdaptSpec,
    attach_recursive_branch,
    build_curriculum_context,
    generate_synth_example,
)
from aro.train.scaling_runner import (
    ScalingJobSpec,
    build_scaling_model_cfg,
    init_scaling_model,
    run_scaling_segment,
)
from aro.witness import GeometricWitnessConfig, GeometricWitnessLayer

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_frame_dim_qr_and_static_session_parity(tmp_path: Path) -> None:
    seed_all(101)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=12,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        scalar_ffn_hidden_dims=(24, 30),
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        emergent_frame_dim=4,
        emergent_frame_method="qr",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=2,
        witness_window=3,
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.randint(0, 32, (2, 8))
    probs = model.forward_pure_probs(ids)
    assert probs.shape == (2, 8, 32)
    assert model.frame_contrasts.shape == (4, 32)

    bd = measure_sim_invariance_breakdown(model, ids, seed=7)
    assert bd.max_error <= 1e-10
    _, op_rep = audit_pure_forward_ops(
        lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert op_rep.transcendental_ops == ()

    session = StaticInferenceSession(model)
    tail_p = session.forward_tail_probs(ids, n_tail=4)
    assert float((tail_p - probs[:, -4:]).abs().max().item()) <= 1e-11
    assert build_eval_session(model, compile_backbone=False) is not None

    ckpt = tmp_path / "wf_k4_qr.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.emergent_frame_dim == 4
    assert loaded.cfg.emergent_frame_method == "qr"
    assert loaded.cfg.scalar_ffn_hidden_dims == (24, 30)
    assert float((loaded.forward_pure_probs(ids) - probs).abs().max().item()) <= 1e-12


def test_frame_conditioning_embedding_geom_and_cuda_dev_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(102)
    model = AROLanguageModel(
        AROLMConfig(vocab_size=32, num_channels=4, spatial_dim=8, n_layers=1, n_heads=2, scalar_dim=0, emergent_frame_dim=4)
    ).double()
    o_mgs, s_mgs = measure_frame_conditioning(model.token_emb, model.frame_contrasts, frame_method="mgs")
    o_qr, s_qr = measure_frame_conditioning(model.token_emb, model.frame_contrasts, frame_method="qr")
    assert o_mgs <= 1e-11
    assert o_qr <= 1e-11
    assert s_mgs > 0.0
    assert s_qr > 0.0

    g0 = measure_embedding_geometry(model.token_emb)
    assert g0["cov_eff_rank"] > 1.0
    g_same = measure_embedding_geometry(model.token_emb, model.token_emb)
    assert g_same["radial_update_frac"] <= 1e-12
    g_shift = measure_embedding_geometry(model.token_emb * 1.1, model.token_emb)
    assert g_shift["rel_step_rho"] > 0.0
    assert g_shift["radial_update_frac"] > 0.9
    g_const = measure_embedding_geometry(torch.ones((8, 2, 4)))
    assert g_const["cov_eff_rank"] <= 1e-12

    clear_static_geometry_cache()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    orig_eye = torch.eye

    def _cpu_eye(n: int, *, device: object = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        _ = device
        return orig_eye(n, device=torch.device("cpu"), dtype=dtype)

    monkeypatch.setattr(torch, "eye", _cpu_eye)
    t_unindexed = cached_eye_bool(5, torch.device("cuda"))
    t_indexed = cached_eye_bool(5, torch.device("cuda", 0))
    assert t_unindexed is t_indexed
    clear_static_geometry_cache()


def test_aro_lm_config_validation_and_shared_wf_body_init() -> None:
    bad_k = AROLMConfig(vocab_size=32, spatial_dim=8, emergent_frame_dim=10)
    with pytest.raises(ValueError, match="emergent_frame_dim"):
        _ = bad_k.resolved_frame_dim
    with pytest.raises(ValueError, match="emergent_frame_dim"):
        _ = AROLMConfig(vocab_size=32, spatial_dim=8, emergent_frame_dim=0).resolved_frame_dim
    with pytest.raises(ValueError, match="scalar_ffn_hidden_dims"):
        _ = AROLanguageModel(
            AROLMConfig(vocab_size=32, n_layers=2, scalar_dim=8, scalar_ffn_hidden_dims=(16,))
        )
    with pytest.raises(ValueError, match="Unsupported emergent_frame_method"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "emergent_frame_method": "bad"})
    with pytest.raises(ValueError, match="Unsupported witness_memory_mode"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "witness_memory_mode": "bad"})

    # Fixed emergent_frame_dim=4 yields bitwise-identical initial body weights across N=8 and N=16!
    base_cfg = asdict(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=8,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
            scalar_mult=2,
            use_bipolar_roles=True,
            use_spatial_frame=True,
            emergent_frame_dim=4,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_match_channels=2,
        )
    )
    m8 = init_scaling_model(
        ScalingJobSpec(run_name="wf8", model_kind="aro", model_cfg=base_cfg, corpus_subdir="c", seed=7)
    )
    m16 = init_scaling_model(
        ScalingJobSpec(
            run_name="wf16",
            model_kind="aro",
            model_cfg={**base_cfg, "spatial_dim": 16},
            corpus_subdir="c",
            seed=7,
        )
    )
    assert isinstance(m8, AROLanguageModel)
    assert isinstance(m16, AROLanguageModel)
    for (n8, p8), (_, p16) in zip(m8.named_parameters(), m16.named_parameters(), strict=True):
        if n8 != "token_emb":
            assert torch.equal(p8, p16)


def test_w_gram_single_point_sim_causality_and_zero_transcendentals() -> None:
    seed_all(202)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=1,
        spatial_dim=16,
        n_layers=2,
        n_heads=1,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        use_gram_ffn=True,
        gram_hidden_dim=32,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=1,
        witness_window=3,
    )
    model = AROLanguageModel(cfg).double().eval()
    assert isinstance(model.aro_layers[0].geom_ffn, CausalGramBlock)
    assert model.supports_static_session is False
    assert build_eval_session(model, compile_backbone=False) is None
    with pytest.raises(ValueError, match="StaticInferenceSession"):
        _ = StaticInferenceSession(model)

    ids = torch.randint(0, 32, (2, 8))
    bd = measure_sim_invariance_breakdown(model, ids, seed=11)
    assert bd.max_error <= 1e-10
    assert measure_causal_leakage(model, ids) <= 1e-12
    _, op_rep = audit_pure_forward_ops(
        lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert op_rep.transcendental_ops == ()

    # Exercise workspace diagnostics, standalone CausalGramBlock fallback (x_pre_attn=None), and generate().
    ws = model.forward_with_workspace(ids, include_log_probs=False)
    assert ws.probs.shape == (2, 8, 32)
    x_dummy = torch.randn((2, 6, 1, 8), dtype=torch.float64)
    block = CausalGramBlock(AROLayerConfig(num_channels=1, n_heads=1, use_gram_ffn=True, gram_hidden_dim=8)).double()
    out_b, _ = block.forward(x_dummy)
    assert out_b.shape == x_dummy.shape
    gen_out = model.generate(ids[:, :4], max_new_tokens=3, temperature=0.0)
    assert gen_out.shape == (2, 7)

    # Verify non-degeneracy: W-Gram backward produces nonzero gradients across MLP weights at C=1, s=0!
    _ = model.train(mode=True)
    loss = model.forward_loss(ids, ids)
    backward_loss(loss)
    layer0 = model.aro_layers[0]
    assert isinstance(layer0, AROLayer)
    assert isinstance(layer0.geom_ffn, CausalGramBlock)
    assert layer0.geom_ffn.g_w2.weight.grad is not None
    assert float(layer0.geom_ffn.g_w2.weight.grad.abs().max().item()) > 1e-8


def test_per_point_rms_adamw_exact_rotation_equivariance_and_builder() -> None:
    seed_all(303)
    cfg = AROLMConfig(
        vocab_size=24,
        max_seq_len=12,
        num_channels=4,
        spatial_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
    )
    m_base = AROLanguageModel(cfg).double()
    m_rot = AROLanguageModel(cfg).double()
    _ = m_rot.load_state_dict(m_base.state_dict())
    rot = random_orthogonal(8, include_reflection=True, dtype=torch.float64)
    with torch.no_grad():
        _ = m_rot.token_emb.copy_(torch.matmul(m_base.token_emb, rot.T))

    opt_b = build_model_optimizer(
        m_base,
        ModelOptimizerConfig(
            optimizer_mode="per_point_rms_adamw", lr=1e-2, weight_decay=0.05, emb_weight_decay=0.0
        ),
    )
    opt_r = build_model_optimizer(
        m_rot,
        ModelOptimizerConfig(
            optimizer_mode="per_point_rms_adamw", lr=1e-2, weight_decay=0.05, emb_weight_decay=0.0
        ),
    )
    assert isinstance(opt_b, PerPointRMSAdamW)
    assert adamw_is_fused(opt_b) is False
    ensure_adamw_fused_flag(opt_b, expected_fused=False)

    xb = torch.randint(0, 24, (2, 6))
    yb = torch.randint(0, 24, (2, 6))
    for step_i in range(2):
        opt_b.zero_grad()
        opt_r.zero_grad()
        backward_loss(m_base.forward_loss(xb, yb))
        backward_loss(m_rot.forward_loss(xb, yb))
        if step_i == 0:
            # Exercise closure branch and None-grad skip branch cleanly.
            val = opt_b.step(lambda: 1.5)
            assert val == pytest.approx(1.5)
            step_optimizer(opt_r)
        else:
            m_base.log_gamma.grad = None
            m_rot.log_gamma.grad = None
            step_optimizer(opt_b)
            step_optimizer(opt_r)

    rot_err = float(
        (m_rot.token_emb - torch.matmul(m_base.token_emb, rot.T)).abs().max().item()
    )
    assert rot_err <= 1e-12

    # Cover remaining `build_model_optimizer` branches: default cfg, adamw emb_wd, emb-only, frozen-emb.
    assert isinstance(build_model_optimizer(m_base), torch.optim.AdamW)
    opt_aw_split = build_model_optimizer(
        m_base, ModelOptimizerConfig(optimizer_mode="adamw", emb_weight_decay=0.0, use_fused=False)
    )
    assert len(opt_aw_split.param_groups) == 2

    emb_only = torch.nn.Module()
    emb_only.register_parameter("token_emb", torch.nn.Parameter(torch.randn(8, 2, 4)))
    assert len(build_model_optimizer(emb_only, ModelOptimizerConfig(emb_weight_decay=0.0)).param_groups) == 1
    assert len(build_model_optimizer(emb_only, ModelOptimizerConfig(optimizer_mode="per_point_rms_adamw")).param_groups) == 1

    m_frz = AROLanguageModel(cfg)
    m_frz.token_emb.requires_grad = False
    assert len(build_model_optimizer(m_frz, ModelOptimizerConfig(optimizer_mode="per_point_rms_adamw")).param_groups) == 1


@pytest.mark.parametrize("mode", ["affine_overwrite", "delta_rule"])
def test_chronological_witness_ladder_sim_causality_pure_ops_and_grad(
    mode: str,
) -> None:
    seed_all(404)
    cfg = AROLMConfig.from_dict(
        {
            "vocab_size": 24,
            "max_seq_len": 12,
            "num_channels": 4,
            "spatial_dim": 6,
            "n_layers": 1,
            "n_heads": 2,
            "scalar_dim": 0,
            "time_ruler_mode": "linear",
            "attn_kernel": "algebraic",
            "gate_mode": "algebraic",
            "readout_mode": "alg_gap",
            "use_witness": True,
            "witness_hops": 2,
            "witness_heads": 2,
            "witness_match_channels": 2,
            "witness_window": 3,
            "witness_memory_mode": mode,
        },
        strict=True,
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.randint(0, 24, (2, 8))
    bd = measure_sim_invariance_breakdown(model, ids, seed=13)
    assert bd.max_error <= 1e-10
    assert measure_causal_leakage(model, ids) <= 1e-12
    _, op_rep = audit_pure_forward_ops(
        lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert op_rep.transcendental_ops == ()

    # Verify finite backward gradients (no cumprod 0/0 NaN or in-place autograd error).
    _ = model.train(mode=True)
    loss = model.forward_loss(ids, ids)
    backward_loss(loss)
    assert model.token_emb.grad is not None
    assert torch.isfinite(model.token_emb.grad).all()
    assert model.witness_layer is not None
    for name_p, p in model.witness_layer.named_parameters():
        if mode == "delta_rule" and name_p == "beta_match_raw":
            continue
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_delta_rule_exact_overwrite_and_orthogonal_key_preservation() -> None:
    k1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    k2 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    v1_old = torch.tensor([[2.0, -1.0, 0.5, 3.0]], dtype=torch.float64)
    v2_keep = torch.tensor([[-4.0, 1.5, 2.5, -0.5]], dtype=torch.float64)
    v1_new = torch.tensor([[9.0, 8.0, -7.0, 6.0]], dtype=torch.float64)
    k_seq = torch.stack([k1, k2, k1, k2], dim=0).view(1, 1, 4, 4)
    v_seq = torch.stack([v1_old, v2_keep, v1_new, torch.zeros_like(v1_old)], dim=0).view(1, 1, 4, 1, 4)
    beta = torch.tensor([1.0], dtype=torch.float64)
    states = GeometricWitnessLayer.scan_delta_memory_states(k_seq, v_seq, beta)
    s3 = states[(0, 0, 3, 0)]
    assert float((s3 @ k1 - v1_new[0]).abs().max().item()) <= 1e-13
    assert float((s3 @ k2 - v2_keep[0]).abs().max().item()) <= 1e-13

    wit = GeometricWitnessLayer(
        GeometricWitnessConfig(num_channels=2, n_heads=1, match_channels=2, memory_mode="affine_overwrite")
    )
    d2 = torch.tensor([[[[0.0, 9.0, 9.0, 9.0], [0.0, 9.0, 9.0, 9.0], [0.0, 9.0, 9.0, 9.0], [0.0, 9.0, 0.0, 9.0]]]])
    vp = torch.tril(torch.ones((1, 1, 4, 4), dtype=torch.bool), diagonal=-1)
    vp[(0, 0, 0, 0)] = True
    w_ov = wit.affine_overwrite_weights(d2, torch.tensor([[[[200.0]]]]), torch.tensor(0.6), vp)
    assert float(w_ov[(0, 0, 3, 2)].item()) > 0.99
    assert float(w_ov[(0, 0, 3, 0)].item()) < 0.01


def test_j4_ctx_norm_and_attach_preservation() -> None:
    seed_all(505)
    parent = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=6,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_match_channels=2,
        )
    ).double()
    spec_j4 = RecursiveAdaptSpec.from_payload(
        {
            "run_name": "j4_ctx",
            "parent_checkpoint": "p.pt",
            "corpus_subdir": "c",
            "stage": "j4",
            "recursive_channels": 8,
            "recursive_struct_heads": 2,
            "recursive_ctx_norm": True,
        }
    )
    m_j4 = attach_recursive_branch(parent, spec_j4)
    assert isinstance(m_j4, AROLanguageModel)
    assert m_j4.cfg.recursive_ctx_norm is True
    ids = torch.randint(0, 32, (2, 8))
    _ = m_j4.eval()
    bd = measure_sim_invariance_breakdown(m_j4, ids, seed=17)
    assert bd.max_error <= 1e-10
    assert measure_causal_leakage(m_j4, ids) <= 1e-12
    _, op_rep = audit_pure_forward_ops(
        lambda: m_j4.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert op_rep.transcendental_ops == ()

    assert m_j4.recursive_branch is not None
    with torch.no_grad():
        _ = m_j4.recursive_branch.w_z_in.fill_(0.42)
    spec_j5 = RecursiveAdaptSpec(
        run_name="j5_from_j4",
        parent_checkpoint="j4.pt",
        corpus_subdir="c",
        stage="j5",
        recursive_channels=8,
        recursive_struct_heads=2,
        recursive_ctx_norm=True,
        seed=99,
    )
    m_j5 = attach_recursive_branch(m_j4, spec_j5)
    assert isinstance(m_j5, AROLanguageModel)
    assert m_j5.recursive_branch is not None
    assert m_j5.recursive_branch.adaptive_halt is not None
    assert float((m_j5.recursive_branch.w_z_in - 0.42).abs().max().item()) <= 1e-12


def test_per_point_rms_scaling_segment(tmp_path: Path) -> None:

    txt_path = tmp_path / "seed_text.txt"
    base = (
        "The cat chased the dog in the garden. The red cup was in the box. Anna held the key. "
        + "Every morning Lily carried a small green basket through the quiet garden.\n"
    )
    _ = txt_path.write_text(base * 20, encoding="utf-8")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        min_frequency=2,
        special_tokens=[EOD_MARKER, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train([str(txt_path)], trainer=trainer)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    data_root = tmp_path / "data"
    subdir = "corpus"
    _ = pack_document_corpus(
        [f"Doc {idx}: {base}" for idx in range(40)],
        PackedCorpusConfig(
            output_dir=data_root / subdir,
            corpus_name=subdir,
            tokenizer_path=tok_path,
            seq_len=8,
            max_train_tokens=512,
            dev_tokens=128,
            final_tokens=128,
            min_long_doc_tokens=200,
            max_long_docs=1,
            seed=7,
            shuffle_buffer_docs=8,
        ),
    )
    with pytest.raises(ValueError, match="Unsupported optimizer_mode"):
        _ = ScalingJobSpec.from_payload(
            {
                "run_name": "bad_opt",
                "model_kind": "aro",
                "model_cfg": {"vocab_size": 300},
                "corpus_subdir": subdir,
                "optimizer_mode": "invalid",
            }
        )
    spec_rms = ScalingJobSpec.from_payload(
        {
            "run_name": "rms_seg",
            "model_kind": "aro",
            "model_cfg": asdict(
                AROLMConfig(
                    vocab_size=300,
                    max_seq_len=16,
                    num_channels=4,
                    spatial_dim=4,
                    n_layers=1,
                    n_heads=2,
                    scalar_dim=0,
                    time_ruler_mode="linear",
                    attn_kernel="algebraic",
                    gate_mode="algebraic",
                    readout_mode="alg_gap",
                )
            ),
            "corpus_subdir": subdir,
            "target_steps": 2,
            "segment_steps": 2,
            "microbatch_size": 2,
            "grad_accum_steps": 1,
            "seq_len": 16,
            "eval_every": 2,
            "eval_batches": 1,
            "optimizer_mode": "per_point_rms_adamw",
            "emb_weight_decay": 0.0,
            "use_cuda_graph": False,
        }
    )
    seg_res = run_scaling_segment(spec_rms, data_root=data_root, output_root=tmp_path / "runs", device="cpu")
    assert seg_res.emb_geometry is not None
    assert seg_res.emb_geometry["cov_eff_rank"] > 0.0
    assert tok.get_vocab_size() > 0
    assert callable(build_curriculum_context)
    assert callable(generate_synth_example)


def test_stage_b_c4_alg_exp_readout_parity_and_static_session(tmp_path: Path) -> None:
    seed_all(401)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_exp",
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=2,
        witness_window=3,
    )
    model = AROLanguageModel(cfg).double().eval()
    assert not model.outputs_log_probs
    assert abs(float(model.log_gamma.item()) - inv_alg_positive(16.0)) <= 1e-6
    assert abs(float(alg_positive(model.log_gamma).item()) - 16.0) <= 1e-5

    ids = torch.randint(0, 32, (2, 8))
    targets = torch.randint(0, 32, (2, 8))
    logits = model.forward(ids)
    probs = model.forward_pure_probs(ids)
    ws = model.forward_with_workspace(ids)
    assert float((probs - torch.softmax(logits, dim=-1)).abs().max().item()) <= 1e-12
    assert float((ws.probs - probs).abs().max().item()) <= 1e-12
    assert float((ws.logits - logits).abs().max().item()) <= 1e-12

    loss_direct = float(model.forward_loss(ids, targets).item())
    loss_ce = float(
        compute_lm_loss(
            logits.reshape(-1, 32), targets.reshape(-1), already_log_probs=model.outputs_log_probs
        ).item()
    )
    loss_nll = float(
        torch.nn.functional.nll_loss(
            to_lm_log_probs(logits, already_log_probs=model.outputs_log_probs).reshape(-1, 32),
            targets.reshape(-1),
        ).item()
    )
    assert abs(loss_direct - loss_ce) <= 1e-12
    assert abs(loss_direct - loss_nll) <= 1e-12
    assert measure_sim_invariance_breakdown(model, ids, seed=11).max_error <= 1e-10
    assert measure_causal_leakage(model, ids) <= 1e-12

    assert model.supports_static_session
    session = StaticInferenceSession(model)
    assert float((session.forward_tail_probs(ids, n_tail=4) - probs[:, -4:]).abs().max().item()) <= 1e-11
    assert (
        float(
            (
                session.forward_tail_log_probs(ids, n_tail=4)
                - torch.log_softmax(logits[:, -4:], dim=-1)
            )
            .abs()
            .max()
            .item()
        )
        <= 1e-11
    )
    assert model.generate(ids[:, :4], max_new_tokens=2, temperature=0.0).shape == (2, 6)

    ckpt = tmp_path / "alg_exp.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.readout_mode == "alg_exp"
    assert float((loaded.forward(ids) - logits).abs().max().item()) <= 1e-12

    with pytest.raises(ValueError, match="Unsupported readout_mode"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "readout_mode": "bogus"})


def test_stage_b_c5_separate_scalar_qk_budget_and_invariants(tmp_path: Path) -> None:
    # Exact zero-parameter delta verification on canonical WF-M (15,356,734 params).
    _, base_raw = build_scaling_model_cfg("aro_wf", "m", spatial_dim=8, vocab_size=4096)
    base_cfg = AROLMConfig.from_dict(base_raw, strict=True, profile="scaling")
    c5_cfg = AROLMConfig.from_dict(
        {
            **base_raw,
            "scalar_separate_qk": True,
            "scalar_metric_head_dims": [27, 28, 27, 28, 27, 28, 27, 28],
        },
        strict=True,
        profile="scaling",
    )
    base_n = sum(p.numel() for p in AROLanguageModel(base_cfg).parameters())
    assert base_n == 15_356_734
    assert sum(p.numel() for p in AROLanguageModel(c5_cfg).parameters()) == base_n

    seed_all(402)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        scalar_metric_head_dims=(3, 5),
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=2,
        witness_window=3,
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.randint(0, 32, (2, 8))
    probs = model.forward_pure_probs(ids)
    assert measure_sim_invariance_breakdown(model, ids, seed=12).max_error <= 1e-10
    assert measure_causal_leakage(model, ids) <= 1e-12
    _, op_rep = audit_pure_forward_ops(
        lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert op_rep.transcendental_ops == ()
    assert model.supports_static_session
    session = StaticInferenceSession(model)
    assert float((session.forward_tail_probs(ids, n_tail=4) - probs[:, -4:]).abs().max().item()) <= 1e-12
    p_pref, st_pref = session.prefill(ids[:, :4], max_capacity=ids.shape[1])
    assert float((p_pref - probs[:, 3]).abs().max().item()) <= 1e-12
    for t in range(4, ids.shape[1]):
        assert float((session.decode_step_probs(ids[:, t : t + 1], st_pref) - probs[:, t]).abs().max().item()) <= 1e-12
    assert model.generate(ids[:, :4], max_new_tokens=2, temperature=0.0).shape == (2, 6)

    ckpt = tmp_path / "sep_qk.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, _ = load_lm_checkpoint(ckpt)
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.scalar_separate_qk
    assert loaded.cfg.scalar_metric_head_dims == (3, 5)
    assert float((loaded.forward_pure_probs(ids) - probs).abs().max().item()) <= 1e-12

    with pytest.raises(ValueError, match="scalar_metric_head_dims length"):
        _ = AROLanguageModel(
            AROLMConfig(
                vocab_size=32,
                num_channels=8,
                spatial_dim=4,
                n_layers=2,
                n_heads=2,
                scalar_dim=16,
                scalar_metric_head_dims=(3,),
            )
        )
    with pytest.raises(ValueError, match="scalar_metric_head_dim must be positive"):
        _ = AROLayer(
            AROLayerConfig(
                num_channels=8,
                n_heads=2,
                scalar_dim=16,
                scalar_separate_qk=True,
                scalar_metric_head_dim=0,
            )
        )


def test_stage_b_c5_separate_scalar_qk_forward_backward_parity() -> None:
    seed_all(404)
    layer = AROLayer(
        AROLayerConfig(
            num_channels=8,
            n_heads=2,
            scalar_dim=16,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            scalar_separate_qk=True,
            scalar_metric_head_dim=3,
        )
    ).double()
    sb0 = layer.attn.scalar_branch
    assert sb0 is not None
    assert sb0.w_s_metric is None
    assert sb0.w_s_q is not None
    assert sb0.w_s_k is not None
    assert sb0.s_metric_head_dim == 3
    assert sb0.s_head_dim == 8

    d2_in = torch.rand((2, 2, 6, 6), dtype=torch.float64, requires_grad=True)
    s_in = torch.randn((2, 6, 16), dtype=torch.float64, requires_grad=True)
    d2_out, sv_out = sb0.fuse_metric_sq(d2_in, s_in, torch.float64)
    g_got = torch.autograd.grad((d2_out * d2_out).sum() + (sv_out * sv_out).sum(), (d2_in, s_in))

    d2_ref_in = d2_in.detach().clone()
    d2_ref_in.requires_grad = True
    s_ref_in = s_in.detach().clone()
    s_ref_in.requires_grad = True
    sq_ref = sb0.w_s_q.forward(sb0.s_norm.forward(s_ref_in)).view(2, 6, 2, 3).permute(0, 2, 1, 3)
    sk_ref = sb0.w_s_k.forward(sb0.s_norm.forward(s_ref_in)).view(2, 6, 2, 3).permute(0, 2, 1, 3)
    sv_ref = sb0.w_s_v.forward(sb0.s_norm.forward(s_ref_in)).view(2, 6, 2, 8).permute(0, 2, 1, 3)
    d2_s_ref = ((sq_ref.unsqueeze(3) - sk_ref.unsqueeze(2)) ** 2).sum(dim=-1)
    assert float(torch.diagonal(d2_s_ref, dim1=-2, dim2=-1).min().item()) > 0.0
    d2_ref = (
        d2_ref_in
        + (alg_positive(sb0.log_lambda_s.to(torch.float64)).view(1, 2, 1, 1) ** 2) * d2_s_ref / 3.0
    )
    g_ref = torch.autograd.grad(
        (d2_ref * d2_ref).sum() + (sv_ref * sv_ref).sum(), (d2_ref_in, s_ref_in)
    )
    assert float((d2_out - d2_ref).abs().max().item()) <= 1e-11
    assert float((sv_out - sv_ref).abs().max().item()) <= 1e-12
    assert float((g_got[0] - g_ref[0]).abs().max().item()) <= 1e-11
    assert float((g_got[1] - g_ref[1]).abs().max().item()) <= 1e-11


def test_stage_b_c6_algebraic_gap_kernel_softmax_masks_and_grads() -> None:
    seed_all(403)
    kern = AlgebraicGapKernel(
        2, log2_power=4, midpoint_refinement=False, attn_weight_norm="softmax"
    ).double()
    for use_causal in (False, True):
        d2 = torch.rand((2, 2, 5, 5), dtype=torch.float64, requires_grad=True)
        mask = (
            torch.tril(torch.ones((5, 5), dtype=torch.bool)).view(1, 1, 5, 5)
            if use_causal
            else None
        )
        w = kern.weights(d2, kern.beta_raw, mask, assume_nonempty_rows=use_causal)
        beta_ref = alg_positive(kern.beta_raw.to(torch.float64)).view(1, 2, 1, 1)
        logits_ref = (-beta_ref * d2).masked_fill(~mask, float("-inf")) if mask is not None else -beta_ref * d2
        w_ref = torch.softmax(logits_ref, dim=-1)
        assert float((w - w_ref).abs().max().item()) <= 1e-12
        g_got = torch.autograd.grad((w * d2.detach()).sum(), (d2, kern.beta_raw))
        g_ref = torch.autograd.grad((w_ref * d2.detach()).sum(), (d2, kern.beta_raw))
        assert float((g_got[0] - g_ref[0]).abs().max().item()) <= 1e-12
        assert float((g_got[1] - g_ref[1]).abs().max().item()) <= 1e-12

    # Mask with an all-masked row (assume_nonempty_rows=False): exact zero output + finite grads!
    d2_c = torch.rand((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
    mask_empty = torch.tril(torch.ones((4, 4), dtype=torch.bool)).view(1, 1, 4, 4).clone()
    mask_empty[:, :, 0, :] = False
    w_c = kern.weights(d2_c, kern.beta_raw, mask_empty, assume_nonempty_rows=False)
    assert float(w_c[:, :, 0, :].abs().max().item()) <= 0.0
    assert float((w_c[:, :, 1:, :].sum(dim=-1) - 1.0).abs().max().item()) <= 1e-12
    g_c0, g_cb = torch.autograd.grad((w_c * w_c).sum(), (d2_c, kern.beta_raw))
    assert bool(torch.isfinite(g_c0).all().item())
    assert bool(torch.isfinite(g_cb).all().item())
    assert float(g_c0[:, :, 0, :].abs().max().item()) <= 0.0


def test_stage_b_c6_softmax_attention_model_and_validation(tmp_path: Path) -> None:
    seed_all(405)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_weight_norm="softmax",
        gate_mode="algebraic",
        readout_mode="alg_gap",
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.randint(0, 32, (2, 8))
    probs = model.forward_pure_probs(ids)
    assert measure_sim_invariance_breakdown(model, ids, seed=13).max_error <= 1e-10
    assert measure_causal_leakage(model, ids) <= 1e-12
    assert model.supports_static_session
    session = StaticInferenceSession(model)
    assert float((session.forward_tail_probs(ids, n_tail=4) - probs[:, -4:]).abs().max().item()) <= 1e-12
    p_pref, st_pref = session.prefill(ids[:, :4], max_capacity=ids.shape[1])
    assert float((p_pref - probs[:, 3]).abs().max().item()) <= 1e-12
    for t in range(4, ids.shape[1]):
        assert float((session.decode_step_probs(ids[:, t : t + 1], st_pref) - probs[:, t]).abs().max().item()) <= 1e-12

    ckpt = tmp_path / "attn_softmax.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, _ = load_lm_checkpoint(ckpt)
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.attn_weight_norm == "softmax"
    assert float((loaded.forward_pure_probs(ids) - probs).abs().max().item()) <= 1e-12

    with pytest.raises(ValueError, match="requires attn_kernel='algebraic'"):
        _ = AROLayer(
            AROLayerConfig(num_channels=8, n_heads=2, attn_kernel="exp_rbf", attn_weight_norm="softmax")
        )
    with pytest.raises(ValueError, match="Unsupported attn_weight_norm"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "attn_weight_norm": "bogus"})


def test_stage_b2_isolated_scalar_ffn_silu_activation_and_validation(tmp_path: Path) -> None:
    seed_all(407)
    base_kw: dict[str, object] = {
        "vocab_size": 32,
        "max_seq_len": 16,
        "num_channels": 8,
        "spatial_dim": 4,
        "n_layers": 2,
        "n_heads": 2,
        "scalar_dim": 16,
        "scalar_mult": 2,
        "time_ruler_mode": "linear",
        "use_bipolar_roles": True,
        "use_spatial_frame": True,
        "attn_kernel": "algebraic",
        "attn_weight_norm": "algebraic",
        "gate_mode": "algebraic",
        "readout_mode": "alg_gap",
    }
    cfg_silu = AROLMConfig.from_dict(
        {**base_kw, "scalar_ffn_activation": "silu"}, strict=True, profile="scaling"
    )
    assert AROLMConfig.from_dict(dict(base_kw), strict=True, profile="scaling").scalar_ffn_activation == "auto"
    assert (
        AROLMConfig.from_dict(
            {**base_kw, "scalar_ffn_activation": "algebraic"}, strict=True, profile="scaling"
        ).scalar_ffn_activation
        == "algebraic"
    )
    assert cfg_silu.scalar_ffn_activation == "silu"

    m_auto = AROLanguageModel(AROLMConfig.from_dict(dict(base_kw), strict=True, profile="scaling")).double().eval()
    m_alg = AROLanguageModel(
        AROLMConfig.from_dict({**base_kw, "scalar_ffn_activation": "algebraic"}, strict=True, profile="scaling")
    ).double().eval()
    m_silu = AROLanguageModel(cfg_silu).double().eval()
    _ = m_alg.load_state_dict(m_auto.state_dict())
    _ = m_silu.load_state_dict(m_auto.state_dict())
    assert sum(p.numel() for p in m_silu.parameters()) == sum(p.numel() for p in m_auto.parameters())

    ids = torch.randint(0, 32, (2, 8))
    p_auto = m_auto.forward_pure_probs(ids)
    p_silu, op_silu = audit_pure_forward_ops(
        lambda: m_silu.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert float((p_auto - m_alg.forward_pure_probs(ids)).abs().max().item()) <= 0.0
    assert op_silu.transcendental_ops == ("aten.silu.default",)
    assert op_silu.unexpected_dtypes == ()
    assert float((p_silu - p_auto).abs().max().item()) > 1e-6
    assert measure_sim_invariance_breakdown(m_silu, ids, seed=19).max_error <= 1e-10
    assert measure_causal_leakage(m_silu, ids) <= 1e-12
    assert (
        float((StaticInferenceSession(m_silu).forward_tail_probs(ids, n_tail=4) - p_silu[:, -4:]).abs().max().item())
        <= 1e-11
    )

    ckpt = tmp_path / "scalar_silu.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg_silu), "state_dict": m_silu.state_dict()}, ckpt)
    loaded, _ = load_lm_checkpoint(ckpt)
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.scalar_ffn_activation == "silu"
    assert float((loaded.forward_pure_probs(ids) - p_silu).abs().max().item()) <= 1e-12

    with pytest.raises(ValueError, match="Unsupported scalar_ffn_activation"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "scalar_ffn_activation": "gelu"})
    bad_cfg = AROLayerConfig(
        num_channels=8,
        n_heads=2,
        scalar_dim=8,
        scalar_ffn_activation=cast("Literal['auto', 'algebraic', 'silu']", cast("object", "gelu")),
    )
    with pytest.raises(ValueError, match="Unsupported scalar_ffn_activation"):
        _ = AROLayer(bad_cfg)


def _capture_scalar_ffn_consumed_activations(
    model: AROLanguageModel,
    ids: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], tuple[str, ...], int]:
    """Capture `(s_w12_out, s_w3_in)` per layer alongside scoped `aten.silu.default` count."""
    w12_outs: list[torch.Tensor] = []
    w3_ins: list[torch.Tensor] = []
    silu_calls = 0

    @final
    class _SiLUCountMode(TorchDispatchMode):
        @override
        def __torch_dispatch__(
            self,
            func: object,
            types: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            nonlocal silu_calls
            if str(func) == "aten.silu.default":
                silu_calls += 1
            callable_fn = cast("Callable[..., object]", func)
            return callable_fn(*args, **({} if kwargs is None else kwargs))

    with monkeypatch.context() as mp:
        for layer in model.aro_layers:
            ffn = layer.geom_ffn
            assert isinstance(ffn, GeometricEquivariantBlock)
            assert ffn.scalar_branch is not None
            orig_w12 = ffn.scalar_branch.s_w12.forward
            orig_w3 = ffn.scalar_branch.s_w3.forward

            def _wrap_w12(
                input: torch.Tensor,  # noqa: A002
                _orig: Callable[[torch.Tensor], torch.Tensor] = orig_w12,
            ) -> torch.Tensor:
                out = _orig(input)
                w12_outs.append(out.detach().clone())
                return out

            def _wrap_w3(
                input: torch.Tensor,  # noqa: A002
                _orig: Callable[[torch.Tensor], torch.Tensor] = orig_w3,
            ) -> torch.Tensor:
                w3_ins.append(input.detach().clone())
                return _orig(input)

            mp.setattr(ffn.scalar_branch.s_w12, "forward", _wrap_w12)
            mp.setattr(ffn.scalar_branch.s_w3, "forward", _wrap_w3)

        with _SiLUCountMode():
            _, audit = audit_pure_forward_ops(
                lambda: model.forward_pure_probs(ids),
                expected_dtype=model.token_emb.dtype,
            )
    assert len(w12_outs) == len(model.aro_layers)
    assert len(w3_ins) == len(model.aro_layers)
    assert audit.unexpected_dtypes == ()
    return list(zip(w12_outs, w3_ins, strict=True)), audit.transcendental_ops, silu_calls


def _build_silu_binding_models() -> tuple[AROLanguageModel, AROLanguageModel, AROLanguageModel]:
    """Build identical-init `(auto, algebraic, silu)` models matching Stage B.2b scalar Q/K layout."""
    base_kw: dict[str, object] = {
        "vocab_size": 32,
        "max_seq_len": 16,
        "num_channels": 8,
        "spatial_dim": 4,
        "n_layers": 3,
        "n_heads": 2,
        "scalar_dim": 16,
        "scalar_mult": 2,
        "scalar_separate_qk": True,
        "scalar_metric_head_dims": (7, 8, 7),
        "time_ruler_mode": "linear",
        "use_bipolar_roles": True,
        "use_spatial_frame": True,
        "attn_kernel": "algebraic",
        "attn_weight_norm": "algebraic",
        "gate_mode": "algebraic",
        "readout_mode": "alg_gap",
    }
    m_auto = AROLanguageModel(
        AROLMConfig.from_dict(dict(base_kw), strict=True, profile="scaling")
    ).double().eval()
    m_alg = AROLanguageModel(
        AROLMConfig.from_dict(
            {**base_kw, "scalar_ffn_activation": "algebraic"}, strict=True, profile="scaling"
        )
    ).double().eval()
    m_silu = AROLanguageModel(
        AROLMConfig.from_dict(
            {**base_kw, "scalar_ffn_activation": "silu"}, strict=True, profile="scaling"
        )
    ).double().eval()
    sd_auto = cast("dict[str, torch.Tensor]", m_auto.state_dict())
    sd_alg = cast("dict[str, torch.Tensor]", m_alg.state_dict())
    sd_silu = cast("dict[str, torch.Tensor]", m_silu.state_dict())
    assert list(sd_alg.keys()) == list(sd_auto.keys())
    assert list(sd_silu.keys()) == list(sd_auto.keys())
    for k, v in sd_auto.items():
        assert sd_alg[k].shape == v.shape
        assert sd_silu[k].shape == v.shape
    _ = m_alg.load_state_dict(sd_auto)
    _ = m_silu.load_state_dict(sd_auto)
    return m_auto, m_alg, m_silu


def _max_gated_activation_error(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    expect_silu: bool,
) -> float:
    errs: list[float] = []
    for w12_out, w3_in in pairs:
        a, b = w12_out.chunk(2, dim=-1)
        expected = fn.silu(a) * b if expect_silu else (a * alg_sigmoid(a)) * b
        errs.append(float((w3_in - expected).abs().max().item()))
    return max(errs)


def test_stage_b2_scalar_ffn_silu_consumed_activation_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind authorized SiLU to the actual tensor consumed by `s_w3` and reject unused substitute calls."""
    seed_all(409)
    m_auto, m_alg, m_silu = _build_silu_binding_models()
    ids = torch.randint(0, 32, (2, 8))

    # 1. Authorized SiLU mode: tensor consumed by s_w3 matches independent fn.silu(a) * b exactly
    #    on every layer while preserving algebraic vector gates and relative-norm features.
    silu_pairs, silu_trans, silu_calls = _capture_scalar_ffn_consumed_activations(
        m_silu, ids, monkeypatch
    )
    assert silu_trans == ("aten.silu.default",)
    assert silu_calls == len(m_silu.aro_layers)
    assert _max_gated_activation_error(silu_pairs, expect_silu=True) <= 1e-12
    assert _max_gated_activation_error(silu_pairs, expect_silu=False) > 1e-3

    # 2. Algebraic and auto modes consume exact algebraic gated activation with zero transcendentals.
    for m_pure in (m_auto, m_alg):
        pure_pairs, pure_trans, pure_calls = _capture_scalar_ffn_consumed_activations(
            m_pure, ids, monkeypatch
        )
        assert pure_trans == ()
        assert pure_calls == 0
        assert _max_gated_activation_error(pure_pairs, expect_silu=False) <= 1e-12

    # 3. Negative mutation: executing an unused fn.silu(a) while returning the algebraic gate still
    #    passes the op-count audit (exact count = n_layers) and MUST fail consumed-activation equivalence!
    def _unused_silu_substitute(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        _ = fn.silu(a)
        return (a * alg_sigmoid(a)) * b

    for layer in m_silu.aro_layers:
        ffn = layer.geom_ffn
        assert isinstance(ffn, GeometricEquivariantBlock)
        assert ffn.scalar_branch is not None
        monkeypatch.setattr(ffn.scalar_branch, "_gated_activation", _unused_silu_substitute)

    mut_pairs, mut_trans, mut_calls = _capture_scalar_ffn_consumed_activations(
        m_silu, ids, monkeypatch
    )
    assert mut_trans == ("aten.silu.default",)
    assert mut_calls == len(m_silu.aro_layers)
    assert _max_gated_activation_error(mut_pairs, expect_silu=True) > 1e-3
    assert _max_gated_activation_error(mut_pairs, expect_silu=False) <= 1e-12
