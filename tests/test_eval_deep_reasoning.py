"""Tests for the read-only Deep Reasoning evaluator, ablation identities, and CLI."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.deep_reasoning_interventions import clone_model_with_overrides
from aro.train.eval_deep_reasoning import (
    AblationRunConfig,
    EvalConditionSpec,
    evaluate_suite_condition,
    main,
    run_ablation_matrix,
)

if TYPE_CHECKING:
    from aro.data.deep_reasoning import DeepReasoningSuite

_TOKENIZER_PATH = str(Path(__file__).parent / "testdata" / "tokenizer.json")


def _make_aro(
    vocab_size: int,
    *,
    use_witness: bool = True,
    use_recursive: bool = True,
    use_contextual_struct: bool = True,
    max_seq_len: int = 128,
) -> AROLanguageModel:
    cfg = AROLMConfig(
        vocab_size=vocab_size,
        spatial_dim=4,
        num_channels=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        max_seq_len=max_seq_len,
        readout_mode="alg_gap",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        use_witness=use_witness,
        witness_heads=2,
        witness_match_channels=4,
        witness_hops=1 if use_witness else 0,
        use_recursive_mediator=use_recursive,
        recursive_channels=8,
        recursive_rounds=2,
        recursive_hops=1,
        recursive_struct_heads=2,
        recursive_use_addr_pointers=True,
        recursive_learned_boundary=True,
        recursive_evidence_gate=True,
        recursive_use_contextual_struct=use_contextual_struct,
    )
    model = AROLanguageModel(cfg)
    _ = model.eval()
    return model


def _make_gpt(vocab_size: int, *, max_seq_len: int = 16) -> StandardGPTBaseline:
    cfg = GPTConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=16,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
    )
    model = StandardGPTBaseline(cfg)
    _ = model.eval()
    return model


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.from_file(_TOKENIZER_PATH)


@pytest.fixture(scope="module")
def joins_suite(tok: Tokenizer) -> DeepReasoningSuite:
    return build_deep_reasoning_suite(
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=1,
            difficulty=2,
            seed=3,
        ),
        tok,
    )


def test_condition_metrics_match_direct_next_token_scoring(
    tok: Tokenizer, joins_suite: DeepReasoningSuite
) -> None:
    _ = torch.default_generator.manual_seed(0)
    aro = _make_aro(tok.get_vocab_size(), max_seq_len=128)
    rep = evaluate_suite_condition(
        aro,
        tok,
        joins_suite,
        EvalConditionSpec("aro", "default", include_query_only=True),
    )

    def _margin(prompt: str, ok_id: int, bad_id: int) -> float:
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
        with torch.no_grad():
            lp = to_lm_log_probs(
                aro.forward(ids), already_log_probs=aro.outputs_log_probs
            )[(0, -1)]
        return float(lp[ok_id] - lp[bad_id])

    examples = [ex for g in joins_suite.groups for ex in g.examples]
    margins = [
        _margin(ex.prompt, ex.correct_token_id, ex.foil_token_id) for ex in examples
    ]
    q_margins = [
        _margin(ex.question_text, ex.correct_token_id, ex.foil_token_id)
        for ex in examples
    ]
    assert rep.metrics.num_examples == len(examples)
    assert rep.metrics.question_acc == pytest.approx(
        sum(m > 0 for m in margins) / len(margins)
    )
    assert rep.metrics.mean_margin == pytest.approx(
        sum(margins) / len(margins), abs=1e-5
    )
    assert rep.query_only_acc == pytest.approx(
        sum(m > 0 for m in q_margins) / len(q_margins)
    )
    assert rep.max_prompt_tokens == max(ex.total_tokens for ex in examples)
    assert rep.is_context_extrapolation is False


def test_ablation_identities_and_gpt_context_extrapolation(
    tok: Tokenizer, joins_suite: DeepReasoningSuite
) -> None:
    aro = _make_aro(tok.get_vocab_size(), max_seq_len=16)
    gpt = _make_gpt(tok.get_vocab_size(), max_seq_len=16)

    # Identity 1: with a single construction round, recursive access has nothing to read.
    r_t1_on = evaluate_suite_condition(
        aro,
        tok,
        joins_suite,
        EvalConditionSpec(
            "aro",
            "t1_on",
            options=RecursiveRunOptions(n_rounds=1, n_hops=1, recursive_access=True),
        ),
    )
    r_t1_off = evaluate_suite_condition(
        aro,
        tok,
        joins_suite,
        EvalConditionSpec(
            "aro",
            "t1_off",
            options=RecursiveRunOptions(n_rounds=1, n_hops=1, recursive_access=False),
        ),
    )
    assert r_t1_on.metrics.mean_margin == pytest.approx(
        r_t1_off.metrics.mean_margin, abs=1e-5
    )
    # Prompts are longer than the declared 16-token context.
    assert r_t1_on.is_context_extrapolation is True

    # Identity 2: H=0 matches removing the recursive branch (Flat Witness alone).
    r_h0 = evaluate_suite_condition(
        aro,
        tok,
        joins_suite,
        EvalConditionSpec(
            "aro", "h0", options=RecursiveRunOptions(n_rounds=2, n_hops=0)
        ),
    )
    aro_no_rec = clone_model_with_overrides(aro)
    aro_no_rec.recursive_branch = None
    r_flat = evaluate_suite_condition(
        aro_no_rec, tok, joins_suite, EvalConditionSpec("aro", "flat")
    )
    assert r_h0.metrics.mean_margin == pytest.approx(
        r_flat.metrics.mean_margin, abs=1e-5
    )

    # A GPT baseline gets a single default report with the query-only baseline and no ARO telemetry.
    r_gpt = run_ablation_matrix(gpt, tok, joins_suite, checkpoint_label="gpt")
    assert [r.condition_label for r in r_gpt] == ["default"]
    assert r_gpt[0].is_context_extrapolation is True
    assert r_gpt[0].query_only_acc is not None
    assert r_gpt[0].telemetry is None


def test_evaluation_rejects_parameter_mutation(
    tok: Tokenizer, joins_suite: DeepReasoningSuite, monkeypatch: pytest.MonkeyPatch
) -> None:
    aro = _make_aro(tok.get_vocab_size(), max_seq_len=16)
    orig_fwd = aro.forward

    # Fault injection: a forward pass that illegally updates the weights it reads.
    def _mutating_fwd(
        token_ids: torch.Tensor,
        *,
        emb_override: torch.Tensor | None = None,
        output_emb_override: torch.Tensor | None = None,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            _ = aro.token_emb.add_(1.0)
        return orig_fwd(
            token_ids,
            emb_override=emb_override,
            output_emb_override=output_emb_override,
            recursive_options=recursive_options,
        )

    monkeypatch.setattr(aro, "forward", _mutating_fwd)
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = evaluate_suite_condition(
            aro, tok, joins_suite, EvalConditionSpec("aro", "mut")
        )


def test_ablation_matrix_covers_requested_sweeps_and_branch_controls(
    tok: Tokenizer,
) -> None:
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "atomic", split="template_transfer", num_groups=1, difficulty=1, seed=4
        ),
        tok,
    )
    coexist = _make_aro(
        tok.get_vocab_size(),
        use_witness=True,
        use_recursive=True,
        use_contextual_struct=True,
    )
    reps = run_ablation_matrix(
        coexist,
        tok,
        suite,
        checkpoint_label="coexist",
        ablation_cfg=AblationRunConfig(
            rounds_sweep=(0, 1, 2),
            hops_sweep=(0, 1, 2),
            include_access_false=True,
            include_branch_controls=True,
            include_query_only=True,
            include_telemetry=True,
            include_endpoint_scores=True,
        ),
    )
    labels = {r.condition_label for r in reps}
    # T=0 has no recursive access to disable, and H=1 at the trained T is already in the rounds sweep.
    assert labels == {
        "T0_H1_recTrue",
        "T1_H1_recTrue",
        "T1_H1_recFalse",
        "T2_H1_recTrue",
        "T2_H1_recFalse",
        "T2_H0_recTrue",
        "T2_H2_recTrue",
        "flat_disabled",
        "both_branches_disabled",
        "contextual_struct_disabled",
    }
    assert len(reps) == len(labels)
    # Telemetry and the query-only baseline are only collected at the trained depth.
    for rep in reps:
        is_trained = rep.condition_label == "T2_H1_recTrue"
        assert (rep.telemetry is not None) == is_trained
        assert (rep.query_only_acc is not None) == is_trained
    assert all(
        r.metrics.endpoint_acc is not None
        for r in reps
        if r.condition_label.startswith("T1_")
    )

    # No witness, no contextual struct, access_false disabled, branch_controls disabled, trained_t not in rounds_sweep
    rec_only = _make_aro(
        tok.get_vocab_size(),
        use_witness=False,
        use_recursive=True,
        use_contextual_struct=False,
    )
    reps_min = run_ablation_matrix(
        rec_only,
        tok,
        suite,
        checkpoint_label="rec_only",
        ablation_cfg=AblationRunConfig(
            rounds_sweep=(1,),
            hops_sweep=(1,),
            include_access_false=False,
            include_branch_controls=False,
            include_query_only=False,
            include_telemetry=False,
            include_endpoint_scores=False,
        ),
    )
    assert [r.condition_label for r in reps_min] == ["T1_H1_recTrue", "T2_H1_recTrue"]
    assert all(r.metrics.endpoint_acc is None and r.telemetry is None for r in reps_min)

    # Without a witness layer or contextual struct there are no branch controls to add.
    reps_nb = run_ablation_matrix(
        rec_only,
        tok,
        suite,
        checkpoint_label="rec_only",
        ablation_cfg=AblationRunConfig(
            rounds_sweep=(2,),
            hops_sweep=(),
            include_access_false=False,
            include_branch_controls=True,
        ),
    )
    assert [r.condition_label for r in reps_nb] == ["T2_H1_recTrue"]

    # Flat-only ARO model gets default + flat_disabled when include_branch_controls=True, and only default when False
    flat_only = _make_aro(tok.get_vocab_size(), use_witness=True, use_recursive=False)
    reps_flat = run_ablation_matrix(flat_only, tok, suite, checkpoint_label="flat_only")
    assert [r.condition_label for r in reps_flat] == ["default", "flat_disabled"]
    reps_flat_nobc = run_ablation_matrix(
        flat_only,
        tok,
        suite,
        checkpoint_label="flat_only",
        ablation_cfg=AblationRunConfig(include_branch_controls=False),
    )
    assert [r.condition_label for r in reps_flat_nobc] == ["default"]


def test_ablation_matrix_reports_trained_depth_for_multi_hop_models(
    tok: Tokenizer,
) -> None:
    """A model trained at H=2 still gets its query-only baseline and telemetry, at T2_H2."""
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig("atomic", split="template_transfer", num_groups=1, difficulty=1, seed=4),
        tok,
    )
    base = _make_aro(tok.get_vocab_size(), use_witness=False, use_contextual_struct=False)
    two_hop = AROLanguageModel(replace(base.cfg, recursive_hops=2)).eval()
    for hops_sweep in ((1, 2), ()):
        reps = run_ablation_matrix(
            two_hop,
            tok,
            suite,
            checkpoint_label="h2",
            ablation_cfg=AblationRunConfig(
                rounds_sweep=(2,), hops_sweep=hops_sweep, include_access_false=False, include_branch_controls=False
            ),
        )
        labels = [r.condition_label for r in reps]
        assert labels[-1] == "T2_H2_recTrue"
        assert len(labels) == len(set(labels))
        for rep in reps:
            is_trained = rep.condition_label == "T2_H2_recTrue"
            assert (rep.telemetry is not None) == is_trained
            assert (rep.query_only_acc is not None) == is_trained


def test_cli_main_end_to_end_and_parser_errors(tok: Tokenizer, tmp_path: Path) -> None:
    model = _make_aro(tok.get_vocab_size())
    ckpt_path = tmp_path / "tiny_aro.pt"
    torch.save(
        {
            "model_kind": "aro",
            "model_cfg": asdict(model.cfg),
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    story = "Warm wind moved across the hillside slowly. Gentle light shimmered over the silent lawn. Clear clouds floated high above the valley. Soft music drifted gently into the evening. Morning dew sparkled along the open lane. Quiet waves rolled steadily toward the cove."
    s_ids = tok.encode(story).ids
    val_bin = tmp_path / "val.bin"
    torch.tensor(
        [*s_ids, 0, *s_ids, 0, *s_ids, 0, *s_ids], dtype=torch.int16
    ).numpy().tofile(val_bin)

    out_json = tmp_path / "out" / "eval.json"
    rc = main(
        [
            "--checkpoints",
            str(ckpt_path),
            "--tasks",
            "atomic,long_retrieval",
            "--lengths",
            "64",
            "--rounds",
            "2",
            "--hops",
            "0,1",
            "--difficulty",
            "1",
            "--split",
            "template_transfer",
            "--pool-split",
            "test",
            "--num-worlds",
            "1",
            "--tokenizer",
            _TOKENIZER_PATH,
            "--val-bin",
            str(val_bin),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    data = cast(
        "dict[str, list[dict[str, object]]]",
        json.loads(out_json.read_text(encoding="utf-8")),
    )
    reports = data["reports"]
    assert {r["checkpoint_label"] for r in reports} == {"tiny_aro"}
    suite_names = {str(r["suite_name"]) for r in reports}
    assert len(suite_names) == 2
    assert any(name.startswith("atomic") for name in suite_names)
    assert any(name.startswith("long_retrieval") for name in suite_names)
    for name in suite_names:
        labels = {r["condition_label"] for r in reports if r["suite_name"] == name}
        assert {"T2_H1_recTrue", "T2_H1_recFalse", "T2_H0_recTrue"} <= labels

    # Run without --val-bin and pool-split=dev
    out_dev = tmp_path / "eval_dev.json"
    rc2 = main(
        [
            "--checkpoints",
            str(ckpt_path),
            "--tasks",
            "atomic",
            "--lengths",
            "64",
            "--rounds",
            "2",
            "--hops",
            "1",
            "--pool-split",
            "dev",
            "--num-worlds",
            "1",
            "--tokenizer",
            _TOKENIZER_PATH,
            "--output",
            str(out_dev),
        ]
    )
    assert rc2 == 0

    # Parser validation error branches
    for bad_args, msg in [
        (["--tasks", "bogus"], "Unknown task family"),
        (["--split", "bogus"], "Unknown split"),
        (["--pool-split", "bogus"], "Unknown pool split"),
    ]:
        with pytest.raises(ValueError, match=msg):
            _ = main(
                [
                    "--checkpoints",
                    str(ckpt_path),
                    "--tokenizer",
                    _TOKENIZER_PATH,
                    "--output",
                    str(out_dev),
                    *bad_args,
                ]
            )
