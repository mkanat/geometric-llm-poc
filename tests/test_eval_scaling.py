"""Tests for the fast Tier B scaling evaluator, doc long-context probe, and geometric observables."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.scaling_corpus import PackedCorpusConfig, pack_document_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.eval_deep_reasoning import EvalConditionSpec, evaluate_suite_condition
from aro.train.eval_scaling import (
    FastLMPanelConfig,
    LongContextConfig,
    TierBSnapshotConfig,
    evaluate_doc_long_context,
    evaluate_fast_lm_panel,
    evaluate_subspace_pruning,
    evaluate_suite_batched_fast,
    main,
    measure_geometric_observables,
    run_tier_b_snapshot,
)
from aro.train.scaling_runner import ScalingJobSpec, save_inference_checkpoint
from aro.train.train_lm import load_token_tensor

if TYPE_CHECKING:
    from aro.data.scaling_corpus import PackedCorpusManifest
    from aro.train.scaling_runner import ModelKind

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _tiny_aro(
    vocab_size: int,
    *,
    use_recursive: bool = True,
    attn_kernel: str = "algebraic",
    recursive_evidence_gate: bool = True,
    recursive_hops: int = 1,
) -> AROLanguageModel:
    seed_all(11)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            spatial_dim=4,
            num_channels=12,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            max_seq_len=32,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic" if attn_kernel == "algebraic" else "exp_rbf",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=use_recursive,
            witness_match_channels=4,
            witness_hops=1,
            use_recursive_mediator=use_recursive,
            recursive_channels=8,
            recursive_rounds=3,
            recursive_hops=recursive_hops,
            recursive_evidence_gate=recursive_evidence_gate,
            recursive_use_contextual_struct=True,
        )
    )
    _ = model.eval()
    return model


def _tiny_gpt(vocab_size: int) -> StandardGPTBaseline:
    seed_all(13)
    model = StandardGPTBaseline(
        GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=32,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    )
    _ = model.eval()
    return model


def _ints(t: torch.Tensor) -> list[int]:
    return [int(v) for v in t.reshape(-1)]


def _direct_log_probs(
    model: AROLanguageModel | StandardGPTBaseline, ids: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        if isinstance(model, AROLanguageModel):
            return to_lm_log_probs(
                model.forward(ids), already_log_probs=model.outputs_log_probs
            )
        return torch.log_softmax(model.forward(ids).double(), dim=-1)


def _tail_nll(
    model: AROLanguageModel | StandardGPTBaseline, x: list[int], y: list[int]
) -> torch.Tensor:
    """Per-target NLL of `y` scored at the last `len(y)` positions of input `x`."""
    lps = _direct_log_probs(model, torch.tensor([x], dtype=torch.long))[0, -len(y) :]
    return -lps.gather(-1, torch.tensor(y, dtype=torch.long).unsqueeze(-1)).squeeze(-1)


def _reference_window_scores(
    model: AROLanguageModel, data: torch.Tensor, seq_len: int, n_targets: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score non-overlapping windows in order and keep the first `n_targets` per-target results."""
    nll_parts: list[torch.Tensor] = []
    hit_parts: list[torch.Tensor] = []
    for w in range(-(-n_targets // seq_len)):
        x = data[w * seq_len : (w + 1) * seq_len]
        y = data[w * seq_len + 1 : (w + 1) * seq_len + 1]
        lps = _direct_log_probs(model, x.unsqueeze(0))[0]
        nll_parts.append(-lps.gather(-1, y.unsqueeze(-1)).squeeze(-1))
        hit_parts.append(lps.argmax(dim=-1) == y)
    return torch.cat(nll_parts)[:n_targets].double(), torch.cat(hit_parts)[:n_targets]


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TOKENIZER_PATH))


@pytest.fixture(scope="module")
def eval_corpus(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, PackedCorpusManifest]:
    base_sent = "The little dog walked beside the warm river while Mary carried a small green basket. "
    corpus_dir = tmp_path_factory.mktemp("eval_scaling") / "corpus"
    docs = [f"Doc {idx}: " + (base_sent * 12) for idx in range(12)]
    manifest = pack_document_corpus(
        docs,
        PackedCorpusConfig(
            output_dir=corpus_dir,
            corpus_name="eval_test",
            tokenizer_path=_TOKENIZER_PATH,
            seq_len=16,
            max_train_tokens=256,
            dev_tokens=256,
            final_tokens=128,
            min_long_doc_tokens=80,
            max_long_docs=4,
            seed=5,
            shuffle_buffer_docs=4,
        ),
    )
    return corpus_dir, manifest


def test_batched_fast_matches_reference_deep_reasoning_exact(tok: Tokenizer) -> None:
    vocab_size = tok.get_vocab_size()
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            family="compositional_joins",
            split="template_transfer",
            pool_split="dev",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            seed=42,
        ),
        tok,
    )

    aro_c = _tiny_aro(vocab_size, use_recursive=True, recursive_evidence_gate=True).to(
        dtype=torch.float64
    )
    fast_res = evaluate_suite_batched_fast(
        aro_c, tok, suite, batch_size=3, sweep_recursive=True
    )
    checks: list[tuple[str, RecursiveRunOptions, bool]] = [
        (
            "T3_H0_recTrue",
            RecursiveRunOptions(n_rounds=3, n_hops=0, recursive_access=True),
            False,
        ),
        (
            "T3_H1_recTrue",
            RecursiveRunOptions(n_rounds=3, n_hops=1, recursive_access=True),
            True,
        ),
        (
            "T3_H2_recTrue",
            RecursiveRunOptions(n_rounds=3, n_hops=2, recursive_access=True),
            True,
        ),
        (
            "T3_H3_recTrue",
            RecursiveRunOptions(n_rounds=3, n_hops=3, recursive_access=True),
            True,
        ),
        (
            "T1_H1_recTrue",
            RecursiveRunOptions(n_rounds=1, n_hops=1, recursive_access=True),
            True,
        ),
        (
            "T2_H1_recTrue",
            RecursiveRunOptions(n_rounds=2, n_hops=1, recursive_access=True),
            True,
        ),
        (
            "T3_H1_recFalse",
            RecursiveRunOptions(n_rounds=3, n_hops=1, recursive_access=False),
            True,
        ),
    ]
    for cond_name, opt, has_ep in checks:
        ref = evaluate_suite_condition(
            aro_c,
            tok,
            suite,
            EvalConditionSpec("aro", cond_name, options=opt, include_endpoint=has_ep),
        )
        got = fast_res[cond_name]
        assert got.question_acc == pytest.approx(ref.metrics.question_acc, abs=1e-12)
        assert got.candidate_set_acc == pytest.approx(
            ref.metrics.candidate_set_acc, abs=1e-12
        )
        assert got.mean_margin == pytest.approx(ref.metrics.mean_margin, abs=1e-11)
        assert got.constituent_acc == pytest.approx(
            ref.metrics.constituent_acc, abs=1e-12
        )
        if has_ep:
            assert got.endpoint_acc == pytest.approx(
                ref.metrics.endpoint_acc, abs=1e-12
            )

    aro_no_eg = _tiny_aro(
        vocab_size, use_recursive=True, recursive_evidence_gate=False
    ).to(dtype=torch.float64)
    opt_h3 = RecursiveRunOptions(n_rounds=3, n_hops=3, recursive_access=True)
    ref_no_eg = evaluate_suite_condition(
        aro_no_eg, tok, suite, EvalConditionSpec("aro", "h3", options=opt_h3)
    )
    fast_no_eg = evaluate_suite_batched_fast(aro_no_eg, tok, suite, batch_size=4)[
        "T3_H3_recTrue"
    ]
    assert fast_no_eg.mean_margin == pytest.approx(
        ref_no_eg.metrics.mean_margin, abs=1e-11
    )

    gpt = _tiny_gpt(vocab_size).to(dtype=torch.float64)
    fast_gpt = evaluate_suite_batched_fast(gpt, tok, suite, batch_size=3)
    ref_gpt = evaluate_suite_condition(
        gpt, tok, suite, EvalConditionSpec("gpt", "default")
    )
    assert set(fast_gpt) == {"default"}
    assert fast_gpt["default"].mean_margin == pytest.approx(
        ref_gpt.metrics.mean_margin, abs=1e-11
    )
    assert fast_gpt["default"].question_acc == pytest.approx(
        ref_gpt.metrics.question_acc, abs=1e-12
    )


def test_fast_lm_panel_scores_first_targets_exactly(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest]
) -> None:
    corpus_dir, manifest = eval_corpus
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename).to(torch.long)
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    seq_len, n_targets = 16, 40
    freq_ids = frozenset(_ints(dev_data[:8]))

    rep = evaluate_fast_lm_panel(
        model,
        dev_data,
        manifest,
        FastLMPanelConfig(
            num_targets=n_targets,
            seq_len=seq_len,
            batch_size=2,
            freq_token_ids=freq_ids,
        ),
    )

    nll, hits = _reference_window_scores(model, dev_data, seq_len, n_targets)
    targets = dev_data[1 : n_targets + 1]
    is_freq = torch.tensor([t in freq_ids for t in _ints(targets)])
    assert bool(is_freq.any())
    assert bool((~is_freq).any())

    assert rep.num_targets == n_targets
    assert rep.mean_nll == pytest.approx(float(nll.mean()), rel=1e-6)
    assert rep.ppl == pytest.approx(math.exp(rep.mean_nll), rel=1e-9)
    assert rep.next_token_acc == pytest.approx(float(hits.double().mean()), abs=1e-12)
    assert rep.freq_token_nll == pytest.approx(float(nll[is_freq].mean()), rel=1e-6)
    assert rep.rare_token_nll == pytest.approx(float(nll[~is_freq].mean()), rel=1e-6)


def test_fast_lm_panel_dynamic_buckets_report_zero_for_empty_buckets(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest]
) -> None:
    _, manifest = eval_corpus
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    small = FastLMPanelConfig(num_targets=16, seq_len=16, batch_size=1)

    # A single observed token is "frequent", leaving the rare bucket empty.
    const = evaluate_fast_lm_panel(
        model, torch.full((33,), 7, dtype=torch.long), manifest, small
    )
    assert const.rare_token_nll == pytest.approx(0.0, abs=0.0)
    assert const.freq_token_nll == pytest.approx(const.mean_nll, rel=1e-9)

    # Tokens seen once are rare; the scored prefix contains no frequent tokens.
    rare_first = torch.cat([torch.arange(1, 18), torch.arange(100, 600).repeat(5)])
    rare = evaluate_fast_lm_panel(model, rare_first, manifest, small)
    assert rare.freq_token_nll == pytest.approx(0.0, abs=0.0)
    assert rare.rare_token_nll == pytest.approx(rare.mean_nll, rel=1e-9)


def test_fast_lm_panel_short_dev_tail_and_exact_bytes(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest]
) -> None:
    corpus_dir, manifest = eval_corpus
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename).to(torch.long)
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    short = dev_data[:10]
    two_bytes = (2,) * tok.get_vocab_size()

    # Data shorter than one window is still scored as a single tail window.
    rep = evaluate_fast_lm_panel(
        model,
        short,
        manifest,
        FastLMPanelConfig(num_targets=9, seq_len=16, token_byte_lengths=two_bytes),
    )
    expected = _tail_nll(model, _ints(short[:-1]), _ints(short[1:]))
    assert rep.num_targets == 9
    assert rep.mean_nll == pytest.approx(float(expected.double().mean()), rel=1e-6)
    assert rep.bpb_kind == "exact_target_bytes"
    assert rep.bpb == pytest.approx(rep.mean_nll / (2.0 * math.log(2.0)), rel=1e-9)

    with pytest.raises(ValueError, match="Exhausted dev_data"):
        _ = evaluate_fast_lm_panel(
            model,
            short,
            manifest,
            FastLMPanelConfig(num_targets=32, seq_len=16, token_byte_lengths=two_bytes),
        )


@pytest.mark.parametrize(
    ("use_recursive", "use_gram_ffn"), [(False, False), (True, False), (False, True)]
)
def test_doc_long_context_intact_nll_matches_direct_scoring(
    tok: Tokenizer,
    eval_corpus: tuple[Path, PackedCorpusManifest],
    *,
    use_recursive: bool,
    use_gram_ffn: bool,
) -> None:
    """Static-session and eager-fallback models both score exactly like a direct forward."""
    corpus_dir, manifest = eval_corpus
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=use_recursive)
    if use_gram_ffn:
        seed_all(11)
        model = AROLanguageModel(replace(model.cfg, use_gram_ffn=True)).eval()
    assert model.supports_static_session == (not use_recursive and not use_gram_ffn)
    long_path = corpus_dir / "long_docs.json"
    lengths, window = (16, 32), 8
    rep = evaluate_doc_long_context(
        model,
        long_path,
        manifest,
        LongContextConfig(lengths=lengths, target_window=window, max_docs=2),
    )
    docs = [
        [int(t) for t in cast("list[int]", d["token_ids"])][: max(lengths) + 1]
        for d in cast(
            "list[dict[str, object]]", json.loads(long_path.read_text(encoding="utf-8"))
        )[:2]
    ]
    assert rep.num_docs == 2
    assert rep.total_targets == 2 * window
    for res in rep.results:
        expected = sum(
            float(
                _tail_nll(model, d[-(res.context_len + 1) : -1], d[-window:])
                .double()
                .mean()
            )
            for d in docs
        ) / len(docs)
        assert res.intact_nll == pytest.approx(expected, rel=1e-5)
        assert res.g_context == pytest.approx(rep.base_nll - res.intact_nll, abs=1e-12)
    # The shortest length is the baseline, so it has no distant prefix to corrupt.
    assert rep.results[0].g_distant == pytest.approx(0.0, abs=1e-12)


def test_doc_long_context_skips_short_docs_and_caps_doc_count(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest], tmp_path: Path
) -> None:
    corpus_dir, manifest = eval_corpus
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    long_path = corpus_dir / "long_docs.json"
    lcfg = LongContextConfig(lengths=(16, 32), target_window=8, max_docs=2)
    assert evaluate_doc_long_context(model, long_path, manifest, lcfg).num_docs == 2
    one_doc_cfg = LongContextConfig(lengths=(16, 32), target_window=8, max_docs=1)
    assert (
        evaluate_doc_long_context(model, long_path, manifest, one_doc_cfg).num_docs == 1
    )

    orig_docs = cast(
        "list[dict[str, object]]", json.loads(long_path.read_text(encoding="utf-8"))
    )
    mixed_path = tmp_path / "mixed_long.json"
    short_doc = {
        "doc_id": 99,
        "num_tokens": 5,
        "num_utf8_bytes": 5,
        "token_ids": [1, 2, 3, 4, 5],
    }
    _ = mixed_path.write_text(json.dumps([short_doc, *orig_docs[:1]]), encoding="utf-8")
    assert evaluate_doc_long_context(model, mixed_path, manifest, lcfg).num_docs == 1

    # The default lengths reach 1024 tokens, which none of the tiny documents have.
    with pytest.raises(ValueError, match="No documents"):
        _ = evaluate_doc_long_context(model, long_path, manifest)


def test_geometric_observables_invariants(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest]
) -> None:
    corpus_dir, manifest = eval_corpus
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename).to(torch.long)
    xb = dev_data[:32].view(2, 16)
    yb = dev_data[1:33].view(2, 16)
    vocab_size = tok.get_vocab_size()

    aro_c = _tiny_aro(vocab_size, use_recursive=True)
    g_c = measure_geometric_observables(
        aro_c, xb, yb, tokenizer=tok, answerable_prompts=("Mary saw Bob.",)
    )
    assert g_c is not None
    # Participation-ratio effective dimension is bounded by the spatial dimension.
    assert 0.0 < g_c.spatial_effective_dim <= aro_c.cfg.spatial_dim + 1e-9
    assert g_c.sim_invariance_error < 1e-3

    g_no_tok = measure_geometric_observables(aro_c, xb, yb, tokenizer=None)
    assert g_no_tok is not None
    assert g_no_tok.answerable_write_gate == pytest.approx(0.0, abs=0.0)
    assert g_no_tok.unanswerable_write_gate == pytest.approx(0.0, abs=0.0)
    g_no_answerable = measure_geometric_observables(
        aro_c, xb, yb, tokenizer=tok, answerable_prompts=()
    )
    assert g_no_answerable is not None
    assert g_no_answerable.answerable_write_gate == pytest.approx(0.0, abs=0.0)
    assert g_no_answerable.unanswerable_write_gate == pytest.approx(
        g_c.unanswerable_write_gate
    )

    g_h0 = measure_geometric_observables(
        _tiny_aro(vocab_size, recursive_hops=0), xb, yb
    )
    assert g_h0 is not None
    assert g_h0.recursive_endpoint_dispersion == pytest.approx(0.0, abs=0.0)

    aro_rbf = _tiny_aro(vocab_size, use_recursive=False, attn_kernel="exp_rbf")
    with torch.no_grad():
        _ = aro_rbf.token_emb.zero_()
    g_zero = measure_geometric_observables(aro_rbf, xb, yb)
    assert g_zero is not None
    assert g_zero.spatial_effective_dim == pytest.approx(0.0)
    assert g_zero.prose_write_gate == pytest.approx(0.0, abs=0.0)

    assert measure_geometric_observables(_tiny_gpt(vocab_size), xb, yb) is None


def test_subspace_pruning_full_rank_projection_is_lossless(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest]
) -> None:
    corpus_dir, manifest = eval_corpus
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    full_dim = model.cfg.spatial_dim
    pruned = evaluate_subspace_pruning(
        model, dev_data, (2, full_dim), num_windows=2, seq_len=16
    )
    assert [p.keep_dim for p in pruned] == [2, full_dim]
    assert pruned[1].principal_delta == pytest.approx(0.0, abs=1e-5)
    assert pruned[1].random_delta == pytest.approx(0.0, abs=1e-5)
    for bad_k in (0, full_dim + 1):
        with pytest.raises(ValueError, match="keep_dim"):
            _ = evaluate_subspace_pruning(
                model, dev_data, (bad_k,), num_windows=2, seq_len=16
            )


def test_blend_recursive_output_requires_recursive_branch(tok: Tokenizer) -> None:
    model = _tiny_aro(tok.get_vocab_size(), use_recursive=False)
    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = model.blend_recursive_output(
            torch.zeros((1, 2, 12, 4)), torch.zeros((1, 2, 12, 4)), torch.zeros((1, 2))
        )


@pytest.mark.parametrize("kind", ["aro", "gpt"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scaling_checkpoint_roundtrip_preserves_outputs(
    tok: Tokenizer, tmp_path: Path, kind: ModelKind, dtype: torch.dtype
) -> None:
    model = (
        _tiny_aro(tok.get_vocab_size())
        if kind == "aro"
        else _tiny_gpt(tok.get_vocab_size())
    ).to(dtype)
    ckpt = tmp_path / f"{kind}.pt"
    save_inference_checkpoint(
        ckpt, model, ScalingJobSpec(kind, kind, asdict(model.cfg), "c"), {"step": 1}
    )
    loaded_ckpt = load_checkpoint(ckpt)
    loaded = loaded_ckpt.model
    assert loaded_ckpt.kind == kind
    assert loaded_ckpt.payload["summary"] == {"step": 1}
    assert type(loaded) is type(model)
    assert loaded.token_emb.dtype == dtype
    ids = torch.tensor(
        [tok.encode("The dog saw Mary near the river.").ids], dtype=torch.long
    )
    torch.testing.assert_close(
        _direct_log_probs(loaded, ids),
        _direct_log_probs(model, ids),
        rtol=0.0,
        atol=0.0,
    )


def test_tier_b_snapshot_writes_report_and_evaluates_available_babi(
    tok: Tokenizer, eval_corpus: tuple[Path, PackedCorpusManifest], tmp_path: Path
) -> None:
    corpus_dir, _ = eval_corpus
    babi_dir = tmp_path / "babi"
    babi_dir.mkdir()
    _ = (babi_dir / "qa1_single-supporting-fact_train.txt").write_text(
        "1 Mary moved to the kitchen.\n2 Where is Mary?\tkitchen\t1\n", encoding="utf-8"
    )
    aro_c = _tiny_aro(tok.get_vocab_size(), use_recursive=True)
    aro_ckpt = tmp_path / "aro_c.pt"
    save_inference_checkpoint(
        aro_ckpt,
        aro_c,
        ScalingJobSpec("aro_c", "aro", asdict(aro_c.cfg), "c"),
        {"step": 1},
    )
    out_json = tmp_path / "out" / "snap.json"
    snap = run_tier_b_snapshot(
        aro_ckpt,
        TierBSnapshotConfig(
            corpus_dir=corpus_dir,
            tokenizer_path=_TOKENIZER_PATH,
            num_lm_targets=32,
            lm_seq_len=16,
            lm_batch_size=2,
            long_doc_lengths=(16, 32),
            long_doc_max_docs=1,
            long_doc_target_window=8,
            reasoning_groups=1,
            babi_dir=babi_dir,
            babi_sample_count=4,
        ),
        output_json=out_json,
    )
    assert json.loads(out_json.read_text(encoding="utf-8")) == json.loads(
        json.dumps(asdict(snap))
    )
    assert snap.model_kind == "aro"
    assert snap.num_params == sum(p.numel() for p in aro_c.parameters())
    assert snap.lm_panel.num_targets == 32
    assert snap.long_context is not None
    assert snap.long_context.num_docs == 1
    assert snap.geometric is not None
    # Only the bAbI task whose file exists is evaluated.
    assert set(snap.babi) == {"qa1"}
    assert snap.babi["qa1"].num_examples == 1


def test_tier_b_snapshot_without_long_docs_and_cli(
    tok: Tokenizer, tmp_path: Path
) -> None:
    no_long_dir = tmp_path / "corpus_nolong"
    _ = pack_document_corpus(
        [
            f"Doc {idx}: The little dog walked near the warm river every morning. " * 4
            for idx in range(12)
        ],
        PackedCorpusConfig(
            output_dir=no_long_dir,
            corpus_name="nolong",
            tokenizer_path=_TOKENIZER_PATH,
            seq_len=16,
            max_train_tokens=256,
            dev_tokens=256,
            final_tokens=128,
            min_long_doc_tokens=9999,
            max_long_docs=0,
            seed=5,
            shuffle_buffer_docs=4,
        ),
    )
    gpt = _tiny_gpt(tok.get_vocab_size())
    gpt_ckpt = tmp_path / "gpt.pt"
    save_inference_checkpoint(
        gpt_ckpt, gpt, ScalingJobSpec("gpt", "gpt", asdict(gpt.cfg), "c"), {"step": 1}
    )
    snap_gpt = run_tier_b_snapshot(
        gpt_ckpt,
        TierBSnapshotConfig(
            corpus_dir=no_long_dir,
            tokenizer_path=_TOKENIZER_PATH,
            num_lm_targets=32,
            lm_seq_len=16,
            lm_batch_size=2,
            reasoning_groups=1,
        ),
    )
    assert snap_gpt.long_context is None
    assert snap_gpt.geometric is None
    assert snap_gpt.babi == {}

    out_json = tmp_path / "cli.json"
    rc = main(
        [
            "--checkpoint",
            str(gpt_ckpt),
            "--corpus-dir",
            str(no_long_dir),
            "--tokenizer",
            str(_TOKENIZER_PATH),
            "--reasoning-groups",
            "1",
            "--num-lm-targets",
            "32",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    cli_rep = cast(
        "dict[str, object]", json.loads(out_json.read_text(encoding="utf-8"))
    )
    assert cli_rep["model_kind"] == "gpt"
    assert cast("dict[str, object]", cli_rep["lm_panel"])["num_targets"] == 32
