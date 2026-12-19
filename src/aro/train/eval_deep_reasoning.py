"""Pure read-only evaluator and CLI for ARO Deep Reasoning Evaluation v1.

Zero optimizer, zero backward pass, zero weight updates (asserts parameter checksum invariance).
Supports:
  - Any saved `AROLanguageModel` or `StandardGPTBaseline` checkpoint.
  - Complete prompt scoring without silent truncation, explicitly flagging context extrapolation
    when prompt token length exceeds `model.cfg.max_seq_len`.
  - Full Codex Section 5 ablation matrix (`T` sweep, `recursive_access` control, `H` sweep,
    branch controls `n_hops=0` / `witness_hops=0` / both disabled / contextual struct disabled,
    plus query-only baseline).
  - Unblended recursive endpoint accuracy alongside final LM accuracy.
  - CLI entrypoint: `python -m aro.train.eval_deep_reasoning`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.deep_reasoning_background import extract_val_documents
from aro.data.phase3_corpus import require_eod_token_id
from aro.geometry import work_float_dtype
from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import module_device
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.deep_reasoning_interventions import (
    clone_model_with_overrides,
    collect_trace_telemetry,
    run_contextual_branch_trace,
)
from aro.train.deep_reasoning_metrics import ExampleScore, aggregate_suite_metrics
from aro.train.train_lm import load_token_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.data.deep_reasoning import DeepReasoningSuite
    from aro.data.deep_reasoning_background import StoryDocument
    from aro.data.deep_reasoning_oracle import RenderedExample
    from aro.data.deep_reasoning_templates import GeneralizationSplit, PoolSplit
    from aro.data.deep_reasoning_worlds import FamilyName
    from aro.models.baselines import StandardGPTBaseline
    from aro.train.deep_reasoning_interventions import TraceTelemetrySummary
    from aro.train.deep_reasoning_metrics import SuiteMetrics


@dataclass(frozen=True, slots=True)
class EvalConditionSpec:
    """Read-only scoring configuration for one model evaluation condition."""

    checkpoint_label: str
    condition_label: str = "default"
    options: RecursiveRunOptions | None = None
    include_endpoint: bool = False
    include_telemetry: bool = False
    include_query_only: bool = False


@dataclass(frozen=True, slots=True)
class SuiteEvalReport:
    """Complete read-only evaluation record for one model condition on one suite."""

    checkpoint_label: str
    condition_label: str
    suite_name: str
    declared_max_seq_len: int
    max_prompt_tokens: int
    is_context_extrapolation: bool
    elapsed_seconds: float
    metrics: SuiteMetrics
    query_only_acc: float | None = None
    telemetry: TraceTelemetrySummary | None = None


@dataclass(frozen=True, slots=True)
class AblationRunConfig:
    """Specification of the architectural ablation matrix to run on one `AROLanguageModel`."""

    rounds_sweep: tuple[int, ...] = (0, 1, 2, 3, 4, 6)
    hops_sweep: tuple[int, ...] = (0, 1, 2, 3, 4)
    include_access_false: bool = True
    include_branch_controls: bool = True
    include_query_only: bool = True
    include_telemetry: bool = True
    include_endpoint_scores: bool = True


def parameter_checksum(model: torch.nn.Module) -> float:
    """Compute a deterministic read-only checksum over all parameters to verify zero mutation."""
    total = 0.0
    for p in model.parameters():
        total += float(p.detach().double().sum().item())
    return total


@torch.no_grad()
def _score_single_example(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    ex: RenderedExample,
    group_id: str,
    spec: EvalConditionSpec,
) -> ExampleScore:
    ids = torch.tensor([tokenizer.encode(ex.prompt).ids], dtype=torch.long, device=module_device(model))
    if isinstance(model, AROLanguageModel):
        lp = to_lm_log_probs(
            model.forward(ids, recursive_options=spec.options)[:, -1:],
            already_log_probs=model.outputs_log_probs,
        )[(0, 0)]
    else:
        raw_logits = model.forward(ids)[:, -1, :]
        lp = torch.log_softmax(raw_logits.to(work_float_dtype(raw_logits.dtype)), dim=-1)[0]

    lp_ok = float(lp[ex.correct_token_id].item())
    lp_bad = float(lp[ex.foil_token_id].item())
    margin = lp_ok - lp_bad
    cand_lps = [float(lp[cid].item()) for cid in ex.candidate_token_ids]
    best_cand = ex.candidate_token_ids[cand_lps.index(max(cand_lps))]
    rank = int((lp > lp_ok).sum().item()) + 1

    ep_ok: bool | None = None
    ep_margin: float | None = None
    if spec.include_endpoint and isinstance(model, AROLanguageModel) and model.recursive_branch is not None:
        tr_out = run_contextual_branch_trace(model, ids, options=spec.options)
        d2 = model.normalized_vocab_dist_sq(tr_out.trace.pred_pts[:, -1:], model.token_emb, tr_out.vocab_scale)[(0, 0)]
        d_ok, d_bad = float(d2[ex.correct_token_id].item()), float(d2[ex.foil_token_id].item())
        ep_ok, ep_margin = d_ok < d_bad, d_bad - d_ok

    return ExampleScore(
        example_id=ex.example_id,
        group_id=group_id,
        binary_correct=margin > 0.0,
        candidate_correct=best_cand == ex.correct_token_id,
        margin=margin,
        vocab_rank=rank,
        endpoint_binary_correct=ep_ok,
        endpoint_margin=ep_margin,
    )


@torch.no_grad()
def evaluate_query_only_baseline(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    suite: DeepReasoningSuite,
) -> float:
    """Evaluate the model on `example.question_text` alone (measuring prior / query-only bias)."""
    n_ok = 0
    n_tot = 0
    for grp in suite.groups:
        for ex in grp.examples:
            q_ids = torch.tensor([tokenizer.encode(ex.question_text).ids], dtype=torch.long, device=module_device(model))
            if isinstance(model, AROLanguageModel):
                lp = to_lm_log_probs(model.forward(q_ids)[:, -1:], already_log_probs=model.outputs_log_probs)[(0, 0)]
            else:
                raw_q = model.forward(q_ids)[:, -1, :]
                lp = torch.log_softmax(raw_q.to(work_float_dtype(raw_q.dtype)), dim=-1)[0]
            n_ok += int(float(lp[ex.correct_token_id].item()) > float(lp[ex.foil_token_id].item()))
            n_tot += 1
    return float(n_ok) / float(max(1, n_tot))


@torch.no_grad()
def evaluate_suite_condition(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    suite: DeepReasoningSuite,
    spec: EvalConditionSpec,
) -> SuiteEvalReport:
    """Evaluate one read-only model condition on `suite` and assert parameter invariance."""
    _ = model.eval()
    chk_before = parameter_checksum(model)
    t0 = time.perf_counter()

    prim_scores: list[ExampleScore] = []
    const_scores: list[ExampleScore] = []
    all_examples: list[RenderedExample] = []
    max_toks = 0
    for grp in suite.groups:
        for ex in grp.examples:
            max_toks = max(max_toks, ex.total_tokens)
            all_examples.append(ex)
            prim_scores.append(_score_single_example(model, tokenizer, ex, grp.group_id, spec))
        for cex in grp.constituent_examples:
            const_scores.append(_score_single_example(model, tokenizer, cex, grp.group_id, spec))

    metrics = aggregate_suite_metrics(tuple(prim_scores), tuple(const_scores))
    q_only = evaluate_query_only_baseline(model, tokenizer, suite) if spec.include_query_only else None
    telem = (
        collect_trace_telemetry(model, tokenizer, tuple(all_examples), options=spec.options)
        if spec.include_telemetry and isinstance(model, AROLanguageModel) and model.recursive_branch is not None
        else None
    )
    chk_after = parameter_checksum(model)
    if abs(chk_after - chk_before) > 1e-9:
        raise RuntimeError(f"Model parameters changed during read-only eval: {chk_before} -> {chk_after}")

    decl_max = model.cfg.max_seq_len
    return SuiteEvalReport(
        checkpoint_label=spec.checkpoint_label,
        condition_label=spec.condition_label,
        suite_name=suite.suite_name,
        declared_max_seq_len=decl_max,
        max_prompt_tokens=max_toks,
        is_context_extrapolation=max_toks > decl_max,
        elapsed_seconds=time.perf_counter() - t0,
        metrics=metrics,
        query_only_acc=q_only,
        telemetry=telem,
    )


def _branch_control_reports(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    suite: DeepReasoningSuite,
    checkpoint_label: str,
) -> list[SuiteEvalReport]:
    reports: list[SuiteEvalReport] = []
    if model.witness_layer is not None:
        m_no_flat = clone_model_with_overrides(model, witness_hops=0)
        reports.append(
            evaluate_suite_condition(m_no_flat, tokenizer, suite, EvalConditionSpec(checkpoint_label, "flat_disabled"))
        )
        if model.recursive_branch is not None:
            reports.append(
                evaluate_suite_condition(
                    m_no_flat,
                    tokenizer,
                    suite,
                    EvalConditionSpec(checkpoint_label, "both_branches_disabled", options=RecursiveRunOptions(n_hops=0)),
                )
            )
    if model.recursive_branch is not None and model.cfg.recursive_use_contextual_struct:
        m_no_ctx = clone_model_with_overrides(model, use_contextual_struct=False)
        reports.append(
            evaluate_suite_condition(
                m_no_ctx, tokenizer, suite, EvalConditionSpec(checkpoint_label, "contextual_struct_disabled")
            )
        )
    return reports


def run_ablation_matrix(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    suite: DeepReasoningSuite,
    *,
    checkpoint_label: str,
    ablation_cfg: AblationRunConfig | None = None,
) -> tuple[SuiteEvalReport, ...]:
    """Run Codex Section 5 construction, traversal, and branch-control ablations on `suite`."""
    acfg = AblationRunConfig() if ablation_cfg is None else ablation_cfg
    if not isinstance(model, AROLanguageModel) or model.recursive_branch is None:
        base = evaluate_suite_condition(
            model,
            tokenizer,
            suite,
            EvalConditionSpec(checkpoint_label, "default", include_query_only=acfg.include_query_only),
        )
        if isinstance(model, AROLanguageModel) and acfg.include_branch_controls:
            return (base, *_branch_control_reports(model, tokenizer, suite, checkpoint_label))
        return (base,)

    reports: list[SuiteEvalReport] = []
    trained_t, trained_h = model.cfg.recursive_rounds, model.cfg.recursive_hops
    for t_val in acfg.rounds_sweep:
        is_trained = t_val == trained_t and trained_h == 1
        reports.append(
            evaluate_suite_condition(
                model,
                tokenizer,
                suite,
                EvalConditionSpec(
                    checkpoint_label=checkpoint_label,
                    condition_label=f"T{t_val}_H1_recTrue",
                    options=RecursiveRunOptions(n_rounds=t_val, n_hops=1, recursive_access=True),
                    include_endpoint=acfg.include_endpoint_scores,
                    include_telemetry=acfg.include_telemetry and is_trained,
                    include_query_only=acfg.include_query_only and is_trained,
                ),
            )
        )
        if acfg.include_access_false and t_val >= 1:
            reports.append(
                evaluate_suite_condition(
                    model,
                    tokenizer,
                    suite,
                    EvalConditionSpec(
                        checkpoint_label=checkpoint_label,
                        condition_label=f"T{t_val}_H1_recFalse",
                        options=RecursiveRunOptions(n_rounds=t_val, n_hops=1, recursive_access=False),
                        include_endpoint=acfg.include_endpoint_scores,
                    ),
                )
            )
    for h_val in acfg.hops_sweep:
        if h_val == 1 and trained_t in acfg.rounds_sweep:
            continue
        reports.append(
            evaluate_suite_condition(
                model,
                tokenizer,
                suite,
                EvalConditionSpec(
                    checkpoint_label=checkpoint_label,
                    condition_label=f"T{trained_t}_H{h_val}_recTrue",
                    options=RecursiveRunOptions(n_rounds=trained_t, n_hops=h_val, recursive_access=True),
                    include_endpoint=acfg.include_endpoint_scores and h_val > 0,
                ),
            )
        )
    if acfg.include_branch_controls:
        reports.extend(_branch_control_reports(model, tokenizer, suite, checkpoint_label))
    return tuple(reports)


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _parse_family(name: str) -> FamilyName:
    mapping: dict[str, FamilyName] = {
        "atomic": "atomic",
        "long_retrieval": "long_retrieval",
        "compositional_joins": "compositional_joins",
        "state_updates": "state_updates",
        "recursive_syntax": "recursive_syntax",
        "distributed_composition": "distributed_composition",
    }
    if name not in mapping:
        raise ValueError(f"Unknown task family {name!r}; expected one of {tuple(mapping)}")
    return mapping[name]


def _parse_split(name: str) -> GeneralizationSplit:
    mapping: dict[str, GeneralizationSplit] = {
        "id_regression": "id_regression",
        "lexical_transfer": "lexical_transfer",
        "template_transfer": "template_transfer",
        "structural_extrapolation": "structural_extrapolation",
    }
    if name not in mapping:
        raise ValueError(f"Unknown split {name!r}")
    return mapping[name]


def _parse_pool(name: str) -> PoolSplit:
    if name == "dev":
        return "dev"
    if name == "test":
        return "test"
    raise ValueError(f"Unknown pool split {name!r}")


def build_cli_parser() -> argparse.ArgumentParser:
    """Create argument parser for `python -m aro.train.eval_deep_reasoning`."""
    parser = argparse.ArgumentParser(description="ARO Deep Reasoning Evaluation v1 (strictly read-only)")
    _ = parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to saved `.pt` checkpoints")
    _ = parser.add_argument("--tasks", default="atomic,compositional_joins,recursive_syntax", help="Comma-separated families")
    _ = parser.add_argument("--lengths", default="128", help="Comma-separated target lengths")
    _ = parser.add_argument("--rounds", default="1,2,3", help="Comma-separated construction rounds T")
    _ = parser.add_argument("--hops", default="0,1", help="Comma-separated traversal hops H")
    _ = parser.add_argument("--difficulty", type=int, default=2, help="Primary difficulty axis value (P, D, or U)")
    _ = parser.add_argument("--split", default="template_transfer", help="Generalization split")
    _ = parser.add_argument("--pool-split", default="test", help="Disjoint entity/background pool (`dev` or `test`)")
    _ = parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed")
    _ = parser.add_argument("--num-worlds", type=int, default=32, help="Number of counterfactual world groups")
    _ = parser.add_argument("--tokenizer", default="data/tokenizer.json", help="Path to BPE tokenizer JSON")
    _ = parser.add_argument("--val-bin", default="", help="Optional path to `val.bin` for TinyStories backgrounds")
    _ = parser.add_argument("--output", required=True, help="Output JSON path")
    return parser


def _eval_cli_checkpoint(
    ckpt_path: Path,
    suites: tuple[DeepReasoningSuite, ...],
    tokenizer: Tokenizer,
    acfg: AblationRunConfig,
) -> list[dict[str, object]]:
    model = load_checkpoint(ckpt_path).model
    out: list[dict[str, object]] = []
    for suite in suites:
        for rep in run_ablation_matrix(model, tokenizer, suite, checkpoint_label=ckpt_path.stem, ablation_cfg=acfg):
            m = rep.metrics
            print(
                f"[{rep.checkpoint_label} | {rep.condition_label}] {rep.suite_name}: "
                + f"q={m.question_acc * 100:5.1f}% pair={m.counterfactual_pair_acc * 100:5.1f}% "
                + f"whole={m.whole_world_acc * 100:5.1f}% cand={m.candidate_set_acc * 100:5.1f}%"
            )
            out.append(asdict(rep))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint running read-only Deep Reasoning v1 evaluations across checkpoints."""
    ns = cast("dict[str, object]", vars(build_cli_parser().parse_args(argv)))
    tokenizer = Tokenizer.from_file(str(ns["tokenizer"]))
    split, pool_split = _parse_split(str(ns["split"])), _parse_pool(str(ns["pool_split"]))
    val_bin = str(ns["val_bin"])
    val_docs: tuple[StoryDocument, ...] = (
        extract_val_documents(
            load_token_tensor(Path(val_bin)),
            tokenizer,
            pool_split=pool_split,
            eod_token_id=require_eod_token_id(tokenizer),
        )
        if val_bin
        else ()
    )
    families: tuple[FamilyName, ...] = tuple(_parse_family(t.strip()) for t in str(ns["tasks"]).split(",") if t.strip())
    num_worlds = int(str(ns["num_worlds"]))
    difficulty = int(str(ns["difficulty"]))
    seed = int(str(ns["seed"]))
    suites = tuple(
        build_deep_reasoning_suite(
            DeepSuiteConfig(
                family=fam,
                split=split,
                pool_split=pool_split,
                num_groups=num_worlds,
                difficulty=difficulty,
                target_length=length,
                seed=seed,
                background_source=(
                    "tinystories_val"
                    if (val_docs and fam in {"long_retrieval", "distributed_composition"})
                    else "neutral_synthetic"
                ),
            ),
            tokenizer,
            val_docs=val_docs,
        )
        for fam in families
        for length in _parse_int_csv(str(ns["lengths"]))
    )
    acfg = AblationRunConfig(
        rounds_sweep=_parse_int_csv(str(ns["rounds"])),
        hops_sweep=_parse_int_csv(str(ns["hops"])),
    )
    all_reports: list[dict[str, object]] = []
    for ckpt_raw in cast("list[str]", ns["checkpoints"]):
        all_reports.extend(_eval_cli_checkpoint(Path(ckpt_raw), suites, tokenizer, acfg))

    out_path = Path(str(ns["output"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ = out_path.write_text(json.dumps({"reports": all_reports}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
