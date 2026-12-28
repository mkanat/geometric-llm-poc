"""Time matched single-H100 generation, likelihood and retention on development inputs."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import torch

from aro.inference import (
    DECODE_GRAPH_WARMUP,
    StaticInferenceSession,
    compile_decode_layers,
)
from aro.train.posttrain_eval import (
    CD2_DECODE_ROWS,
    score_preference_case,
    score_raw_windows,
)
from aro.train.posttrain_retention import public_case_counts
from aro.train.public_eval import score_long_context

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_eval import EvalPanel

_MAX_DIFFERENCE = 1e-4
_DOMAINS = ("chat", "math", "grounding", "code", "code_broad", "chat_broad", "tools", "python_tool")


def _tick(dev: torch.device, stop: float) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    if time.time() >= stop:
        raise ValueError("Evaluation calibration reached its deadline")
    return time.perf_counter()


def _prefixes(panel: EvalPanel, n: int) -> list[tuple[int, ...]]:
    picks: list[tuple[int, ...]] = []
    if panel.panel_kind != "dev" or n < 1:
        raise ValueError("Only development prompts may be used in calibration")
    for domain in _DOMAINS:
        rows = [case.prompt_ids for case in panel.cases if case.domain == domain]
        if len(rows) < n:
            raise ValueError("Missing representative development inputs")
        picks.extend(rows[:n])
    return picks


def _greedy_path(session: StaticInferenceSession, ids: Tensor, cap: int, steps: int) -> list[Tensor]:
    probs, state = session.prefill(ids, max_capacity=cap)
    path = [probs]
    for _ in range(steps):
        selected = path[-1].argmax(dim=1, keepdim=True)
        path.append(session.decode_step_probs(selected, state))
    return path


def _check_replay(
    session: StaticInferenceSession, ids: Tensor, cap: int, direct: list[Tensor],
) -> int:
    if not session.graph_decode:
        return 0
    probs, state = session.prefill(ids, max_capacity=cap)
    step = session.action_stepper(state)
    for i, expected in enumerate(direct):
        if i:
            selected = probs.argmax(dim=1, keepdim=True)
            probs = session.probs_from_points(step(selected)).squeeze(1)
        if not torch.equal(probs, expected):
            raise ValueError(f"CUDA graph replay changed probabilities at step {i}")
    if not 0 < state.graph_replays == len(direct) - 1 - DECODE_GRAPH_WARMUP:
        raise ValueError("Decoder qualification did not exercise graph replay")
    return state.graph_replays


@torch.inference_mode()
def qualify_decoder(
    model: AROLanguageModel, session: StaticInferenceSession, prompts: Sequence[Sequence[int]], *, budget: int, steps: int,
) -> dict[str, object]:
    """Compare full-prefix, eager and compiled predictions and require exact graph replay."""
    if model.training or steps <= 0 or steps > budget or not prompts or min(map(len, prompts)) <= 0:
        raise ValueError("Invalid incremental qualification request")
    width = max(map(len, prompts))
    if width + budget > model.cfg.max_seq_len or model.cfg.eod_token_id is None:
        raise ValueError("Invalid context for decoder qualification")
    padded = [[model.cfg.eod_token_id] * (width - len(p)) + list(p) for p in prompts]
    ids = torch.tensor(padded, device=model.token_emb.device, dtype=torch.long)
    direct = _greedy_path(StaticInferenceSession(model), ids, width + budget, steps)
    actual = _greedy_path(session, ids, width + budget, steps)
    replays = _check_replay(session, ids, width + budget, actual)
    errors: list[float] = []
    for i, (want, got) in enumerate(zip(direct, actual, strict=True)):
        pairs = [(want, got)]
        if i in {0, steps}:
            pairs.append((model.forward_pure_probs(ids[:2])[:, -1], got[:2]))
        for ref, value in pairs:
            error = float((value - ref).abs().amax())
            if not 0 <= error <= _MAX_DIFFERENCE or not torch.equal(value.argmax(dim=1), ref.argmax(dim=1)):
                raise ValueError(f"Incremental decoder parity failed at step {i}, max error {error}")
            errors.append(error)
        if i < steps:
            ids = torch.cat((ids, want.argmax(dim=1, keepdim=True)), dim=1)
    return {
        "steps": steps, "rows": len(prompts), "width": width, "capacity": width + budget,
        "graph_replays": replays, "graph_exact": replays > 0,
        "max_probability_error": max(errors), "top_choice_changes": 0, "full_prefix_comparisons": 2,
    }


def decode_measurement(
    session: StaticInferenceSession, prompts: Sequence[Sequence[int]], *, cap: int, sampled: bool, stop: float,
) -> dict[str, float]:
    """Count actual generated steps including masked lanes. Time prefill and host readback too."""
    size = len(prompts)
    start = _tick(session.emb.device, stop)
    batch = session.sample_actions(
        prompts, max_new_tokens=cap, max_new_tokens_per_prompt=[cap] * size, temperature=1.0 if sampled else 0.0,
        seeds=[943_211 + i for i in range(size)] if sampled else None, check_every=8,
    )
    elapsed = _tick(session.emb.device, stop) - start
    lengths = [len(a) for a in batch.action_ids]
    if len(lengths) != size or min(lengths) < 1 or max(lengths) > cap or elapsed <= 0:
        raise ValueError("Incomplete decoder timing")
    steps = min(cap, 8 * math.ceil(max(lengths) / 8))
    return {
        "positions_per_s": steps * size / elapsed, "seconds": elapsed, "steps": steps, "batch": size,
        "generated": sum(lengths), "cap": cap, "prompt_tokens": sum(map(len, prompts)),
    }


@torch.no_grad()
def dev_timings(  # noqa: PLR0914
    model: AROLanguageModel, panel: EvalPanel, *, start: float, stop: float,
) -> dict[str, object]:
    """Retain workload and cost measurements only. No selection based on the calibration predictions."""
    dev = model.token_emb.device
    if dev.type != "cuda" or model.cfg.readout_gap_version != 2 or not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Evaluation calibration requires the reviewed GPU numerical policy")
    _ = model.eval()
    prompts = _prefixes(panel, CD2_DECODE_ROWS // len(_DOMAINS))
    session = StaticInferenceSession(model, compiled_decode_layers=compile_decode_layers(model), graph_decode=True)
    parity = qualify_decoder(model, session, prompts, budget=1024, steps=8)
    startup = _tick(dev, stop) - start
    long_decode = decode_measurement(session, prompts, cap=1024, sampled=False, stop=stop)
    short_decode = decode_measurement(session, prompts, cap=512, sampled=False, stop=stop)
    sampled = decode_measurement(session, prompts, cap=1024, sampled=True, stop=stop)
    tick = _tick(dev, stop)
    _, targets, _, _, _ = score_raw_windows(model, panel.raw_windows[:8], panel.raw_window_utf8_bytes[:8])
    raw_s = _tick(dev, stop) - tick
    tick = _tick(dev, stop)
    docs = panel.long_docs[:8]
    sums = score_long_context(session, docs, panel.long_context_lens, panel.long_target_window, corrupt=True)
    long_s = _tick(dev, stop) - tick
    tick = _tick(dev, stop)
    ranking = [case for case in panel.cases if case.domain == "preference"][:16]
    for case in ranking:
        _ = score_preference_case(model, case, dev)
    rank_s = _tick(dev, stop) - tick
    if targets != 8 * 2048 or len(docs) != 8 or len(sums) != 2 or len(ranking) != 16:
        raise ValueError("Missing evaluation timing coverage")
    return {
        "startup_s": startup, "greedy_parity": True, "decoder_check": parity,
        "eval_tok_per_s": long_decode["positions_per_s"], "short_tok_per_s": short_decode["positions_per_s"],
        "sample_tok_per_s": sampled["positions_per_s"],
        "decode_measurements": {"chain": long_decode, "single": short_decode, "sample": sampled},
        "raw_positions_per_s": targets / raw_s, "ranking_cases_per_s": len(ranking) / rank_s,
        "long_documents_per_s": len(docs) / long_s, "dev_panel_sha256": panel.sha256(),
        "raw_targets": targets, "long_documents": len(docs), "ranking_cases": len(ranking),
    }


def price_public_work(timings: dict[str, float], tasks: Sequence[str]) -> dict[str, object]:
    """Time the pinned development slice. Weight the timings by each suite's full workload."""
    full = public_case_counts()
    if set(timings) != set(tasks) or set(tasks) != set(full) or not all(math.isfinite(v) and v > 0 for v in timings.values()):
        raise ValueError("Missing public suite timing")
    total_s = sum(timings[k] * full[k] / 128 for k in full if k != "wikitext103")
    count = sum(int(n) for k, n in full.items() if k != "wikitext103")
    dev_s = sum(timings[k] for k in full if k != "wikitext103")
    if count != 26_118:
        raise ValueError("Changed public retention workload")
    return {
        "choice_examples_per_s": min(count / total_s, 1024 / dev_s),
        "wiki_documents_per_s": 58 / timings["wikitext103"],
        "public_dev_seconds": timings.copy(),
    }
