"""Measure transfer on frozen developer tasks locally. Only --with-repairs uses paid Modal sandboxes."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

from aro.data.chat_format import EOD_ID, IM_END_ID, render_generation_prefix
from aro.data.posttrain_developer import developer_diagnostics
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    token_id_byte_table,
)
from aro.inference import StaticInferenceSession
from aro.train.posttrain_sandbox import ModalSandboxBackend, qualify_sandbox_backend
from aro.train.posttrain_worker import score_task_ids
from aro.train.public_eval import load_strict_fp32_master
from tools.build_developer_sft import TOKENIZER

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task

PANEL = "75ea63d99bd67c506bc9945c3a7c768092b0c0d1a92673c2b911b05d827c20ee"
type Actions = dict[int, tuple[tuple[int, ...], ...]]


def _sample(
    session: StaticInferenceSession, prompts: list[tuple[int, ...]], indices: list[int], limit: int, draws: int,
) -> Actions:
    """Keep the seed of a problem independent of its length and its position in a batch."""
    ordered = sorted(indices, key=lambda i: len(prompts[i]))
    seeds = {i: 420_000 + 4 * j for j, i in enumerate(indices)}
    actions: Actions = {}
    for start in range(0, len(ordered), 8):
        batch = ordered[start:start + 8]
        result = session.sample_actions(
            [prompts[i] for i in batch], group_size=draws, max_new_tokens=limit,
            temperature=0.0 if draws == 1 else 1.0, top_k=0, im_end_token_id=IM_END_ID,
            seeds=None if draws == 1 else [seeds[i] + j for i in batch for j in range(draws)], check_every=2,
        )
        if len(result.action_ids) != len(batch) * draws:
            raise ValueError("Incomplete diagnostic generation")
        for j, i in enumerate(batch):
            actions[i] = result.action_ids[draws * j:draws * (j + 1)]
    return actions


def summarize(
    tasks: tuple[Task, ...], greedy: dict[int, list[bool]], samples: dict[int, list[bool]],
) -> dict[str, object]:
    """Report both sides of a changed requirement and separate unfamiliar transfer from practice."""
    original = {i for i in range(64) if tasks[i].domain == "chat"}
    pairs = range(64, 128, 2)
    reviews = original | set(range(64, 128))
    present = set(greedy)
    if (present != reviews and present != set(range(152))) or set(samples) != original:
        raise ValueError("Wrong diagnostic roster")
    if any(len(v) != 1 for v in greedy.values()) or any(len(v) != 4 for v in samples.values()):
        raise ValueError("Wrong diagnostic draw count")
    passed = {i for i, values in greedy.items() if values[0]}
    mixed = {i for i, values in samples.items() if 0 < sum(values) < 4}

    def types(hits: set[int]) -> list[str]:
        return sorted({str(tasks[i].private_key["developer_kind"]) for i in hits})

    return {
        "review_48": len(passed & original),
        "transfer_64": len(passed & set(range(64, 128))),
        "both_32": sum(i in passed and i + 1 in passed for i in pairs),
        "repairs_16": len(passed & (set(range(64)) - original)) if len(greedy) == 152 else None,
        "transfer_repairs_24": len(passed & set(range(128, 152))) if len(greedy) == 152 else None,
        "sampled_192": sum(sum(draws) for draws in samples.values()),
        "mixed_48": len(mixed), "mixed_types": types(mixed), "solved_types": types(passed & original),
    }


def _generate(
    checkpoint: Path, sha256: str, tasks: tuple[Task, ...], prompts: list[tuple[int, ...]], *, with_repairs: bool,
) -> tuple[Actions, Actions]:
    if not sha256:
        raise ValueError("A pinned checkpoint SHA-256 is required")
    torch.set_num_threads(10)
    torch.set_num_interop_threads(1)
    model, _ = load_strict_fp32_master(checkpoint, sha256, torch.device("cpu"))
    model.cfg = replace(model.cfg, readout_gap_version=2)
    _ = model.eval()
    reviews = [i for i, t in enumerate(tasks) if t.domain == "chat"]
    repairs = [i for i, t in enumerate(tasks) if t.domain == "code"]
    with torch.inference_mode():
        session = StaticInferenceSession(model)
        greedy = _sample(session, prompts, reviews, 64, 1)
        if with_repairs:
            greedy.update(_sample(session, prompts, repairs, 256, 1))
        samples = _sample(session, prompts, [i for i in reviews if i < 64], 64, 4)
    return greedy, samples


def evaluate(tokenizer: Path, checkpoint: Path, sha256: str, output: Path, *, with_repairs: bool) -> None:
    """Evaluate one immutable checkpoint. The model sees only prompt turns."""
    if output.exists():
        raise ValueError("Choose a new diagnostic output file")
    tok = load_verified_tokenizer(tokenizer, expected_sha256=TOKENIZER)
    table = token_id_byte_table(tok)
    tasks = developer_diagnostics()
    prompts = [(EOD_ID, *render_generation_prefix(tok, t.prompt_turns)) for t in tasks]
    digest = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    if digest != PANEL or len(set(prompts)) != 152:
        raise ValueError("Changed developer diagnostic prompts")
    greedy, samples = _generate(checkpoint, sha256, tasks, prompts, with_repairs=with_repairs)
    backend = ModalSandboxBackend()
    if with_repairs:
        qualify_sandbox_backend(backend)

    def grade(actions: Actions) -> dict[int, list[bool]]:
        def one(i: int) -> list[bool]:
            return [
                bool(score_task_ids(tasks[i], answer, None, byte_table=table, sandbox_backend=backend)[0])
                for answer in actions[i]
            ]

        with ThreadPoolExecutor(max_workers=5) as pool:
            return dict(zip(actions, pool.map(one, actions), strict=True))

    g, s = grade(greedy), grade(samples)
    summary = summarize(tasks, g, s)
    _ = atomic_write_json(output, {
        "checkpoint": sha256, "panel": digest, "summary": summary, "greedy": greedy, "samples": samples,
        "greedy_pass": g, "sample_pass": s,
    })
    print(json.dumps(summary, indent=2))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("tokenizer", "checkpoint", "output"):
        _ = parser.add_argument("--" + option, type=Path, required=True)
    _ = parser.add_argument("--sha256", required=True)
    _ = parser.add_argument("--with-repairs", action="store_true", help="Pay for 40 isolated Python checks on Modal.")
    options = cast("dict[str, object]", vars(parser.parse_args()))
    evaluate(
        Path(str(options["tokenizer"])), Path(str(options["checkpoint"])), str(options["sha256"]),
        Path(str(options["output"])), with_repairs=bool(options["with_repairs"]),
    )
