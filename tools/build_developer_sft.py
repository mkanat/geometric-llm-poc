"""Build the small V5 maintenance continuation locally, using only repository generators."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

from aro.data.chat_format import render_generation_prefix, render_training_record
from aro.data.posttrain_data import (
    PostTrainBuildRecipe,
    PostTrainRow,
    build_receipt_digest,
    build_shards,
    matches_exclusion_fingerprints,
    normalize_fingerprint,
    publish_complete_marker,
    scheduled_prefix_stats,
    verify_build_with_sha,
    verify_exclusion_payload,
)
from aro.data.posttrain_developer import (
    DEBUG_CYCLE,
    WORKFLOW_CYCLE,
    developer_diagnostics,
    developer_practice,
    make_developer_task,
    verify_developer_answer,
)
from aro.data.posttrain_eval_tasks import task_fingerprints
from aro.data.posttrain_tasks import (
    make_broad_code,
    make_code,
    make_compositional_chat,
    make_contract_code,
    make_grounded,
    make_math,
    make_python_tool_task,
    make_tool_world,
    make_tool_world_reference_conversation,
    make_word_problem,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
)
from aro.data.sota_corpus import BenchmarkFirewall
from aro.train.posttrain_sandbox import SandboxJob, SubprocessSandboxBackend, verify_one
from tools.modal_build_posttrain import passes_v5_firewall_and_holdout

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import ContractCodeStyle, GroundedVariant, Task

BUILD = "pt_cd2_maintenance_02"
TOKENIZER = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
FIREWALL = "d9276585b7a72154a652f66c8216ef210edbd1937f850e01408e0a3fcfd1be07"
EXCLUSIONS = "0750ca9bb35b873091b86205f9439406cd6ea9673af910b35e46d0994eaa4f5e"
POSITIONS = 16_384
# Only these sources contain deliberately broken drafts. Other prior answers were correct at the time.
BROKEN = ("local_repair", "local_reproduce")
DEVELOPER_COUNTS = {
    "setting": 224, "window": 224, "rerun": 224,
    "boundary": 384, "threshold": 384, "pages": 192, "quota": 192,
    "move": 768, "rename": 768, "restore": 768, "checks": 960, "timing": 1152,
}
COUNTS = {
    **DEVELOPER_COUNTS,
    "chat": 192, "tools": 128, "math": 96, "code": 128,
    # Append families to preserve the seed ranges and examples in the first release.
    "basic": 256, "broad": 320, "contract": 192, "warehouse": 288,
    "grounded": 320, "arithmetic": 192, "word": 128, "python": 128,
}


def _reserved() -> set[tuple[str, str]]:
    """Keep all requests and drafts from the diagnostics, RL problems and RL demos out of SFT."""
    seen = {(t.prompt_turns[0].content, t.prompt_turns[1].content) for t in developer_diagnostics()}
    for namespace in (5_200_000, 6_200_000):
        for b in range(32):
            for slot, cycle in ((11, DEBUG_CYCLE), (15, WORKFLOW_CYCLE)):
                seed = namespace + 16 * b + slot
                task = make_developer_task(seed, family=cycle[b % 8], layout=0)
                turns = task.prompt_turns
                seen.update((turns[i].content, turns[i + 1].content) for i in range(0, len(turns), 4))
    return seen


def _general_practice(family: str, seed: int, tok: Tokenizer) -> Task:
    """Sample fresh training problems with the original V5 generators."""
    if family == "warehouse":
        world = make_tool_world(seed, turns=4 + seed % 3)
        return replace(world.to_task(), reference_conversation=make_tool_world_reference_conversation(world))
    if family == "grounded":
        variants: tuple[GroundedVariant, ...] = ("normal", "swapped", "missing", "reordered")
        variant = variants[seed % len(variants)]
        return make_grounded(seed, tok, budget=256, variant=variant, train_easy=bool((seed // 4) % 2))
    if family == "arithmetic":
        return make_math(seed, level=1 + seed % 3)
    if family == "word":
        return make_word_problem(seed, split="train", difficulty="c3")
    if family == "basic":
        return make_code(seed)
    if family == "contract":
        styles: tuple[ContractCodeStyle, ...] = ("prose", "docstring", "examples")
        return make_contract_code(seed, style=styles[seed % len(styles)])
    raise ValueError(f"Unknown family {family}")


def _make(family: str, seed: int, tok: Tokenizer) -> Task:
    if family == "chat":
        return make_compositional_chat(seed)
    if family in {"tools", "python"}:
        return make_python_tool_task(seed, include_debug_turn=False)
    if family in {"code", "broad"}:
        return make_broad_code(seed)
    if family == "math":
        return make_word_problem(seed, split="train", difficulty="c2")
    if family in DEVELOPER_COUNTS:
        return developer_practice(seed, family)
    return _general_practice(family, seed, tok)


def check_fixture(t: Task) -> None:
    """Execute only trusted synthetic reference functions and mutations in the isolated test backend."""
    cases = cast("list[dict[str, JsonValue]]", t.private_key["cases"])
    # Contract tasks have executable examples but no paired mutant.
    negative = (
        f"def {t.private_key['function_name']}(*args): return None"
        if t.private_key.get("code_kind") == "contract" else t.private_key["wrong_mutation"]
    )
    for key, solution in (("golden_solution", t.private_key["golden_solution"]), ("wrong_mutation", negative)):
        active = cases[:1] if key == "wrong_mutation" and "developer_kind" in t.private_key else cases
        job = SandboxJob(
            code=str(solution), function_name=str(t.private_key["function_name"]),
            case_args=tuple(tuple(cast("list[JsonValue]", c["args"])) for c in active),
            expected_outputs=tuple(c["expected"] for c in active),
        )
        result = verify_one(job, SubprocessSandboxBackend())
        if result.infra_error or result.passed != (key == "golden_solution"):
            raise ValueError(f"Invalid fixture {t.task_id} {key} {result}")


def _examples(tok: Tokenizer, firewall: BenchmarkFirewall, excluded: frozenset[str]) -> list[Task]:
    seen = _reserved()
    users: set[str] = set()
    groups: set[str] = set()
    tasks: list[Task] = []
    for index, (family, target) in enumerate(COUNTS.items()):
        accepted = 0
        for i in range(50_000):
            task = _make(family, 24_000_000 + 100_000 * index + i, tok)
            conv = task.reference_conversation
            if conv is None or conv.turns[:len(task.prompt_turns)] != task.prompt_turns:
                raise ValueError(f"No aligned demonstration for {task.task_id}")
            prompt = normalize_fingerprint("\n".join(t.content for t in task.prompt_turns if t.role == "user"))
            request = (conv.turns[0].content, conv.turns[1].content)
            if task.group_id in groups or prompt in users or request in seen or task_fingerprints(task) & excluded:
                continue
            if matches_exclusion_fingerprints(conv, prompt, excluded) or not passes_v5_firewall_and_holdout(conv, firewall):
                continue
            rendered = render_training_record(tok, conv)
            body = rendered.record.body_ids
            if len(body) > 2047:
                continue
            prefixes = (conv.turns[:j] for j, turn in enumerate(conv.turns) if turn.role == "assistant")
            if any(
                render_generation_prefix(tok, turns) != body[:start]
                for turns, (start, _) in zip(prefixes, rendered.assistant_spans, strict=True)
            ):
                raise ValueError(f"Serving prefix drift for {task.task_id}")
            if task.domain == "chat" and "developer_kind" in task.private_key:
                answer = conv.turns[-1].content
                if not verify_developer_answer(task, answer)[0] or verify_developer_answer(task, conv.turns[1].content)[0]:
                    continue
            groups.add(task.group_id)
            users.add(prompt)
            seen.add(request)
            tasks.append(task)
            accepted += 1
            if accepted == target:
                break
        if accepted != target:
            raise ValueError(f"Insufficient {family} practice, collected {accepted}/{target}")

    return tasks


def _row(task: Task) -> PostTrainRow:
    code = task.domain == "code"
    kind = task.private_key.get("developer_kind", task.domain)
    if task.domain == "tools" and "required_transitions" not in task.private_key:
        kind = "python_tool"
    return PostTrainRow(
        task.task_id, task.group_id, task.domain, f"local_{kind}", task.reference_conversation,
        code_lang="python" if code else "",
    )


def build(tokenizer: Path, firewall: Path, exclusions: Path, out: Path) -> str:
    """Require checked inputs, verified code fixtures and full wire reconstruction before publication."""
    if out.exists() or out.name != BUILD:
        raise ValueError(f"Choose a fresh output directory named {BUILD}")
    if sha256_file(exclusions) != EXCLUSIONS or sha256_file(firewall / "firewall_index.json") != FIREWALL:
        raise ValueError("Unexpected v9 exclusion file or B01 firewall")
    torch.set_num_threads(2)
    tok = load_verified_tokenizer(tokenizer, expected_sha256=TOKENIZER)
    payload = cast("dict[str, object]", json.loads(exclusions.read_bytes()))
    excluded = frozenset(cast("list[str]", payload["fingerprints"]))
    tasks = _examples(tok, BenchmarkFirewall.load_binary(firewall, verify_hashes=True), excluded)
    with ThreadPoolExecutor(max_workers=4) as pool:
        _ = list(pool.map(check_fixture, (t for t in tasks if t.domain == "code")))
    recipe = PostTrainBuildRecipe(
        BUILD, firewall_fingerprints=excluded, batch_positions=POSITIONS,
        exclusion_cases_per_domain=128, sft_final_only_sources=BROKEN, min_utilization=0.95,
    )
    built = build_shards([_row(t) for t in tasks], recipe, tok, out, tokenizer_sha256=TOKENIZER)
    if built.total_records != len(tasks) or built.unique_groups != len(tasks):
        raise ValueError("Unexpected example drop or shared task group")
    _ = shutil.copyfile(exclusions, out / "eval_exclusions.json")
    _ = verify_exclusion_payload(payload, built, expected_seed=42, min_cases_per_domain=128)
    verified, sha = verify_build_with_sha(out, require_complete=False)
    if verified != built:
        raise ValueError("Immutable manifest mismatch")
    stats = scheduled_prefix_stats(
        verified, out, total_steps=verified.buckets[2048].num_windows // 8,
        batch_positions=POSITIONS, world_size=1, max_seq_len=2048, long_fraction=0.0, allow_wrap=False,
    )
    _ = atomic_write_json(out / "build_receipt.json", {
        "build_id": BUILD, "manifest_digest": build_receipt_digest(verified), "cost_usd": 0.0,
        "firewall_sha256": FIREWALL, "exclusions_sha256": EXCLUSIONS, "instances": COUNTS, "schedule": stats,
    })
    _ = publish_complete_marker(out)
    if verify_build_with_sha(out) != (verified, sha):
        raise ValueError("Publication mismatch")
    return sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("tokenizer", "firewall", "exclusions", "out"):
        _ = parser.add_argument("--" + option, type=Path, required=True)
    options = cast("dict[str, Path]", vars(parser.parse_args()))
    print(build(**options))  # noqa: T201
