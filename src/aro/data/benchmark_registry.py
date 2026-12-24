"""Pinned, versioned benchmark registry shared by decontamination and public evaluation.

Every benchmark dataset used by either Stage 1 corpus decontamination (`BenchmarkFirewall`)
or zero-shot evaluation (`public_eval.py`) is pinned here to an exact 40-hex HuggingFace
commit SHA, validated for required columns and minimum record counts, and formatted via
shared helpers so decontamination and evaluation protect the exact same text spans.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

BENCHMARK_REGISTRY_VERSION = "v5_reg_1"


@dataclass(frozen=True, slots=True)
class BenchmarkDatasetSpec:
    """Immutable pinned specification for one HuggingFace benchmark dataset."""

    task: str
    hf_repo: str
    hf_config: str | None
    hf_split: str
    hf_revision: str
    required_columns: tuple[str, ...]
    expected_min_rows: int
    used_in_public_eval: bool = True


PINNED_BENCHMARK_SPECS: tuple[BenchmarkDatasetSpec, ...] = (
    BenchmarkDatasetSpec(
        task="lambada_openai",
        hf_repo="EleutherAI/lambada_openai",
        hf_config="default",
        hf_split="test",
        hf_revision="900124bf3b8235c6daf21033af9948b3f07346c4",
        required_columns=("text",),
        expected_min_rows=5_000,
    ),
    BenchmarkDatasetSpec(
        task="hellaswag",
        hf_repo="Rowan/hellaswag",
        hf_config=None,
        hf_split="validation",
        hf_revision="218ec52e09a7e7462a5400043bb9a69a41d06b76",
        required_columns=("activity_label", "ctx", "ctx_a", "ctx_b", "endings", "label"),
        expected_min_rows=10_000,
    ),
    BenchmarkDatasetSpec(
        task="piqa",
        hf_repo="baber/piqa",
        hf_config=None,
        hf_split="validation",
        hf_revision="142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        required_columns=("goal", "sol1", "sol2", "label"),
        expected_min_rows=1_800,
    ),
    BenchmarkDatasetSpec(
        task="arc_easy",
        hf_repo="allenai/ai2_arc",
        hf_config="ARC-Easy",
        hf_split="test",
        hf_revision="210d026faf9955653af8916fad021475a3f00453",
        required_columns=("question", "choices", "answerKey"),
        expected_min_rows=2_300,
    ),
    BenchmarkDatasetSpec(
        task="arc_challenge",
        hf_repo="allenai/ai2_arc",
        hf_config="ARC-Challenge",
        hf_split="test",
        hf_revision="210d026faf9955653af8916fad021475a3f00453",
        required_columns=("question", "choices", "answerKey"),
        expected_min_rows=1_100,
    ),
    BenchmarkDatasetSpec(
        task="sciq",
        hf_repo="allenai/sciq",
        hf_config=None,
        hf_split="test",
        hf_revision="2c94ad3e1aafab77146f384e23536f97a4849815",
        required_columns=("support", "question", "correct_answer", "distractor1", "distractor2", "distractor3"),
        expected_min_rows=1_000,
    ),
    BenchmarkDatasetSpec(
        task="winogrande",
        hf_repo="allenai/winogrande",
        hf_config="winogrande_xl",
        hf_split="validation",
        hf_revision="01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        required_columns=("sentence", "option1", "option2", "answer"),
        expected_min_rows=1_200,
    ),
    BenchmarkDatasetSpec(
        task="wikitext103",
        hf_repo="Salesforce/wikitext",
        hf_config="wikitext-103-raw-v1",
        hf_split="test",
        hf_revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        required_columns=("text",),
        expected_min_rows=4_000,
    ),
    BenchmarkDatasetSpec(
        task="boolq",
        hf_repo="google/boolq",
        hf_config=None,
        hf_split="validation",
        hf_revision="35b264d03638db9f4ce671b711558bf7ff0f80d5",
        required_columns=("passage", "question", "answer"),
        expected_min_rows=3_200,
    ),
    BenchmarkDatasetSpec(
        task="gsm8k",
        hf_repo="openai/gsm8k",
        hf_config="main",
        hf_split="test",
        hf_revision="740312add88f781978c0658806c59bc2815b9866",
        required_columns=("question", "answer"),
        expected_min_rows=1_300,
        used_in_public_eval=False,
    ),
    BenchmarkDatasetSpec(
        task="openai_humaneval",
        hf_repo="openai/openai_humaneval",
        hf_config=None,
        hf_split="test",
        hf_revision="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        required_columns=("prompt", "canonical_solution", "test"),
        expected_min_rows=164,
        used_in_public_eval=False,
    ),
    BenchmarkDatasetSpec(
        task="pg19_val",
        hf_repo="emozilla/pg19",
        hf_config=None,
        hf_split="validation",
        hf_revision="d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
        required_columns=("text",),
        expected_min_rows=50,
    ),
    BenchmarkDatasetSpec(
        task="pg19_test",
        hf_repo="emozilla/pg19",
        hf_config=None,
        hf_split="test",
        hf_revision="d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
        required_columns=("text",),
        expected_min_rows=100,
    ),
)

BENCHMARK_SPECS_BY_TASK: dict[str, BenchmarkDatasetSpec] = {
    spec.task: spec for spec in PINNED_BENCHMARK_SPECS
}

POSTTRAIN_BENCHMARK_REGISTRY_VERSION = "v5_pt_reg_1"

# Dedicated post-training public benchmark specs (separate from v5 pretrain `PINNED_BENCHMARK_SPECS`
# so v5 corpus hashes and base `public_eval_cache` remain strictly immutable).
POSTTRAIN_BENCHMARK_SPECS: tuple[BenchmarkDatasetSpec, ...] = (
    BenchmarkDatasetSpec(
        task="ifeval",
        hf_repo="google/IFEval",
        hf_config="default",
        hf_split="train",
        hf_revision="966cd89545d6b6acfd7638bc708b98261ca58e84",
        required_columns=("key", "prompt", "instruction_id_list", "kwargs"),
        expected_min_rows=541,
    ),
    BENCHMARK_SPECS_BY_TASK["gsm8k"],
    BenchmarkDatasetSpec(
        task="openai_humaneval",
        hf_repo="openai/openai_humaneval",
        hf_config=None,
        hf_split="test",
        hf_revision="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        required_columns=("task_id", "prompt", "canonical_solution", "test", "entry_point"),
        expected_min_rows=164,
    ),
    BenchmarkDatasetSpec(
        task="mbpp",
        hf_repo="google-research-datasets/mbpp",
        hf_config="full",
        hf_split="test",
        hf_revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        required_columns=("task_id", "text", "code", "test_list", "test_setup_code"),
        expected_min_rows=500,
    ),
)

POSTTRAIN_BENCHMARK_SPECS_BY_TASK: dict[str, BenchmarkDatasetSpec] = {
    spec.task: spec for spec in POSTTRAIN_BENCHMARK_SPECS
}
POSTTRAIN_PUBLIC_TASKS: tuple[str, ...] = tuple(spec.task for spec in POSTTRAIN_BENCHMARK_SPECS)


def stable_json_sha256(obj: object) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable object."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def benchmark_registry_sha256() -> str:
    """Return a stable SHA-256 fingerprint covering every pinned benchmark revision and schema."""
    return stable_json_sha256(
        {
            "version": BENCHMARK_REGISTRY_VERSION,
            "specs": [asdict(s) for s in PINNED_BENCHMARK_SPECS],
        }
    )


def posttrain_benchmark_registry_sha256() -> str:
    """Return a stable SHA-256 fingerprint covering every pinned post-training public benchmark spec."""
    return stable_json_sha256(
        {
            "version": POSTTRAIN_BENCHMARK_REGISTRY_VERSION,
            "specs": [asdict(s) for s in POSTTRAIN_BENCHMARK_SPECS],
        }
    )


DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH = f"eval_cache/posttrain_v1_{posttrain_benchmark_registry_sha256()[:12]}"


def write_verified_posttrain_suite(
    cache_dir: Path,
    task: str,
    items: Sequence[dict[str, object]],
) -> tuple[Path, str]:
    """Atomically write one revision- and SHA-256-verified post-training public benchmark suite JSON."""
    if task not in POSTTRAIN_BENCHMARK_SPECS_BY_TASK:
        raise ValueError(f"Unknown post-training public benchmark task {task!r}")
    spec = POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task]
    item_list = [dict(item) for item in items]
    sha = stable_json_sha256(item_list)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{task}.json"
    payload = {
        "task": task,
        "hf_repo": spec.hf_repo,
        "hf_config": spec.hf_config,
        "hf_split": spec.hf_split,
        "hf_revision": spec.hf_revision,
        "count": len(item_list),
        "sha256": sha,
        "items": item_list,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(cache_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            _ = fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path, sha


def load_verified_posttrain_suite(cache_dir: Path, task: str) -> tuple[list[dict[str, object]], str]:
    """Load and revision/SHA-256 verify one offline cached post-training benchmark JSON."""
    if task not in POSTTRAIN_BENCHMARK_SPECS_BY_TASK:
        raise ValueError(f"Unknown post-training public benchmark task {task!r}")
    spec = POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task]
    path = cache_dir / f"{task}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing offline post-training eval cache for {task!r} at {path}; run cache builder first"
        )
    try:
        raw_obj = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:
        raise ValueError(f"Corrupt JSON in offline eval cache for {task!r} at {path}") from exc
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Corrupt offline eval cache for {task!r} at {path}: expected JSON object")  # noqa: TRY004
    raw = cast("dict[str, object]", raw_obj)
    items_obj = raw.get("items")
    if not isinstance(items_obj, list) or not items_obj:
        raise ValueError(f"Corrupt or empty offline eval cache for {task!r} at {path}")
    items = cast("list[dict[str, object]]", items_obj)
    actual_sha = stable_json_sha256(items)
    if (
        raw.get("task") != task
        or raw.get("hf_revision") != spec.hf_revision
        or actual_sha != str(raw.get("sha256", ""))
        or ("count" in raw and raw.get("count") != len(items))
    ):
        raise ValueError(
            f"Corrupt or mismatched offline eval cache for {task!r} at {path} "
            + f"(expected revision={spec.hf_revision}, computed sha256={actual_sha[:12]})"
        )
    return items, actual_sha


def clean_hellaswag_text(text: str) -> str:
    """Canonical HellaSwag whitespace/bracket normalization shared by eval and firewall."""
    cleaned = text.strip()
    cleaned = cleaned.replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", cleaned).replace("  ", " ")


def format_hellaswag_prompt(row: Mapping[str, object]) -> str:
    """Return the exact cleaned HellaSwag prompt scored by `public_eval.py`."""
    return clean_hellaswag_text(
        f"{row['activity_label']}: {row['ctx_a']} {str(row['ctx_b']).capitalize()}"
    )


def validate_benchmark_rows(spec: BenchmarkDatasetSpec, rows: Sequence[Mapping[str, object]]) -> None:
    """Verify required columns and minimum row count for a pinned benchmark split."""
    if len(rows) < spec.expected_min_rows:
        raise RuntimeError(
            f"Benchmark {spec.task} ({spec.hf_repo}@{spec.hf_revision[:10]}) returned "
            + f"{len(rows)} rows < expected_min_rows={spec.expected_min_rows}"
        )
    sample = rows[0]
    missing = [col for col in spec.required_columns if col not in sample]
    if missing:
        raise RuntimeError(
            f"Benchmark {spec.task} missing required columns {missing}; found {sorted(sample.keys())}"
        )


@dataclass(frozen=True, slots=True)
class BenchmarkFirewallSpans:
    """Extracted text/pair/math/code spans for one benchmark example."""

    fields: tuple[str, ...]
    disambiguated_pairs: tuple[str, ...] = ()
    math_spans: tuple[str, ...] = ()
    code_spans: tuple[str, ...] = ()


def format_piqa_prompt(goal: str) -> str:
    """Canonical PIQA evaluation prompt shared with the benchmark contamination firewall."""
    return f"Question: {goal}\nAnswer:"


def format_arc_prompt(question: str) -> str:
    """Canonical ARC evaluation prompt shared with the benchmark contamination firewall."""
    return f"Question: {question}\nAnswer:"


def format_sciq_prompt(support: str, question: str) -> str:
    """Canonical SciQ evaluation prompt shared with the benchmark contamination firewall."""
    return f"{support.lstrip()}\nQuestion: {question}\nAnswer:"


def format_boolq_prompt(passage: str, question: str) -> str:
    """Canonical BoolQ evaluation prompt shared with the benchmark contamination firewall."""
    return f"{passage}\nQuestion: {question}\nAnswer:"


def extract_firewall_spans(task: str, row: Mapping[str, object]) -> BenchmarkFirewallSpans:
    """Extract all protected fields, scored choices, and disambiguated pairs for `task`."""
    if task == "lambada_openai":
        text = str(row["text"]).rstrip()
        return BenchmarkFirewallSpans(fields=(text,))

    if task == "hellaswag":
        raw_ctx = str(row["ctx"])
        eval_prompt = format_hellaswag_prompt(row)
        raw_endings = [str(e) for e in cast("Sequence[object]", row["endings"])]
        clean_endings = [clean_hellaswag_text(e) for e in raw_endings]
        fields = [raw_ctx, eval_prompt, *raw_endings, *clean_endings]
        pairs = [f"{eval_prompt} {e}" for e in clean_endings] + [f"{raw_ctx} {e}" for e in raw_endings]
        return BenchmarkFirewallSpans(fields=tuple(fields), disambiguated_pairs=tuple(pairs))

    if task == "piqa":
        goal = str(row["goal"])
        s1, s2 = str(row["sol1"]), str(row["sol2"])
        eval_prompt = format_piqa_prompt(goal)
        return BenchmarkFirewallSpans(
            fields=(goal, s1, s2),
            disambiguated_pairs=(
                f"{goal} {s1}",
                f"{goal} {s2}",
                f"Goal: {goal} Solution: {s1}",
                f"Goal: {goal} Solution: {s2}",
                f"{eval_prompt} {s1}",
                f"{eval_prompt} {s2}",
            ),
        )

    if task in {"arc_easy", "arc_challenge"}:
        q = str(row["question"])
        eval_prompt = format_arc_prompt(q)
        choices_map = cast("Mapping[str, Sequence[object]]", row["choices"])
        choice_texts = [str(t) for t in choices_map["text"]]
        pairs = [f"{q} {c}" for c in choice_texts] + [f"{eval_prompt} {c}" for c in choice_texts]
        return BenchmarkFirewallSpans(
            fields=(q, *choice_texts),
            disambiguated_pairs=tuple(pairs),
        )

    if task == "sciq":
        support = str(row["support"]).lstrip()
        q = str(row["question"])
        choices = [
            str(row["correct_answer"]),
            str(row["distractor1"]),
            str(row["distractor2"]),
            str(row["distractor3"]),
        ]
        non_empty_choices = [c for c in choices if c.strip()]
        fields = [f for f in (support, q) if f.strip()] + non_empty_choices
        pairs = [f"{q} {c}" for c in non_empty_choices] + [
            f"Question: {q}\nAnswer: {c}" for c in non_empty_choices
        ]
        if support.strip():
            eval_prompt = format_sciq_prompt(support, q)
            pairs.append(f"{support} {q}")
            pairs.extend(f"{eval_prompt} {c}" for c in non_empty_choices)
        return BenchmarkFirewallSpans(fields=tuple(fields), disambiguated_pairs=tuple(pairs))

    if task == "winogrande":
        sent = str(row["sentence"])
        opt1, opt2 = str(row["option1"]), str(row["option2"])
        return BenchmarkFirewallSpans(
            fields=(sent, sent.replace("_", opt1), sent.replace("_", opt2)),
        )

    if task == "boolq":
        passage = str(row["passage"])
        q = str(row["question"])
        eval_prompt = format_boolq_prompt(passage, q)
        return BenchmarkFirewallSpans(
            fields=(passage, q),
            disambiguated_pairs=(
                f"{passage} {q}",
                f"{q} yes",
                f"{q} no",
                f"{eval_prompt} yes",
                f"{eval_prompt} no",
            ),
        )

    if task == "gsm8k":
        q = str(row["question"])
        a = str(row["answer"])
        return BenchmarkFirewallSpans(
            fields=(q, a),
            disambiguated_pairs=(f"{q} {a}",),
            math_spans=(q, a),
        )

    if task == "openai_humaneval":
        prompt = str(row["prompt"])
        sol = str(row["canonical_solution"])
        test = str(row["test"])
        return BenchmarkFirewallSpans(
            fields=(prompt, sol),
            code_spans=(prompt, sol, f"{prompt}\n{sol}", test),
        )

    if task in {"pg19_val", "pg19_test"}:
        return BenchmarkFirewallSpans(fields=(str(row["text"]),))

    raise ValueError(f"Unknown benchmark task {task!r}")
