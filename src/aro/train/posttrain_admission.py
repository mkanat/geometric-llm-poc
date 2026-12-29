"""Content and execution checks for fresh, reviewed CD2 SFT releases."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.chat_format import EOD_ID, PAD_ID
from aro.data.posttrain_data import (
    load_bucket_metas,
    read_verified_code_config,
    resolve_steps_for_scored_target,
    scheduled_prefix_stats,
    verify_exclusion_payload,
)
from aro.data.posttrain_eval_tasks import PANEL_SOURCES
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import posttrain_judgments as judgments
from aro.train.posttrain_calibration import TRIAL_STEPS, rank_summary
from aro.train.posttrain_campaign import (
    CAMPAIGN_DIR,
    CAMPAIGN_ID,
    CampaignLedger,
    InferenceRates,
    MeasuredRates,
    h100_cost,
    quote_calibration,
    quote_production,
)
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256, sft_execution_policy
from aro.train.posttrain_eval import CD2_DECODE_ROWS
from aro.train.posttrain_observability import quarter_steps, validate_sft_receipts
from aro.train.posttrain_review import (
    verify_fresh_ballots,
    verify_membership,
    verify_reader_validation,
    verify_review,
    verify_review_history,
    verify_trial_reviews,
)
from aro.train.posttrain_transfer_run import protocol_digest

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from aro.data.posttrain_data import PostTrainManifest
    from aro.train.posttrain_campaign import Quote

BASE_PATH = "aro717_v5_c8_cd2_21b_ext/step_160000.pt"
V4_PATH = "posttrain/aro717_v5_c8_cd2_pt_v4_sft_bb141100/sft/checkpoint_step_002791.pt"
V5_PATH = "posttrain/aro717_v5_c8_cd2_pt_v5_sft_19ecc924/sft/checkpoint_step_003970.pt"
TOKENIZER = "/data/scaling_v5/sota_v5_21b/b01/tokenizer.json"
BASE_SHA = "c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200"
V4_SHA = "9232c813ea4919a8cb4d66b5f0bcb6cad64dfea9f151219fea7f9f171a86fe6a"
V5_SHA = "f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643"
TOK_SHA = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
CORPUS_SHA = "c313e31bd6e6c913ecfb23d397fb5bb9f103dbcaa7f36cd25c12a1e575986b7d"
PRIVATE_TRIAL = "pt_cd2_v9_trial_01"
_REVIEW_EVIDENCE = (
    "plan", "preview", "ordered_replay", "preview_review", "scheduled_review", "controls", "reader_validation",
    "eligibility", "replacements", "transfer", "qualification", "reviewer",
)
_DOMAIN_PCT = {"chat": 32, "code": 30, "math": 28, "tools": 5, "grounded": 5}
_MASK_BYTES = tuple(bytes((i >> bit) & 1 for bit in range(8)) for i in range(256))
_WINDOW = struct.Struct("<2049H")


def _load(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"Missing required campaign file {path.name}")
    return cast("dict[str, object]", json.loads(path.read_bytes()))


def _expect(actual: Mapping[str, object], expected: Mapping[str, object]) -> None:
    for name, value in expected.items():
        if name not in actual or stable_json_sha256(actual[name]) != stable_json_sha256(value):
            raise ValueError(f"CD2 admission mismatch for {name}")


def _sha(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest in CD2 evidence")
    return value


def runtime_identity() -> str:
    """Bind the reviewed worker, optimizer, kernels, wire format and scoring implementations."""
    root = Path(__file__).parent.parent
    files = (
        *PANEL_SOURCES,
        "geometry.py", "inference.py", "kernels.py", "layers.py", "nn_utils.py",
        "models/aro_lm.py", "models/checkpoint.py", "data/benchmark_registry.py", "data/ifeval_verifier.py",
        "data/chat_format.py", "data/posttrain_data.py", "data/posttrain_tasks.py",
        "data/scaling_corpus.py", "train/distributed.py", "train/distributed_worker.py", "train/modal_train.py",
        "train/posttrain_admission.py", "train/posttrain_assessment.py", "train/posttrain_calibration.py", "train/posttrain_campaign.py", "train/posttrain_child.py",
        "train/posttrain_config.py", "train/posttrain_confirmation.py", "train/posttrain_dispatch.py", "train/posttrain_eval.py", "train/posttrain_eval_calibration.py",
        "train/posttrain_execution.py", "train/posttrain_judgments.py", "train/posttrain_losses.py",
        "train/posttrain_observability.py", "train/posttrain_probes.py", "train/posttrain_public_eval.py",
        "train/posttrain_retention.py", "train/posttrain_review.py", "train/posttrain_rewards.py", "train/posttrain_rollouts.py",
        "train/posttrain_runner.py", "train/posttrain_sandbox.py", "train/posttrain_state.py",
        "train/posttrain_transfer.py", "train/posttrain_transfer_run.py", "train/posttrain_worker.py", "train/public_eval.py", "train/train_lm.py",
    )
    return stable_json_sha256({f: sha256_file(root / f) for f in files})


def reviewed_campaign(build_dir: Path, manifest: PostTrainManifest) -> bool:
    """Identify curated releases even when the client does not supply an enrollment flag."""
    if build_dir.name.startswith("pt_cd2_v9") or manifest.build_id.startswith("pt_cd2_v9"):
        return True
    path = build_dir / "build_receipt.json"
    return path.is_file() and bool(_load(path).get("curated_sft_sha256"))


def _prefix_sha(path: Path, n: int) -> str:
    with path.open("rb") as fp:
        data = fp.read(n)
    if len(data) != n:
        raise ValueError("Truncated scheduled data")
    return hashlib.sha256(data).hexdigest()


def _check_mix(prefix: dict[str, object], sources: list[str]) -> None:
    scored = int(str(prefix["total_scored_tokens"]))
    domains = cast("dict[str, int]", prefix["domain_scored_tokens"])
    counts = cast("dict[str, int]", prefix["source_scored_tokens"])
    local = {s for s in counts if s == "local" or s.startswith("local_")}
    if not sources or set(sources) != set(counts) or sum(counts.values()) != scored:
        raise ValueError("Scheduled source identities or denominators missing")
    if set(domains) != set(_DOMAIN_PCT) or sum(domains.values()) != scored or any(
        abs(100 * domains[d] - pct * scored) > scored for d, pct in _DOMAIN_PCT.items()
    ):
        raise ValueError("Scheduled domain allocation exceeds tolerance")
    if (
        sum(counts[s] for s in local) * 100 > 38 * scored
        or sum(s in local for s in sources) * 100 > 65 * len(sources)
        or sum(s.startswith("local_code") for s in sources) > 60_000
    ):
        raise ValueError("Scheduled local exposure exceeds limits")


def trial_update_order(steps: int) -> list[int]:
    """Repeat each complete global batch once, in a reproducible second order."""
    if steps < 2:
        raise ValueError("A second pass needs distinct batches")
    first = list(range(steps))
    second = sorted(first, key=lambda i: hashlib.sha256(f"cd2-pass-2:42:{i}".encode()).digest())
    if second == first or second[0] == first[-1]:
        second = second[1:] + second[:1]
    return first + second


def trial_exposure(summary: Mapping[str, object]) -> dict[str, object]:
    """Price and reconcile exactly two passes through the same audited prefix, excluding the tail."""
    counts = cast("list[int]", summary["update_scored_tokens"])
    order = trial_update_order(len(counts))
    if len(counts) != summary["total_steps"] or sum(counts) != summary["total_scored_tokens"]:
        raise ValueError("Inconsistent single-pass token totals")
    result = dict(summary)
    for key in ("total_steps", "total_packed_positions", "total_scored_tokens"):
        result[key] = 2 * int(str(summary[key]))
    for key in ("domain_scored_tokens", "source_scored_tokens"):
        result[key] = {k: 2 * v for k, v in cast("dict[str, int]", summary[key]).items()}
    result["update_scored_tokens"] = [counts[i] for i in order]
    result["batch_order_sha256"] = stable_json_sha256(order)
    return result


def release_identity(
    build_dir: Path, manifest: PostTrainManifest, manifest_sha: str, target: int,
) -> dict[str, object]:
    """Recompute exact prefix identity from a digest-verified publication on the host and each worker."""
    if (
        manifest.build_id != build_dir.name or manifest.is_fixture or manifest.seed != 42
        or set(manifest.buckets) != {2048} or manifest.tokenizer_sha256 != TOK_SHA
    ):
        raise ValueError("Incompatible CD2 release")
    if target not in {16_777_216, 33_554_432, 67_108_864}:
        raise ValueError("Incompatible CD2 release or token goal")
    config = read_verified_code_config(build_dir, manifest)
    if config is None:
        raise ValueError("CD2 requires complete imported Python verification")
    receipt = _load(build_dir / "build_receipt.json")
    if not receipt.get("curated_sft_sha256") or receipt.get("sft_scored_tokens_target") != target:
        raise ValueError("Missing curated source hashes or incorrect target")
    exclusions = _load(build_dir / "eval_exclusions.json")
    if not verify_exclusion_payload(exclusions, manifest, expected_seed=42, min_cases_per_domain=128):
        raise ValueError("Missing CD2 exclusions")
    metas = load_bucket_metas(build_dir, [2048])
    steps = resolve_steps_for_scored_target(
        manifest, build_dir, target, 65_536, 4, 2048, long_fraction=0.0, allow_wrap=False, meta_by_bucket=metas,
    )
    summary = scheduled_prefix_stats(
        manifest, build_dir, total_steps=steps, batch_positions=65_536, world_size=4, max_seq_len=2048,
        long_fraction=0.0, allow_wrap=False, meta_by_bucket=metas,
    )
    _expect(receipt, {"scheduled_prefix": summary})
    increments = cast("list[int]", summary["update_scored_tokens"])
    if min(increments) <= 0 or not sum(increments[:-1]) < target <= sum(increments):
        raise ValueError("Invalid update counts or scheduled target")
    windows = 32 * steps
    rows = metas[2048][:windows]
    if len(rows) != windows:
        raise ValueError("Incomplete scheduled prefix")
    sources = [s for row in rows for s in cast("list[str]", row["sources"])]
    _check_mix(summary, sources)
    folder = build_dir / "sft_L2048"
    # 32 windows per update always ends exactly on a byte boundary.
    identity: dict[str, object] = {
        "version": 2, "build_id": manifest.build_id, "manifest_sha256": _sha(manifest_sha),
        "exclusions_sha256": stable_json_sha256(exclusions), "data_config_sha256": config,
        "curated_sha256": stable_json_sha256(receipt["curated_sft_sha256"]),
        "target": target, "steps": steps, "positions": 65_536 * steps, "scored": sum(increments),
        "records": len(sources), "schedule_sha256": stable_json_sha256(summary),
        "sources": dict(Counter(sources)), "scores": summary["source_scored_tokens"],
        "ids_sha256": _prefix_sha(folder / "ids.bin", 2 * windows * 2049),
        "masks_sha256": _prefix_sha(folder / "mask.bin", windows * 2049 // 8),
        "metadata_sha256": stable_json_sha256(rows),
    }
    if manifest.build_id != PRIVATE_TRIAL:
        return identity
    if target != 16_777_216:
        raise ValueError("The private comparison requires a 16M unique prefix")
    exposure = trial_exposure(summary)
    return {
        **identity, "version": 3, "passes": 2, "unique_prefix": identity,
        "target": 2 * target, "steps": 2 * steps, "positions": exposure["total_packed_positions"],
        "scored": exposure["total_scored_tokens"], "records": 2 * len(sources),
        "sources": {k: 2 * n for k, n in Counter(sources).items()}, "scores": exposure["source_scored_tokens"],
        "schedule_sha256": stable_json_sha256(exposure), "batch_order_sha256": exposure["batch_order_sha256"],
    }


def _window_wires(ids: bytes, mask: bytes, meta: dict[str, object]) -> Iterator[tuple[str, str, int]]:
    tokens = cast("tuple[int, ...]", _WINDOW.unpack(ids))
    sources = cast("list[str]", meta["sources"])
    scores = cast("list[int]", meta["record_scored_tokens"])
    if tokens[0] != EOD_ID or mask[0] or not sources:
        raise ValueError("Invalid start of scheduled CD2 window")
    start = 1
    for source, score in zip(sources, scores, strict=True):
        end = tokens.index(EOD_ID, start)
        actions = mask[start:end]
        if mask[end] or score <= 0 or actions.count(1) != score:
            raise ValueError("Invalid scheduled CD2 record mask or score")
        wire = hashlib.sha256(ids[2 * start : 2 * end] + actions).hexdigest()
        yield wire, source, score
        start = end + 1
    if any(mask[start:]) or any(t != PAD_ID for t in tokens[start:]):
        raise ValueError("Unaccounted scheduled CD2 window contents")


def scheduled_wires(folder: Path, steps: int) -> Iterator[tuple[str, str, int]]:
    """Decode only complete scheduled updates. Eight L+1 windows end at a mask byte boundary."""
    with (folder / "ids.bin").open("rb") as ids, (folder / "mask.bin").open("rb") as bits, (
        folder / "meta.jsonl"
    ).open("rb") as metadata:
        for _ in range(steps * 4):
            packed = bits.read(2049)
            if len(packed) != 2049:
                raise ValueError("Truncated CD2 schedule mask")
            masks = b"".join(_MASK_BYTES[b] for b in packed)
            for start in range(0, len(masks), 2049):
                raw = ids.read(_WINDOW.size)
                line = metadata.readline()
                if len(raw) != _WINDOW.size or not line:
                    raise ValueError("Truncated CD2 schedule")
                meta = cast("dict[str, object]", json.loads(line))
                yield from _window_wires(raw, masks[start : start + 2049], meta)


def verify_approval(directory: Path, release: dict[str, object], expected_sha: str) -> dict[str, object]:
    """Require independent replay, a fresh review and all referenced evidence, including negative controls."""
    file = directory / "approval.json"
    document = _load(file)
    if sha256_file(file) != _sha(expected_sha):
        raise ValueError("CD2 approval digest mismatch")
    _expect(document, {
        "campaign": CAMPAIGN_ID, "release": release, "independent_replay": release,
        "runtime_sha256": runtime_identity(), "execution": sft_execution_policy("off"),
        "probe_sha256": B01_SFT_PROBE_SHA256, "parent_sha256": BASE_SHA, "incumbent_sha256": V5_SHA,
        "decision": "approved", "unresolved_blockers": [], "known_bad_scheduled": 0,
    })
    files = cast("dict[str, str]", document.get("evidence_sha256", {}))
    for key in _REVIEW_EVIDENCE:
        path = directory / f"{key}.json"
        if not path.is_file() or sha256_file(path) != _sha(files.get(key)):
            raise ValueError(f"Missing or changed CD2 review evidence {key}")
    preview = _load(directory / "preview_review.json")
    scheduled = _load(directory / "scheduled_review.json")
    for report in (preview, scheduled):
        _expect(cast("dict[str, object]", report["template_census"]), {"tokenizer_sha256": TOK_SHA})
    eligibility = _load(directory / "eligibility.json")
    _expect(eligibility, {
        "eligible": True, "schedule_sha256": release["schedule_sha256"], "known_bad_scheduled": 0,
        "unresolved_decisions": 0, "prior_negatives_replayed": True, "review_complete": True,
    })
    folder = directory.parent / "sft_L2048"
    population = _load(directory / "preview.json")
    if release.get("build_id") == PRIVATE_TRIAL:
        # Retain both failed qualifications and the actual earlier ballots.
        # This experiment uses the predeclared gross limits and has no release authority.
        _expect(files, {"reader_validation": "1dc540fe343f23bce1ef9e32737914dcd3ad932e2221c244b38f2cf6f1949e52"})
        _expect(_load(directory / "plan.json"), {
            "decision_sha256": "351bc3d60ba02621ef166d5d62fd5ebaa48832f032f6a8bd3fd8212a97f9f170",
            "public_release": False, "passes": 2, "preview_seed": 451275, "scheduled_seed": 451381,
        })
        unique = cast("dict[str, object]", release["unique_prefix"])
        verify_trial_reviews(
            eligibility, preview, scheduled, populations=(population, unique),
            digests=(files["preview"], stable_json_sha256(release)),
            records=scheduled_wires(folder, int(str(unique["steps"]))),
        )
    else:
        controls = _load(directory / "reader_validation.json")
        verify_reader_validation(controls)
        preview_id = verify_review(preview, "preview", files["preview"], population)
        scheduled_id = verify_review(scheduled, "scheduled", stable_json_sha256(release), release)
        if preview_id == scheduled_id:
            raise ValueError("CD2 scheduled review reused preview audit")
        verify_fresh_ballots(controls, preview, scheduled)
        verify_review_history(_load(directory / "controls.json"), controls, preview, scheduled)
        verify_membership(scheduled_wires(folder, int(str(release["steps"]))), preview, scheduled, eligibility)
    _expect(_load(directory / "reviewer.json"), {
        "skill": "sft-review", "fresh_context": True, "approved": True,
        "release_sha256": stable_json_sha256(release), "runtime_sha256": document["runtime_sha256"],
    })
    _ = protocol_digest(directory)
    return document


def _positive(obj: Mapping[str, object], key: str) -> float:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Missing positive measured value for {key}")
    return float(value)


def _check_trial(record: Mapping[str, object], mode: str, approval: str) -> None:
    ranks = 4 if mode == "sft" else 1
    _expect(record, {
        "stage": "calibrate", "calibrate_for": mode, "probes_executed": [mode],
        "approval_sha256": _sha(approval), "parent_sha256": BASE_SHA, "sft_fp8": "off",
        "world_size": ranks, "gpu": "H100!:4" if ranks == 4 else "H100!",
        "batch_positions": 65_536, "max_seq_len": 2048, "sft_execution": sft_execution_policy("off"),
        "use_compile": True, "truncated_by_deadline": False, "qualified": True,
    })
    if record.get("stopped_early_reason") or record.get("calibration_failed"):
        raise ValueError(f"Aborted {mode} calibration")


def inference_rates(evaluation: dict[str, object], approval: str) -> InferenceRates:
    """Validate and price the first probe before any SFT trial can be authorized."""
    _check_trial(evaluation, "eval", approval)
    _expect(evaluation, {"greedy_parity": True, "sandbox_qualified": True, "readout_gap_version": 2})
    check = evaluation.get("decoder_check")
    measurements = evaluation.get("decode_measurements")
    if not isinstance(check, dict) or not isinstance(measurements, dict) or not measurements:
        raise ValueError("Missing decoder qualification or timings")
    _expect(cast("dict[str, object]", check), {
        "rows": CD2_DECODE_ROWS, "steps": 8, "graph_exact": True, "graph_replays": 4,
        "top_choice_changes": 0, "full_prefix_comparisons": 2,
    })
    for kind, key, cap in (
        ("chain", "eval_tok_per_s", 1024), ("single", "short_tok_per_s", 512), ("sample", "sample_tok_per_s", 1024),
    ):
        timing = cast("dict[str, object]", measurements).get(kind)
        if not isinstance(timing, dict) or not timing:
            raise ValueError(f"Missing decoder timing for {kind}")
        record = cast("dict[str, object]", timing)
        _expect(record, {"batch": CD2_DECODE_ROWS, "cap": cap})
        if _positive(evaluation, key) != _positive(record, "positions_per_s"):
            raise ValueError(f"Decoder timing disagrees with {key}")
    return InferenceRates(
        decode_tokens_per_s=_positive(evaluation, "eval_tok_per_s"),
        choice_examples_per_s=_positive(evaluation, "choice_examples_per_s"),
        raw_positions_per_s=_positive(evaluation, "raw_positions_per_s"),
        long_documents_per_s=_positive(evaluation, "long_documents_per_s"),
        ranking_cases_per_s=_positive(evaluation, "ranking_cases_per_s"),
        eval_start_s=_positive(evaluation, "startup_s"),
        sandbox_call_s=_positive(evaluation, "sandbox_call_s"),
        short_tokens_per_s=_positive(evaluation, "short_tok_per_s"),
        sample_tokens_per_s=_positive(evaluation, "sample_tok_per_s"),
        wiki_documents_per_s=_positive(evaluation, "wiki_documents_per_s"),
    )


def calibration_rates(sft: dict[str, object], evaluation: dict[str, object], approval: str) -> MeasuredRates:
    """Reject missing probes, stale execution settings, unequal workloads and failed calibration."""
    _check_trial(sft, "sft", approval)
    inference = inference_rates(evaluation, approval)
    _expect(sft, {
        "fast_hopper": True, "gradient_parity": True, "update_parity": True, "rank_count": 4,
        "reload_exact": True, "diagnostics_exact": True, "readout_gap_version": 2,
    })
    maximum = sft.get("sim_max")
    steps = _positive(sft, "steps_completed")
    _ = _positive(sft, "final_loss")
    if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not 0 <= maximum <= 1e-4:
        raise ValueError("Invalid or unqualified maximum probability change")
    if steps != TRIAL_STEPS or _positive(sft, "consumed_tokens") != steps * 65_536:
        raise ValueError("Incomplete or unqualified SFT calibration")
    throughput = _positive(sft, "short_sft_pos_per_s")
    _expect(sft, rank_summary(sft.get("rank_measurements")))
    return MeasuredRates(
        calibration_sha256=stable_json_sha256([sft, evaluation]),
        positions_per_gpu_s=throughput, train_start_s=_positive(sft, "startup_s"),
        probe_s=_positive(sft, "probe_s"), boundary_s=_positive(sft, "boundary_s"), resume_s=_positive(sft, "resume_s"),
        decode_tokens_per_s=inference.decode_tokens_per_s, choice_examples_per_s=inference.choice_examples_per_s,
        raw_positions_per_s=inference.raw_positions_per_s, long_documents_per_s=inference.long_documents_per_s,
        ranking_cases_per_s=inference.ranking_cases_per_s, eval_start_s=inference.eval_start_s,
        sandbox_call_s=inference.sandbox_call_s, short_tokens_per_s=inference.short_tokens_per_s,
        sample_tokens_per_s=inference.sample_tokens_per_s, wiki_documents_per_s=inference.wiki_documents_per_s,
    )


def attempt_path(attempt: str) -> str:
    """Return a fresh campaign-scoped output directory for a single reservation."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", attempt):
        raise ValueError("Invalid campaign attempt ID")
    return f"{CAMPAIGN_DIR}/attempts/{attempt}"


def publication_path(build_id: str, approval: object) -> str:
    """Keep each reviewed trial runtime immutable even when the packed data are identical."""
    if not re.fullmatch(r"pt_cd2_v9_[a-zA-Z0-9_-]+", build_id):
        raise ValueError("Invalid CD2 publication ID")
    if build_id == PRIVATE_TRIAL:
        return f"{CAMPAIGN_DIR}/releases/{_sha(approval)}/{build_id}"
    return f"posttrain/data/{build_id}"


def validate_ticket(
    payload: dict[str, object], ledger: CampaignLedger, world_size: int, *, now: float,
) -> None:
    """Check the exact dispatch request against its sole unspent, time-limited reservation."""
    attempt = str(payload.get("campaign_attempt", ""))
    stage = str(payload["stage"])
    phase = "calibration" if stage == "calibrate" else stage
    _expect(payload, {"attempt_relpath": attempt_path(attempt)})
    if phase not in {"calibration", "sft", "eval"}:
        raise ValueError("Unapproved CD2 campaign stage")
    pending = [a for a in ledger.attempts if a.incurred is None]
    if len(pending) != 1 or pending[0].attempt != attempt or pending[0].phase != phase:
        raise ValueError("Missing unique CD2 campaign liability")
    charge = pending[0]
    if charge.request_sha256 != stable_json_sha256(payload):
        raise ValueError("Reserved request differs from dispatch")
    ttl = _positive(payload, "campaign_timeout_s")
    stop = _positive(payload, "stop_deadline_unix")
    if not ttl.is_integer() or not now < stop < now + ttl:
        raise ValueError("Expired or unbounded campaign deadline")
    if charge.authorized < h100_cost(ttl, world_size):
        raise ValueError("Worker timeout exceeds authorized liability")
    ledger.check({})


def claim_dispatch(root: Path, payload: dict[str, object], world_size: int) -> Path:
    """Reserve one new remote directory before any torchrun process can touch its checkpoints."""
    ledger = CampaignLedger.read(root / CAMPAIGN_DIR / "ledger.json")
    validate_ticket(payload, ledger, world_size, now=time.time())
    directory = root / attempt_path(str(payload["campaign_attempt"]))
    directory.mkdir(parents=True, exist_ok=False)
    _ = atomic_write_json(directory / "request.json", payload)
    return directory


def lineage(approval: str, *, trial_attempt: str | None, calibration: str | None) -> str:
    """Make a disposable trial incompatible with any production resume, including on identical rows."""
    if trial_attempt is None:
        source = {"production_calibration": _sha(calibration)}
    elif calibration is None:
        source = {"disposable": attempt_path(trial_attempt)}
    else:
        raise ValueError("Conflicting calibration identities")
    return stable_json_sha256({"campaign": CAMPAIGN_ID, "approval": _sha(approval), **source})


def _accounted(
    root: Path, ledger: CampaignLedger, attempt: str, phase: str, approval: str,
) -> tuple[dict[str, object], dict[str, object]]:
    directory = root / attempt_path(attempt)
    charge = next((c for c in ledger.attempts if c.attempt == attempt and c.phase == phase), None)
    if charge is None or charge.incurred is None or charge.incurred <= 0 or charge.incurred > charge.authorized:
        raise ValueError(f"Missing or unaccounted {phase} execution")
    receipt = directory / "settlement.json"
    if sha256_file(receipt) != charge.receipt_sha256:
        raise ValueError("Changed campaign settlement")
    request = _load(directory / "request.json")
    if stable_json_sha256(request) != charge.request_sha256:
        raise ValueError("Changed campaign request")
    _expect(request, {"campaign_attempt": attempt, "approval_sha256": approval,
                      "stage": "calibrate" if phase == "calibration" else phase})
    evidence = _load(receipt)
    _expect(evidence, {
        "attempt": attempt, "request_sha256": charge.request_sha256, "incurred": charge.incurred,
        "phase": phase, "teardown_verified": True,
    })
    return request, evidence


def _settled_trial(
    root: Path, ledger: CampaignLedger, attempt: str, approval: str, mode: str,
) -> dict[str, object]:
    request, evidence = _accounted(root, ledger, attempt, "calibration", approval)
    trial = lineage(approval, trial_attempt=attempt, calibration=None)
    _expect(request, {"calibrate_for": mode, "lineage_sha256": trial})
    path = root / attempt_path(attempt) / "calibration_receipt.json"
    _expect(evidence, {"status": "complete", "calibration_receipt_sha256": sha256_file(path)})
    receipt = _load(path)
    _expect(receipt, {
        "attempt": attempt, "lineage_sha256": trial, "request_sha256": stable_json_sha256(request),
    })
    return receipt


def _verify_campaign_rates(
    payload: Mapping[str, object], ledger: CampaignLedger, root: Path, approval: str,
) -> MeasuredRates:
    records = [
        _settled_trial(root, ledger, str(payload.get(f"{mode}_calibration_attempt", "")), approval, mode)
        for mode in ("sft", "eval")
    ]
    rates = calibration_rates(records[0], records[1], approval)
    if rates.calibration_sha256 != payload.get("calibration_sha256"):
        raise ValueError("Changed SFT or evaluation rate receipt")
    return rates


def verify_recovered_final(
    directory: Path, request: Mapping[str, object], pointer: Mapping[str, object], evidence: Mapping[str, object],
) -> None:
    """Replay the final worker checks when a completed save outlived its result message."""
    step = int(str(request["total_steps"]))
    snapshot = cast("dict[str, object]", pointer["snapshot"])
    _expect(snapshot, {
        "step": step, "lineage_sha256": request["lineage_sha256"], "sft_probe_sha256": B01_SFT_PROBE_SHA256,
        "sft_execution": sft_execution_policy("off"), "consumed_tokens": step * 65_536,
    })
    resume = directory / f"resume_step_{step:06d}.pt"
    meta = resume.with_suffix(".meta.json")
    _expect(_load(meta), {"snapshot": snapshot})
    log = validate_sft_receipts(resume, _sha(pointer["resume_sha256"]), _sha(pointer["infer_sha256"]), final=True)
    _expect(log, {
        "failure": "", "start_step": request["start_step"], "quarter_steps": list(quarter_steps(step)),
        "predecessor": request.get("resume_sha256") or "",
    })
    telemetry = sha256_file(directory / "telemetry.json")
    _expect(evidence, {
        "telemetry_sha256": telemetry, "milestone_sha256": telemetry, "sidecar_sha256": sha256_file(meta),
    })
    milestone = directory / "milestones" / f"{step:06d}_{log['segment_id']}.json"
    if sha256_file(milestone) != telemetry or "worker_result_sha256" in evidence:
        raise ValueError("Conflicting final SFT receipts")


def check_production_boundary(  # noqa: PLR0913
    root: Path, ledger: CampaignLedger, payload: Mapping[str, object], release: Mapping[str, object], *,
    attempt: str, final: bool,
) -> tuple[str, str]:
    """Resolve the exact previous boundary only through a settled, non-calibration SFT attempt."""
    prefix = attempt_path(attempt)
    request, evidence = _accounted(root, ledger, attempt, "sft", _sha(payload["approval_sha256"]))
    run_id = _sha(payload["lineage_sha256"])
    _expect(request, {
        "lineage_sha256": run_id, "calibration_sha256": payload["calibration_sha256"],
        "total_steps": release["steps"], "parent_sha256": BASE_SHA,
    })
    current = root / prefix / "latest_boundary.json"
    _expect(evidence, {
        "status": "complete" if final else "interrupted", "latest_boundary_sha256": sha256_file(current),
    })
    pointer = _load(current)
    snapshot = cast("dict[str, object]", pointer["snapshot"])
    step = int(str(snapshot["step"]))
    total = int(str(release["steps"]))
    if not 0 < step <= total or final != (step == total):
        raise ValueError("Unexpected production SFT boundary")
    _expect(snapshot, {
        "stage": "sft", "input_sha256": release["manifest_sha256"], "parent_sha256": BASE_SHA,
        "lineage_sha256": run_id, "tokenizer_sha256": TOK_SHA, "corpus_sha256": CORPUS_SHA,
        "sft_probe_sha256": B01_SFT_PROBE_SHA256, "sft_execution": sft_execution_policy("off"),
        "executed_steps": step, "scheduled_steps": step, "policy_version": step, "data_cursor": step,
        "consumed_tokens": step * 65536,
    })
    resume = f"{prefix}/resume_step_{step:06d}.pt"
    inference = f"{prefix}/checkpoint_step_{step:06d}.pt"
    _expect(pointer, {"resume_path": resume, "infer_path": inference, "path_base": "runs_root"})
    if not final:
        return resume, _sha(pointer["resume_sha256"])
    _expect(snapshot, {"scored_tokens": release["scored"], "consumed_tokens": release["positions"]})
    if evidence.get("recovered_final") is True:
        verify_recovered_final(root / prefix, request, pointer, evidence)
        return inference, _sha(pointer["infer_sha256"])
    result = root / prefix / "worker_result.json"
    _expect(evidence, {"worker_result_sha256": sha256_file(result)})
    _expect(_load(result), {
        "stage": "sft", "steps_completed": step, "skipped_steps": 0, "stopped_early_reason": None,
        "final_infer_sha256": pointer["infer_sha256"], "scored_tokens": release["scored"],
        "consumed_tokens": release["positions"], "telemetry_segment_id": snapshot["sft_segment_id"],
        "telemetry_sha256": sha256_file(root / prefix / "telemetry.json"),
    })
    return inference, _sha(pointer["infer_sha256"])


def validate_recipe(payload: Mapping[str, object], release: Mapping[str, object], world_size: int) -> None:
    """Bind calibration and production to one approved training recipe and matched controls."""
    stage = str(payload["stage"])
    if payload.get("allow_fixture") or not payload.get("enforce_c8_contract", True):
        raise ValueError("CD2 requires the production contract")
    _expect(payload, {
        "build_relpath": publication_path(str(release["build_id"]), payload.get("approval_sha256")), "seed": 42,
        "tested_code_config_sha256": release["data_config_sha256"], "expected_max_seq_len": 2048,
        "expected_corpus_manifest_hash": CORPUS_SHA, "tokenizer_path": TOKENIZER,
        "sft_probe_sha256": B01_SFT_PROBE_SHA256,
    })
    if stage in {"sft", "calibrate"}:
        mode = str(payload.get("calibrate_for", "")) if stage == "calibrate" else "sft"
        if mode not in {"sft", "eval"} or world_size != (4 if mode == "sft" else 1):
            raise ValueError("Unmatched CD2 workload or rank count")
        _expect(payload, {
            "gpu": "H100!:4" if mode == "sft" else "H100!", "parent_sha256": BASE_SHA,
            "parent_checkpoint": BASE_PATH, "required_milestone": "21b", "batch_positions": 65_536, "sft_fp8": "off", "peak_lr": 3e-5,
            "sft_execution": sft_execution_policy("off"), "sft_probe_sha256": B01_SFT_PROBE_SHA256,
            "emb_lr_scale": 1.0, "radial_lr_scale": 1.0, "res_alpha_lr_scale": 1.0, "role_pairs_lr_scale": 1.0,
        })
        if mode == "sft":
            _expect(payload, {
                "sft_scored_tokens": release["target"], "total_steps": release["steps"], "long_sft_fraction": 0.0,
                "segment_end_step": release["steps"], "checkpoint_interval_s": 0.0,
            })
        if payload.get("eval_panel") is not None:
            raise ValueError("Evaluation panels are not permitted in an SFT or calibration dispatch")
        if stage == "calibrate":
            _expect(payload, {
                "calibration_receipt_relpath": f"{payload['attempt_relpath']}/calibration_receipt.json",
                "sandbox_backend": "modal", "resume_from": None,
            })
    elif stage == "eval" and world_size == 1 and payload.get("eval_panel") in {"transfer", "readiness", "public"}:
        _expect(payload, {
            "gpu": "H100!", "eval_stage": "sft", "sandbox_backend": "modal", "resume_from": None,
        })
    elif stage == "eval" and world_size == 1 and payload.get("eval_panel") in {"dev", "locked"}:
        locked = payload["eval_panel"] == "locked"
        _expect(payload, {
            "gpu": "H100!", "eval_stage": "sft", "baseline_sha256": BASE_SHA,
            "baseline_checkpoint": BASE_PATH, "reference_checkpoint": V4_PATH,
            "bootstrap_resamples": 10_000, "resume_from": None,
            "reference_sha256": V4_SHA, "reference_report_path": None, "require_reference_report": True,
            "eval_max_new_tokens": 1024, "sandbox_backend": "modal", "eval_cases_per_domain": 128,
            "eval_grounded_cases": 256 if locked else 128, "public_eval_max_examples": 0 if locked else 128,
        })
    else:
        raise ValueError("CD2 stage or rank count not covered by the SFT review")


def validate_worker_admission(  # noqa: PLR0913
    payload: dict[str, object], build_dir: Path, manifest: PostTrainManifest, manifest_sha: str,
    *, output_root: Path, world_size: int,
) -> None:
    """Verify approval, calibration and reserved spend again after actual worker readback."""
    approval = _sha(payload.get("approval_sha256"))
    ledger = CampaignLedger.read(output_root / CAMPAIGN_DIR / "ledger.json")
    validate_ticket(payload, ledger, world_size, now=time.time())
    target = int(str(_load(build_dir / "build_receipt.json")["sft_scored_tokens_target"]))
    identity = release_identity(build_dir, manifest, manifest_sha, target)
    _expect(payload, {"campaign_target": identity["target"]})
    _ = verify_approval(build_dir / "admission", identity, approval)
    validate_recipe(payload, identity, world_size)
    if stable_json_sha256(_load(output_root / str(payload["attempt_relpath"]) / "request.json")) != stable_json_sha256(payload):
        raise ValueError("Dispatch claim mismatch")
    validate_history(output_root, payload, ledger, identity)
    if payload.get("eval_panel") in {"locked", "public"}:
        verify_selection(output_root, build_dir, ledger, payload)


def assessment_archives(  # noqa: PLR0913
    root: Path, ledger: CampaignLedger, completed: Mapping[str, str], *,
    panel: str, approval: str, candidate: str, dev: str,
) -> dict[str, judgments.Archive]:
    """Read each transcript hash from a paid assessment for this particular development winner."""
    archives: dict[str, judgments.Archive] = {}
    for arm, sha in (("candidate", _sha(candidate)), ("v5", V5_SHA)):
        job = f"{panel}-{arm}"
        attempt = completed.get(job)
        if attempt is None:
            raise ValueError(f"Missing matched results for {job}")
        request, settlement = _accounted(root, ledger, attempt, "eval", approval)
        _expect(request, {"dev_attempt": dev, "eval_panel": panel, "parent_sha256": sha, "campaign_job": job})
        folder = root / attempt_path(attempt)
        result = folder / "worker_result.json"
        _expect(settlement, {"status": "complete", "worker_result_sha256": sha256_file(result)})
        report = _load(result)
        _expect(report, {
            "attempt": attempt, "panel": panel, "checkpoint_sha256": sha,
            "request_sha256": stable_json_sha256(request), "approval_sha256": approval,
        })
        archives[arm] = judgments.Archive(attempt, sha, folder / "generations.json", _sha(report["generations_sha256"]))
    return archives


def verify_selection(root: Path, build: Path, ledger: CampaignLedger, payload: Mapping[str, object]) -> None:
    """Recompute the decision from saved generations and ballots before any locked or public run."""
    approval = _sha(payload["approval_sha256"])
    dev = str(payload["dev_attempt"])
    request, _ = _accounted(root, ledger, dev, "eval", approval)
    selected = root / CAMPAIGN_DIR / "selected.json"
    if sha256_file(selected) != _sha(payload["selection_sha256"]):
        raise ValueError("Changed CD2 selection")
    document = _load(selected)
    archives = assessment_archives(
        root, ledger, cast("dict[str, str]", payload["completed_assessments"]), panel="transfer",
        approval=approval, candidate=_sha(request["parent_sha256"]), dev=dev,
    )
    pair = judgments.Matched.load(build / "admission", TOK_SHA, archives, "transfer")
    expected = pair.selection(cast("judgments.Votes", document["votes"]), approval=approval, dev=dev, archives=archives)
    if stable_json_sha256(document) != stable_json_sha256(expected):
        raise ValueError("Selected result differs from matched transfer replay")


def paid_public_report(
    root: Path, ledger: CampaignLedger, attempt: str, *, approval: str, checkpoint: str,
) -> tuple[dict[str, object], dict[str, object]]:
    """Bind a full public report and its prediction archive to one settled comparison arm."""
    request, settlement = _accounted(root, ledger, attempt, "eval", approval)
    job = "public-v5" if checkpoint == V5_SHA else "public-candidate"
    _expect(request, {
        "eval_panel": "public", "parent_sha256": _sha(checkpoint), "campaign_job": job,
        "selection_sha256": sha256_file(root / CAMPAIGN_DIR / "selected.json"),
    })
    folder = root / attempt_path(attempt)
    result = folder / "worker_result.json"
    report = folder / "public_report.json"
    predictions = sha256_file(folder / "predictions.jsonl.gz")
    artifacts = {"public_report_sha256": sha256_file(report), "predictions_sha256": predictions}
    _expect(settlement, {"status": "complete", "worker_result_sha256": sha256_file(result)})
    _expect(_load(result), {
        "attempt": attempt, "request_sha256": stable_json_sha256(request), "approval_sha256": approval,
        "panel": "public", "checkpoint_sha256": checkpoint, **artifacts,
    })
    document = _load(report)
    _expect(document, {"run_id": attempt, "checkpoint": request["parent_checkpoint"], "predictions_sha256": predictions})
    return request, document


def validate_history(
    output_root: Path, payload: dict[str, object], ledger: CampaignLedger, identity: dict[str, object],
) -> None:
    """Check request dependencies and costs on both sides before launch."""
    approval = _sha(payload["approval_sha256"])
    stage = str(payload["stage"])
    if stage == "calibrate":
        _ = validate_reserved_work(output_root, payload, ledger, identity, None)
        disposable = lineage(approval, trial_attempt=str(payload["campaign_attempt"]), calibration=None)
        _expect(payload, {"lineage_sha256": disposable})
        return
    rates = _verify_campaign_rates(payload, ledger, output_root, approval)
    run_id = lineage(approval, trial_attempt=None, calibration=rates.calibration_sha256)
    _expect(payload, {"lineage_sha256": run_id})
    _ = validate_reserved_work(output_root, payload, ledger, identity, rates)
    if stage == "sft":
        if payload.get("resume_from") is not None:
            resume, digest = check_production_boundary(
                output_root, ledger, payload, identity, attempt=str(payload["predecessor_attempt"]), final=False,
            )
            _expect(payload, {
                "resume_from": resume, "resume_sha256": digest,
                "resume_pointer_sha256": sha256_file((output_root / resume).with_name("latest_boundary.json")),
                "start_step": int(Path(resume).stem.split("_")[-1]),
            })
        elif any(payload.get(k) is not None for k in ("predecessor_attempt", "resume_sha256", "resume_pointer_sha256")):
            raise ValueError("Unmatched SFT restart")
        else:
            _expect(payload, {"start_step": 0})
        return
    _validate_evaluation(payload, ledger, output_root, identity)


def verify_dev_incumbent(directory: Path, result: Mapping[str, object]) -> None:
    """Authenticate the matched v5 report independently of the cooled parent and v4 controls."""
    incumbent = directory / "incumbent_report.json"
    candidate = cast("dict[str, object]", result["report"])
    panel = _sha(candidate["panel_sha256"])
    _expect(result, {"incumbent_sha256": V5_SHA, "incumbent_report_sha256": sha256_file(incumbent)})
    _expect(_load(incumbent), {"checkpoint_sha256": V5_SHA, "panel_sha256": panel, "truncated_by_deadline": False})


def _validate_evaluation(
    payload: dict[str, object], ledger: CampaignLedger, root: Path, release: dict[str, object],
) -> None:
    panel = str(payload["eval_panel"])
    approval = _sha(payload["approval_sha256"])
    candidate, digest = check_production_boundary(
        root, ledger, payload, release, attempt=str(payload["candidate_attempt"]), final=True,
    )
    if panel in {"transfer", "public", "readiness"} and payload["parent_sha256"] == V5_SHA:
        _expect(payload, {"parent_checkpoint": V5_PATH})
    else:
        _expect(payload, {"parent_checkpoint": candidate, "parent_sha256": digest})
    if panel == "dev":
        return
    dev = str(payload["dev_attempt"])
    request, settlement = _accounted(root, ledger, dev, "eval", approval)
    _expect(request, {"eval_panel": "dev", "parent_sha256": digest, "lineage_sha256": payload["lineage_sha256"]})
    result = root / attempt_path(dev) / "worker_result.json"
    _expect(settlement, {"status": "complete", "worker_result_sha256": sha256_file(result)})
    dev_result = _load(result)
    _expect(dev_result, {"checkpoint_sha256": digest, "promoted": True})
    verify_dev_incumbent(result.parent, dev_result)
    if panel in {"locked", "public"}:
        selected = root / CAMPAIGN_DIR / "selected.json"
        if sha256_file(selected) != _sha(payload.get("selection_sha256")):
            raise ValueError("Missing matched selection for confirmation")
        _expect(_load(selected), {
            "approval_sha256": approval, "checkpoint_sha256": digest, "dev_attempt": dev,
            "dev": True, "transfer": True, "incumbent_sha256": V5_SHA, "uncertain": False,
        })


def dispatch_job(payload: Mapping[str, object]) -> str:
    """Compute the priced operation from the actual actor and panel."""
    if payload["stage"] == "sft":
        return "sft"
    if payload["stage"] == "calibrate":
        return "calibrate-" + str(payload["calibrate_for"])
    if payload["stage"] != "eval":
        raise ValueError("Unknown campaign operation")
    panel = str(payload["eval_panel"])
    if panel in {"dev", "locked"}:
        return panel
    return f"{panel}-v5" if payload["parent_sha256"] == V5_SHA else f"{panel}-candidate"


def _completion_credit(
    root: Path, ledger: CampaignLedger, payload: Mapping[str, object],
) -> frozenset[str]:
    completed = cast("dict[str, str]", payload["completed_assessments"])
    for job, attempt in completed.items():
        request, settlement = _accounted(root, ledger, attempt, "eval", _sha(payload["approval_sha256"]))
        _expect(request, {
            "candidate_attempt": payload["candidate_attempt"], "campaign_job": job,
            "lineage_sha256": payload["lineage_sha256"],
        })
        if job != dispatch_job(request):
            raise ValueError("Mismatched assessment credit")
        directory = root / attempt_path(attempt)
        _expect(settlement, {
            "status": "complete", "worker_result_sha256": sha256_file(directory / "worker_result.json"),
        })
        _expect(_load(directory / "telemetry.json"), {
            "attempt": attempt, "status": "complete", "request_sha256": stable_json_sha256(request),
        })
    return frozenset(completed)


def validate_reserved_work(
    root: Path, payload: dict[str, object], ledger: CampaignLedger, identity: Mapping[str, object],
    rates: MeasuredRates | None,
) -> Quote:
    """Recompute the entire reservation using the worker's exact measured inputs and paid history."""
    job = dispatch_job(payload)
    _expect(payload, {"campaign_job": job})
    previous = CampaignLedger(tuple(c for c in ledger.attempts if c.incurred is not None))
    if rates is None:
        inference = None
        if job == "calibrate-sft":
            attempt = str(payload["eval_calibration_attempt"])
            approval = _sha(payload["approval_sha256"])
            inference = inference_rates(_settled_trial(root, previous, attempt, approval, "eval"), approval)
        quote = quote_calibration(job, previous, inference)
    else:
        credit = _completion_credit(root, ledger, payload)
        quote = quote_production(
            job, rates, int(str(identity["steps"])), completed=credit, start=int(str(payload["start_step"])),
        )
    reserved = quote.reserve(previous, payload)
    if set(reserved.attempts) != set(ledger.attempts):
        raise ValueError("Campaign liability does not match the full remaining work")
    return quote
