"""Bounded asynchronous code-verification sandbox broker (`POST_TRAINING.md` §4, §7).

Lives inside `aro.train` so Modal GPU images mounting `aro` always ship both the broker and the
standalone child runner source without relying on external `tools/` mounts. Executes untrusted
candidate code in fresh disposable sandboxes (`block_network=True`, hard 1 CPU / 512 MiB limits,
unprivileged `nobody`, no secrets/mounts/ports/GPU, 3s wall / 10s outer TTL, 64 KiB output cap),
isolates the trusted receipt channel via a duplicated descriptor + per-invocation startup handshake
nonce (so candidate stdout cannot forge receipts and startup/interpreter failures like exit 127 are
always classified as `infra_error=True`), and compares typed outputs strictly broker-side.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import secrets
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from aro.train.posttrain_rewards import compare_cases

if TYPE_CHECKING:
    from collections.abc import Sequence

    import modal

    from aro.data.chat_format import JsonValue

MAX_STREAM_BYTES = 65_536
WALL_TIMEOUT_SECONDS = 3.0
SANDBOX_OUTER_TTL_SECONDS = 10
HANDSHAKE_PREFIX = "ARO_HANDSHAKE:"
CHILD_RUNNER_PATH = Path(__file__).with_name("posttrain_child.py")
CHILD_RUNNER_SOURCE = CHILD_RUNNER_PATH.read_text(encoding="utf-8")


class SandboxInfraError(RuntimeError):
    """Raised when sandbox verification fails due to infrastructure rather than candidate code."""


@dataclass(frozen=True, slots=True)
class SandboxJob:
    """One candidate code execution request with private expectations kept broker-side."""

    job_id: str
    language: str
    code: str
    function_name: str
    case_args: tuple[tuple[JsonValue, ...], ...]
    expected_outputs: tuple[JsonValue, ...]


@dataclass(frozen=True, slots=True)
class SandboxRawResult:
    """Raw process execution receipt returned by a sandbox backend."""

    exit_code: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    infra_error: str | None = None


@dataclass(frozen=True, slots=True)
class SandboxVerdict:
    """Broker-verified outcome distinguishing candidate failures from infrastructure errors."""

    job_id: str
    passed: bool
    reward: float
    status: str
    failure_reason: str | None = None
    infra_error: bool = False


class SandboxBackend(Protocol):
    """Minimal pluggable backend implemented by Modal Sandbox or local test subprocesses."""

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Execute `payload_bytes` in an isolated sandbox and return the raw receipt."""
        ...


class SubprocessSandboxBackend:
    """Local isolated `python -I -S` subprocess backend for benign CPU unit tests ONLY."""

    @staticmethod
    def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Run `python -I -S` directly on `posttrain_child.py` in its own process group with wall timeout."""
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-I", "-S", str(CHILD_RUNNER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=payload_bytes, timeout=timeout_s)
            return SandboxRawResult(
                exit_code=int(proc.returncode),
                stdout=stdout[: MAX_STREAM_BYTES + 256],
                stderr=stderr[:4096],
            )
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            stdout_part, stderr_part = proc.communicate(timeout=2)
            return SandboxRawResult(
                exit_code=-9,
                stdout=stdout_part[: MAX_STREAM_BYTES + 256],
                stderr=stderr_part[:4096],
                timed_out=True,
            )


def build_modal_exec_command(child_src: str) -> tuple[str, ...]:
    """Build the unprivileged `nobody` shell invocation passing `child_src` as `$1` (not `$0`!)."""
    return (
        "su",
        "-s",
        "/bin/sh",
        "nobody",
        "-c",
        'exec python -I -S -c "$1" --strict-limits',
        "--",
        "aro_child",
        child_src,
    )


class ModalSandboxBackend:  # pragma: no cover - live Modal cloud sandbox execution
    """Fresh disposable Modal Sandbox backend (`block_network=True`, hard 1 CPU / 512 MiB, unprivileged)."""

    def __init__(self, app_name: str = "aro-posttrain-sandbox") -> None:
        """Store Modal app name and embedded child source for fresh per-candidate sandboxes."""
        self._app_name: str = app_name
        self._child_src: str = CHILD_RUNNER_SOURCE

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Launch a fresh Modal Sandbox, execute `python -I -S` as `nobody`, and terminate in `finally`."""
        import modal  # noqa: PLC0415

        app = modal.App.lookup(self._app_name, create_if_missing=True)
        img = modal.Image.debian_slim(python_version="3.15").run_commands("id nobody")
        sb = modal.Sandbox.create(
            app=app,
            image=img,
            cpu=(1.0, 1.0),
            memory=(512, 512),
            timeout=SANDBOX_OUTER_TTL_SECONDS,
            block_network=True,
        )
        try:
            return self._exec_in_sandbox(sb, payload_bytes, timeout_s)
        except Exception as exc:  # noqa: BLE001
            return SandboxRawResult(exit_code=-1, stdout=b"", stderr=b"", infra_error=str(exc))
        finally:
            sb.terminate()

    def _exec_in_sandbox(
        self, sb: modal.Sandbox, payload_bytes: bytes, timeout_s: float
    ) -> SandboxRawResult:
        exec_timeout = max(1, min(SANDBOX_OUTER_TTL_SECONDS, math.ceil(timeout_s)))
        proc = sb.exec(*build_modal_exec_command(self._child_src), timeout=exec_timeout, text=False)
        proc.stdin.write(payload_bytes)
        proc.stdin.write_eof()
        proc.stdin.drain()
        out_chunks: list[bytes] = []
        out_total = 0
        for b in proc.stdout:
            out_total += len(b)
            out_chunks.append(b)
            if out_total > MAX_STREAM_BYTES + 256:
                sb.terminate()
                return SandboxRawResult(
                    exit_code=-9,
                    stdout=b"".join(out_chunks)[: MAX_STREAM_BYTES + 256],
                    stderr=b"",
                )
        err_chunks: list[bytes] = []
        err_total = 0
        for eb in proc.stderr:
            err_total += len(eb)
            if err_total <= 4096:
                err_chunks.append(eb)
            else:
                sb.terminate()
                return SandboxRawResult(
                    exit_code=-9,
                    stdout=b"".join(out_chunks),
                    stderr=b"".join(err_chunks),
                )
        exit_code = int(proc.wait())
        return SandboxRawResult(
            exit_code=exit_code,
            stdout=b"".join(out_chunks),
            stderr=b"".join(err_chunks),
            timed_out=exit_code == -1,
        )


def _evaluate_one(job: SandboxJob, backend: SandboxBackend, timeout_s: float) -> SandboxVerdict:  # noqa: PLR0911
    # Private `expected_outputs` NEVER leave the trusted broker!
    nonce = secrets.token_hex(16)
    handshake_line = f"{HANDSHAKE_PREFIX}{nonce}\n".encode()
    req_bytes = json.dumps(
        {
            "language": job.language,
            "code": job.code,
            "function_name": job.function_name,
            "case_args": [list(a) for a in job.case_args],
            "nonce": nonce,
        },
        allow_nan=False,
    ).encode("utf-8")
    raw = backend.run(req_bytes, timeout_s=timeout_s)
    if raw.infra_error is not None:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="infra_error",
            failure_reason=raw.infra_error,
            infra_error=True,
        )
    # Require verified post-rlimit startup handshake BEFORE classifying exit/timeout as candidate failure!
    # Missing handshake (e.g. exit 127 "python not found", su failure, broken image) is an INFRA error.
    if not raw.stdout.startswith(handshake_line):
        err_msg = raw.stderr.decode("utf-8", errors="replace").strip()
        detail = f"missing_startup_handshake:exit={raw.exit_code}" + (f":{err_msg[:160]}" if err_msg else "")
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="infra_error",
            failure_reason=detail,
            infra_error=True,
        )
    body_bytes = raw.stdout[len(handshake_line) :]
    if raw.timed_out:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="timeout",
            failure_reason="wall_timeout",
        )
    if len(body_bytes) > MAX_STREAM_BYTES:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="output_overflow",
            failure_reason="stdout_cap_exceeded",
        )
    if raw.exit_code in {-9, 137}:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="oom_or_killed",
            failure_reason=f"exit_code={raw.exit_code}",
        )
    if raw.exit_code != 0:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="nonzero_exit",
            failure_reason=f"exit_code={raw.exit_code}",
        )
    try:
        receipt = cast("object", json.loads(body_bytes.decode("utf-8")))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="bad_receipt",
            failure_reason="invalid_child_json",
        )
    if not isinstance(receipt, dict):
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="bad_receipt",
            failure_reason="non_object_receipt",
        )
    rec_map = cast("dict[str, object]", receipt)
    if str(rec_map.get("nonce", "")) != nonce:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="bad_receipt",
            failure_reason="receipt_nonce_mismatch",
        )
    status = str(rec_map.get("status", "unknown"))
    if status != "ok":
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status=status,
            failure_reason=str(rec_map.get("error", status)),
        )
    invoked = rec_map.get("invoked_cases")
    if isinstance(invoked, bool) or not isinstance(invoked, int) or invoked != len(job.case_args):
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="bad_receipt",
            failure_reason="invoked_case_count_mismatch",
        )
    outputs_raw = rec_map.get("outputs")
    if not isinstance(outputs_raw, list):
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status="bad_receipt",
            failure_reason="missing_outputs_list",
        )
    verdict = compare_cases(job.expected_outputs, cast("list[JsonValue]", outputs_raw))
    return SandboxVerdict(
        job_id=job.job_id,
        passed=verdict.passed,
        reward=verdict.reward,
        status="ok" if verdict.passed else "wrong_answer",
        failure_reason=verdict.failure_reason,
    )


def qualify_sandbox_backend(backend: SandboxBackend, *, timeout_s: float = WALL_TIMEOUT_SECONDS) -> None:
    """Qualify a sandbox backend with known-good and known-wrong probes before admitting GPU rollouts."""
    probes = (
        SandboxJob(
            "qual_good",
            "python",
            "def solve(xs):\n    return sum(xs)\n",
            "solve",
            (([1, 2, 3],), ([4, 5],)),
            (6, 9),
        ),
        SandboxJob(
            "qual_wrong",
            "python",
            "def solve(xs):\n    return 0\n",
            "solve",
            (([1, 2, 3],),),
            (6,),
        ),
    )
    verdicts = verify_batch(probes, backend, max_concurrency=1, timeout_s=timeout_s)
    if any(v.infra_error for v in verdicts):
        reasons = [v.failure_reason for v in verdicts if v.infra_error]
        raise SandboxInfraError(f"Sandbox qualification failed with infra errors: {reasons}")
    if not verdicts[0].passed or verdicts[1].passed:
        raise SandboxInfraError(
            f"Sandbox qualification produced unexpected verdicts: good={verdicts[0]}, wrong={verdicts[1]}"
        )


def verify_batch(
    jobs: Sequence[SandboxJob],
    backend: SandboxBackend,
    *,
    max_concurrency: int = 4,
    timeout_s: float = WALL_TIMEOUT_SECONDS,
) -> list[SandboxVerdict]:
    """Verify a batch of candidate code jobs concurrently with bounded workers."""
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
    if not jobs:
        return []
    if max_concurrency == 1 or len(jobs) == 1:
        return [_evaluate_one(job, backend, timeout_s) for job in jobs]
    with ThreadPoolExecutor(max_workers=min(max_concurrency, len(jobs))) as pool:
        futs = [pool.submit(_evaluate_one, job, backend, timeout_s) for job in jobs]
        return [f.result() for f in futs]
