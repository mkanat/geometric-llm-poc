"""Bounded asynchronous code-verification sandbox broker (`POST_TRAINING.md` §4, §7).

Lives inside `aro.train` so Modal GPU images mounting `aro` always ship both the broker and the
standalone child runner source without relying on external `tools/` mounts. Security isolation relies
on fresh disposable networkless `nobody` containers (`block_network=True`, hard 1 CPU / 512 MiB
limits, no secrets/mounts/ports/GPU, 3s wall / 30s outer TTL, 64 KiB output cap) and keeping private
expected outputs strictly broker-side. The child redirects candidate stdout/stderr into `cap_fd` and
emits a startup handshake line so startup/interpreter infrastructure failures (such as exit 127) are
classified as `infra_error=True` rather than candidate failures (not cryptographic authentication
against arbitrary code in the same Python process).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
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
SANDBOX_OUTER_TTL_SECONDS = 30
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


@dataclass(frozen=True, slots=True)
class PythonScriptResult:
    """Broker-verified outcome of executing a standalone Python script via `run_python`."""

    ok: bool
    stdout: str
    error: str | None = None
    truncated: bool = False
    infra_error: bool = False


class SandboxBackend(Protocol):
    """Minimal pluggable backend implemented by Modal Sandbox or local test subprocesses."""

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Execute `payload_bytes` in an isolated sandbox and return the raw receipt."""
        ...


class SubprocessSandboxBackend:
    """Local isolated `python -I -S` subprocess backend (empty env, read-only cwd, kernel Landlock + seccomp)."""

    @staticmethod
    def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Run `python -I -S` on `posttrain_child.py` with stripped env, read-only cwd, and kernel lockdown."""
        work_dir = Path(tempfile.mkdtemp(prefix="aro_child_sandbox_"))
        try:
            work_dir.chmod(0o500)
            proc = subprocess.Popen(  # noqa: S603
                [sys.executable, "-I", "-S", str(CHILD_RUNNER_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=work_dir,
                env={},
                start_new_session=True,
                close_fds=True,
            )
            # Child enforces `timeout_s` via SIGALRM; give outer kill-switch startup headroom.
            outer_timeout_s = timeout_s + 2.0
            try:
                stdout, stderr = proc.communicate(input=payload_bytes, timeout=outer_timeout_s)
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
        finally:
            with contextlib.suppress(OSError):
                work_dir.chmod(0o700)
            shutil.rmtree(work_dir, ignore_errors=True)


def build_modal_exec_command(child_src: str) -> tuple[str, ...]:
    """Build the unprivileged `nobody` shell invocation passing `child_src` as `$1` (not `$0`!)."""
    return (
        "su",
        "-s",
        "/bin/sh",
        "nobody",
        "-c",
        'exec python -I -S -c "$1" --modal-sandbox',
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
        self._init_lock: threading.Lock = threading.Lock()
        self._app: modal.App | None = None
        self._img: modal.Image | None = None

    def _ensure_app_and_img(self) -> tuple[modal.App, modal.Image]:
        import modal  # noqa: PLC0415

        with self._init_lock:
            if self._app is None:
                self._app = modal.App.lookup(self._app_name, create_if_missing=True)
            if self._img is None:
                self._img = modal.Image.debian_slim(python_version="3.15").run_commands("id nobody")
            return self._app, self._img

    def _run_attempt_bounded(
        self, app: modal.App, img: modal.Image, payload_bytes: bytes, timeout_s: float
    ) -> SandboxRawResult:
        import modal  # noqa: PLC0415

        attempt_timeout_s = SANDBOX_OUTER_TTL_SECONDS + 15.0
        done_evt = threading.Event()
        res_box: list[SandboxRawResult] = []
        sb_box: list[modal.Sandbox | None] = [None]

        def _worker() -> None:
            sb: modal.Sandbox | None = None
            try:
                sb = modal.Sandbox.create(
                    app=app,
                    image=img,
                    cpu=(1.0, 1.0),
                    memory=(512, 512),
                    timeout=SANDBOX_OUTER_TTL_SECONDS,
                    block_network=True,
                )
                sb_box[0] = sb
                res_box.append(self._exec_in_sandbox(sb, payload_bytes, timeout_s))
            except Exception as exc:  # noqa: BLE001
                res_box.append(SandboxRawResult(exit_code=-1, stdout=b"", stderr=b"", infra_error=str(exc)))
            finally:
                if sb is not None:
                    with contextlib.suppress(Exception):
                        sb.terminate()
                done_evt.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        if not done_evt.wait(attempt_timeout_s):
            hung_sb = sb_box[0]
            if hung_sb is not None:
                threading.Thread(target=_terminate_quiet, args=(hung_sb,), daemon=True).start()
            return SandboxRawResult(exit_code=-1, stdout=b"", stderr=b"", infra_error="sandbox_client_timeout")
        return res_box[0]

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        """Launch a fresh Modal Sandbox with a hard client wall timeout, execute as `nobody`, and terminate."""
        app, img = self._ensure_app_and_img()
        for _ in range(2):
            res = self._run_attempt_bounded(app, img, payload_bytes, timeout_s)
            transient_startup_blip = res.infra_error is not None or (
                res.exit_code in {-1, -9, 137} and not res.stdout
            )
            if not transient_startup_blip:
                return res
        return self._run_attempt_bounded(app, img, payload_bytes, timeout_s)

    def _exec_in_sandbox(
        self, sb: modal.Sandbox, payload_bytes: bytes, timeout_s: float
    ) -> SandboxRawResult:
        # Child enforces `timeout_s` via SIGALRM; add 9s headroom (min 12s) for Modal `su` + Python startup handshake.
        exec_timeout = max(12, min(SANDBOX_OUTER_TTL_SECONDS, math.ceil(timeout_s) + 9))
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


def _terminate_quiet(sb: modal.Sandbox) -> None:  # pragma: no cover - live Modal cleanup
    with contextlib.suppress(Exception):
        sb.terminate()


def _clean_utf8(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _run_child_receipt(  # noqa: PLR0911
    req_payload: dict[str, object],
    backend: SandboxBackend,
    timeout_s: float,
) -> tuple[dict[str, object] | None, str, str | None, bool]:
    """Execute one child request and validate the startup handshake, limits, exit status, and JSON receipt."""
    nonce = secrets.token_hex(16)
    handshake_line = f"{HANDSHAKE_PREFIX}{nonce}\n".encode()
    req_bytes = json.dumps(
        {**req_payload, "nonce": nonce, "timeout_s": float(timeout_s)},
        allow_nan=False,
    ).encode("utf-8")
    raw = backend.run(req_bytes, timeout_s=timeout_s)
    if raw.infra_error is not None:
        return None, "infra_error", raw.infra_error, True
    # Require verified post-rlimit startup handshake BEFORE classifying exit/timeout as candidate failure!
    # Missing handshake (e.g. exit 127 "python not found", su failure, broken image) is an INFRA error.
    if not raw.stdout.startswith(handshake_line):
        err_msg = raw.stderr.decode("utf-8", errors="replace").strip()
        detail = f"missing_startup_handshake:exit={raw.exit_code}" + (f":{err_msg[:160]}" if err_msg else "")
        return None, "infra_error", detail, True
    body_bytes = raw.stdout[len(handshake_line) :]
    if raw.timed_out:
        return None, "timeout", "wall_timeout", False
    if len(body_bytes) > MAX_STREAM_BYTES:
        return None, "output_overflow", "stdout_cap_exceeded", False
    if raw.exit_code in {-9, 137}:
        return None, "oom_or_killed", f"exit_code={raw.exit_code}", False
    if raw.exit_code != 0:
        return None, "nonzero_exit", f"exit_code={raw.exit_code}", False
    try:
        receipt = cast("object", json.loads(body_bytes.decode("utf-8")))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, "bad_receipt", "invalid_child_json", False
    if not isinstance(receipt, dict):
        return None, "bad_receipt", "non_object_receipt", False
    rec_map = cast("dict[str, object]", receipt)
    if str(rec_map.get("nonce", "")) != nonce:
        return None, "bad_receipt", "receipt_nonce_mismatch", False
    return rec_map, str(rec_map.get("status", "unknown")), None, False


def verify_one(
    job: SandboxJob,
    backend: SandboxBackend,
    timeout_s: float = WALL_TIMEOUT_SECONDS,
) -> SandboxVerdict:
    """Verify one candidate code job inside `backend`, keeping private expectations broker-side."""
    rec_map, status, err_detail, is_infra = _run_child_receipt(
        {
            "language": job.language,
            "code": job.code,
            "function_name": job.function_name,
            "case_args": [list(a) for a in job.case_args],
        },
        backend,
        timeout_s,
    )
    if rec_map is None:
        return SandboxVerdict(
            job_id=job.job_id,
            passed=False,
            reward=0.0,
            status=status,
            failure_reason=err_detail,
            infra_error=is_infra,
        )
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


def execute_python_script(
    code: str,
    *,
    backend: SandboxBackend,
    timeout_s: float = WALL_TIMEOUT_SECONDS,
    require_completion: bool = False,
) -> PythonScriptResult:
    """Execute one untrusted Python script inside `backend` and return captured stdout or error."""
    rec_map, status, err_detail, is_infra = _run_child_receipt(
        {"mode": "exec_script", "language": "python", "code": code, "require_completion": require_completion},
        backend,
        timeout_s,
    )
    if is_infra:
        return PythonScriptResult(
            ok=False,
            stdout="",
            error=_clean_utf8(err_detail) if err_detail is not None else None,
            infra_error=True,
        )
    if rec_map is None:
        err_msg = f"{status}: {err_detail}" if err_detail else status
        return PythonScriptResult(ok=False, stdout="", error=_clean_utf8(err_msg))
    stdout = _clean_utf8(str(rec_map.get("stdout", "")))
    truncated = bool(rec_map.get("truncated", False))
    if status == "ok":
        return PythonScriptResult(ok=True, stdout=stdout, truncated=truncated)
    return PythonScriptResult(
        ok=False,
        stdout=stdout,
        error=_clean_utf8(str(rec_map.get("error", status))),
        truncated=truncated,
    )


def qualify_sandbox_backend(backend: SandboxBackend) -> None:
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
    verdicts = verify_batch(probes, backend, max_concurrency=1)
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
        return [verify_one(job, backend, timeout_s) for job in jobs]
    with ThreadPoolExecutor(max_workers=min(max_concurrency, len(jobs))) as pool:
        futs = [pool.submit(verify_one, job, backend, timeout_s) for job in jobs]
        return [f.result() for f in futs]
