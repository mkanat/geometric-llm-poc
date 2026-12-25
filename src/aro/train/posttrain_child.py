"""Standalone sandbox child runner for candidate code verification (`POST_TRAINING.md` §4).

Uses only Python standard library modules so it runs inside a disposable networkless `nobody`
container (`python -I -S`) with strict `resource` limits, broker-side private expected outputs,
`cap_fd` stdout/stderr separation (64 KiB cap), and a startup handshake distinguishing startup or
interpreter infrastructure failures (such as exit 127) from candidate code failures. Isolation comes
from the disposable container and broker-side evaluation rather than in-process authentication.
"""

from __future__ import annotations

import contextlib
import json
import os
import resource
import signal
import sys
import types
from typing import cast

MAX_OUTPUT_BYTES = 65_536
MAX_SCRIPT_STDOUT_BYTES = 4_096
CPU_LIMIT_SECONDS = 2
NOFILE_LIMIT = 32
FSIZE_LIMIT_BYTES = 1_048_576
STRICT_AS_BYTES = 256 * 1024 * 1024


class _WallTimeoutError(BaseException):
    """Raised on `SIGALRM` so candidate `except Exception:` blocks cannot suppress wall timeouts."""


def _handle_wall_timeout(_signum: int, _frame: types.FrameType | None) -> None:  # pragma: no cover - SIGALRM handler
    raise _WallTimeoutError


def apply_resource_limits(*, strict_container_limits: bool = False) -> None:  # pragma: no cover - subprocess child limits
    """Apply strict POSIX CPU, open-file, file-size, and optional container AS/NPROC caps."""
    _ = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT_SECONDS, CPU_LIMIT_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_LIMIT_BYTES, FSIZE_LIMIT_BYTES))
    soft_nf, hard_nf = resource.getrlimit(resource.RLIMIT_NOFILE)
    cap_nf = min(NOFILE_LIMIT, hard_nf if hard_nf != resource.RLIM_INFINITY else NOFILE_LIMIT)
    if soft_nf == resource.RLIM_INFINITY or soft_nf > cap_nf:
        resource.setrlimit(resource.RLIMIT_NOFILE, (cap_nf, cap_nf))
    if strict_container_limits:  # pragma: no cover - Linux container sandbox limits
        resource.setrlimit(resource.RLIMIT_AS, (STRICT_AS_BYTES, STRICT_AS_BYTES))
        resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))


def _clean_utf8(text: str) -> str:  # pragma: no cover - subprocess child sanitization
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _execute_python_raw(  # pragma: no cover - subprocess child execution
    code: str,
    function_name: str,
    case_args: list[list[object]],
) -> dict[str, object]:
    """Execute pure Python candidate function on typed input lists and return raw result dict."""
    ns: dict[str, object] = {}
    try:
        compiled = compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {"status": "syntax_error", "error": _clean_utf8(f"{type(exc).__name__}: {exc}"), "invoked_cases": 0}
    try:
        exec(compiled, ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {"status": "runtime_error", "error": _clean_utf8(f"{type(exc).__name__}: {exc}"), "invoked_cases": 0}

    fn_obj = ns.get(function_name)
    if not callable(fn_obj):
        return {
            "status": "missing_function",
            "error": f"Function {function_name!r} not defined",
            "invoked_cases": 0,
        }

    outputs: list[object] = []
    try:
        for idx, args in enumerate(case_args):
            try:
                outputs.append(fn_obj(*args))
            except Exception as exc:  # noqa: BLE001
                return {
                    "status": "runtime_error",
                    "error": _clean_utf8(f"case {idx}: {type(exc).__name__}: {exc}"),
                    "invoked_cases": len(outputs),
                }
    except _WallTimeoutError:
        return {"status": "timeout", "error": "wall_timeout", "invoked_cases": len(outputs)}
    return {"status": "ok", "outputs": outputs, "invoked_cases": len(outputs)}


def _execute_python_script_raw(code: str, *, require_completion: bool) -> dict[str, object]:  # pragma: no cover - subprocess child execution
    """Execute a standalone Python script in a fresh registered `__main__` module and return status/error receipt."""
    try:
        compiled = compile(code, "<script>", "exec")
    except SyntaxError as exc:
        return {"status": "syntax_error", "error": _clean_utf8(f"{type(exc).__name__}: {exc}")}
    main_mod = types.ModuleType("__main__")
    sys.modules["__main__"] = main_mod
    try:
        exec(compiled, main_mod.__dict__, main_mod.__dict__)  # noqa: S102
    except SystemExit as exc:
        if not require_completion and (exc.code is None or exc.code == 0):
            return {"status": "ok"}
        return {"status": "runtime_error", "error": _clean_utf8(f"SystemExit: {exc.code}")}
    except Exception as exc:  # noqa: BLE001
        return {"status": "runtime_error", "error": _clean_utf8(f"{type(exc).__name__}: {exc}")}
    return {"status": "ok"}


def _write_all(fd: int, data: bytes) -> None:  # pragma: no cover - subprocess child I/O
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _open_capture_fd(name: str, target_fd: int) -> int:  # pragma: no cover - subprocess child I/O
    fd = os.memfd_create(name)
    os.set_inheritable(fd, False)  # noqa: FBT003
    _ = os.dup2(fd, target_fd)
    return fd


def _encode_receipt(result: dict[str, object], captured_bytes: int, nonce: str) -> bytes:  # pragma: no cover - subprocess child I/O
    result["nonce"] = nonce
    try:
        encoded = (json.dumps(result, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        err_res: dict[str, object] = {
            "status": "non_json_output",
            "error": _clean_utf8(str(exc)),
            "invoked_cases": result.get("invoked_cases", 0),
            "nonce": nonce,
        }
        return (json.dumps(err_res, allow_nan=False) + "\n").encode("utf-8")
    if len(encoded) + captured_bytes > MAX_OUTPUT_BYTES and result.get("status") == "ok":
        overflow_res: dict[str, object] = {
            "status": "output_overflow",
            "error": f"combined output exceeded {MAX_OUTPUT_BYTES} bytes",
            "invoked_cases": result.get("invoked_cases", 0),
            "nonce": nonce,
        }
        return (json.dumps(overflow_res, allow_nan=False) + "\n").encode("utf-8")
    return encoded


def _dispatch_request(  # pragma: no cover - subprocess child dispatch
    req: dict[str, object], mode: str
) -> dict[str, object]:
    lang = str(req.get("language", "python"))
    if lang != "python":
        return {"status": "unsupported_language", "error": f"language={lang!r}", "invoked_cases": 0}
    if mode == "exec_script":
        return _execute_python_script_raw(str(req["code"]), require_completion=bool(req.get("require_completion")))
    return _execute_python_raw(
        str(req["code"]),
        str(req["function_name"]),
        cast("list[list[object]]", req["case_args"]),
    )


def main() -> int:  # pragma: no cover - subprocess child entrypoint
    """Read one JSON job from stdin, apply limits, emit handshake, capture candidate I/O, and write receipt."""
    apply_resource_limits(strict_container_limits="--strict-limits" in sys.argv[1:])
    raw = sys.stdin.buffer.read(MAX_OUTPUT_BYTES + 1)
    if len(raw) > MAX_OUTPUT_BYTES:
        _ = sys.stdout.write(json.dumps({"status": "input_overflow", "error": "stdin too large"}))
        return 1
    req = cast("dict[str, object]", json.loads(raw.decode("utf-8")))
    nonce = str(req["nonce"])

    # Save trusted receipt channel on a private descriptor and capture candidate stdout/stderr separately.
    receipt_fd = os.dup(1)
    os.set_inheritable(receipt_fd, False)  # noqa: FBT003
    cap_out_fd = _open_capture_fd("aro_candidate_out", 1)
    cap_err_fd = _open_capture_fd("aro_candidate_err", 2)

    _write_all(receipt_fd, f"ARO_HANDSHAKE:{nonce}\n".encode())
    mode = str(req.get("mode", "call_function"))
    raw_timeout = req.get("timeout_s")
    wall_timeout_s = float(raw_timeout) if isinstance(raw_timeout, (int, float)) else None
    result: dict[str, object]
    try:
        if wall_timeout_s is not None:
            _ = signal.signal(signal.SIGALRM, _handle_wall_timeout)
            _ = signal.setitimer(signal.ITIMER_REAL, wall_timeout_s)
        result = _dispatch_request(req, mode)
    except _WallTimeoutError:
        result = {"status": "timeout", "error": "wall_timeout", "invoked_cases": 0}
    finally:
        if wall_timeout_s is not None:
            _ = signal.setitimer(signal.ITIMER_REAL, 0.0)
            _ = signal.signal(signal.SIGALRM, signal.SIG_DFL)

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError):
            _ = stream.flush()
    out_bytes = os.fstat(cap_out_fd).st_size
    err_bytes = os.fstat(cap_err_fd).st_size
    captured_bytes = out_bytes + err_bytes
    if mode == "exec_script" and captured_bytes <= MAX_OUTPUT_BYTES:
        result["stdout"] = os.pread(cap_out_fd, MAX_SCRIPT_STDOUT_BYTES, 0).decode("utf-8", errors="replace")
        result["stderr"] = os.pread(cap_err_fd, MAX_SCRIPT_STDOUT_BYTES, 0).decode("utf-8", errors="replace")
        result["truncated"] = out_bytes > MAX_SCRIPT_STDOUT_BYTES
    os.close(cap_out_fd)
    os.close(cap_err_fd)
    if captured_bytes > MAX_OUTPUT_BYTES:
        result = {
            "status": "output_overflow",
            "error": f"candidate stdout/stderr ({captured_bytes} bytes) exceeded {MAX_OUTPUT_BYTES} bytes",
            "invoked_cases": result.get("invoked_cases", 0),
        }
    _write_all(receipt_fd, _encode_receipt(result, captured_bytes, nonce))
    os.close(receipt_fd)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
