"""Standalone isolated sandbox child runner for candidate code verification (`POST_TRAINING.md` §4).

Uses only Python standard library modules so it runs inside a minimal `python -I -S` sandbox image
with strict `resource` limits, duplicated private receipt descriptor, bounded stdout/stderr capture
(64 KiB cap), per-invocation startup handshake nonce, and zero self-reported pass flags.
"""

from __future__ import annotations

import contextlib
import json
import os
import resource
import signal
import sys
from typing import cast

MAX_OUTPUT_BYTES = 65_536
CPU_LIMIT_SECONDS = 2
NOFILE_LIMIT = 32
FSIZE_LIMIT_BYTES = 1_048_576
STRICT_AS_BYTES = 256 * 1024 * 1024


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


def execute_python_candidate(  # noqa: PLR0911
    code: str,
    function_name: str,
    case_args: list[list[object]],
) -> dict[str, object]:
    """Execute pure Python candidate function on typed input lists and return raw typed JSON outputs."""
    ns: dict[str, object] = {}
    try:
        compiled = compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {"status": "syntax_error", "error": f"{type(exc).__name__}: {exc}", "invoked_cases": 0}
    try:
        exec(compiled, ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}", "invoked_cases": 0}

    fn_obj = ns.get(function_name)
    if not callable(fn_obj):
        return {
            "status": "missing_function",
            "error": f"Function {function_name!r} not defined",
            "invoked_cases": 0,
        }

    outputs: list[object] = []
    for idx, args in enumerate(case_args):
        try:
            outputs.append(fn_obj(*args))
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "runtime_error",
                "error": f"case {idx}: {type(exc).__name__}: {exc}",
                "invoked_cases": len(outputs),
            }

    try:
        encoded = json.dumps({"status": "ok", "outputs": outputs}, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return {"status": "non_json_output", "error": str(exc), "invoked_cases": len(outputs)}
    if len(encoded) > MAX_OUTPUT_BYTES:
        return {
            "status": "output_overflow",
            "error": f"serialized output exceeded {MAX_OUTPUT_BYTES} bytes",
            "invoked_cases": len(outputs),
        }
    return {"status": "ok", "outputs": outputs, "invoked_cases": len(outputs)}


def _write_all(fd: int, data: bytes) -> None:  # pragma: no cover - subprocess child I/O
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def main() -> int:  # pragma: no cover - subprocess child entrypoint
    """Read one JSON job from stdin, apply limits, emit handshake, capture candidate I/O, and write receipt."""
    strict_limits = "--strict-limits" in sys.argv[1:]
    apply_resource_limits(strict_container_limits=strict_limits)
    raw = sys.stdin.buffer.read(MAX_OUTPUT_BYTES + 1)
    if len(raw) > MAX_OUTPUT_BYTES:
        _ = sys.stdout.write(json.dumps({"status": "input_overflow", "error": "stdin too large"}))
        return 1
    req = cast("dict[str, object]", json.loads(raw.decode("utf-8")))
    nonce = str(req.get("nonce", ""))

    # Save trusted receipt channel on a private descriptor and capture candidate stdout+stderr into an in-memory fd.
    receipt_fd = os.dup(1)
    os.set_inheritable(receipt_fd, False)  # noqa: FBT003
    cap_fd = os.memfd_create("aro_candidate_io")
    os.set_inheritable(cap_fd, False)  # noqa: FBT003
    _ = os.dup2(cap_fd, 1)
    _ = os.dup2(cap_fd, 2)

    if nonce:
        _write_all(receipt_fd, f"ARO_HANDSHAKE:{nonce}\n".encode())
    lang = str(req.get("language", "python"))
    if lang != "python":
        result: dict[str, object] = {
            "status": "unsupported_language",
            "error": f"language={lang!r}",
            "invoked_cases": 0,
        }
    else:
        result = execute_python_candidate(
            str(req["code"]),
            str(req["function_name"]),
            cast("list[list[object]]", req["case_args"]),
        )

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError):
            _ = stream.flush()
    captured_bytes = os.fstat(cap_fd).st_size
    os.close(cap_fd)
    if captured_bytes > MAX_OUTPUT_BYTES:
        result = {
            "status": "output_overflow",
            "error": f"candidate stdout/stderr ({captured_bytes} bytes) exceeded {MAX_OUTPUT_BYTES} bytes",
            "invoked_cases": result.get("invoked_cases", 0),
        }
    if nonce:
        result["nonce"] = nonce
    encoded_receipt = (json.dumps(result, allow_nan=False) + "\n").encode("utf-8")
    if len(encoded_receipt) + captured_bytes > MAX_OUTPUT_BYTES and result.get("status") == "ok":
        overflow_res: dict[str, object] = {
            "status": "output_overflow",
            "error": f"combined output exceeded {MAX_OUTPUT_BYTES} bytes",
            "invoked_cases": result.get("invoked_cases", 0),
        }
        if nonce:
            overflow_res["nonce"] = nonce
        encoded_receipt = (json.dumps(overflow_res, allow_nan=False) + "\n").encode("utf-8")
    _write_all(receipt_fd, encoded_receipt)
    os.close(receipt_fd)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
