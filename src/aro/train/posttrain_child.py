"""Standalone sandbox child runner for candidate code verification (`POST_TRAINING.md` §4).

Uses only Python standard library modules so it runs inside a disposable networkless `nobody`
container (`python -I -S`) with strict `resource` limits, broker-side private expected outputs,
`cap_fd` stdout/stderr separation (64 KiB cap), and a startup handshake distinguishing startup or
interpreter infrastructure failures (such as exit 127) from candidate code failures. Isolation comes
from the disposable container and broker-side evaluation rather than in-process authentication.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import os
import platform
import pwd
import resource
import signal
import struct
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import cast, final

type _CFunc = Callable[..., int]

MAX_OUTPUT_BYTES = 65_536
MAX_SCRIPT_STDOUT_BYTES = 4_096
CPU_LIMIT_SECONDS = 2
NOFILE_LIMIT = 32
FSIZE_LIMIT_BYTES = 1_048_576
STRICT_AS_BYTES = 256 * 1024 * 1024


_alarm_state: list[bool] = [False]


class _WallTimeoutError(BaseException):
    """Raised on `SIGALRM` so candidate `except Exception:` blocks cannot suppress wall timeouts."""


def _handle_wall_timeout(_signum: int, _frame: types.FrameType | None) -> None:  # pragma: no cover - SIGALRM handler
    if _alarm_state[0]:
        raise _WallTimeoutError


def _ro_stdlib_dirs() -> tuple[str, ...]:  # pragma: no cover - subprocess child sandbox
    dirs: list[str] = []
    for p in (
        sys.base_prefix,
        sys.base_exec_prefix,
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/usr/share/zoneinfo",
    ):
        if p and Path(p).is_dir():
            rp = os.path.realpath(p)
            if rp not in dirs:
                dirs.append(rp)
    return tuple(dirs)


_BLOCKED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {
        "ctypes.dlopen",
        "ctypes.dlsym",
        "os.chmod",
        "os.chown",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.link",
        "os.mkdir",
        "os.posix_spawn",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.symlink",
        "os.system",
        "os.truncate",
        "shutil.chown",
        "shutil.copyfile",
        "shutil.copytree",
        "shutil.move",
        "shutil.rmtree",
        "socket.__new__",
        "socket.bind",
        "socket.connect",
        "subprocess.Popen",
    }
)


def _install_audit_hook(allowed_ro_dirs: tuple[str, ...]) -> None:  # pragma: no cover - subprocess child sandbox
    o_tmp = getattr(os, "O_TMPFILE", 0) & ~getattr(os, "O_DIRECTORY", 0)
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | o_tmp

    def _in_allowed_ro(raw_path: object) -> bool:
        if not isinstance(raw_path, (str, bytes)):
            return False
        try:
            rp = os.path.realpath(os.fsdecode(raw_path))
        except (OSError, ValueError):
            return False
        if rp in {"/etc/ld.so.cache", "/dev/null"}:
            return True
        return any(rp == d or rp.startswith(d + "/") for d in allowed_ro_dirs)

    def _hook(event: str, args: tuple[object, ...]) -> None:
        if event in _BLOCKED_AUDIT_EVENTS:
            raise PermissionError(f"Sandbox blocked audit event: {event}")
        if event in {"os.listdir", "os.scandir"}:
            target = args[0] if args else None
            if not _in_allowed_ro(target):
                raise PermissionError(f"Sandbox blocked directory listing: {event}")
        elif event == "open":
            path = args[0] if len(args) > 0 else None
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
                raise PermissionError("Sandbox blocked write open()")
            if isinstance(flags, int) and (flags & write_flags):
                raise PermissionError("Sandbox blocked write flags in open()")
            if not isinstance(path, int) and not _in_allowed_ro(path):
                raise PermissionError("Sandbox blocked filesystem open() outside Python stdlib")

    sys.addaudithook(_hook)


def _add_landlock_path_rule(  # pragma: no cover - subprocess child sandbox
    call: _CFunc,
    rs_fd: int,
    path: str,
    access: int,
) -> None:
    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    try:
        rule = struct.pack("=Qi", access, fd)
        if call(ctypes.c_long(445), ctypes.c_int(rs_fd), ctypes.c_int(1), ctypes.c_char_p(rule), ctypes.c_uint32(0)) != 0:
            raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
    finally:
        os.close(fd)


def _install_landlock(  # pragma: no cover - subprocess child sandbox
    syscall: _CFunc,
    allowed_ro_dirs: tuple[str, ...],
    *,
    require_landlock: bool,
) -> None:
    abi = syscall(ctypes.c_long(444), ctypes.c_void_p(0), ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        if require_landlock:
            raise OSError(ctypes.get_errno(), "Landlock LSM unavailable for local child sandbox")
        return
    fs_all = 0x1FFF | ((1 << 13) if abi >= 2 else 0) | ((1 << 14) if abi >= 3 else 0) | ((1 << 15) if abi >= 5 else 0)
    ro_file = (1 << 0) | (1 << 2)
    ro_dir = ro_file | (1 << 3)
    attr = struct.pack("=QQ", fs_all, 0x3) if abi >= 4 else struct.pack("=Q", fs_all)
    rs_fd = syscall(ctypes.c_long(444), ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    if rs_fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        for d in allowed_ro_dirs:
            _add_landlock_path_rule(syscall, rs_fd, d, ro_dir)
        for fpath in ("/etc/ld.so.cache", "/dev/null"):
            if Path(fpath).exists():
                _add_landlock_path_rule(syscall, rs_fd, fpath, ro_file)
        if syscall(ctypes.c_long(446), ctypes.c_int(rs_fd), ctypes.c_uint32(0)) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(rs_fd)


def _install_seccomp(prctl: _CFunc) -> None:  # pragma: no cover - subprocess child sandbox
    arch = platform.machine().lower()
    allowed: tuple[int, ...]
    if arch in {"x86_64", "amd64"}:
        audit_arch = 0xC000003E
        nr_open: int | None = 2
        nr_openat = 257
        allowed = (
            0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 17, 19, 20, 21,
            24, 25, 28, 32, 33, 35, 39, 60, 72, 79, 89, 96, 102, 104, 107, 108,
            131, 186, 201, 202, 204, 217, 228, 229, 230, 231, 262, 267, 269,
            273, 292, 318, 332, 334, 436, 439,
        )
    elif arch in {"aarch64", "arm64"}:
        audit_arch = 0xC00000B7
        nr_open = None
        nr_openat = 56
        allowed = (
            17, 23, 24, 25, 48, 57, 61, 62, 63, 64, 65, 66, 67, 78, 79, 80,
            93, 94, 98, 99, 101, 113, 114, 115, 123, 124, 132, 135, 139, 169,
            172, 174, 175, 176, 177, 178, 214, 215, 216, 222, 226, 233, 278,
            291, 293, 436, 439,
        )
    else:
        raise RuntimeError(f"Unsupported architecture for seccomp sandbox: {arch}")

    o_tmp = getattr(os, "O_TMPFILE", 0) & ~getattr(os, "O_DIRECTORY", 0)
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | o_tmp
    ret_allow = 0x7FFF0000
    ret_kill = 0x80000000
    ret_eperm = 0x00050000 | errno.EPERM
    insns: list[bytes] = [
        struct.pack("=HBBI", 0x20, 0, 0, 4),
        struct.pack("=HBBI", 0x15, 1, 0, audit_arch),
        struct.pack("=HBBI", 0x06, 0, 0, ret_kill),
        struct.pack("=HBBI", 0x20, 0, 0, 0),
        struct.pack("=HBBI", 0x15, 0, 4, nr_openat),
        struct.pack("=HBBI", 0x20, 0, 0, 32),
        struct.pack("=HBBI", 0x45, 1, 0, write_flags),
        struct.pack("=HBBI", 0x06, 0, 0, ret_allow),
        struct.pack("=HBBI", 0x06, 0, 0, ret_eperm),
    ]
    if nr_open is not None:
        insns.extend(
            [
                struct.pack("=HBBI", 0x15, 0, 4, nr_open),
                struct.pack("=HBBI", 0x20, 0, 0, 24),
                struct.pack("=HBBI", 0x45, 1, 0, write_flags),
                struct.pack("=HBBI", 0x06, 0, 0, ret_allow),
                struct.pack("=HBBI", 0x06, 0, 0, ret_eperm),
            ]
        )
    n_allow = len(allowed)
    for idx in range(n_allow):
        insns.append(struct.pack("=HBBI", 0x15, n_allow - idx, 0, allowed[idx]))
    insns.extend((struct.pack("=HBBI", 0x06, 0, 0, ret_eperm), struct.pack("=HBBI", 0x06, 0, 0, ret_allow)))

    buf = ctypes.create_string_buffer(b"".join(insns))

    @final
    class _SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    prog = _SockFprog(len(insns), ctypes.addressof(buf))
    # PR_SET_SECCOMP = 22, SECCOMP_MODE_FILTER = 2
    if prctl(22, 2, ctypes.addressof(prog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP) failed")


def install_kernel_sandbox() -> None:  # pragma: no cover - subprocess child sandbox
    """Require Landlock locally. Only the disposable unprivileged Modal sandbox may lack it."""
    if sys.platform != "linux":
        raise RuntimeError(f"Kernel sandbox requires Linux, got {sys.platform}")
    libc = ctypes.CDLL(None, use_errno=True)
    prctl_fn = libc.prctl
    prctl_fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl_fn.restype = ctypes.c_int
    syscall_fn = libc.syscall
    syscall_fn.restype = ctypes.c_long
    prctl = cast("_CFunc", prctl_fn)
    syscall = cast("_CFunc", syscall_fn)

    # PR_SET_NO_NEW_PRIVS = 38 (required before unprivileged Landlock & Seccomp)
    if prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")

    is_nobody = False
    with contextlib.suppress(KeyError, AttributeError):
        is_nobody = os.geteuid() == pwd.getpwnam("nobody").pw_uid
    allowed_ro_dirs = _ro_stdlib_dirs()
    _install_landlock(syscall, allowed_ro_dirs, require_landlock=not (is_nobody and "--modal-sandbox" in sys.argv[1:]))
    _install_seccomp(prctl)
    _install_audit_hook(allowed_ro_dirs)


def apply_resource_limits(*, strict_container_limits: bool) -> None:  # pragma: no cover - subprocess child limits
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
    apply_resource_limits(strict_container_limits="--modal-sandbox" in sys.argv[1:])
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

    mode = str(req.get("mode", "call_function"))
    wall_timeout_s = cast("float", req["timeout_s"])
    os.environ.clear()
    _ = signal.signal(signal.SIGALRM, _handle_wall_timeout)
    # A timeout during setup must abort before the startup handshake.
    _alarm_state[0] = True
    _ = signal.setitimer(signal.ITIMER_REAL, wall_timeout_s)
    # Lock down kernel Landlock + default-deny Seccomp-BPF BEFORE emitting startup handshake:
    # any sandbox setup failure terminates without handshake and is classified as `infra_error=True`.
    install_kernel_sandbox()
    _write_all(receipt_fd, f"ARO_HANDSHAKE:{nonce}\n".encode())
    result: dict[str, object]
    try:
        result = _dispatch_request(req, mode)
    except _WallTimeoutError:
        result = {"status": "timeout", "error": "wall_timeout", "invoked_cases": 0}
    finally:
        _alarm_state[0] = False
        with contextlib.suppress(OSError):
            _ = signal.setitimer(signal.ITIMER_REAL, 0.0)
        with contextlib.suppress(OSError):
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
