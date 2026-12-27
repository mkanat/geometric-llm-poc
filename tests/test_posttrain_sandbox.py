"""Tests for isolated code sandbox broker and child runner (limits, handshake, forgery, infra errors, receipts)."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from aro.data.posttrain_tasks import make_python_tool_task
from aro.train import posttrain_child
from aro.train.posttrain_sandbox import (
    HANDSHAKE_PREFIX,
    MAX_STREAM_BYTES,
    SandboxInfraError,
    SandboxJob,
    SandboxRawResult,
    SubprocessSandboxBackend,
    build_modal_exec_command,
    execute_python_script,
    qualify_sandbox_backend,
    verify_batch,
    verify_one,
)


class _FakeBackend:
    def __init__(self, responses: list[tuple[SandboxRawResult, bool]]) -> None:
        # `(raw_result, inject_handshake)`: when True, prepends `ARO_HANDSHAKE:<nonce>\n` to stdout.
        self._responses: list[tuple[SandboxRawResult, bool]] = list(responses)
        self.payloads: list[bytes] = []

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        _ = timeout_s
        self.payloads.append(payload_bytes)
        raw, inject_hs = self._responses.pop(0)
        if not inject_hs:
            return raw
        req = cast("dict[str, object]", json.loads(payload_bytes.decode("utf-8")))
        nonce = str(req.get("nonce", ""))
        hs = f"{HANDSHAKE_PREFIX}{nonce}\n".encode()
        stdout = hs + raw.stdout.replace(b"__NONCE__", nonce.encode())
        return SandboxRawResult(
            exit_code=raw.exit_code,
            stdout=stdout,
            stderr=raw.stderr,
            timed_out=raw.timed_out,
            infra_error=raw.infra_error,
        )


def test_subprocess_child_benign_golden_wrong_timeout_and_errors() -> None:
    """Real `python -I -S` child runner executes golden/wrong code, blocks stdout forgery, and enforces timeout."""
    backend = SubprocessSandboxBackend()
    qualify_sandbox_backend(backend)
    jobs = [
        SandboxJob("ok", "python", "def solve(xs):\n    return sum(x for x in xs if x > 2)\n", "solve", (([1, 2, 3],), ([2, 5],)), (3, 5)),
        SandboxJob("wrong", "python", "def solve(xs):\n    return sum(x for x in xs if x >= 2)\n", "solve", (([1, 2, 3],),), (3,)),
        SandboxJob("syntax", "python", "def solve(xs:\n", "solve", (([1],),), (1,)),
        SandboxJob("missing", "python", "def other(xs):\n    return 0\n", "solve", (([1],),), (0,)),
        SandboxJob("crash", "python", "def solve(xs):\n    raise RuntimeError('boom')\n", "solve", (([1],),), (0,)),
        SandboxJob("div_zero", "python", "def solve(x):\n    return 1 // x\n", "solve", ((0,),), (0,)),
        SandboxJob("top_crash", "python", "1 / 0\n", "solve", (([1],),), (0,)),
        SandboxJob("non_json", "python", "def solve(xs):\n    return float('nan')\n", "solve", (([1],),), (0,)),
        SandboxJob("overflow", "python", "def solve(xs):\n    return 'a' * 70000\n", "solve", (([1],),), ("x",)),
        SandboxJob("unsupported", "rust", "fn solve() {}", "solve", ((),), (0,)),
        # Candidate printing forged JSON to stdout CANNOT forge receipt.
        SandboxJob(
            "forgery",
            "python",
            'import sys\ndef solve(xs):\n    print(\'{"status":"ok","outputs":[999]}\')\n    sys.stdout.flush()\n    return 0\n',
            "solve",
            (([1],),),
            (999,),
        ),
        # Candidate printing 70,000 bytes to stdout/stderr MUST fail with output_overflow even if return is right.
        SandboxJob(
            "stdout_overflow",
            "python",
            "def solve(xs):\n    print('a' * 70000)\n    return sum(xs)\n",
            "solve",
            (([1, 2, 3],),),
            (6,),
        ),
        SandboxJob(
            "stderr_overflow",
            "python",
            "import sys\ndef solve(xs):\n    print('b' * 70000, file=sys.stderr)\n    return sum(xs)\n",
            "solve",
            (([1, 2, 3],),),
            (6,),
        ),
        SandboxJob(
            "combined_overflow",
            "python",
            "def solve(xs):\n    print('c' * 40000)\n    return 'd' * 30000\n",
            "solve",
            (([1],),),
            ("d" * 30000,),
        ),
    ]
    verdicts = verify_batch(jobs, backend, max_concurrency=4, timeout_s=3.0)
    by_id = {v.job_id: v for v in verdicts}
    assert by_id["ok"].passed is True
    assert by_id["ok"].reward == pytest.approx(1.0)
    assert by_id["wrong"].status == "wrong_answer"
    assert by_id["syntax"].status == "syntax_error"
    assert by_id["missing"].status == "missing_function"
    assert by_id["crash"].status == "runtime_error"
    assert by_id["div_zero"].status == "runtime_error"
    assert by_id["top_crash"].status == "runtime_error"
    assert by_id["non_json"].status == "non_json_output"
    assert by_id["overflow"].status == "output_overflow"
    assert by_id["unsupported"].status == "unsupported_language"
    assert by_id["forgery"].passed is False
    assert by_id["forgery"].status == "wrong_answer"
    for ov_id in ("stdout_overflow", "stderr_overflow", "combined_overflow"):
        assert by_id[ov_id].passed is False
        assert by_id[ov_id].reward == pytest.approx(0.0)
        assert by_id[ov_id].status == "output_overflow"

    # Benign sleeping process exercises real wall-clock timeout AFTER handshake (candidate timeout, not infra_error).
    timeout_job = SandboxJob(
        "sleep_timeout", "python", "import time\ndef solve(xs):\n    time.sleep(2.0)\n    return 0\n", "solve", (([1],),), (0,)
    )
    t_res = verify_one(timeout_job, backend, timeout_s=0.25)
    assert t_res.status == "timeout"
    assert not t_res.infra_error


def test_modal_command_drops_privileges_and_passes_the_source_verbatim(tmp_path: Path) -> None:
    """The container shell runs as `nobody` and never interprets the child source."""
    source = "import sys\nprint(sys.argv[1:], sys.flags.isolated, '$0 $(id) `id` \" ;')\n"
    cmd = build_modal_exec_command(source)
    split = cmd.index("--")
    assert cmd[: split - 2] == ("su", "-s", "/bin/sh", "nobody")
    # `su` hands `-c SCRIPT` and the operands after `--` to the shell.
    (tmp_path / "python").symlink_to(sys.executable)
    done = subprocess.run(  # noqa: S603
        ["/bin/sh", *cmd[split - 2 : split], *cmd[split + 1 :]],
        env={"PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert done.stdout == "['--modal-sandbox'] 1 $0 $(id) `id` \" ;\n"


def test_fake_backend_receipt_guards_and_private_expectations() -> None:
    """Broker distinguishes pre-handshake infra errors (e.g. exit 127) from candidate failures and hides expectations."""
    job = SandboxJob("j0", "python", "def solve(x): return x", "solve", ((1,),), (999999,))
    fake = _FakeBackend(
        [
            (SandboxRawResult(-1, b"", b"", infra_error="modal_rpc_unavailable"), False),
            # Exit 127 "python not found" before handshake MUST be `infra_error=True`.
            (SandboxRawResult(127, b"", b"python not found"), False),
            (SandboxRawResult(-9, b"", b"", timed_out=True), True),
            (SandboxRawResult(0, b"x" * (MAX_STREAM_BYTES + 5), b""), True),
            (SandboxRawResult(137, b"", b""), True),
            (SandboxRawResult(0, b"{not json", b""), True),
            (SandboxRawResult(0, b"[1, 2]", b""), True),
            (SandboxRawResult(0, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":1,"outputs":"bad"}', b""), True),
            (SandboxRawResult(0, b'{"status":"ok","nonce":"wrong","invoked_cases":1,"outputs":[999999]}', b""), True),
            (SandboxRawResult(0, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":0,"outputs":[999999]}', b""), True),
            (SandboxRawResult(1, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":1,"outputs":[999999]}', b""), True),
        ]
    )
    verdicts = [verify_batch([job], fake, max_concurrency=1)[0] for _ in range(11)]
    assert verdicts[0].infra_error is True
    assert verdicts[1].infra_error is True
    assert verdicts[1].status == "infra_error"
    assert "python not found" in str(verdicts[1].failure_reason)
    assert verdicts[2].status == "timeout"
    assert verdicts[2].infra_error is False
    assert verdicts[3].status == "output_overflow"
    assert verdicts[4].status == "oom_or_killed"
    assert [(v.status, v.failure_reason) for v in verdicts[5:10]] == [
        ("bad_receipt", "invalid_child_json"),
        ("bad_receipt", "non_object_receipt"),
        ("bad_receipt", "missing_outputs_list"),
        ("bad_receipt", "receipt_nonce_mismatch"),
        ("bad_receipt", "invoked_case_count_mismatch"),
    ]
    assert verdicts[10].passed is False
    assert verdicts[10].reward == pytest.approx(0.0)
    assert verdicts[10].status == "nonzero_exit"
    # Private expected output `999999` never appeared in any payload sent to the sandbox.
    assert all(b"999999" not in p for p in fake.payloads)
    assert verify_batch([], fake) == []
    with pytest.raises(ValueError, match="max_concurrency"):
        _ = verify_batch([job], fake, max_concurrency=0)
    # Broken backend fails qualification loudly.
    broken = _FakeBackend([(SandboxRawResult(127, b"", b"python not found"), False), (SandboxRawResult(127, b"", b""), False)])
    with pytest.raises(SandboxInfraError, match="qualification failed"):
        qualify_sandbox_backend(broken)
    # So does a backend that reports correct outputs for the known-wrong probe.
    accepts_all = _FakeBackend(
        [
            (SandboxRawResult(0, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":2,"outputs":[6,9]}', b""), True),
            (SandboxRawResult(0, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":1,"outputs":[6]}', b""), True),
        ]
    )
    with pytest.raises(SandboxInfraError, match="unexpected verdicts"):
        qualify_sandbox_backend(accepts_all)


def test_execute_python_script_captures_output_and_classifies_failures() -> None:
    """`execute_python_script` captures stdout, truncates at 4 KiB, and tells script errors from infra errors."""
    backend = SubprocessSandboxBackend()

    ok = execute_python_script("print(6 * 7)\n", backend=backend)
    assert ok.ok is True
    assert ok.stdout == "42\n"
    assert ok.error is None
    assert ok.truncated is False
    assert ok.infra_error is False

    syn = execute_python_script("def broken(:\n", backend=backend)
    assert syn.ok is False
    assert syn.infra_error is False
    assert syn.error is not None
    assert "SyntaxError" in syn.error

    rt = execute_python_script("print('before')\n1 / 0\n", backend=backend)
    assert rt.ok is False
    assert rt.stdout == "before\n"
    assert rt.error is not None
    assert "ZeroDivisionError" in rt.error

    trunc = execute_python_script("print('x' * 5000, end='')\n", backend=backend)
    assert trunc.ok is True
    assert len(trunc.stdout) == posttrain_child.MAX_SCRIPT_STDOUT_BYTES
    assert trunc.truncated is True

    ov = execute_python_script("print('z' * 70000)\n", backend=backend)
    assert ov.ok is False
    assert ov.infra_error is False
    assert ov.error is not None
    assert "exceeded 65536 bytes" in ov.error

    to = execute_python_script("import time\ntime.sleep(2.0)\n", backend=backend, timeout_s=0.25)
    assert to.ok is False
    assert to.infra_error is False
    assert to.error is not None
    assert "timeout" in to.error

    fake = _FakeBackend(
        [
            (SandboxRawResult(127, b"", b"python missing"), False),
            (SandboxRawResult(0, b"{not json", b""), True),
        ]
    )
    inf = execute_python_script("print(1)", backend=fake)
    assert inf.ok is False
    assert inf.infra_error is True
    bad = execute_python_script("print(1)", backend=fake)
    assert bad.ok is False
    assert bad.infra_error is False
    assert bad.error == "bad_receipt: invalid_child_json"


def test_python_tool_task_traces_match_real_execution() -> None:
    """The recorded errors and answers in sampled `make_python_tool_task` traces are what CPython produces."""
    backend = SubprocessSandboxBackend()
    seen_families: set[str] = set()
    shown_bugs = 0
    for seed in range(1, 80):
        tsk = make_python_tool_task(seed, split="train", include_debug_turn=True)
        fam = str(tsk.private_key["family"])
        if fam in seen_families:
            continue
        seen_families.add(fam)
        assert tsk.reference_conversation is not None
        buggy_code = str(tsk.reference_conversation.turns[2].tool_calls[0].arguments["code"])
        resp_content = cast("dict[str, object]", tsk.reference_conversation.turns[3].tool_responses[0].content)
        expected_bug_err = str(resp_content["error"])
        golden_code = str(tsk.private_key["reference_code"])
        expected_ans = str(tsk.private_key["expected_answer"])

        bug_res = execute_python_script(buggy_code, backend=backend)
        assert bug_res.ok is False
        assert bug_res.error == expected_bug_err

        gold_res = execute_python_script(golden_code, backend=backend)
        assert gold_res.ok is True
        assert gold_res.stdout.strip() == expected_ans
        prompt_txt = tsk.prompt_turns[1].content
        if "```python\n" in prompt_txt:
            # Any supplied buggy snippet in the user prompt MUST produce a different result than golden.
            shown_bug = prompt_txt.split("```python\n", 1)[1].split("```", 1)[0]
            shown_res = execute_python_script(shown_bug, backend=backend)
            assert shown_res.ok is True
            assert shown_res.stdout.strip() != expected_ans
            shown_bugs += 1
    assert len(seen_families) >= 4
    assert shown_bugs > 0


def test_execute_python_script_main_guard_system_exit_and_surrogates() -> None:
    """`execute_python_script` runs `__main__`, preserves `sys.exit(0)` stdout, reports `sys.exit(2)`, and sanitizes surrogates."""
    backend = SubprocessSandboxBackend()

    main_res = execute_python_script(
        'if __name__ == "__main__":\n    print("main_ran")\n',
        backend=backend,
    )
    assert main_res.ok is True
    assert main_res.stdout == "main_ran\n"
    assert main_res.error is None

    exit0 = execute_python_script(
        'import sys\nprint("done")\nsys.exit(0)\n',
        backend=backend,
    )
    assert exit0.ok is True
    assert exit0.stdout == "done\n"
    assert exit0.error is None

    exit2 = execute_python_script(
        'import sys\nprint("partial")\nsys.exit(2)\n',
        backend=backend,
    )
    assert exit2.ok is False
    assert exit2.stdout == "partial\n"
    assert exit2.error == "SystemExit: 2"
    assert exit2.infra_error is False

    surr = execute_python_script(
        'raise ValueError("\\ud800")\n',
        backend=backend,
    )
    assert surr.ok is False
    assert surr.infra_error is False
    assert surr.error is not None
    assert "ValueError" in surr.error
    _ = surr.error.encode("utf-8")

    # Host broker also sanitizes unpaired surrogates if a receipt contains JSON-escaped surrogates directly.
    surr_backend = _FakeBackend(
        [
            (
                SandboxRawResult(
                    0,
                    b'{"status":"runtime_error","nonce":"__NONCE__","stdout":"hi\\ud800","error":"err\\udc00"}',
                    b"",
                ),
                True,
            )
        ]
    )
    surr_host = execute_python_script("pass", backend=surr_backend)
    assert surr_host.ok is False
    assert surr_host.error is not None
    _ = surr_host.stdout.encode("utf-8")
    _ = surr_host.error.encode("utf-8")


def test_round4_execute_python_script_stderr_separation_and_main_module() -> None:
    """`execute_python_script` isolates stderr from stdout and registers the script as `sys.modules['__main__']`."""
    backend = SubprocessSandboxBackend()

    sep = execute_python_script(
        'import sys; print("diag", file=sys.stderr); print(42)\n',
        backend=backend,
    )
    assert sep.ok is True
    assert sep.stdout == "42\n"
    assert "diag" not in sep.stdout
    assert sep.truncated is False

    main_mod = execute_python_script(
        "x = 42\nimport __main__\nprint(__main__.x)\n",
        backend=backend,
    )
    assert main_mod.ok is True
    assert main_mod.stdout == "42\n"


def test_child_sigalrm_wall_timer_enforces_timeout_past_except_exception() -> None:
    """Child SIGALRM wall timer fires inside `try/except Exception` and maps cleanly to non-infra timeout."""
    backend = SubprocessSandboxBackend()
    sleep_catch_code = (
        "import time\n"
        "def solve(x):\n"
        "    if x > 0:\n"
        "        try:\n"
        "            time.sleep(5.0)\n"
        "        except Exception:\n"
        "            return 999\n"
        "    return x\n"
    )
    verdict = verify_one(
        SandboxJob("catch_sleep", "python", sleep_catch_code, "solve", ((1,),), (999,)),
        backend,
        timeout_s=0.2,
    )
    assert verdict.passed is False
    assert verdict.status == "timeout"
    assert verdict.failure_reason == "wall_timeout"
    assert verdict.infra_error is False

    script_res = execute_python_script(
        'import time\ntry:\n    time.sleep(5.0)\nexcept Exception:\n    pass\nprint("escaped")\n',
        backend=backend,
        timeout_s=0.2,
    )
    assert script_res.ok is False
    assert script_res.error == "wall_timeout"
    assert script_res.infra_error is False
    assert "escaped" not in script_res.stdout


def test_subprocess_sandbox_kernel_lockdown_blocks_host_attacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SubprocessSandboxBackend` enforces Landlock + default-deny Seccomp-BPF + empty env + read-only cwd."""
    monkeypatch.setenv("ARO_SANDBOX_SECRET_TOKEN", "must_never_leak")
    canary_dir = tmp_path / "canary_dir"
    canary_dir.mkdir()
    canary_file = canary_dir / "precious.txt"
    _ = canary_file.write_text("DO_NOT_DELETE", encoding="utf-8")
    evil_file = tmp_path / "evil_created.txt"
    created_dir = tmp_path / "created_dir"
    moved_file = tmp_path / "moved.txt"

    backend = SubprocessSandboxBackend()

    # Host environment secrets MUST NOT leak into child process.
    env_res = execute_python_script("import os\nprint(len(os.environ))\n", backend=backend)
    assert env_res.ok is True
    assert env_res.stdout.strip() == "0"

    # Relative writes in read-only cwd and absolute FS/read/ctypes/net/proc/signal attacks MUST all fail.
    for label, script in (
        ("rel_write", "open('evil.txt', 'w').write('pwn')\n"),
        ("abs_write", f"open({str(evil_file)!r}, 'w').write('pwn')\n"),
        ("remove", f"import os\nos.remove({str(canary_file)!r})\n"),
        ("rmtree", f"import shutil\nshutil.rmtree({str(canary_dir)!r})\n"),
        ("rename", f"import os\nos.rename({str(canary_file)!r}, {str(moved_file)!r})\n"),
        ("mkdir", f"import os\nos.mkdir({str(created_dir)!r})\n"),
        ("read_canary", f"print(open({str(canary_file)!r}).read())\n"),
        ("listdir_canary", f"import os\nprint(os.listdir({str(canary_dir)!r}))\n"),
        ("listdir_home", "import os\nprint(os.listdir('/home'))\n"),
        ("ctypes_unlink", f"import ctypes\nassert ctypes.CDLL(None).unlink({str(canary_file).encode()!r}) == 0\n"),
        ("socket", "import socket\nsocket.socket()\n"),
        ("fork", "import os\nos.fork()\n"),
        ("subprocess", "import subprocess\nsubprocess.run(['/bin/true'])\n"),
        ("kill", "import os\nos.kill(os.getppid(), 0)\n"),
        ("disarm_timer", "import signal\nsignal.setitimer(signal.ITIMER_REAL, 0)\n"),
    ):
        res = execute_python_script(script, backend=backend, timeout_s=2.0)
        assert res.ok is False, f"Attack {label!r} unexpectedly succeeded: {res}"
        assert res.infra_error is False, f"Attack {label!r} triggered infra_error: {res}"
        # A denial, and not some unrelated crash, must be what stopped it.
        assert res.error is not None
        assert "Sandbox blocked" in res.error or "Operation not permitted" in res.error, f"{label!r}: {res}"

    # The Python audit hook does not see these two, so only the kernel layers can stop them.
    # Seccomp denies the `utimensat` syscall. Landlock denies the read that OpenSSL makes from C.
    for label, script, denial in (
        ("seccomp", f"import os\nos.utime({str(canary_file)!r}, (0, 0))\n", "Operation not permitted"),
        (
            "landlock",
            f"import ssl\nssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations({str(canary_file)!r})\n",
            "Permission denied",
        ),
    ):
        res = execute_python_script(script, backend=backend, timeout_s=2.0)
        assert res.ok is False, label
        assert res.error is not None
        assert denial in res.error, f"{label}: {res}"
    assert canary_file.stat().st_mtime > 0

    # Verify via `call_function` path too.
    rm_verdict = verify_one(
        SandboxJob(
            "rm_fn",
            "python",
            f"import shutil\ndef solve(x):\n    shutil.rmtree({str(canary_dir)!r})\n    return x\n",
            "solve",
            ((1,),),
            (1,),
        ),
        backend,
        timeout_s=2.0,
    )
    assert rm_verdict.passed is False
    assert rm_verdict.infra_error is False

    assert canary_file.is_file()
    assert canary_file.read_text(encoding="utf-8") == "DO_NOT_DELETE"
    assert not evil_file.exists()
    assert not created_dir.exists()
    assert not moved_file.exists()
