"""Tests for isolated code sandbox broker and child runner (limits, handshake, forgery, infra errors, receipts)."""

from __future__ import annotations

import json
from typing import cast

import pytest

from aro.data.posttrain_tasks import make_python_tool_task
from aro.train import posttrain_child
from aro.train.posttrain_sandbox import (
    CHILD_RUNNER_SOURCE,
    HANDSHAKE_PREFIX,
    MAX_STREAM_BYTES,
    SANDBOX_OUTER_TTL_SECONDS,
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
        # Round 4 P1-16: candidate printing forged JSON to stdout CANNOT forge receipt!
        SandboxJob(
            "forgery",
            "python",
            'import sys\ndef solve(xs):\n    print(\'{"status":"ok","outputs":[999]}\')\n    sys.stdout.flush()\n    return 0\n',
            "solve",
            (([1],),),
            (999,),
        ),
        # Round 5 P1-13: candidate printing 70,000 bytes to stdout/stderr MUST fail with output_overflow even if return is right!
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

    # Benign sleeping process exercises real wall-clock timeout AFTER handshake (candidate timeout, not infra_error!).
    timeout_job = SandboxJob(
        "sleep_timeout", "python", "import time\ndef solve(xs):\n    time.sleep(2.0)\n    return 0\n", "solve", (([1],),), (0,)
    )
    t_res = verify_one(timeout_job, backend, timeout_s=0.25)
    assert t_res.status == "timeout"
    assert not t_res.infra_error

    # Modal exec command passes embedded child source as `$1` under `su -s /bin/sh nobody -c ... -- aro_child <src>`.
    cmd = build_modal_exec_command(CHILD_RUNNER_SOURCE)
    assert cmd[:4] == ("su", "-s", "/bin/sh", "nobody")
    assert cmd[4] == "-c"
    assert '"$1"' in cmd[5]
    assert cmd[6:8] == ("--", "aro_child")
    assert cmd[8] == CHILD_RUNNER_SOURCE
    assert posttrain_child.MAX_OUTPUT_BYTES == MAX_STREAM_BYTES
    assert issubclass(SandboxInfraError, RuntimeError)

    # Direct SubprocessSandboxBackend receipt check.
    raw_ok = backend.run(
        json.dumps({"nonce": "n1", "language": "python", "code": "def f(x): return x + 1", "function_name": "f", "case_args": [[2]]}).encode("utf-8"),
        timeout_s=3.0,
    )
    assert raw_ok.exit_code == 0
    lines = raw_ok.stdout.decode("utf-8").splitlines()
    assert lines[0] == f"{HANDSHAKE_PREFIX}n1"
    assert json.loads(lines[1]) == {"status": "ok", "outputs": [3], "invoked_cases": 1, "nonce": "n1"}


def test_fake_backend_receipt_guards_and_private_expectations() -> None:
    """Broker distinguishes pre-handshake infra errors (e.g. exit 127) from candidate failures and hides expectations."""
    job = SandboxJob("j0", "python", "def solve(x): return x", "solve", ((1,),), (999999,))
    fake = _FakeBackend(
        [
            (SandboxRawResult(-1, b"", b"", infra_error="modal_rpc_unavailable"), False),
            # Round 4 P1-16: exit 127 "python not found" before handshake MUST be `infra_error=True`!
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
    assert verdicts[5].status == "bad_receipt"
    assert verdicts[6].status == "bad_receipt"
    assert verdicts[7].status == "bad_receipt"
    assert verdicts[8].status == "bad_receipt"
    assert verdicts[9].status == "bad_receipt"
    assert verdicts[10].passed is False
    assert verdicts[10].reward == pytest.approx(0.0)
    assert verdicts[10].status == "nonzero_exit"
    # Private expected output `999999` never appeared in any payload sent to the sandbox!
    assert all(b"999999" not in p for p in fake.payloads)
    assert verify_batch([], fake) == []
    with pytest.raises(ValueError, match="max_concurrency"):
        _ = verify_batch([job], fake, max_concurrency=0)
    # Broken backend fails qualification loudly.
    broken = _FakeBackend([(SandboxRawResult(127, b"", b"python not found"), False), (SandboxRawResult(127, b"", b""), False)])
    with pytest.raises(SandboxInfraError, match="qualification failed"):
        qualify_sandbox_backend(broken)


def test_execute_python_script_and_python_tool_task_traces() -> None:  # noqa: PLR0914, PLR0915
    """`execute_python_script` captures stdout, truncates at 4 KiB, reports syntax/runtime/infra errors, and matches all 4 task families."""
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
    assert "exceeded" in ov.error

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
    assert bad.error is not None
    assert "bad_receipt" in bad.error

    # Verify EVERY `make_python_tool_task` family's golden AND buggy debug scripts match real CPython output/errors!
    seen_families: set[str] = set()
    for seed in range(1, 240):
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
        if fam == "debug_snippet_py":
            # Supplied buggy snippet in the user prompt MUST produce a different result than golden!
            prompt_txt = tsk.prompt_turns[1].content
            shown_bug = prompt_txt.split("```python\n", 1)[1].split("```", 1)[0]
            shown_res = execute_python_script(shown_bug, backend=backend)
            assert shown_res.ok is True
            assert shown_res.stdout.strip() != expected_ans
        if len(seen_families) == 8:
            break
    assert seen_families == {
        "arith_combo",
        "table_stats",
        "prime_divisors",
        "string_transform",
        "word_problem_py",
        "structured_records_py",
        "debug_snippet_py",
        "grounded_records_py",
    }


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


def test_modal_sandbox_retries_pre_handshake_sigkill_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModalSandboxBackend retries a transient pre-handshake exit=137 container kill before returning."""
    from aro.train.posttrain_sandbox import ModalSandboxBackend  # noqa: PLC0415

    backend = ModalSandboxBackend()
    monkeypatch.setattr(backend, "_ensure_app_and_img", lambda: (object(), object()))
    attempts = [
        SandboxRawResult(exit_code=137, stdout=b"", stderr=b"Killed"),
        SandboxRawResult(exit_code=0, stdout=b"ARO_HANDSHAKE:abc\n{}", stderr=b""),
    ]
    calls = 0

    def _fake_attempt(_app: object, _img: object, _payload: bytes, _timeout: float) -> SandboxRawResult:
        nonlocal calls
        calls += 1
        return attempts.pop(0)

    monkeypatch.setattr(backend, "_run_attempt_bounded", _fake_attempt)
    res = backend.run(b"{}", timeout_s=3.0)
    assert calls == 2
    assert res.exit_code == 0


def test_child_sigalrm_wall_timer_and_modal_ttl_headroom() -> None:
    """Child SIGALRM wall timer fires inside `try/except Exception`, maps to non-infra timeout, and Modal TTL headroom is widened."""
    from aro.train.posttrain_sandbox import ModalSandboxBackend  # noqa: PLC0415

    assert SANDBOX_OUTER_TTL_SECONDS == 30
    assert issubclass(posttrain_child._WallTimeoutError, BaseException)  # pyright: ignore[reportPrivateUsage]
    assert not issubclass(posttrain_child._WallTimeoutError, Exception)  # pyright: ignore[reportPrivateUsage]

    # Broker forwards requested `timeout_s` into the trusted child payload.
    fake = _FakeBackend([(SandboxRawResult(0, b'{"status":"ok","nonce":"__NONCE__","invoked_cases":1,"outputs":[1]}', b""), True)])
    v_ok = verify_one(SandboxJob("j_to", "python", "def solve(x): return x", "solve", ((1,),), (1,)), fake, timeout_s=1.75)
    assert v_ok.passed is True
    sent = cast("dict[str, object]", json.loads(fake.payloads[0].decode("utf-8")))
    assert sent["timeout_s"] == pytest.approx(1.75)

    # ModalSandboxBackend._exec_in_sandbox uses `max(12, min(30, ceil(timeout_s) + 9))`.
    seen_timeouts: list[int] = []

    class _FakeStdin:
        def write(self, data: bytes) -> None:
            _ = data

        def write_eof(self) -> None:
            return None

        def drain(self) -> None:
            return None

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin: _FakeStdin = _FakeStdin()
            self.stdout: list[bytes] = [b"ARO_HANDSHAKE:x\n{}"]
            self.stderr: list[bytes] = []

        def wait(self) -> int:
            return 0

    class _FakeModalSb:
        def exec(self, *args: object, timeout: int, text: bool) -> _FakeProc:
            _ = (args, text)
            seen_timeouts.append(timeout)
            return _FakeProc()

        def terminate(self) -> None:
            return None

    modal_sb = ModalSandboxBackend()
    _ = modal_sb._exec_in_sandbox(_FakeModalSb(), b"{}", 3.0)  # pyright: ignore[reportArgumentType, reportPrivateUsage]
    _ = modal_sb._exec_in_sandbox(_FakeModalSb(), b"{}", 25.0)  # pyright: ignore[reportArgumentType, reportPrivateUsage]
    assert seen_timeouts == [12, 30]

    # Real child runner: `SIGALRM` fires cleanly even inside `try: time.sleep(5) except Exception: pass`!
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
    raw = backend.run(
        json.dumps(
            {
                "nonce": "n_alrm",
                "language": "python",
                "code": sleep_catch_code,
                "function_name": "solve",
                "case_args": [[0], [1]],
                "timeout_s": 0.2,
            }
        ).encode("utf-8"),
        timeout_s=3.0,
    )
    assert raw.exit_code == 0
    assert raw.timed_out is False
    lines = raw.stdout.decode("utf-8").splitlines()
    assert lines[0] == f"{HANDSHAKE_PREFIX}n_alrm"
    assert json.loads(lines[1]) == {
        "status": "timeout",
        "error": "wall_timeout",
        "invoked_cases": 1,
        "nonce": "n_alrm",
    }

    # End-to-end `verify_one` and `execute_python_script` map child wall timeout to `timeout` with `infra_error=False`.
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
