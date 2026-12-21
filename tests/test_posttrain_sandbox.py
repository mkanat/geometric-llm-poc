"""Tests for isolated code sandbox broker and child runner (limits, handshake, forgery, infra errors, receipts)."""

from __future__ import annotations

import json
from typing import cast

import pytest

from aro.train.posttrain_child import execute_python_candidate
from aro.train.posttrain_sandbox import (
    CHILD_RUNNER_SOURCE,
    HANDSHAKE_PREFIX,
    MAX_STREAM_BYTES,
    SandboxInfraError,
    SandboxJob,
    SandboxRawResult,
    SubprocessSandboxBackend,
    build_modal_exec_command,
    qualify_sandbox_backend,
    verify_batch,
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
    t_res = verify_batch([timeout_job], backend, max_concurrency=1, timeout_s=0.25)
    assert t_res[0].status == "timeout"
    assert not t_res[0].infra_error

    # Modal exec command passes embedded child source as `$1` under `su -s /bin/sh nobody -c ... -- aro_child <src>`.
    cmd = build_modal_exec_command(CHILD_RUNNER_SOURCE)
    assert cmd[:4] == ("su", "-s", "/bin/sh", "nobody")
    assert cmd[4] == "-c"
    assert '"$1"' in cmd[5]
    assert cmd[6:8] == ("--", "aro_child")
    assert cmd[8] == CHILD_RUNNER_SOURCE
    assert issubclass(SandboxInfraError, RuntimeError)

    # Direct in-process helper check.
    assert execute_python_candidate("def f(x): return x + 1", "f", [[2]]) == {
        "status": "ok",
        "outputs": [3],
        "invoked_cases": 1,
    }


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

    # In-process candidate error classifications in `execute_python_candidate`.
    assert execute_python_candidate("def f(:", "f", [[1]])["status"] == "syntax_error"
    assert execute_python_candidate("raise RuntimeError('boom')", "f", [[1]])["status"] == "runtime_error"
    assert execute_python_candidate("def other(x): return x", "f", [[1]])["status"] == "missing_function"
    assert execute_python_candidate("def f(x): return 1 // x", "f", [[0]])["status"] == "runtime_error"
    assert execute_python_candidate("def f(x): return float('nan')", "f", [[1]])["status"] == "non_json_output"
    assert execute_python_candidate("def f(x): return 'a' * 70000", "f", [[1]])["status"] == "output_overflow"
