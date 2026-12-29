"""Check the optional project adapter against the portable preference audit CLI."""

# Use the standard library so this optional check runs without pytest.
# ruff: noqa: PT009, PT027
from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import audit_preferences

from aro.train.posttrain_sandbox import SandboxVerdict

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT = Path(audit_preferences.__file__).resolve()
ADAPTER = Path(__file__).resolve().parent


class AuditTest(unittest.TestCase):
    """Exercise the project adapter together with the installed skill."""

    def setUp(self) -> None:
        """Create private output directories for CLI tests."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.attempt = 0

    def write(self, name: str, *rows: object) -> Path:
        """Write a disposable input fixture."""
        path = self.work / name
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row) if isinstance(row, dict) else row, file=stream)
        return path

    def cli(
        self, *args: str | Path, error: str | None = None, aro: bool = False
    ) -> dict | None:
        """Run either CLI in a fresh working directory and verify its exit status."""
        self.attempt += 1
        self.out = self.work / str(self.attempt)
        script = ADAPTER.joinpath("export_aro_preferences.py") if aro else SCRIPT
        target = "receipt.json" if aro else "report.json"
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-B", script, *args, "--out", self.out],
            cwd=self.work,
            text=True,
            capture_output=True,
            check=False,
        )
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse((self.out / target).exists())
            self.error_text = proc.stderr
            return None
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads((self.out / target).read_text())
        return data if aro else data["analysis"]

    def test_dev_export_uses_the_same_contrasts_for_both_views(self) -> None:
        """Exercise the production panel builder without loading weights or generating answers."""
        bundle = ADAPTER.parents[1] / "configs/posttrain/sft_v9/tokenizer.json.gz"
        tokenizer = self.work / "tokenizer.json"
        tokenizer.write_bytes(gzip.decompress(bundle.read_bytes()))
        self.cli("dev", "--tokenizer", tokenizer, "--seed", "42", "--cases", "128", aro=True)
        roster = [json.loads(line) for line in (self.out / "roster.jsonl").read_text().splitlines()]
        wire = [json.loads(line) for line in (self.out / "wire.jsonl").read_text().splitlines()]
        self.assertEqual(len(roster), 128)
        self.assertEqual(len({row["id"] for row in roster}), 128)
        for case, rendered in zip(roster, wire, strict=True):
            self.assertEqual(case["id"], rendered["id"])
            self.assertIn(case["prompt"], rendered["prompt"])
            self.assertNotEqual(case["chosen"], case["rejected"])
            for branch in ("chosen", "rejected"):
                self.assertIn(case[branch], rendered[branch])

    def test_secondary_grader_derives_controls_from_public_instructions(self) -> None:
        """Check secondary grader derives controls from public instructions."""
        spec = importlib.util.spec_from_file_location(
            "aro_regrade", ADAPTER.joinpath("aro_regrade.py")
        )
        grade = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grade)
        p = "Use at least 9 whitespace-separated words.\nDoor opens."
        a = "Door opens. Registration is now open for all visitors."
        self.assertTrue(grade.check_text("minimum", p, a))
        self.assertFalse(grade.check_text("minimum", p, a.replace("opens.", "shuts.")))
        self.assertFalse(grade.check_text("minimum", p, a.replace("now ", "")))
        prompt = "Start with ID alone on line one. Give exactly 2 bullets.\nRed; Blue"
        self.assertTrue(grade.check_text("stars", prompt, "ID\n* Red\n* Blue"))
        self.assertFalse(grade.check_text("stars", prompt, "ID\n* Blue\n* Blue"))
        prompt = (
            "Return the sum of list entries x where x <= 3.\n"
            + "assert fn([1, 2], 2) == 3\nassert fn([3], 1) == 3\nassert fn([-4], 1) == -4"
        )
        name, args, expected = grade.python_calls(prompt)
        self.assertEqual(name, "fn")
        self.assertEqual(len(args), 11)
        self.assertTrue(all(len(xs) == size for xs, size in args))
        self.assertEqual(expected[:7], (3, 3, -4, 0, 3, -7, 9))
        case = SimpleNamespace(function=name, prompt=prompt)
        with patch("aro.train.posttrain_sandbox.verify_one") as verify:
            for passed in (True, False):
                verify.return_value = SandboxVerdict(passed=passed, status="ok")
                self.assertEqual(grade.check_content(case, "pass", object()), passed)
                job, _ = verify.call_args.args
                self.assertEqual(job.case_args, args)
                self.assertEqual(job.expected_outputs, expected)
            verify.return_value = SandboxVerdict(
                passed=False, status="infra_error", infra_error=True
            )
            with self.assertRaisesRegex(ValueError, "unavailable"):
                grade.check_content(case, "pass", object())
        self.assertEqual(expected[-1], 3)
        with self.assertRaisesRegex(ValueError, "disagree"):
            grade.python_calls(prompt.replace("sum", "count"))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            grade.python_calls(prompt.replace("fn([3], 1)", "fn([3], 3)"))

    @staticmethod
    def _exporter() -> ModuleType:
        spec = importlib.util.spec_from_file_location(
            "export_aro_preferences", ADAPTER.joinpath("export_aro_preferences.py")
        )
        exporter = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(ADAPTER))
        try:
            spec.loader.exec_module(exporter)
        finally:
            sys.path.pop(0)
        return exporter

    def test_select_prefers_generation_gains_among_eligible_steps(self) -> None:
        """Break a tie at the midpoint and skip a public comparison if both fail."""
        select = self._exporter().select_step
        steps = {
            64: {"correct": 55, "promotion": {"promote": False}},
            32: {"correct": 52, "promotion": {"promote": False}},
        }
        self.assertIsNone(select(steps))
        steps[32]["promotion"]["promote"] = True
        self.assertEqual(select(steps), 32)
        steps[64]["promotion"]["promote"] = True
        self.assertEqual(select(steps), 64)
        steps[64]["correct"] = 52
        self.assertEqual(select(steps), 32)

    def test_select_rejects_different_parent_answers(self) -> None:
        """A shared checkpoint alone does not make two comparisons comparable."""
        for name in ("mid", "end"):
            path = self.work / name
            (path / "dev_preference").mkdir(parents=True)
            self.write(f"{name}/baseline_report.json", {})
            self.write(f"{name}/dev_preference/roster.jsonl", {})
            self.write(f"{name}/dev_preference/parent.jsonl", {"generated": name})
        self.cli(
            "select",
            "--config",
            ADAPTER.parents[1] / "configs/posttrain/campaign_pref.json",
            "--training",
            self.work,
            "--midpoint",
            self.work / "mid",
            "--final",
            self.work / "end",
            aro=True,
            error="different baselines or rosters",
        )

    def test_simpo_readout_counts_ties_and_ranking_reversals(self) -> None:
        """Check simpo readout counts ties and ranking reversals."""
        exporter = self._exporter()
        rows = [
            {"simpo_gap": a, "packed_gap": b, "simpo_max_token_abs_difference": err}
            for a, b, err in [(0, -1, 1.0), (1, -1, 2.5), (0, 0, 0), (1, 0.5, 0.5)]
        ]
        self.assertEqual(
            exporter.summarize_readout(rows),
            {
                "checked": 4,
                "max_token_abs_difference": 2.5,
                "max_mean_gap_abs_difference": 2,
                "rank_disagreements": 2,
            },
        )

    def test_scoring_needs_a_pinned_checkpoint_before_importing_the_project(
        self,
    ) -> None:
        """Check scoring needs a pinned checkpoint before importing the project."""
        for mode, args in [
            ("pairs", ["--build", "data"]),
            (
                "preview",
                ["--config", "cfg", "--public-cache", "public", "--sft-build", "prior"],
            ),
        ]:
            self.cli(
                mode,
                *args,
                "--tokenizer",
                "tok",
                "--sample",
                "1",
                "--checkpoint",
                "model",
                aro=True,
                error="rescore requires",
            )

    def test_aro_history_excludes_ranking_cases_and_refuses_partial_reports(
        self,
    ) -> None:
        """Check aro history excludes ranking cases and refuses partial reports."""
        case = {
            "case_id": "one",
            "domain": "visible",
            "group_id": "task",
            "passed": True,
            "valid_stop": False,
            "output_tokens": 7,
        }
        summary = {"eligible": 1, "passed": 1, "valid_stop_rate": 0.0}
        report = {
            "checkpoint_sha256": "abc",
            "panel_kind": "dev",
            "panel_sha256": "test",
            "truncated_by_deadline": False,
            "cases": [case, case | {"case_id": "two", "domain": "preference"}],
            "domains": {"visible": summary, "preference": summary},
        }
        path = self.write("archive", {"report": report})
        self.cli("history", path, "--protocol", "original", aro=True)
        folder = self.out
        result = self.cli(
            "compare",
            folder / "observed.jsonl",
            folder / "observations_0.jsonl",
            "--measure",
            "generation",
            "--observed-roster",
        )
        self.assertEqual(result["checkpoints"][0]["slices"]["all"]["cases"], 1)
        for override in ({"truncated_by_deadline": True}, {"panel_kind": "locked"}):
            self.cli(
                "history",
                self.write("bad", report | override),
                "--protocol",
                "old",
                aro=True,
                error="complete development",
            )
        self.cli(
            "history",
            self.write("bad", report | {"cases": [case]}),
            "--protocol",
            "old",
            aro=True,
            error="reconcile",
        )
        summary["passed"] = 0
        self.cli(
            "history",
            self.write("bad", report),
            "--protocol",
            "old",
            aro=True,
            error="verdict",
        )

    def test_aro_updates_separate_deltas_and_running_counters(self) -> None:
        """Check aro updates separate deltas and running counters."""
        attempt = {
            "stage": "pref",
            "step": 1,
            "stepped": True,
            "skipped_reason": None,
            "consumed_tokens": 20,
            "scored_tokens": 13,
            "global_count": 3.0,
            "loss": 1.0,
            "grad_norm": 1.0,
            "lr": 0.01,
            "metrics": {
                "pair_count": 3.0,
                "consumed_tokens": 20.0,
                "scored_tokens": 13.0,
                "chosen_nll": 0.2,
                "rejected_nll": 0.3,
                "margin": 0.1,
                "win_rate": 1.0,
            },
        }
        second = attempt | {"step": 2, "scored_tokens": 26, "consumed_tokens": 40}
        snapshot = {
            "step": 2,
            "stage": "pref",
            "consumed_tokens": 40,
            "scored_tokens": 26,
            "parent_sha256": "parent",
            "input_sha256": "build",
            "tokenizer_sha256": "tok",
        }
        boundary = {"infer_sha256": "final", "snapshot": snapshot}
        log = self.write("log", attempt, second)
        receipt = self.cli(
            "updates", log, "--boundary", self.write("boundary", boundary), aro=True
        )
        self.assertEqual(receipt["totals"]["scored_tokens"], 26)
        result = self.cli("updates", self.out / "updates.jsonl")
        self.assertEqual(result["committed"]["consumed_tokens"], 40)
        snapshot["step"] = 3
        self.cli(
            "updates",
            log,
            "--boundary",
            self.write("wrong", boundary),
            aro=True,
            error="final boundary",
        )
        self.cli(
            "updates",
            self.write("bad", attempt, second | {"scored_tokens": 13}),
            aro=True,
            error="cumulative",
        )
        self.cli(
            "updates",
            self.write("bad", attempt | {"global_count": 2}),
            aro=True,
            error="denominator",
        )
