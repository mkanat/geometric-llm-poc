"""One CD2 SFT budget across builds, trials, retries, evaluation and confirmation.

Use integer microdollars for all balances. A reservation is outstanding until
its own final receipt is recorded, including after launcher or worker failure.
"""

from __future__ import annotations

import fcntl
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, cast

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json
from aro.train.posttrain_config import MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

CAMPAIGN_ID = "aro717-cd2-v9"
CAMPAIGN_DIR = f"posttrain/{CAMPAIGN_ID}"
MICROS = 1_000_000
TOTAL_LIMIT = 60 * MICROS
PHASE_LIMITS = {"build": TOTAL_LIMIT, "calibration": 5 * MICROS, "sft": 40 * MICROS, "eval": 15 * MICROS}


def to_micros(usd: float) -> int:
    """Round a measured or bounded nonnegative charge up to the nearest microdollar."""
    if not math.isfinite(usd) or usd < 0 or isinstance(usd, bool):
        raise ValueError("Invalid dollar charge")
    return math.ceil(usd * MICROS)


def h100_cost(seconds: float, world_size: int) -> int:
    """Include four cores and 16 GiB of host memory per H100."""
    if type(world_size) is not int or world_size not in {1, 4}:
        raise ValueError("CD2 requires one evaluation GPU or four training GPUs")
    return to_micros(seconds * world_size * MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR / 3600)


def _amount(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer microdollars")


def reserve_cost(micros: int) -> int:
    """Apply 1.2x once to remaining costs, with upward rounding."""
    _amount(micros)
    return (micros * 6 + 4) // 5


def _digest(value: object) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Missing or invalid evidence digest")


@dataclass(frozen=True, slots=True)
class Charge:
    """Single-use attempt, with its authorized upper bound and any final receipt."""

    attempt: str
    phase: str
    request_sha256: str
    authorized: int
    incurred: int | None = None
    receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        """Keep the full liability on a failure without a receipt."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", self.attempt) or self.phase not in PHASE_LIMITS:
            raise ValueError("Unknown phase or invalid attempt ID")
        _digest(self.request_sha256)
        _amount(self.authorized)
        if (self.incurred is None) != (self.receipt_sha256 is None):
            raise ValueError("Incomplete settlement")
        if self.incurred is not None and self.receipt_sha256 is not None:
            _amount(self.incurred)
            _digest(self.receipt_sha256)

    @property
    def liability(self) -> int:
        """Count one final charge or the entire reservation."""
        return self.authorized if self.incurred is None else self.incurred


@dataclass(frozen=True, slots=True)
class CampaignLedger:
    """Append-only attempts. Merge by immutable intent, independent of arm or run name."""

    attempts: tuple[Charge, ...] = ()

    def __post_init__(self) -> None:
        """Reject duplicate IDs and duplicated final receipts under aliases."""
        if len({a.attempt for a in self.attempts}) != len(self.attempts):
            raise ValueError("Repeated campaign attempt")
        receipts = [a.receipt_sha256 for a in self.attempts if a.receipt_sha256 is not None]
        if len(receipts) != len(set(receipts)):
            raise ValueError("Duplicated final receipt")

    def merge(self, other: CampaignLedger) -> CampaignLedger:
        """Take the union of disjoint local and remote work. Only settlement may change."""
        indexed = {a.attempt: a for a in self.attempts}
        for nxt in other.attempts:
            old = indexed.get(nxt.attempt)
            if old is not None and old != nxt:
                if replace(nxt, incurred=None, receipt_sha256=None) == old:
                    indexed[nxt.attempt] = nxt
                elif replace(old, incurred=None, receipt_sha256=None) != nxt:
                    raise ValueError(f"Conflicting campaign receipts for {nxt.attempt}")
            else:
                indexed[nxt.attempt] = nxt
        return CampaignLedger(tuple(indexed[key] for key in sorted(indexed)))

    def balances(self) -> dict[str, int]:
        """Actual plus in-flight liability by phase, including unsuccessful attempts."""
        totals = dict.fromkeys(PHASE_LIMITS, 0)
        for a in self.attempts:
            totals[a.phase] += a.liability
        return totals

    def check(self, remaining: Mapping[str, int]) -> None:
        """Require headroom within each phase AND the $60 campaign ceiling."""
        totals = self.balances()
        for phase, pending in remaining.items():
            if phase not in PHASE_LIMITS:
                raise ValueError(f"Unknown campaign phase {phase}")
            totals[phase] += reserve_cost(pending)
        for phase, total in totals.items():
            if total > PHASE_LIMITS[phase]:
                raise ValueError(f"Insufficient {phase} budget for {total / MICROS:.6f} USD including reserve")
        if sum(totals.values()) > TOTAL_LIMIT:
            raise ValueError("Insufficient total CD2 budget including reserve")

    def reserve(self, charge: Charge, remaining: Mapping[str, int]) -> CampaignLedger:
        """Include the hard worker timeout in the liability before dispatch."""
        if charge.incurred is not None or charge.authorized <= 0:
            raise ValueError("New campaign liability must be open and positive")
        if any(a.incurred is not None and a.incurred > a.authorized for a in self.attempts):
            raise ValueError("Unexpected campaign overrun requires reconciliation")
        if any(a.incurred is None for a in self.attempts):
            raise ValueError("Resolve the outstanding campaign attempt first")
        next_ledger = CampaignLedger((*self.attempts, charge))
        next_ledger.check(remaining)
        return next_ledger

    def settle(self, attempt: str, incurred: int, receipt_sha256: str) -> CampaignLedger:
        """Preserve actual cost even when an overrun needs reconciliation."""
        current = next((c for c in self.attempts if c.attempt == attempt), None)
        if current is None or current.incurred is not None:
            raise ValueError("Can only settle an outstanding campaign attempt")
        updated = replace(current, incurred=incurred, receipt_sha256=receipt_sha256)
        return CampaignLedger(tuple(updated if c == current else c for c in self.attempts))

    def payload(self) -> dict[str, object]:
        """Use a self-checking transport record for both volume and local copies."""
        data = {"campaign": CAMPAIGN_ID, "version": 1, "attempts": [asdict(c) for c in self.attempts]}
        return {**data, "sha256": stable_json_sha256(data)}

    @classmethod
    def from_payload(cls, data: Mapping[str, object]) -> CampaignLedger:
        """Require complete records and the correct campaign, without zero defaults."""
        records = cast("list[dict[str, object]]", data["attempts"])
        entries = tuple(
            Charge(
                str(d["attempt"]), str(d["phase"]), str(d["request_sha256"]), cast("int", d["authorized"]),
                cast("int | None", d["incurred"]), cast("str | None", d["receipt_sha256"]),
            )
            for d in records
        )
        ledger = cls(entries)
        if ledger.payload() != data:
            raise ValueError("Campaign ledger identity, schema or digest mismatch")
        return ledger

    @classmethod
    def read(cls, path: Path) -> CampaignLedger:
        """Treat missing and malformed journals as errors after campaign initialization."""
        return cls.from_payload(cast("dict[str, object]", json.loads(path.read_bytes())))

    def save(self, path: Path) -> str:
        """Never supersede a concurrent receipt or turn a settled bill back into a reservation."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                old = self.read(path)
                if set(old.merge(self).attempts) != set(self.attempts):
                    raise ValueError("Refusing to discard campaign history")
            return atomic_write_json(path, self.payload())


@dataclass(frozen=True, slots=True, kw_only=True)
class InferenceRates:
    """Single-H100 rates used to protect evaluation before any training trial."""

    decode_tokens_per_s: float
    choice_examples_per_s: float
    raw_positions_per_s: float
    long_documents_per_s: float
    ranking_cases_per_s: float
    eval_start_s: float
    sandbox_call_s: float
    short_tokens_per_s: float
    sample_tokens_per_s: float
    wiki_documents_per_s: float

    def __post_init__(self) -> None:
        """Reject any missing, default or invalid measurement."""
        for key, value in cast("dict[str, object]", asdict(self)).items():
            if key == "calibration_sha256":
                _digest(value)
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Missing or invalid calibration for {key}")


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredRates(InferenceRates):
    """Paired measurements from one approved release and runtime."""

    calibration_sha256: str
    positions_per_gpu_s: float
    train_start_s: float
    probe_s: float
    boundary_s: float
    resume_s: float

    def training(self, steps: int, *, probes: int, boundaries: int, starts: int = 1) -> int:
        """Estimate the cost for an exact packed schedule, including instrumentation and recovery."""
        if any(type(n) is not int or n <= 0 for n in (steps, probes, boundaries, starts)):
            raise ValueError("Expected exact positive SFT workload counts")
        seconds = (
            steps * 65_536 / (4 * self.positions_per_gpu_s)
            + starts * self.train_start_s + probes * self.probe_s + boundaries * self.boundary_s
            + (starts - 1) * self.resume_s
        )
        return h100_cost(seconds, 4)


@dataclass(frozen=True, slots=True)
class EvalWork:
    """One uncached checkpoint on one panel, with an explicit generation and verification budget."""

    model: str
    panel: str
    generated_tokens: int
    public_examples: int = 0
    raw_positions: int = 0
    long_documents: int = 0
    ranking_cases: int = 0
    sandbox_calls: int = 0
    short_tokens: int = 0
    sampled_tokens: int = 0
    wiki_documents: int = 0

    def cost(self, rates: InferenceRates) -> int:
        """Include GPU waits and CPU verifier costs even if they overlap."""
        for count in (
            self.generated_tokens, self.public_examples, self.raw_positions, self.long_documents,
            self.ranking_cases, self.sandbox_calls, self.short_tokens, self.sampled_tokens, self.wiki_documents,
        ):
            _amount(count)
        if not self.generated_tokens or not self.model or not self.panel:
            raise ValueError("Missing model, panel or generation count")
        chain_tokens = self.generated_tokens - self.short_tokens - self.sampled_tokens
        if chain_tokens < 0 or self.long_documents < self.wiki_documents:
            raise ValueError("Overlapping evaluation workloads")
        sandbox_seconds = self.sandbox_calls * rates.sandbox_call_s
        seconds = (
            rates.eval_start_s + chain_tokens / rates.decode_tokens_per_s
            + self.short_tokens / rates.short_tokens_per_s + self.sampled_tokens / rates.sample_tokens_per_s
            + self.public_examples / rates.choice_examples_per_s + self.raw_positions / rates.raw_positions_per_s
            + (self.long_documents - self.wiki_documents) / rates.long_documents_per_s
            + self.wiki_documents / rates.wiki_documents_per_s + self.ranking_cases / rates.ranking_cases_per_s
            + sandbox_seconds / 8
        )
        # Each sandbox requests 1 CPU and 512 MiB. Charge 4 GiB to also cover broker and cleanup time.
        return h100_cost(seconds, 1) + to_micros(sandbox_seconds * (0.0000131 + 4 * 0.00000222))


def confirmation_work(*, incumbent: str, candidate: str) -> tuple[EvalWork, ...]:
    """Count full token caps, including interventions, sampled groups and private code verification."""
    if len({"cd2", "v4", incumbent, candidate}) != 4 or not incumbent or not candidate:
        raise ValueError("Expected four distinct checkpoint identities")
    retention = tuple(
        EvalWork(
            model, panel, (1152 if panel == "locked" else 1024) * 1024,
            public_examples=26_118 if panel == "locked" else 1024, raw_positions=128 * 2048,
            long_documents=58 + (64 if panel == "locked" else 32), ranking_cases=128,
            sandbox_calls=2 + 128 * (2 + 3), wiki_documents=58,
        )
        for panel, models in (("dev", (candidate, "cd2", "v4", incumbent)), ("locked", (candidate, "cd2", "v4")))
        for model in models
    )
    extra: list[EvalWork] = []
    for model in (incumbent, candidate):
        # The 1,536 paired cases have 96 changed tool observations and 128 changed evidence controls.
        extra.append(EvalWork(
            model, "transfer", 1408 * 512 + 352 * 1024, sandbox_calls=2 + 256 * 2, short_tokens=1408 * 512,
        ))
        group = 80 * 512 + 16 * 1024
        extra.extend((
            EvalWork(
                model, "readiness", 5 * group, ranking_cases=96, sandbox_calls=2 + 16 * 5 * 2,
                short_tokens=80 * 512, sampled_tokens=4 * group,
            ),
            EvalWork(model, "public", 2524 * 512, sandbox_calls=2 + 2 * (500 + 164), short_tokens=2524 * 512),
        ))
    return (*retention, *extra)


def confirmation_cost(
    rates: InferenceRates, work: tuple[EvalWork, ...], *, incumbent: str, candidate: str,
) -> int:
    """Count both comparisons and all cold controls before committing training funds."""
    required = {(job.model, job.panel): job for job in confirmation_work(incumbent=incumbent, candidate=candidate)}
    keys = {(w.model, w.panel) for w in work}
    if len(required) != 13 or len(keys) != len(work) or required.keys() != keys:
        raise ValueError("Missing or repeated model in the full comparison")
    for job in work:
        if job.panel in {"dev", "locked"}:
            locked = job.panel == "locked"
            if (
                job.raw_positions != 128 * 2048 or job.long_documents != (64 if locked else 32) + 58
                or job.public_examples != (26_118 if locked else 8 * 128)
            ):
                raise ValueError("Incomplete retention workload")
        if job.panel == "readiness" and job.ranking_cases != 96:
            raise ValueError("Missing readiness ranking")
        if job.panel == "public" and job.sandbox_calls < 2 * (500 + 164):
            raise ValueError("Missing duplicate public verification")
        if not job.sandbox_calls:
            raise ValueError("No verifier budget")
    if any(job != required[(job.model, job.panel)] for job in work):
        raise ValueError("Incomplete or mismatched confirmation workload")
    return sum(job.cost(rates) for job in work)


# Both comparisons include the candidate, cooled parent and v4. Dev also measures the incumbent.
CALIBRATIONS = ("calibrate-eval", "calibrate-sft")
ASSESSMENTS: tuple[str, ...] = (
    "dev", "transfer-v5", "transfer-candidate", "locked",
    "public-v5", "public-candidate", "readiness-v5", "readiness-candidate",
)
_NO_ASSESSMENTS: frozenset[str] = frozenset()
_DISPATCH_MARGIN = 25
_SHUTDOWN_SECONDS = 40
_SANDBOX_RATE = 0.0000131 + 4 * 0.00000222
_CPU_ALLOWANCE = 10_000


@dataclass(frozen=True, slots=True)
class Quote:
    """Bound one dispatch and protect all unfinished confirmation work before committing funds."""

    job: str
    phase: str
    ranks: int
    timeout: int
    authorized: int
    remaining: dict[str, int]
    forecast: int

    def reserve(self, ledger: CampaignLedger, payload: dict[str, object]) -> CampaignLedger:
        """Bind an exact payload to its budget, including independent controls still to come."""
        if payload["campaign_job"] != self.job or payload["campaign_timeout_s"] != self.timeout:
            raise ValueError("Dispatch differs from budget quote")
        charge = Charge(str(payload["campaign_attempt"]), self.phase, stable_json_sha256(payload), self.authorized)
        return ledger.reserve(charge, self.remaining)

    def deadline(self, now: float) -> float:
        """Keep time for the last durable checkpoint and return trip inside the Modal timeout."""
        return now + self.timeout - _SHUTDOWN_SECONDS


def sandbox_cost(seconds: float) -> int:
    """Charge aggregate isolated wall time at one core and a conservative four GiB per sandbox."""
    return to_micros(seconds * _SANDBOX_RATE)


def _liability(timeout: int, ranks: int, *, sandbox: bool) -> int:
    # Eight clients may each have an outstanding sandbox with 30 seconds of life after a deadline.
    cpu = sandbox_cost(8 * (timeout + 30)) if sandbox else 0
    return h100_cost(timeout + _DISPATCH_MARGIN, ranks) + _CPU_ALLOWANCE + cpu


def _duration(micros: int, ranks: int) -> int:
    per_second = ranks * MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR / 3600
    return math.ceil(reserve_cost(micros) / (MICROS * per_second)) + _SHUTDOWN_SECONDS


def _future_eval(price: int) -> int:
    """Cover the actual future dispatch, including teardown, CPU and live sandbox limits."""
    limit = _liability(_duration(price, 1), 1, sandbox=True)
    # The duration already includes 20% headroom. The ledger applies 6/5
    # to pending work at reservation, so express the same limit before that.
    return (5 * limit + 5) // 6


def quote_calibration(job: str, ledger: CampaignLedger, rates: InferenceRates | None = None) -> Quote:
    """Measure inference first. Require a funded full comparison before touching the optimizer."""
    if job not in CALIBRATIONS:
        raise ValueError("Unknown calibration job")
    evaluation = job == "calibrate-eval"
    ranks = 1 if evaluation else 4
    timeout = 650 if evaluation else 765
    # The evaluation probe uses no training data. Measure it first and reserve one real SFT trial.
    if evaluation:
        remaining = {"calibration": _liability(560, 4, sandbox=False)}
    elif rates is None:
        raise ValueError("Missing measured inference rates before training trial")
    else:
        remaining = {"eval": sum(_future_eval(price) for price in assessment_costs(rates).values())}
    ledger.check(remaining)
    room = PHASE_LIMITS["calibration"] - ledger.balances()["calibration"] - reserve_cost(remaining.get("calibration", 0))
    while timeout >= 120 and _liability(timeout, ranks, sandbox=evaluation) > room:
        timeout -= 1
    if timeout < 120:
        raise ValueError("Insufficient calibration budget")
    cost = _liability(timeout, ranks, sandbox=evaluation)
    return Quote(job, "calibration", ranks, timeout, cost, remaining, cost)


def assessment_costs(rates: InferenceRates) -> dict[str, int]:
    """Price the same set of thirteen checkpoint workloads as eight worker calls."""
    work = confirmation_work(incumbent="v5", candidate="candidate")
    complete = confirmation_cost(rates, work, incumbent="v5", candidate="candidate")
    prices = dict.fromkeys(ASSESSMENTS, 0)
    for item in work:
        job = item.panel if item.panel in {"dev", "locked"} else f"{item.panel}-{item.model}"
        prices[job] += item.cost(rates)
    if not all(prices.values()) or sum(prices.values()) != complete:
        raise ValueError("Missing or duplicated confirmation work")
    return prices


def quote_production(
    job: str, rates: MeasuredRates, steps: int, *, start: int = 0, completed: frozenset[str] = _NO_ASSESSMENTS,
) -> Quote:
    """Price the exact remaining steps and each matched evaluation separately, with no free cache hits."""
    prices = assessment_costs(rates)
    if not completed <= set(prices) or job in completed:
        raise ValueError("Unknown or repeated completed assessment")
    if job == "sft":
        if type(start) is not int or type(steps) is not int or not 0 <= start < steps or completed:
            raise ValueError("Invalid production schedule or premature completion credit")
        quarters = {(steps * i + 3) // 4 for i in range(1, 5)}
        probes = quarters | {max(1, round(steps * 0.03)), steps - max(1, round(steps * 0.10))}
        forecast = rates.training(
            steps - start, probes=1 + sum(i > start for i in probes), boundaries=sum(i > start for i in quarters),
        )
        if start:
            forecast += h100_cost(rates.resume_s, 4)
        phase = "sft"
        ranks = 4
    else:
        if job not in prices or start != 0:
            raise ValueError("Unsupported assessment")
        forecast = prices[job]
        phase = "eval"
        ranks = 1
    remaining = sum(_future_eval(price) for name, price in prices.items() if name != job and name not in completed)
    timeout = _duration(forecast, ranks)
    authorized = _liability(timeout, ranks, sandbox=phase == "eval")
    return Quote(job, phase, ranks, timeout, authorized, {"eval": remaining}, forecast)
