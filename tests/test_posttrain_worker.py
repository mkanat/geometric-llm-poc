"""Multi-rank post-training worker parity, CPU chain, sharded eval, and lineage tests."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import shutil
import socket
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import numpy as np
import pytest
import torch
import torch.distributed as dist

from aro.data.chat_format import (
    IM_END_ID,
    PAD_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
)
from aro.data.posttrain_preferences import preference_panel
from aro.data.scaling_corpus import sha256_file, token_id_byte_table
from aro.inference import ActionBatch, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext
from aro.train.train_lm import save_model_checkpoint
from tests.tiny_release import build_release
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from tokenizers import Tokenizer

    from aro.data.posttrain_data import PostTrainManifest
    from aro.data.posttrain_sources import PreferencePair
    from aro.data.posttrain_tasks import Task, ToolWorldState
    from aro.train.posttrain_config import PostTrainDataConfig
    from aro.train.posttrain_eval import EvalPanel
    from aro.train.posttrain_losses import LossTerms

_BASIC_TEXT = "Compute 1+1=2 \\boxed{2} def solve(x): return x Project Aurora DOC-01 user assistant Yes No"
_CORPUS_TEXT = "system user assistant tool Compute 12 * 7 - 5 \\boxed{79} Project Aurora DOC-01 SKU-100"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(cast("tuple[str, int]", s.getsockname())[1])


def _set_single_rank_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in (("MASTER_ADDR", "127.0.0.1"), ("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))


def test_private_trial_reads_each_global_batch_once_per_pass() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    plan = posttrain_worker._sft_step_plan  # pyright: ignore[reportPrivateUsage]
    batches = [(2048, 8)] * 6
    once = [(2048, 8, i) for i in range(6)]
    assert plan(batches, repeat=False) == once
    twice = plan(batches, repeat=True)
    assert twice == once + [once[i] for i in (4, 3, 0, 2, 5, 1)]
    for start in (0, 5, 6, 7, 11):
        assert plan(batches, repeat=True)[start:] == twice[start:]
    for offset in (0, 6):
        indices = [
            (batch * 4 + rank) * width + row
            for _, width, batch in twice[offset : offset + 6]
            for rank in range(4)
            for row in range(width)
        ]
        assert sorted(indices) == list(range(192))


def _run_payload(
    payload: dict[str, object], root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[bool, dict[str, object]]:
    """Run one worker payload in-process as a single CPU rank with `root` as both data and output root."""
    from aro.train import posttrain_worker  # noqa: PLC0415

    _set_single_rank_env(monkeypatch)
    return posttrain_worker.run_worker_payload(payload, data_root=root, output_root=root, device_type="cpu")


def _c8_lineage_only_validator() -> Callable[..., None]:
    """Delegate to real `validate_v5_c8_parent_contract` using canonical 717M geometry so CPU tests exercise lineage."""
    from dataclasses import asdict  # noqa: PLC0415

    from aro.train.posttrain_config import (  # noqa: PLC0415
        EXPECTED_717M_C8_PARAMS,
        validate_v5_c8_parent_contract,
    )
    from aro.train.sota_717m import build_717m_aro_cfg  # noqa: PLC0415

    canon_cfg = asdict(build_717m_aro_cfg("c8"))

    def _validate(  # noqa: PLR0913
        _model_cfg: object,
        *,
        num_params: int,
        expected_max_seq_len: int | None = None,
        parent_summary: object = None,
        expected_corpus_manifest_hash: str | None = None,
        expected_tokenizer_sha256: str | None = None,
        required_milestone: Literal["21b", "long_extension"] | None = None,
    ) -> None:
        _ = num_params
        validate_v5_c8_parent_contract(
            canon_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            expected_max_seq_len=expected_max_seq_len,
            parent_summary=cast("dict[str, object] | None", parent_summary),
            expected_corpus_manifest_hash=expected_corpus_manifest_hash,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
            required_milestone=required_milestone,
        )

    return _validate


def _tiny_model(tok: Tokenizer, *, max_seq_len: int = 2048, eod_token_id: int | None = 0) -> AROLanguageModel:
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=tok.get_vocab_size(),
            max_seq_len=max_seq_len,
            num_channels=4,
            spatial_dim=8,
            emergent_frame_dim=8,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
            eod_token_id=eod_token_id,
        )
    )


def _save_parent(path: Path, model: AROLanguageModel, summary: dict[str, object] | None = None) -> str:
    """Write `model` as a worker parent checkpoint and return its digest."""
    save_model_checkpoint(
        path,
        model,
        model_kind="aro",
        precision="fp32",
        training_seq_len=model.cfg.max_seq_len,
        summary={} if summary is None else summary,
    )
    return sha256_file(path)


def _encode_turn(tok: Tokenizer, text: str) -> tuple[int, ...]:
    return (*tok.encode(text, add_special_tokens=False).ids, IM_END_ID)


def _encode_call(tok: Tokenizer, call_id: str, name: str, arguments: dict[str, object]) -> tuple[int, ...]:
    js = json.dumps({"id": call_id, "name": name, "arguments": arguments})
    return (TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)


class _ScriptedSampler:
    """Replay scripted turns by prompt in place of `sample_actions`; any other prompt gets an empty answer.

    A later turn is served only to a prompt that extends the history of the turns before it.
    """

    def __init__(self, turns_by_prompt: Mapping[tuple[int, ...], Sequence[tuple[int, ...]]]) -> None:
        self._pending: dict[tuple[int, ...], list[tuple[int, ...]]] = {p: list(t) for p, t in turns_by_prompt.items()}

    @property
    def unused_turns(self) -> int:
        return sum(len(turns) for turns in self._pending.values())

    def _next_turn(self, prompt: tuple[int, ...], group_size: int) -> tuple[int, ...]:
        for history, turns in self._pending.items():
            continues = prompt == history or (len(prompt) > len(history) and prompt[: len(history)] == history)
            if turns and continues:
                turn = turns.pop(0)
                if turns and group_size == 1:
                    del self._pending[history]
                    self._pending[(*prompt, *turn)] = turns
                return turn
        return (IM_END_ID,)

    def __call__(  # noqa: PLR0913
        self,
        prompt_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        im_end_token_id: int = 2,
        seeds: Sequence[int] | None = None,
        max_new_tokens_per_prompt: Sequence[int] | None = None,
    ) -> ActionBatch:
        _ = (temperature, top_k)
        prompts = [tuple(p) for p in prompt_ids]
        budgets = [max_new_tokens] * len(prompts) if max_new_tokens_per_prompt is None else list(max_new_tokens_per_prompt)
        assert len(budgets) == len(prompts)
        assert seeds is None or len(seeds) == len(prompts) * group_size
        assert im_end_token_id == IM_END_ID
        actions = [self._next_turn(p, group_size) for p in prompts for _ in range(group_size)]
        for row, action in enumerate(actions):
            assert len(action) <= budgets[row // group_size], "a real session would have cut this scripted turn"
        return ActionBatch(
            prompt_ids=tuple(p for p in prompts for _ in range(group_size)),
            action_ids=tuple(actions),
            behavior_log_probs=tuple((0.0,) * len(a) for a in actions),
            stop_reasons=("im_end",) * len(actions),
            group_indices=tuple(i for i in range(len(prompts)) for _ in range(group_size)),
        )


def _run_ranks(target: Callable[..., None], out_dir: Path, **kwargs: object) -> None:
    mp_ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    procs = [mp_ctx.Process(target=target, args=(r, port, str(out_dir)), kwargs=kwargs) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0


def _tiny_double_model(seed: int) -> AROLanguageModel:
    seed_all(seed)
    cfg = AROLMConfig(
        vocab_size=32, spatial_dim=4, emergent_frame_dim=4, num_channels=4, scalar_dim=16, n_heads=2, n_layers=1, eod_token_id=0
    )
    return AROLanguageModel(cfg).double()


def _one_update(
    m: AROLanguageModel, ctx: DistributedContext, batches: Sequence[object], loss_fn: Callable[[object], LossTerms]
) -> dict[str, object]:
    from aro.train.posttrain_runner import build_posttrain_optimizer, step_update  # noqa: PLC0415

    reducer = CoalescedGradAllReducer([p for p in m.parameters() if p.requires_grad], torch.device("cpu"))
    res = step_update(m, build_posttrain_optimizer(m, lr=1e-2), reducer, ctx, batches, loss_fn)
    return {
        "stepped": res.stepped, "loss": res.loss, "count": res.global_count, "grad_norm": res.grad_norm, "sd": m.state_dict()
    }


def _assert_ranks_match_reference(run_d: Path, reference: dict[str, object]) -> None:
    assert reference["stepped"] is True
    for rank in range(2):
        out = cast("dict[str, object]", torch.load(run_d / f"r{rank}.pt", weights_only=True))
        assert out["stepped"] is True
        torch.testing.assert_close(out, reference, atol=1e-12, rtol=1e-12)


def _sft_update(ctx: DistributedContext, ranks: Sequence[int], *, empty_rank1: bool) -> dict[str, object]:
    """Apply one SFT update to the microbatches that belong to `ranks`."""
    from aro.train.posttrain_losses import masked_nll  # noqa: PLC0415

    m = _tiny_double_model(808)
    mask1 = [[False] * 5] if empty_rank1 else [[False, False, True, False, True]]
    by_rank = [
        (torch.tensor([[0, 4, 5, 6, 7]]), torch.tensor([[4, 5, 6, 7, 2]]), torch.tensor([[False, True, True, True, False]])),
        (torch.tensor([[0, 8, 9, 10, 11]]), torch.tensor([[8, 9, 10, 11, 2]]), torch.tensor(mask1)),
    ]

    def loss(mb: object) -> LossTerms:
        xb, yb, mb_mask = cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", mb)
        return masked_nll(m.forward_action_log_probs(xb, yb, mb_mask, chunk_size=4))

    return _one_update(m, ctx, [by_rank[r] for r in ranks], loss)


def _posttrain_gloo_worker(rank: int, port: int, out_dir: str, *, empty_rank1: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        torch.save(_sft_update(ctx, [rank], empty_rank1=empty_rank1), Path(out_dir) / f"r{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("empty_rank1", [False, True])
def test_two_rank_sft_update_matches_single_rank(tmp_path: Path, *, empty_rank1: bool) -> None:
    """Uneven token counts, including none on rank 1, share one global denominator."""
    _run_ranks(_posttrain_gloo_worker, tmp_path, empty_rank1=empty_rank1)
    reference = _sft_update(DistributedContext(), [0, 1], empty_rank1=empty_rank1)
    assert reference["count"] == pytest.approx(3.0 if empty_rank1 else 5.0)
    _assert_ranks_match_reference(tmp_path, reference)


_RL_IDS = torch.tensor([[0, 4, 5, 6, 7], [0, 8, 9, 10, 11]], dtype=torch.long)
_RL_TARGETS = torch.tensor([[4, 5, 6, 7, 2], [8, 9, 10, 11, 2]], dtype=torch.long)
_RL_MASK = torch.tensor([[False, True, True, True, True], [False, True, True, True, True]])


def _rl_rewards(rank: int) -> torch.Tensor:
    """Give only rank 0 a group with a reward signal."""
    return torch.tensor([1.0, 0.0] if rank == 0 else [1.0, 1.0], dtype=torch.float64)


def _rl_update(ctx: DistributedContext, ranks: Sequence[int]) -> dict[str, object]:
    """Apply one RL update to the groups that belong to `ranks`."""
    from aro.train.posttrain_losses import (  # noqa: PLC0415
        PolicyLossConfig,
        advantages,
        selected_policy_loss,
    )

    m = _tiny_double_model(819)
    with torch.no_grad():
        old_lp = m.forward_action_log_probs(_RL_IDS, _RL_TARGETS, _RL_MASK)

    def loss(rank: object) -> LossTerms:
        r = cast("int", rank)
        return selected_policy_loss(
            m.forward_action_log_probs(_RL_IDS, _RL_TARGETS, _RL_MASK),
            old_lp,
            advantages(_rl_rewards(r), torch.tensor([r, r]), mode="dr_grpo"),
            _RL_MASK,
            None,
            PolicyLossConfig(mode="dr_grpo", action_budget_h=10),
        )

    return _one_update(m, ctx, ranks, loss)


def _posttrain_rl_gloo_worker(rank: int, port: int, out_dir: str, *, mode: str) -> None:
    from aro.train.posttrain_losses import PolicyLossConfig  # noqa: PLC0415
    from aro.train.posttrain_runner import (  # noqa: PLC0415
        OnlineRlConfig,
        OnlineRolloutMinibatch,
        train_online,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        if mode == "update":
            torch.save(_rl_update(ctx, [rank]), Path(out_dir) / f"r{rank}.pt")
            return
        m = _tiny_double_model(819)

        def _collect(pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
            with torch.no_grad():
                olp = m.forward_action_log_probs(_RL_IDS, _RL_TARGETS, None)
            mb = OnlineRolloutMinibatch(
                pv, _RL_IDS, _RL_TARGETS, _RL_MASK, olp, _rl_rewards(rank), torch.tensor([rank, rank]),
                domains=("math", "math"), strata=("math", "math"),
            )
            return mb, mb

        rl_res = train_online(
            m,
            OnlineRlConfig(
                num_rollout_batches=3,
                peak_lr=5e-1,
                policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=10, clip_low=0.999, clip_high=1.001),
                max_clip_frac=0.0,
                consecutive_guard_limit=1,
            ),
            ctx,
            _collect,
            attempt_dir=Path(out_dir) / "shared_att",
        )
        torch.save(
            {"stopped": rl_res.stopped_early_reason, "steps": rl_res.steps_completed, "sd": m.state_dict()},
            Path(out_dir) / f"r{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_rl_update_with_a_constant_reward_rank_matches_single_rank(tmp_path: Path) -> None:
    """The rank without a signal contributes to the denominator and applies the other rank's gradient."""
    _run_ranks(_posttrain_rl_gloo_worker, tmp_path, mode="update")
    reference = _rl_update(DistributedContext(), [0, 1])
    assert reference["count"] == pytest.approx(4 * 10)
    _assert_ranks_match_reference(tmp_path, reference)


def test_two_rank_rl_divergence_on_one_rank_rolls_back_both(tmp_path: Path) -> None:
    """Only rank 0 has a signal, yet both ranks stop and return to the weights before the streak."""
    _run_ranks(_posttrain_rl_gloo_worker, tmp_path, mode="divergence")
    initial = _tiny_double_model(819).state_dict()
    for rank in range(2):
        out = cast("dict[str, object]", torch.load(tmp_path / f"r{rank}.pt", weights_only=True))
        assert (out["stopped"], out["steps"]) == ("rl_divergence_guard_triggered", 0)
        torch.testing.assert_close(out["sd"], dict(initial), rtol=0.0, atol=0.0)


_BUILD_REL = "posttrain/fixtures/chain01"


@dataclass(frozen=True)
class _Chain:
    """One tiny production-built release and parent checkpoint below `root`."""

    root: Path
    tok: Tokenizer
    manifest: PostTrainManifest
    data_cfg: PostTrainDataConfig
    parent: AROLanguageModel

    @property
    def tok_path(self) -> Path:
        return self.root / "tok.json"

    @property
    def parent_path(self) -> Path:
        return self.root / "parent.pt"

    @property
    def parent_sha(self) -> str:
        return sha256_file(self.parent_path)

    def run_cli(self, spec: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        """Run one stage through the command line and return the result file."""
        name = str(spec["attempt_relpath"])
        spec_p, res_p = self.root / f"{name}_spec.json", self.root / f"{name}_res.json"
        _ = spec_p.write_text(
            json.dumps({"tokenizer_path": str(self.tok_path), "enforce_c8_contract": False, **spec}), encoding="utf-8"
        )
        _set_single_rank_env(monkeypatch)
        from aro.train import posttrain_worker  # noqa: PLC0415

        posttrain_worker.main([
            "--spec", str(spec_p), "--data-root", str(self.root), "--output-root", str(self.root),
            "--result-out", str(res_p), "--device-type", "cpu",
        ])
        return cast("dict[str, object]", json.loads(res_p.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def chain_template(tmp_path_factory: pytest.TempPathFactory) -> _Chain:
    from aro.train.posttrain_config import load_data_config  # noqa: PLC0415
    from tools.modal_build_posttrain import build_posttrain_release  # noqa: PLC0415

    root = tmp_path_factory.mktemp("chain_template")
    tok = train_tiny_tokenizer([_BASIC_TEXT])
    tok.save(str(root / "tok.json"))
    data_cfg = load_data_config(Path(__file__).resolve().parent.parent / "configs" / "posttrain" / "data.json")
    manifest, _rec = build_posttrain_release(
        data_cfg=data_cfg,
        build_id="chain01",
        pref_pairs=16,
        tokenizer_path=root / "tok.json",
        out_root=root,
        local_count_per_domain=4,
        is_fixture=True,
    )
    seed_all(7)
    parent = _tiny_model(tok)
    _ = _save_parent(root / "parent.pt", parent)
    return _Chain(root, tok, manifest, data_cfg, parent)


@pytest.fixture
def chain(chain_template: _Chain, tmp_path: Path) -> _Chain:
    """Return a private copy, so that a test may write to or damage any file."""
    root = tmp_path / "runs"
    _ = shutil.copytree(chain_template.root, root)
    return replace(chain_template, root=root)


@pytest.mark.parametrize(
    ("build_relpath", "error"),
    [
        (None, "A release is required to verify imported Python test coverage"),
        (_BUILD_REL, "Worker cannot verify the release's imported Python test coverage"),
    ],
)
def test_worker_requires_a_release_with_the_tested_code_config(
    chain: _Chain, monkeypatch: pytest.MonkeyPatch, build_relpath: str | None, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        _ = _run_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(chain.parent_path),
                "parent_sha256": chain.parent_sha,
                "enforce_c8_contract": False,
                "allow_fixture": True,
                "build_relpath": build_relpath,
                "tested_code_config_sha256": chain.data_cfg.canonical_sha256(),
            },
            chain.root,
            monkeypatch,
        )


def test_compact_simpo_only_removes_padding() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    compact = posttrain_worker._compact_simpo_batches  # pyright: ignore[reportPrivateUsage]
    wire = torch.full((32, 2049), PAD_ID, dtype=torch.long)
    wire[:, :365] = torch.arange(365)
    wire[30:, 365:1750] = 8
    cm = torch.zeros((32, 2048), dtype=torch.bool)
    rm = torch.zeros_like(cm)
    cm[:, 50:70] = rm[:, 320:360] = rm[30:, 1575:1710] = True
    batch = wire[:, :-1], wire[:, 1:], cm, rm, tuple(range(32))
    parts = compact(batch)
    assert [tuple(part[0].shape) for part in parts] == [(30, 384), (2, 2048)]
    assert [i for part in parts for i in part[-1]] == list(range(32))
    for original, slices in ((batch[0], [p[0] for p in parts]), (batch[1], [p[1] for p in parts])):
        tokens = torch.cat([t[p[2] | p[3]] for t, p in zip(slices, parts, strict=True)])
        assert torch.equal(tokens, original[cm | rm])
    with pytest.raises(ValueError, match="32 targeted pairs"):
        _ = compact((*batch[:4], (0,)))
    for tensor in (wire, cm, rm):
        tensor[(29, 400)] = 1
        with pytest.raises(ValueError, match="truncate"):
            _ = compact(batch)
        tensor[(29, 400)] = PAD_ID if tensor is wire else 0


def test_preference_training_checks_frozen_prompt_and_branches(chain: _Chain) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    frozen = posttrain_worker._load_build_exclusions(  # pyright: ignore[reportPrivateUsage]
        chain.root / _BUILD_REL, manifest=chain.manifest, expected_seed=42, min_cases_per_domain=8,
    )
    rows = preference_panel(42, "dev", 8)
    with pytest.raises(ValueError, match="not frozen"):
        _ = posttrain_worker.targeted_preference_cases(chain.tok, "dev", 42, rows, exclusions=frozenset())
    expected = sorted(
        c.case_id for c in posttrain_worker.targeted_preference_cases(chain.tok, "dev", 42, rows, exclusions=frozen)
    )
    assert len(expected) == 8


def test_posttrain_worker_end_to_end_cpu_chain(  # noqa: PLR0914, PLR0915
    chain: _Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass each stage's checkpoint to the next: calibrate, SFT, DPO, RL, then comparative eval."""
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_runner import ReferenceCacheHeader  # noqa: PLC0415

    data_r = chain.root
    base_sha = chain.parent_sha
    parent: dict[str, object] = {"parent_checkpoint": str(chain.parent_path), "parent_sha256": base_sha}
    release: dict[str, object] = {"build_relpath": _BUILD_REL, "allow_fixture": True}

    def assert_trained(res: dict[str, object], steps: int) -> dict[str, object]:
        """Check the published checkpoint and return the payload fields that name it as a parent."""
        assert res["steps_completed"] == steps
        assert res["promoted"] is False
        assert res["checkpoint_sha256"] == sha256_file(Path(str(res["checkpoint"])))
        return {"parent_checkpoint": res["checkpoint"], "parent_sha256": res["checkpoint_sha256"]}

    cal_res = chain.run_cli(
        {
            **parent,
            **release,
            "stage": "calibrate",
            "batch_positions": 2048,
            "calibrate_steps": 1,
            "peak_lr": 1e-3,
            "sft_fp8": "off",
            "attempt_relpath": "att_cal",
            "calibration_receipt_relpath": "posttrain/chain_camp/calibration_receipt.json",
        },
        monkeypatch,
    )
    assert cal_res["promoted"] is False
    assert float(str(cal_res["short_sft_pos_per_s"])) > 0.0
    assert float(str(cal_res["eval_tok_per_s"])) > 0.0
    receipt = cast(
        "dict[str, object]", json.loads((data_r / "posttrain/chain_camp/calibration_receipt.json").read_text(encoding="utf-8"))
    )
    assert receipt["parent_sha256"] == base_sha
    assert receipt.items() <= cal_res.items()

    sft_res = chain.run_cli(
        {
            **parent,
            **release,
            "stage": "sft",
            "batch_positions": 2048,
            "total_steps": 2,
            "peak_lr": 1e-3,
            "sft_fp8": "off",
            "attempt_relpath": "att_sft",
        },
        monkeypatch,
    )
    sft = assert_trained(sft_res, 2)
    # The forecast from the release metadata must equal the tokens that training really scored.
    forecast = cast("dict[str, object]", sft_res["scheduled_prefix_stats"])
    assert (forecast["total_steps"], forecast["total_packed_positions"]) == (2, 2 * 2048)
    assert forecast["total_scored_tokens"] == sft_res["scored_tokens"]

    pref_spec: dict[str, object] = {
        **sft, **release, "stage": "pref", "batch_pairs": 2, "peak_lr": 1e-3, "attempt_relpath": "att_pref"
    }
    pref_res = chain.run_cli({**pref_spec, "pref_mode": "dpo", "total_steps": 2}, monkeypatch)
    pref = assert_trained(pref_res, 2)
    # A second DPO run on the same attempt_dir reuses the cached reference scores without rewriting them.
    (dpo_cache_file,) = (data_r / "att_pref").glob("dpo_ref_cache_*.json")
    dpo_cache_bytes = dpo_cache_file.read_bytes()
    dpo_cache_mtime = dpo_cache_file.stat().st_mtime_ns

    raw_cache = cast("dict[str, object]", json.loads(dpo_cache_bytes))
    hdr = cast("dict[str, str]", raw_cache["header"])
    header = ReferenceCacheHeader(hdr["sft_sha256"], hdr["tokenizer_sha256"], hdr["pairs_sha256"])
    corrupt_path = data_r / "bad_cache.json"
    reversed_scores = {
        key: list(reversed(cast("list[object]", raw_cache[key])))
        for key in ("chosen_sums", "rejected_sums", "chosen_counts", "rejected_counts")
    }
    for change, error in (
        (reversed_scores, "digest"),
        ({"chosen_counts": list[int]()}, "cardinality"),
        ({"header": {**hdr, "reduction": "mean"}}, "reduction"),
        ({"chosen_sums": [float("nan")] * chain.manifest.pref_pairs}, "Nonfinite"),
    ):
        _ = corrupt_path.write_text(json.dumps({**raw_cache, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            _ = posttrain_worker._load_dpo_cache(  # pyright: ignore[reportPrivateUsage]
                corrupt_path, header, chain.manifest, data_r / _BUILD_REL
            )

    pref_res_cached = chain.run_cli({**pref_spec, "pref_mode": "dpo-mean", "total_steps": 1}, monkeypatch)
    assert pref_res_cached["steps_completed"] == 1
    assert dpo_cache_file.stat().st_mtime_ns == dpo_cache_mtime
    assert dpo_cache_file.read_bytes() == dpo_cache_bytes

    rl_res = chain.run_cli(
        {
            **pref,
            "stage": "rl",
            "num_rollout_batches": 1,
            "prompts_per_batch": 4,
            "group_size": 2,
            "max_new_tokens": 8,
            "kl_coeff": 0.01,
            "peak_lr": 1e-4,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_rl",
        },
        monkeypatch,
    )
    rl = assert_trained(rl_res, 2)

    baseline: dict[str, object] = {"baseline_checkpoint": str(chain.parent_path), "baseline_sha256": base_sha}
    eval_spec: dict[str, object] = {
        **baseline,
        "stage": "eval",
        "eval_panel": "dev",
        "eval_max_new_tokens": 4,
        "bootstrap_resamples": 200,
        "sandbox_backend": "subprocess",
    }
    # A second eval against the same baseline and frozen panel reuses the baseline report and reaches the same decision.
    fresh, cached = (
        chain.run_cli({**eval_spec, **rl, "eval_cases_per_domain": 1, "attempt_relpath": name}, monkeypatch)
        for name in ("att_eval", "att_eval_cached")
    )
    assert (fresh["baseline_cache_hit"], cached["baseline_cache_hit"]) == (False, True)
    assert cached["promotion"] == fresh["promotion"]
    assert cached["domain_diagnostics"] == fresh["domain_diagnostics"]
    assert {"math", "grounding", "tools", "chat_broad", "code_broad"} <= set(
        cast("dict[str, object]", fresh["domain_diagnostics"])
    )
    fresh_report = cast("dict[str, object]", fresh["report"])
    assert fresh_report["checkpoint_sha256"] == rl["parent_sha256"]
    assert {"chat", "code", "chat_broad", "code_broad", "python_tool"} <= set(
        cast("dict[str, object]", fresh_report["domains"])
    )

    # Check both a fresh comparison and a cache hit, including the dev data for independent review.
    expected = [c.case_id for c in posttrain_worker.targeted_preference_cases(chain.tok, "dev", 42, preference_panel(42, "dev", 2))]
    pref_eval_spec: dict[str, object] = {**eval_spec, **pref, "eval_stage": "pref", "eval_cases_per_domain": 2}
    for is_cached in (False, True):
        label = f"eval_pref_{is_cached}"
        pref_eval = chain.run_cli({**pref_eval_spec, "attempt_relpath": label}, monkeypatch)
        assert pref_eval["baseline_cache_hit"] == is_cached
        folder = Path(str(pref_eval["dev_preference_path"]))
        for role, checkpoint, diagnostics in (
            ("parent", base_sha, "baseline_domain_diagnostics"),
            ("candidate", pref["parent_sha256"], "domain_diagnostics"),
        ):
            evidence = _read_jsonl(folder / f"{role}.jsonl")
            assert [row["id"] for row in evidence] == expected
            assert all(row["checkpoint"] == checkpoint for row in evidence)
            assert all((row["stop_reason"] == "im_end") == row["valid_stop"] for row in evidence)
            assert all(isinstance(row["generated"], str) and row["tool_calls"] == 0 for row in evidence)
            assert all("raw_output" not in row for row in evidence)
            wins = [
                float(str(row["chosen_sum"])) / int(str(row["chosen_tokens"]))
                > float(str(row["rejected_sum"])) / int(str(row["rejected_tokens"]))
                for row in evidence
            ]
            generated_well = [bool(row["passed"]) and bool(row["valid_stop"]) for row in evidence]
            stats = cast("dict[str, dict[str, object]]", pref_eval[diagnostics])["preference_generation"]
            assert stats["total"] == stats["matched_rankings"] == 2
            assert stats["passed"] == sum(generated_well)
            assert stats["ranking_wins"] == sum(wins)
            assert stats["ranking_wins_without_generation_pass"] == sum(
                win and not good for win, good in zip(wins, generated_well, strict=True)
            )
        roster = _read_jsonl(folder / "roster.jsonl")
        assert [row["id"] for row in roster] == expected
        assert [row["family"] for row in roster] == ["inline", "lines"]
        assert all("Copy the following notice" in str(row["prompt"]) for row in roster)
        assert all("private_key" not in row for row in roster)
        if is_cached:
            for file in folder.iterdir():
                assert file.read_bytes() == (data_r / "eval_pref_False/dev_preference" / file.name).read_bytes()

    # A matching panel and checkpoint cannot authenticate changed answer text.
    from aro.data.benchmark_registry import stable_json_sha256  # noqa: PLC0415

    (pref_cache,) = (
        p for p in (data_r / "posttrain/eval_cache").glob("*.json") if "dev_preference_answers_sha256" in p.read_text()
    )
    damaged = cast("dict[str, object]", json.loads(pref_cache.read_bytes()))
    cast("list[dict[str, object]]", damaged["dev_preference_answers"])[0]["content"] = "changed"
    _ = pref_cache.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="Evaluation cache digest mismatch"):
        _ = chain.run_cli({**pref_eval_spec, "attempt_relpath": "eval_pref_damaged"}, monkeypatch)
    del damaged["cache_sha256"]
    damaged["cache_sha256"] = stable_json_sha256(damaged)
    _ = pref_cache.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="Cached preference answers failed"):
        _ = chain.run_cli({**pref_eval_spec, "attempt_relpath": "eval_pref_corrupt"}, monkeypatch)
    assert not (data_r / "eval_pref_corrupt/dev_preference/parent.jsonl").exists()


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [cast("dict[str, object]", json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def test_preference_generation_cases_accept_only_the_chosen_answer_with_a_valid_stop() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer(["Copy the following notice user assistant Yes No"])
    panel, pref_tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="pref", panel_kind="dev", cases_per_domain=8, seed=42, max_new_tokens=8, targeted_preferences=True,
    )
    bt = token_id_byte_table(tok)
    ranks = [c for c in panel.cases if c.domain == "preference"]
    generations = {c.group_id: c for c in panel.cases if c.domain == "preference_generation"}
    assert len(ranks) == 8
    assert set(generations) == {c.case_id for c in ranks}
    for rank in ranks:
        gen = generations[rank.case_id]
        assert gen.prompt_ids == rank.prompt_ids
        assert gen.max_new_tokens == 8
        assert gen.chosen_ids is None
        assert gen.rejected_ids is None
        for branch, correct in ((rank.chosen_ids, True), (rank.rejected_ids, False)):
            assert branch is not None
            answer = branch[len(rank.prompt_ids):]
            for stopped in (True, False):
                verdict = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
                    gen, answer if stopped else answer[:-1],
                    task_map=pref_tasks, bt=bt, sandbox_backend=SubprocessSandboxBackend(),
                )
                assert verdict.content_passed == correct
                assert verdict.valid_stop == stopped
                assert verdict.passed == (correct and stopped)


def test_score_task_ids_verifies_each_rl_domain() -> None:
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_code,
        make_grounded,
        make_math,
        make_tool_world,
    )
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import (  # noqa: PLC0415
        SandboxInfraError,
        SandboxRawResult,
        SubprocessSandboxBackend,
    )

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    bt = token_id_byte_table(tok)
    math_t = make_math(1, level=1)
    grounded_t = make_grounded(2, tok, 256, variant="normal")
    code_t = make_code(3, language="python")
    world = make_tool_world(4)
    evidence = grounded_t.private_key["evidence_ids"]
    solution = f"```python\n{code_t.private_key['golden_solution']}\n```"
    for task, turn, task_world, expected in (
        (math_t, _encode_turn(tok, f"\\boxed{{{math_t.private_key['expected_answer']}}}"), None, (1.0, None)),
        (math_t, _encode_turn(tok, "\\boxed{-999999}"), None, (0.0, "wrong_answer")),
        (math_t, (0,), None, (0.0, "bad_stop:eod_error")),
        (
            grounded_t,
            _encode_turn(tok, json.dumps({"answer": grounded_t.private_key["answer"], "evidence_ids": evidence})),
            None,
            (1.0, None),
        ),
        (
            grounded_t,
            _encode_turn(tok, json.dumps({"answer": "WRONG", "evidence_ids": evidence})),
            None,
            (0.0, "wrong_grounded_answer"),
        ),
        (code_t, _encode_turn(tok, solution), None, (1.0, None)),
        (code_t, _encode_turn(tok, f"{solution}\n{solution}"), None, (0.0, "ambiguous_code_fences")),
        (
            world.to_task(),
            _encode_turn(
                tok,
                json.dumps({
                    "total_cost": world.expected_final_total,
                    "within_budget": world.within_budget,
                    "warehouse": world.backup_warehouse,
                }),
            ),
            world,
            (0.0, "transition_sequence_mismatch:[]"),
        ),
    ):
        assert posttrain_worker.score_task_ids(
            task, turn, task_world, byte_table=bt, sandbox_backend=SubprocessSandboxBackend()
        ) == expected

    class _InfraFailBackend:
        def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = (payload_bytes, timeout_s)
            return SandboxRawResult(-1, b"", b"", infra_error="container_gone")

    with pytest.raises(SandboxInfraError, match="Sandbox infrastructure failure"):
        _ = posttrain_worker.score_task_ids(
            code_t, _encode_turn(tok, solution), None, byte_table=bt, sandbox_backend=_InfraFailBackend()
        )


def test_eval_code_requires_the_requested_single_python_block() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev", panel_kind="dev", cases_per_domain=1, seed=42, max_new_tokens=1024,
    )
    table = token_id_byte_table(tok)
    for case in panel.cases:
        if case.domain not in {"code", "code_broad"}:
            continue
        task = tasks[case.case_id]
        source = str(task.private_key["golden_solution"])
        block = f"```python\n{source}\n```"
        for answer, reason in (
            (block, None),
            (source, "python_block_required"),
            ("Intro\n" + block, "python_block_required"),
            (block + "\nExtra", "python_block_required"),
            (block.replace("```python", "```java"), "python_block_required"),
            (block + "\n" + block, "ambiguous_code_fences"),
        ):
            assert posttrain_worker.score_task_ids(
                task, _encode_turn(tok, answer), None, byte_table=table, sandbox_backend=SubprocessSandboxBackend(),
            ) == (float(reason is None), reason)


def test_dev_and_locked_panels_share_no_prompts_and_count_contamination() -> None:
    from aro.data.chat_format import EOD_ID  # noqa: PLC0415
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])

    def build(kind: Literal["dev", "locked"], seen: frozenset[str]) -> tuple[EvalPanel, dict[str, Task], int]:
        panel, tasks, _, families = posttrain_worker.build_eval_panel_and_tasks(
            tok, panel_id=f"{kind}_test", panel_kind=kind, cases_per_domain=2, seed=42, max_new_tokens=8,
            train_prompt_fingerprints=seen, include_fixture_raw=True,
        )
        assert set(families) == {case.case_id for case in panel.cases}
        return panel, tasks, sum(c.domain == "chat" for c in panel.cases)

    dev_panel, dev_tasks, n_dev_chat = build("dev", frozenset())
    locked_panel, locked_tasks, _ = build("locked", frozenset())
    assert {"code", "chat_broad", "code_broad"} <= {c.domain for c in dev_panel.cases}
    assert "code" in {c.domain for c in locked_panel.cases}
    assert n_dev_chat == 2
    # Grounding cases come in twins, so two groups make four cases.
    grounding = [c for c in locked_panel.cases if c.domain == "grounding"]
    assert (len(grounding), len({c.group_id for c in grounding})) == (4, 2)
    # Synthetic regression text requires an explicit fixture request and a dev panel.
    no_fixture, *_ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev_test", panel_kind="dev", cases_per_domain=1, seed=42, max_new_tokens=8,
    )
    assert not no_fixture.raw_windows
    assert len(dev_panel.raw_windows) == 2
    assert len(locked_panel.raw_windows) == 0
    assert set(dev_tasks).isdisjoint(locked_tasks)
    assert all(c.prompt_ids[0] == EOD_ID for c in dev_panel.cases)
    assert {c.prompt_ids for c in dev_panel.cases}.isdisjoint({c.prompt_ids for c in locked_panel.cases})

    assert dev_panel.contamination_hits == 0
    planted = frozenset({task_prompt_fingerprint(next(iter(dev_tasks.values())))})
    assert build("dev", planted)[0].contamination_hits == 1


def test_panel_checks_packed_user_turns_for_rankings_and_chat_revisions() -> None:
    from aro.data.chat_format import encode_literal  # noqa: PLC0415
    from aro.data.posttrain_data import SftUserIndex  # noqa: PLC0415
    from aro.data.posttrain_ranking_eval import make_ranking_eval  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])

    def build(users: SftUserIndex | None) -> tuple[EvalPanel, dict[str, Task]]:
        panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
            tok, panel_id="dev", panel_kind="dev", cases_per_domain=4,
            seed=42, max_new_tokens=1024, sft_users=users,
        )
        return panel, tasks

    panel, tasks = build(None)
    assert panel.contamination_hits == 0
    revision = next(tasks[c.case_id] for c in panel.cases if c.domain == "chat_broad")
    assert len(revision.prompt_turns) == 3
    ids = (
        encode_literal(tok, revision.prompt_turns[0].content),
        encode_literal(tok, revision.prompt_turns[-1].content),
        encode_literal(tok, make_ranking_eval(42, 0, split="dev").prompt),
    )
    hashes = [hashlib.sha256(np.asarray(row, dtype="<u2").tobytes()).digest() for row in ids]
    assert build(SftUserIndex(1, frozenset(hashes[1:2])))[0].contamination_hits == 1
    # Two exposed turns in the same conversation count as one affected case.
    assert build(SftUserIndex(3, frozenset(hashes)))[0].contamination_hits == 2


def test_eval_stage_scores_scripted_warehouse_and_chat_answers(  # noqa: PLR0914
    chain: _Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    # The full warehouse chain needs more than 2048 tokens with this tokenizer.
    tok = chain.tok
    ckpt_p = chain.root / "parent_4k.pt"
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(tok, max_seq_len=4096))
    panel, tasks, worlds, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev", panel_kind="dev", cases_per_domain=4, seed=42, max_new_tokens=1024,
        model_max_seq_len=4096,
    )
    pass_case, fail_case = [c for c in panel.cases if c.domain == "tools"][:2]
    pass_w, fail_w = worlds[pass_case.case_id], worlds[fail_case.case_id]
    script: dict[tuple[int, ...], list[tuple[int, ...]]] = {
        pass_case.prompt_ids: _winning_warehouse_turns(tok, pass_w),
        fail_case.prompt_ids: [_encode_call(tok, "c0", "lookup_inventory", {"sku": fail_w.sku, "extra": 1})],
    }
    expected: dict[str, tuple[bool, str | None]] = {
        pass_case.case_id: (True, None), fail_case.case_id: (False, "invalid_intermediate_tool_call:extra_arg:extra")
    }
    chat_cases = [c for c in panel.cases if c.domain == "chat"]
    assert len(chat_cases) == 4
    for index, case in enumerate(chat_cases):
        task = tasks[case.case_id]
        assert task.reference_conversation is not None
        text = task.reference_conversation.turns[-1].content
        reason = None
        if index == 1:
            text += "\nextra line"
            reason = "line_count"
        elif index == 2:
            text = text.replace(cast("list[str]", task.private_key["items"])[0], "wrong")
            reason = "selection"
        script[case.prompt_ids] = [_encode_turn(tok, text)]
        expected[case.case_id] = (reason is None, reason)

    sampler = _ScriptedSampler(script)
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    result = chain.run_cli(
        {
            "stage": "eval",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "eval_panel": "dev",
            "eval_cases_per_domain": 4,
            "eval_max_new_tokens": 1024,
            "bootstrap_resamples": 200,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_eval_tool",
        },
        monkeypatch,
    )
    assert sampler.unused_turns == 0
    cases = {
        str(c["case_id"]): (c["passed"], c["failure_reason"])
        for c in cast("list[dict[str, object]]", cast("dict[str, object]", result["report"])["cases"])
    }
    assert {case_id: cases[case_id] for case_id in expected} == expected


def test_preference_diagnostics_separate_ranking_wins_from_generation_passes(
    chain: _Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first four cases also generate the chosen answer, so only later ranking wins lack a generation pass."""
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_eval import score_preference_case  # noqa: PLC0415

    cases = posttrain_worker.targeted_preference_cases(chain.tok, "dev", 42, preference_panel(42, "dev", 8))
    wins = [score_preference_case(chain.parent, c, torch.device("cpu")).passed for c in cases]
    assert any(wins[:4])
    script = {c.prompt_ids: [c.chosen_ids[len(c.prompt_ids):]] for c in cases[:4] if c.chosen_ids is not None}
    sampler = _ScriptedSampler(script)
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    result = chain.run_cli(
        {
            "stage": "eval",
            "eval_stage": "pref",
            "parent_checkpoint": str(chain.parent_path),
            "parent_sha256": chain.parent_sha,
            "eval_panel": "dev",
            "eval_cases_per_domain": 8,
            "eval_max_new_tokens": 512,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_eval_pref",
        },
        monkeypatch,
    )
    assert sampler.unused_turns == 0
    stats = cast("dict[str, dict[str, object]]", result["domain_diagnostics"])["preference_generation"]
    assert (stats["passed"], stats["total"], stats["matched_rankings"]) == (4, 8, 8)
    assert stats["ranking_wins"] == sum(wins)
    assert stats["ranking_wins_without_generation_pass"] == sum(wins[4:])


def _winning_warehouse_turns(tok: Tokenizer, w: ToolWorldState) -> list[tuple[int, ...]]:
    return [
        *(_encode_call(tok, f"c{i}", name, dict(args)) for i, (_, name, args) in enumerate(w.required_call_sequence())),
        _encode_turn(
            tok,
            json.dumps(
                {"total_cost": w.expected_final_total, "within_budget": w.within_budget, "warehouse": w.backup_warehouse}
            ),
        ),
    ]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        pytest.param({"stage": "sft", "parent_sha256": None, "enforce_c8_contract": True}, "requires explicit parent_sha256", id="no_parent_sha"),
        pytest.param({"stage": "sft", "build_relpath": _BUILD_REL}, "Refusing fixture build", id="fixture_build"),
        pytest.param({"stage": "invalid"}, "Unsupported posttrain_worker stage", id="unknown_stage"),
        pytest.param({"stage": "sft", "enforce_c8_contract": True}, "717M c8 parent", id="not_a_c8_parent"),
        pytest.param(
            {"stage": "sft", "build_relpath": _BUILD_REL, "tokenizer_path": "other_tok.json", "allow_fixture": True},
            "Build manifest tokenizer_sha256=.* != expected",
            id="build_of_another_tokenizer",
        ),
        pytest.param({"stage": "sft"}, "SFT stage requires build_relpath", id="sft_without_build"),
        pytest.param({"stage": "pref"}, "Preference stage requires build_relpath", id="pref_without_build"),
        pytest.param({"stage": "calibrate"}, "Calibrate stage requires build_relpath", id="calibrate_without_build"),
        pytest.param({"stage": "rl"}, "RL stage requires tokenizer_path", id="rl_without_tokenizer"),
        pytest.param(
            {"stage": "rl_pilot", "build_relpath": _BUILD_REL, "release_manifest_sha256": "0" * 64},
            "does not match the pinned manifest",
            id="pilot_with_wrong_release",
        ),
        pytest.param(
            {"stage": "rl_pilot", "release_manifest_sha256": "0" * 64},
            "A release is required",
            id="pilot_without_pinned_release",
        ),
        pytest.param({"stage": "eval"}, "Eval stage requires tokenizer_path", id="eval_without_tokenizer"),
        pytest.param({"stage": "rl_pilot"}, "RL pilot stage requires tokenizer_path", id="pilot_without_tokenizer"),
        pytest.param(
            {"stage": "rl", "tokenizer_path": "tok.json", "num_rollout_batches": 1, "sandbox_backend": "bogus"},
            "Unsupported sandbox_backend",
            id="unknown_sandbox",
        ),
        pytest.param(
            {
                "stage": "pref",
                "build_relpath": _BUILD_REL,
                "batch_pairs": 0,
                "total_steps": 1,
                "peak_lr": 1e-3,
                "allow_fixture": True,
            },
            "batch_pairs=0 must be a positive multiple",
            id="no_pairs_per_batch",
        ),
    ],
)
def test_worker_rejects_payloads_that_break_its_contract(
    chain: _Chain, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object], error: str
) -> None:
    _ = (chain.root / "other_tok.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _ = _run_payload(
            {
                "parent_checkpoint": str(chain.parent_path),
                "parent_sha256": chain.parent_sha,
                "attempt_relpath": "att_bad",
                "enforce_c8_contract": False,
                **overrides,
            },
            chain.root,
            monkeypatch,
        )


def test_production_worker_forbids_the_local_subprocess_sandbox(chain: _Chain, monkeypatch: pytest.MonkeyPatch) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    ckpt_p = chain.root / "prod_lineage.pt"
    ckpt_sha = _save_parent(
        ckpt_p, chain.parent, {"tokenizer_hash": sha256_file(chain.tok_path), "corpus_manifest_hash": "a" * 64}
    )
    monkeypatch.setattr(posttrain_worker, "validate_v5_c8_parent_contract", _c8_lineage_only_validator())
    with pytest.raises(ValueError, match="forbids local 'subprocess'"):
        _ = _run_payload(
            {
                "stage": "eval",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "tokenizer_path": str(chain.tok_path),
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_prod_subproc",
                "enforce_c8_contract": True,
            },
            chain.root,
            monkeypatch,
        )


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ({"tokenizer_path": "tok.json"}, "Parent checkpoint tokenizer_sha256=1{12}.* != requested"),
        ({"build_relpath": _BUILD_REL, "allow_fixture": True}, "Build manifest tokenizer_sha256=.* != checkpoint 1{12}"),
    ],
)
def test_worker_rejects_a_parent_trained_with_another_tokenizer(
    chain: _Chain, monkeypatch: pytest.MonkeyPatch, source: dict[str, object], error: str
) -> None:
    """A mismatched build fails even when the payload names no tokenizer."""
    ckpt_p = chain.root / "bad_tok.pt"
    ckpt_sha = _save_parent(ckpt_p, chain.parent, {"tokenizer_hash": "1" * 64, "corpus_manifest_hash": "2" * 64})
    with pytest.raises(ValueError, match=error):
        _ = _run_payload(
            {"stage": "sft", "parent_checkpoint": str(ckpt_p), "parent_sha256": ckpt_sha, "enforce_c8_contract": False, **source},
            chain.root,
            monkeypatch,
        )


def test_worker_rejects_a_parent_without_an_eod_token(chain: _Chain, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_p = chain.root / "bad_eod.pt"
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(chain.tok, max_seq_len=64, eod_token_id=None))
    with pytest.raises(ValueError, match="eod_token_id"):
        _ = _run_payload(
            {"stage": "sft", "parent_checkpoint": str(ckpt_p), "parent_sha256": ckpt_sha, "enforce_c8_contract": False},
            chain.root,
            monkeypatch,
        )


def _write_eval_corpus(corpus_dir: Path, tok: Tokenizer) -> tuple[dict[str, list[int]], list[int], list[list[int]]]:
    """Write small v5 eval artifacts beside a tokenizer; return the token streams, byte lengths and long documents."""
    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415

    (corpus_dir / "eval").mkdir(parents=True)
    tok.save(str(corpus_dir / "tokenizer.json"))
    # Two whole 2049-token windows, with a remainder that must be dropped.
    streams = {
        name: [start + i % 9 for i in range(5000)] for name, start in (("dev", 40), ("final", 60))
    }
    for name, stream in streams.items():
        _ = (corpus_dir / "eval" / f"{name}.bin").write_bytes(np.asarray(stream, dtype="<u2").tobytes())
    byte_lengths = [0 if i < len(V5_SPECIAL_TOKENS) else i % 5 + 1 for i in range(tok.get_vocab_size())]
    _ = (corpus_dir / "token_byte_lengths.bin").write_bytes(np.asarray(byte_lengths, dtype="<u2").tobytes())
    docs = [[40 + i, *(((i + j) % 40) + 40 for j in range(2079))] for i in range(100)]
    _ = (corpus_dir / "eval" / "long_docs.json").write_text(
        json.dumps([
            {"doc_id": i, "num_tokens": len(d), "num_utf8_bytes": 3 * len(d), "token_ids": d} for i, d in enumerate(docs)
        ]),
        encoding="utf-8",
    )
    return streams, byte_lengths, docs


def _corpus_panel(
    tok: Tokenizer, tok_path: Path | None, kind: Literal["dev", "locked"], *, max_seq_len: int = 2048
) -> EvalPanel:
    from aro.train import posttrain_worker  # noqa: PLC0415

    panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id=f"corpus_{kind}",
        panel_kind=kind,
        cases_per_domain=1,
        seed=42,
        max_new_tokens=8,
        model_max_seq_len=max_seq_len,
        tokenizer_path=tok_path,
        require_locked_corpus=kind == "locked",
        include_expanded=False,
    )
    return panel


def test_corpus_panels_read_their_own_raw_windows_and_long_documents(tmp_path: Path) -> None:
    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    streams, byte_lengths, docs = _write_eval_corpus(tmp_path, tok)
    tok_path = tmp_path / "tokenizer.json"
    kinds: tuple[tuple[Literal["dev", "locked"], str, list[list[int]]], ...] = (
        ("dev", "dev", docs[:32]), ("locked", "final", docs[32:96])
    )
    for kind, stream, expected_docs in kinds:
        panel = _corpus_panel(tok, tok_path, kind)
        tokens = streams[stream]
        windows = (tuple(tokens[:2049]), tuple(tokens[2049:4098]))
        assert panel.raw_windows == windows
        # The first token of each window is context only, so its bytes are not scored.
        assert panel.raw_window_utf8_bytes == tuple(sum(byte_lengths[t] for t in row[1:]) for row in windows)
        assert panel.long_docs == tuple(tuple(d[:2049]) for d in expected_docs)
        assert panel.long_context_lens == (1024, 2048)
    # An 8K model falls back to 2048-token contexts when the documents are shorter than its window.
    fallback = _corpus_panel(tok, tok_path, "locked", max_seq_len=8192)
    assert fallback.long_docs == tuple(tuple(d[:2049]) for d in docs[32:96])
    assert fallback.long_context_lens == (1024, 2048)


def test_locked_panel_requires_every_corpus_artifact(tmp_path: Path) -> None:
    """Add the artifacts one at a time; each missing or short one stops the locked panel."""
    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    tok_path = tmp_path / "tok.json"
    _ = tok_path.write_text("{}", encoding="utf-8")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    with pytest.raises(ValueError, match="requires tokenizer_path"):
        _ = _corpus_panel(tok, None, "locked")
    with pytest.raises(ValueError, match=r"final\.bin"):
        _ = _corpus_panel(tok, tok_path, "locked")
    _ = (eval_dir / "final.bin").write_bytes(np.arange(64, dtype="<u2").tobytes())
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin"):
        _ = _corpus_panel(tok, tok_path, "locked")
    _ = (tmp_path / "token_byte_lengths.bin").write_bytes(np.full(tok.get_vocab_size(), 3, dtype="<u2").tobytes())
    with pytest.raises(ValueError, match=r"long_docs\.json"):
        _ = _corpus_panel(tok, tok_path, "locked")
    long_docs = eval_dir / "long_docs.json"
    # The first 32 documents belong to the dev panel, so 95 leave the locked panel one short.
    _ = long_docs.write_text(json.dumps([{"token_ids": [1] * 2050} for _ in range(95)]), encoding="utf-8")
    with pytest.raises(ValueError, match=r">=64 disjoint .* got 63"):
        _ = _corpus_panel(tok, tok_path, "locked")

    docs = [[32 + i] * (2049 if i < 32 else 8200) for i in range(96)]
    _ = long_docs.write_text(json.dumps([{"token_ids": d} for d in docs]), encoding="utf-8")
    locked = _corpus_panel(tok, tok_path, "locked", max_seq_len=8192)
    assert locked.long_docs == tuple(tuple(d[:8193]) for d in docs[32:])
    assert locked.long_context_lens == (2048, 4096, 8192)
    dev = _corpus_panel(tok, tok_path, "dev", max_seq_len=8192)
    assert dev.long_docs == tuple(tuple(d) for d in docs[:32])


def test_eval_panel_at_8k_keeps_short_and_long_grounding_budgets() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="ext_8k", panel_kind="dev", cases_per_domain=8, seed=42, max_new_tokens=8, model_max_seq_len=8192
    )
    assert {c.context_budget for c in panel.cases if c.domain == "grounding"} == {256, 4096, 7168}


def _rl_batch(  # noqa: PLR0913
    tok: Tokenizer,
    batch_idx: int,
    *,
    prompts: int = 16,
    max_new_tokens: int = 512,
    max_seq_len: int = 8192,
    exclude: frozenset[str] | None = None,
) -> _RlBatch:
    from aro.train import posttrain_worker  # noqa: PLC0415

    strata: dict[str, str] = {}
    prompt_ids: dict[str, tuple[int, ...]] = {}
    tasks, worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok,
        seed=42,
        batch_idx=batch_idx,
        prompts_per_batch=prompts,
        max_new_tokens=max_new_tokens,
        model_max_seq_len=max_seq_len,
        prompt_ids_out=prompt_ids,
        strata_out=strata,
        excluded_fingerprints=frozenset() if exclude is None else exclude,
    )
    return _RlBatch(tasks, worlds, prompt_ids, [strata[t.task_id] for t in tasks])


class _RlBatch(NamedTuple):
    tasks: list[Task]
    worlds: dict[str, ToolWorldState]
    prompt_ids: dict[str, tuple[int, ...]]
    strata: list[str]


def test_rl_batches_cover_every_domain_and_fit_an_8k_context() -> None:
    """Cover paired and varied evidence, all context lengths and long warehouse chains."""
    from aro.data.chat_format import render_generation_prefix  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    batches = [_rl_batch(tok, i) for i in range(8)]
    for batch in batches:
        assert len(batch.tasks) == 16
        assert {t.domain for t in batch.tasks} == {"math", "code", "grounded", "tools", "chat"}
        assert Counter(batch.strata)["python_tool"] == 4
        for t in batch.tasks:
            prompt = batch.prompt_ids.get(t.task_id) or (0, *render_generation_prefix(tok, t.prompt_turns))
            assert 0 < t.max_new_tokens <= 8192 - len(prompt)
    horizons = {w.max_turns for batch in batches for w in batch.worlds.values()}
    assert horizons == {4, 5, 6, 7, 8}
    grounded = [(t, len(b.prompt_ids[t.task_id])) for b in batches for t in b.tasks if t.domain == "grounded"]
    assert {str(t.private_key["variant"]) for t, _ in grounded} == {"normal", "swapped", "reordered", "missing"}
    assert Counter(int(t.group_id.split("_")[3]) for t, _ in grounded) == {256: 12, 4096: 6, 7168: 6}
    assert min(n for _, n in grounded) < 1024
    assert max(n for _, n in grounded) > 4096


def test_rl_pilot_includes_broad_code_and_full_warehouse_routes_at_2k() -> None:
    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    batches = [_rl_batch(tok, i, max_seq_len=2048) for i in range(8)]
    code = [b.tasks[0] for b in batches]
    assert len({str(t.private_key["category"]) for t in code}) == 8
    assert all(t.private_key["require_python_block"] and "one ```python``` block" in t.prompt_turns[0].content for t in code)
    worlds = [w for b in batches for w in b.worlds.values()]
    assert Counter(b.strata[9] for b in batches) == {"warehouse": 5, "warehouse_resume": 1, "warehouse_next": 2}
    assert {w.max_turns for w in worlds if not w.transitions_done} == {4, 5, 6, 7}
    assert {(w.max_turns, w.quote_style) for w in worlds} == {
        (n, style) for n in (4, 5, 6, 7) for style in ("concise", "guided")
    }
    for world in worlds:
        prompt = world.to_task().prompt_turns[-1].content
        assert "Quote only" in prompt
        assert f"{world.quantity} units of {world.sku}" in prompt
        assert str(world.budget_limit) in prompt
        assert ("tariff before" in prompt) == (world.max_turns >= 6)
        assert ("carrier after" in prompt) == (world.max_turns >= 7)


@pytest.mark.parametrize(("idx", "prefix_calls"), [(1, 4), (2, 2), (3, 3)])
def test_rl_warehouse_history_is_unscored_and_controls_the_next_call(
    monkeypatch: pytest.MonkeyPatch, idx: int, prefix_calls: int
) -> None:
    from aro.data.posttrain_tasks import make_tool_world_reference_conversation  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_rollouts import collect  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    batch = _rl_batch(tok, idx, max_seq_len=4096)
    task = batch.tasks[9]
    world = batch.worlds[task.task_id]
    reference = make_tool_world_reference_conversation(replace(world, transitions_done=(), used_call_ids=frozenset()))
    assert task.prompt_turns == reference.turns[:2 + 2 * prefix_calls]
    assert len(world.transitions_done) == prefix_calls
    assert world.used_call_ids == {f"c{i}" for i in range(prefix_calls)}
    prompt = batch.prompt_ids[task.task_id]
    actions = _winning_warehouse_turns(tok, world)[prefix_calls:]
    next_only = batch.strata[9] == "warehouse_next"
    if next_only:
        actions = actions[:1]
    sampler = _ScriptedSampler({prompt: actions})
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    model = _tiny_double_model(seed=42).eval()
    model.cfg = replace(model.cfg, max_seq_len=4096)

    def grade(t: Task, turn: tuple[int, ...], state: ToolWorldState | None) -> tuple[float, str | None]:
        return posttrain_worker.score_task_ids(t, turn, state, byte_table=bt, sandbox_backend=SubprocessSandboxBackend())

    (traj,) = collect(
        StaticInferenceSession(model), [task], group_size=1, policy_version=0, tok=tok, byte_table=bt,
        verifier=grade, tool_worlds=batch.worlds,
    ).trajectories
    assert (traj.reward, traj.failure_reason) == (1.0, None)
    assert sampler.unused_turns == 0
    assert traj.full_ids[:len(prompt)] == prompt
    assert not any(traj.action_mask[:len(prompt)])
    assert sum(traj.action_mask) == sum(map(len, actions))
    assert grade(task, _winning_warehouse_turns(tok, world)[-1], world)[0] == pytest.approx(0.0)
    if next_only:
        _, name, args = world.required_call_sequence()[prefix_calls]
        assert grade(task, _encode_call(tok, "c0", name, dict(args)), world) == (0.0, "reused_call_id")
        assert grade(task, _encode_call(tok, "new", name, {"warehouse": world.primary_warehouse}), world) == (
            0.0, "call_mismatch",
        )
        assert grade(task, actions[0][:-1], world) == (0.0, "bad_stop:max_tokens")
        with pytest.raises(ValueError, match="unfinished warehouse"):
            _ = grade(task, actions[0], None)
    else:
        assert grade(task, actions[0], world) == (0.0, "expected_final_answer")


@pytest.mark.parametrize("exclude_slot", [4, 8])
def test_rl_grounding_exclusions_replace_both_variants_even_across_batches(exclude_slot: int) -> None:
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    original = _rl_batch(tok, 0).tasks
    excluded = frozenset({task_prompt_fingerprint(original[exclude_slot])})
    replaced = _rl_batch(tok, 0, exclude=excluded)
    small = [_rl_batch(tok, i, prompts=4, exclude=excluded) for i in range(4)]
    assert [t for b in small for t in b.tasks] == replaced.tasks
    assert [s for b in small for s in b.strata] == replaced.strata
    assert [i for i, (a, b) in enumerate(zip(original, replaced.tasks, strict=True)) if a != b] == [4, 8]
    assert replaced.tasks[4].group_id == replaced.tasks[8].group_id


def test_rl_grounding_requires_the_right_price_record_and_adjustment() -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    for i in range(8):
        batch = _rl_batch(tok, i)
        full, missing = batch.tasks[4], batch.tasks[8]
        assert full.group_id == missing.group_id
        assert full.task_id != missing.task_id
        lines = full.prompt_turns[-1].content.splitlines()
        other = missing.prompt_turns[-1].content.splitlines()
        assert 'Reply with JSON: {"answer": <int or "INSUFFICIENT_EVIDENCE">' in lines[-1]
        changes = [(a, b) for a, b in zip(lines, other, strict=True) if a != b]
        assert len(changes) == 1
        assert all("Current unit cost" in line for line in changes[0])
        units = re.search(r"authorized (\d+) units", full.prompt_turns[-1].content)
        price = re.search(r"is (\d+) credits", changes[0][0])
        assert units
        assert price
        expected = int(units[1]) * int(price[1])
        if fee := re.search(r"one-time fee of (\d+)", lines[-1]):
            expected += int(fee[1])
        if budget := re.search(r"the (\d+) credit budget", lines[-1]):
            expected = int(budget[1]) - expected
        assert full.private_key["answer"] == expected
        assert missing.private_key["answer"] == "INSUFFICIENT_EVIDENCE"
        for source in (full, missing):
            assert source.reference_conversation is not None
            answer = _encode_turn(tok, source.reference_conversation.turns[-1].content)
            for target in (full, missing):
                reward, _ = posttrain_worker.score_task_ids(
                    target, answer, None, byte_table=bt, sandbox_backend=SubprocessSandboxBackend()
                )
                assert reward == pytest.approx(float(source is target))


def test_rl_batch_replaces_a_prompt_that_the_release_excludes() -> None:
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])

    def fingerprints(exclude: frozenset[str]) -> list[str]:
        return [task_prompt_fingerprint(t) for t in _rl_batch(tok, 0, prompts=4, max_seq_len=2048, exclude=exclude).tasks]

    original = fingerprints(frozenset())
    replaced = fingerprints(frozenset({original[0]}))
    assert replaced[0] != original[0]
    assert replaced[1:] == original[1:]


def test_score_task_ids_verifies_chat_and_python_tool_answers() -> None:
    from aro.data.chat_format import encode_literal  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    tasks = _rl_batch(tok, 0).tasks
    chat = next(t for t in tasks if t.domain == "chat")
    python = next(t for t in tasks if t.private_key.get("tool_kind") == "python_repl")
    assert chat.reference_conversation is not None
    for task, turn, expected in (
        (chat, (*encode_literal(tok, chat.reference_conversation.turns[-1].content), IM_END_ID), (1.0, None)),
        (chat, _encode_turn(tok, "wrong"), (0.0, "wrong_sentence_count")),
        (python, _encode_turn(tok, f"\\boxed{{{python.private_key['expected_answer']}}}"), (1.0, None)),
        (python, _encode_turn(tok, "\\boxed{-999999}"), (0.0, "wrong_answer")),
        (python, _encode_call(tok, "c1", "run_python", {"code": "print(1)"}), (0.0, "unfinished_python_tool_call")),
    ):
        assert posttrain_worker.score_task_ids(
            task, turn, None, byte_table=bt, sandbox_backend=SubprocessSandboxBackend()
        ) == expected


def test_rl_chat_reward_checks_owner_and_zone_in_the_generated_answer() -> None:
    """Changing who owns the subject must change credit, even when all words survive."""
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    chat = _rl_batch(tok, 1, max_new_tokens=1024, max_seq_len=2048).tasks[1]
    assert chat.task_id == "comp_chat_train_5200017"
    assert [t.role for t in chat.prompt_turns] == ["user", "assistant", "user"]
    assert "Liam Cho" not in chat.prompt_turns[1].content
    assert "- Owner: Liam Cho\n- Zone: metro" in chat.prompt_turns[-1].content
    assert chat.reference_conversation
    assert chat.reference_conversation.turns[:-1] == chat.prompt_turns
    answer = chat.reference_conversation.turns[-1].content
    assert "Owner is Liam Cho" in answer
    assert "Zone is metro" in answer
    paraphrase = answer.replace("Owner is Liam Cho", "Liam Cho is the owner").replace("Zone is metro", "Zone: metro")
    swapped = answer.replace("Owner is Liam Cho", "Owner is metro").replace("Zone is metro", "Zone is Liam Cho")
    for text, expected in (
        (answer, 1.0),
        (chat.prompt_turns[1].content, 0.0),
        (paraphrase, 1.0),
        (swapped, 0.0),
        (answer.replace("Owner is Liam Cho", "Owner is metro, according to Liam Cho"), 0.0),
        (answer.replace("Zone is metro", "Zone is north, formerly metro"), 0.0),
    ):
        reward, _ = posttrain_worker.score_task_ids(
            chat, _encode_turn(tok, text), None, byte_table=bt, sandbox_backend=SubprocessSandboxBackend()
        )
        assert reward == expected


def test_rl_python_tool_tasks_cover_all_eight_families_equally() -> None:
    tok = train_tiny_tokenizer(["system user assistant tool run_python Project Aurora DOC-01 SKU-100"], vocab_size=256)
    families = Counter(
        str(t.private_key["family"])
        for i in range(8)
        for t in _rl_batch(tok, i, max_new_tokens=256, max_seq_len=2048).tasks
        if t.private_key.get("tool_kind") == "python_repl"
    )
    assert len(families) == 8
    assert set(families.values()) == {4}


def test_developer_schedule_and_worker_rewards() -> None:
    """Score the real prefixes, including the old code and a patch that only fixes the visible example."""
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    counts = Counter[str]()
    groups: set[str] = set()

    def grade(task: Task, turn: tuple[int, ...]) -> float:
        return posttrain_worker.score_task_ids(task, turn, None, byte_table=bt, sandbox_backend=SubprocessSandboxBackend())[0]

    for batch_idx in range(8):
        batch = _rl_batch(tok, batch_idx, max_seq_len=2048)
        assert batch.strata.count("math_word") == 2
        for slot in (11, 15):
            task = batch.tasks[slot]
            counts.update([batch.strata[slot]])
            assert task.task_id not in batch.worlds
            assert task.group_id not in groups
            groups.add(task.group_id)
            assert task.reference_conversation is not None
            ref = _encode_turn(tok, task.reference_conversation.turns[-1].content)
            assert len(ref) <= task.max_new_tokens
            assert grade(task, ref) == 1
            assert grade(task, ref[:-1]) == 0
            assert grade(task, _encode_call(tok, "a", "run_python", {"code": "pass"})) == 0
            assert grade(task, _encode_turn(tok, task.prompt_turns[-2].content)) == 0
            if task.domain == "code":
                key = task.private_key
                visible = cast("list[dict[str, object]]", key["cases"])[0]
                patch = f"```python\ndef {key['function_name']}(x):\n    return {visible['expected']!r}\n```"
                assert grade(task, _encode_turn(tok, patch)) == 0
    assert counts == {
        "developer_repair": 4, "review_reproduce": 4, "review_revision": 3, "review_checks": 3, "review_timing": 2,
    }


def test_copying_the_example_position_has_no_advantage_in_any_review_family() -> None:
    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    layouts: dict[str, Counter[tuple[int, int]]] = {}
    for batch_idx in range(32):
        batch = _rl_batch(tok, batch_idx, max_seq_len=2048)
        for slot in (11, 15):
            task = batch.tasks[slot]
            if task.domain == "code":
                continue
            assert task.reference_conversation is not None
            turns = task.reference_conversation.turns
            demo = turns[2].content.splitlines()[-3:-1].index(turns[3].content)
            target = turns[-2].content.splitlines()[-3:-1].index(turns[-1].content)
            family = str(task.private_key["family"])
            layouts.setdefault(family, Counter())[(demo, target)] += 1
    assert len(layouts) == 9
    for counts in layouts.values():
        assert len(counts) == 4
        assert len(set(counts.values())) == 1


@pytest.mark.parametrize("slot", [11, 15])
def test_developer_history_never_contributes_actions(monkeypatch: pytest.MonkeyPatch, slot: int) -> None:
    from aro.data.chat_format import EOD_ID, render_generation_prefix  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_rollouts import collect  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    bt = token_id_byte_table(tok)
    batch = _rl_batch(tok, 0, max_seq_len=2048)
    task = batch.tasks[slot]
    assert task.reference_conversation is not None
    prompt = (EOD_ID, *render_generation_prefix(tok, task.prompt_turns))
    actions = [_encode_turn(tok, t.content) for t in (task.reference_conversation.turns[-1], task.prompt_turns[-2])]
    sampler = _ScriptedSampler({prompt: actions})
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    model = _tiny_double_model(seed=42).eval()
    model.cfg = replace(model.cfg, max_seq_len=2048)

    def grade(t: Task, turn: tuple[int, ...], state: ToolWorldState | None) -> tuple[float, str | None]:
        return posttrain_worker.score_task_ids(t, turn, state, byte_table=bt, sandbox_backend=SubprocessSandboxBackend())

    trajectories = collect(
        StaticInferenceSession(model), [task], group_size=2, policy_version=0, tok=tok, byte_table=bt, verifier=grade,
    ).trajectories
    assert sampler.unused_turns == 0
    assert [tr.reward for tr in trajectories] == [1.0, 0.0]
    for tr, action in zip(trajectories, actions, strict=True):
        assert tr.full_ids == (*prompt, *action)
        assert tr.action_mask == (False,) * len(prompt) + (True,) * len(action)


def test_maintenance_exclusions_cover_individual_user_turns_including_demos() -> None:
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    original = _rl_batch(tok, 0).tasks
    for slot in (11, 15):
        task = original[slot]
        for turn in task.prompt_turns:
            if turn.role != "user":
                continue
            excluded = frozenset({normalize_fingerprint(turn.content)})
            replaced = _rl_batch(tok, 0, exclude=excluded).tasks
            assert replaced[slot].task_id != task.task_id
            assert turn not in replaced[slot].prompt_turns
            assert [t.task_id for i, t in enumerate(original) if i != slot] == [
                t.task_id for i, t in enumerate(replaced) if i != slot
            ]


def test_rl_batch_caps_every_task_at_the_requested_budget() -> None:
    tok = train_tiny_tokenizer(["system user assistant tool run_python Project Aurora DOC-01 SKU-100"], vocab_size=256)
    assert {t.max_new_tokens for t in _rl_batch(tok, 0, max_new_tokens=8, max_seq_len=2048).tasks} == {8}


@pytest.fixture
def eval_setup(tmp_path: Path) -> dict[str, object]:
    """Return an eval payload for a 64-token model beside a corpus tokenizer and small public benchmark caches."""
    from aro.data.benchmark_registry import stable_json_sha256  # noqa: PLC0415

    tok = train_tiny_tokenizer([_CORPUS_TEXT])
    _ = _write_eval_corpus(tmp_path / "v5_corpus", tok)
    tok_path = tmp_path / "v5_corpus" / "tokenizer.json"
    pub_cache = tmp_path / "pub_cache"
    pub_cache.mkdir()
    caches: dict[str, list[dict[str, object]]] = {
        "lambada_openai": [{"prompt": "user assistant", "target": " tool"}],
        "piqa": [{"prompt": "user", "choices": [" assistant", " tool"], "answer": 0}],
        "boolq": [{"prompt": "Passage: user\nQuestion: tool?\nAnswer:", "choices": [" no", " yes"], "answer": 1}],
        "wikitext103": [{"text": "system user assistant tool " * 40}],
    }
    for name, items in caches.items():
        _ = (pub_cache / f"{name}.json").write_text(
            json.dumps({"task": name, "sha256": stable_json_sha256(items), "items": items}), encoding="utf-8"
        )
    seed_all(42)
    ckpt_p = tmp_path / "eval_base.pt"
    ckpt_sha = _save_parent(
        ckpt_p,
        _tiny_model(tok, max_seq_len=64),
        {"tokenizer_hash": sha256_file(tok_path), "corpus_manifest_hash": "a" * 64},
    )
    return {
        "stage": "eval",
        "eval_stage": "sft",
        "eval_panel": "dev",
        "eval_cases_per_domain": 1,
        "eval_max_new_tokens": 4,
        "parent_checkpoint": str(ckpt_p),
        "parent_sha256": ckpt_sha,
        "tokenizer_path": str(tok_path),
        "public_eval_cache_dir": str(pub_cache),
        "public_eval_max_examples": 1,
        "sandbox_backend": "subprocess",
        "enforce_c8_contract": False,
        "bootstrap_resamples": 100,
        "attempt_relpath": "att_eval",
    }


def test_two_rank_eval_merges_into_the_single_rank_report(
    eval_setup: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    spec = {**eval_setup, "eval_cases_per_domain": 2}
    spec_p, out_p = tmp_path / "eval_spec.json", tmp_path / "eval_out.json"
    _ = spec_p.write_text(json.dumps({**spec, "attempt_relpath": "att_eval_2r"}), encoding="utf-8")
    env = {
        **os.environ,
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(_free_port()),
        "WORLD_SIZE": "2",
        "LOCAL_WORLD_SIZE": "2",
        # Run the same source tree as this process, whatever the environment has installed.
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    procs = [
        subprocess.Popen(  # noqa: S603
            [
                sys.executable, "-m", "aro.train.posttrain_worker", "--spec", str(spec_p), "--data-root", str(tmp_path),
                "--output-root", str(tmp_path), "--result-out", str(out_p), "--device-type", "cpu",
            ],
            env={**env, "RANK": str(r), "LOCAL_RANK": str(r)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for r in range(2)
    ]
    for p in procs:
        _, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
    merged = cast("dict[str, object]", json.loads(out_p.read_text(encoding="utf-8")))
    _, single = _run_payload({**spec, "attempt_relpath": "att_eval_1r"}, tmp_path, monkeypatch)
    single = cast("dict[str, object]", json.loads(json.dumps(single)))
    merged_report = cast("dict[str, object]", merged["report"])
    assert merged_report == single["report"]
    assert merged["public_eval_details"] == single["public_eval_details"]

    panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        train_tiny_tokenizer([_CORPUS_TEXT]),
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=2,
        seed=42,
        max_new_tokens=4,
        model_max_seq_len=64,
        tokenizer_path=Path(str(spec["tokenizer_path"])),
    )
    assert [c["case_id"] for c in cast("list[dict[str, object]]", merged_report["cases"])] == [
        c.case_id for c in panel.cases
    ]
    details = cast("dict[str, object]", merged["public_eval_details"])
    assert set(cast("list[str]", details["scored_tasks"])) == {"lambada_openai", "piqa", "boolq", "wikitext103"}
    assert float(str(details["wikitext103_bpb"])) > 0.0
    assert merged_report["public_macro"] is not None


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"baseline_checkpoint": "other_corpus.pt"}, "Eval baseline corpus_manifest_hash=b{12}"),
        ({"expected_corpus_manifest_hash": "c" * 64}, "Parent checkpoint corpus_manifest_hash=a{12}.* c{12}"),
    ],
)
def test_eval_rejects_a_checkpoint_from_another_corpus(
    eval_setup: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    error: str,
) -> None:
    tok_path = Path(str(eval_setup["tokenizer_path"]))
    other_sha = _save_parent(
        tmp_path / "other_corpus.pt",
        _tiny_model(train_tiny_tokenizer([_CORPUS_TEXT]), max_seq_len=64),
        {"tokenizer_hash": sha256_file(tok_path), "corpus_manifest_hash": "b" * 64},
    )
    with pytest.raises(ValueError, match=error):
        _ = _run_payload({**eval_setup, "baseline_sha256": other_sha, **overrides}, tmp_path, monkeypatch)


def test_eval_enforces_the_corpus_manifest_beside_the_tokenizer(
    eval_setup: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    _ = Path(str(eval_setup["tokenizer_path"])).with_name("manifest.json").write_text(
        json.dumps({"manifest_root_sha256": "9" * 64, "schema": "sota_v5"}), encoding="utf-8"
    )
    monkeypatch.setattr(posttrain_worker, "validate_v5_c8_parent_contract", _c8_lineage_only_validator())
    with pytest.raises(ValueError, match="999999999999"):
        _ = _run_payload({**eval_setup, "enforce_c8_contract": True}, tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("cache", "error"),
    [
        ("absent", "public eval cache directory"),
        ("incomplete", "missing required cached public benchmark"),
        ("tampered", "Corrupt or unverified"),
    ],
)
def test_locked_eval_requires_complete_verified_public_caches(
    eval_setup: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: str, error: str
) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415

    cache_dir = tmp_path / "no_cache" if cache == "absent" else Path(str(eval_setup["public_eval_cache_dir"]))
    if cache == "tampered":
        for name in posttrain_worker.POSTTRAIN_PUBLIC_EVAL_TASKS:
            _ = (cache_dir / f"{name}.json").write_text(
                json.dumps({"task": name, "sha256": "0" * 64, "items": [{"prompt": "x", "target": " y"}]}), encoding="utf-8"
            )
    ckpt_p = tmp_path / "eval_2k.pt"
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(train_tiny_tokenizer([_CORPUS_TEXT])))
    with pytest.raises(ValueError, match=error):
        _ = _run_payload(
            {
                **eval_setup,
                "eval_panel": "locked",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "public_eval_cache_dir": str(cache_dir),
            },
            tmp_path,
            monkeypatch,
        )


def test_eval_after_the_deadline_scores_no_public_task(
    eval_setup: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, out = _run_payload(
        {
            **eval_setup,
            "baseline_checkpoint": eval_setup["parent_checkpoint"],
            "baseline_sha256": eval_setup["parent_sha256"],
            "stop_deadline_unix": 1.0,
        },
        tmp_path,
        monkeypatch,
    )
    assert out["stopped_early_reason"] == "wall_clock_deadline_reached"
    assert cast("dict[str, object]", out["public_eval_details"])["scored_tasks"] == []


@pytest.mark.parametrize(("kind", "n_cases"), [("dev", 32), ("locked", 128)])
def test_code_broad_panel_has_no_duplicate_prompts_or_groups(kind: Literal["dev", "locked"], n_cases: int) -> None:
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id=f"bc_{kind}", panel_kind=kind, cases_per_domain=n_cases, seed=42, max_new_tokens=16
    )
    cases = [c for c in panel.cases if c.domain == "code_broad"]
    assert len(cases) == n_cases
    assert len({c.group_id for c in cases}) == n_cases
    assert len({task_prompt_fingerprint(tasks[c.case_id]) for c in cases}) == n_cases


@dataclass(frozen=True)
class _SmallRelease:
    """A non-fixture release of 64-token SFT and preference rows, with a matching parent, below `root`."""

    root: Path
    monkeypatch: pytest.MonkeyPatch
    parent: AROLanguageModel
    probe_sha: str

    @property
    def build_dir(self) -> Path:
        return self.root / "pt_nonfix"

    @property
    def parent_path(self) -> Path:
        return self.root / "base.pt"

    def receipt(self, attempt: str) -> Path:
        return self.root / "receipts" / f"{attempt}.json"

    def run(self, stage: str, attempt: str, **overrides: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "sft_probe_sha256": self.probe_sha,
            "stage": stage,
            "attempt_relpath": attempt,
            "parent_checkpoint": str(self.parent_path),
            "parent_sha256": sha256_file(self.parent_path),
            "build_relpath": str(self.build_dir),
            "tokenizer_path": str(self.root / "tok.json"),
            "batch_positions": 64,
            "total_steps": 1,
            "peak_lr": 1e-4,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        }
        if stage == "calibrate":
            payload |= {
                "sft_fp8": "off",
                "calibrate_steps": 1,
                "calibrate_timed_iters": 1,
                "calibration_receipt_relpath": str(self.receipt(attempt).relative_to(self.root)),
            }
        _, result = _run_payload({**payload, **overrides}, self.root, self.monkeypatch)
        return result


@pytest.fixture
def small_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _SmallRelease:
    from aro.data.chat_format import ChatConversation, ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_data import PostTrainBuildRecipe, PostTrainRow  # noqa: PLC0415
    from aro.data.posttrain_sources import build_validated_preference_pair  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_probes import ProbePanel  # noqa: PLC0415

    tok = train_tiny_tokenizer(["system user assistant def solve(x): return x + 1 Compute value explain step by step carefully ok"])
    tok.save(str(tmp_path / "tok.json"))
    tok_sha = sha256_file(tmp_path / "tok.json")
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "upstream",
            ChatConversation((ChatTurn("user", f"Question {i}"), ChatTurn("assistant", f"Answer {i} ok ok"))),
        )
        for i in range(16)
    ]
    pairs: list[PreferencePair] = []
    for i in range(8):
        pair = build_validated_preference_pair(
            (ChatTurn("user", f"Pref prompt {i}"),),
            ChatTurn("assistant", f"Good {i} ok"),
            ChatTurn("assistant", f"Bad {i} ok"),
            source="upstream",
            tok=tok,
        )
        assert pair is not None
        pairs.append(pair)
    _ = build_release(
        rows,
        PostTrainBuildRecipe("pt_nonfix", buckets=(64,), batch_positions=64, min_utilization=0.3),
        tok,
        tmp_path / "pt_nonfix",
        pairs=pairs,
        pref_slot_len=64,
        tokenizer_sha256=tok_sha,
        is_fixture=False,
    )
    seed_all(42)
    parent = _tiny_model(tok, max_seq_len=64)
    _ = _save_parent(tmp_path / "base.pt", parent, {"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64})
    panel = ProbePanel(tok_sha, "dev", "bytes", 0, (7, 8, 9, 7, 8), (1, 1, 2, 1, 1), (7, 9))

    def fixture_panel(_raw: Path, _lengths: Path, _tokenizer: str) -> ProbePanel:
        return panel

    monkeypatch.setattr(posttrain_worker, "load_probe_panel", fixture_panel)
    return _SmallRelease(tmp_path, monkeypatch, parent, panel.digest())


def test_sft_probe_identity_is_mandatory(small_release: _SmallRelease) -> None:
    with pytest.raises(ValueError, match="diagnostic panel differs"):
        _ = small_release.run("sft", "wrong_panel", sft_probe_sha256="e" * 64)
    assert not (small_release.root / "wrong_panel" / "latest_boundary.json").exists()


def test_sft_stage_fails_when_it_scores_fewer_tokens_than_requested(small_release: _SmallRelease) -> None:
    scored = int(str(small_release.run("sft", "att_met", sft_scored_tokens=1)["scored_tokens"]))
    assert small_release.run("sft", "att_exact", sft_scored_tokens=scored)["scored_tokens"] == scored
    with pytest.raises(ValueError, match=f"SFT undertrained scored-token target: realized={scored} < requested={scored + 1}"):
        _ = small_release.run("sft", "att_under", sft_scored_tokens=scored + 1)


def test_every_saved_sft_boundary_has_a_sidecar_that_the_volume_probe_reads(small_release: _SmallRelease) -> None:
    from tools.modal_posttrain import LocalVolumeProbe  # noqa: PLC0415

    res = small_release.run("sft", "att_sft", total_steps=2, save_every=1)
    assert res["steps_completed"] == 2
    attempt = small_release.root / "att_sft"
    probe = LocalVolumeProbe(small_release.root)
    for step in (1, 2):
        resume, infer = attempt / f"resume_step_{step:06d}.pt", attempt / f"checkpoint_step_{step:06d}.pt"
        sidecar = cast("dict[str, object]", json.loads(resume.with_suffix(".meta.json").read_text(encoding="utf-8")))
        assert sidecar["resume_sha256"] == sha256_file(resume)
        assert (sidecar["infer_checkpoint"], sidecar["infer_sha256"]) == (infer.name, sha256_file(infer))
        assert cast("dict[str, object]", sidecar["snapshot"])["step"] == step
        # The inference digest exists only in the sidecar, so the probe must have read it from there.
        meta = probe.read_checkpoint_meta(str(resume))
        assert meta is not None
        assert (meta["resume_sha256"], meta["infer_sha256"]) == (sha256_file(resume), sha256_file(infer))
    # The last sidecar and the pointer to the latest boundary both describe the stage result.
    assert res["last_boundary_path"] == str(resume)
    assert (res["checkpoint"], res["checkpoint_sha256"]) == (str(infer), sha256_file(infer))
    assert cast("dict[str, object]", sidecar["snapshot"])["scored_tokens"] == res["scored_tokens"]
    latest = cast("dict[str, object]", json.loads((attempt / "latest_boundary.json").read_text(encoding="utf-8")))
    assert (latest["resume_sha256"], latest["infer_sha256"]) == (sha256_file(resume), sha256_file(infer))


def test_sft_calibration_runs_only_the_sft_probe_and_records_its_workload(small_release: _SmallRelease) -> None:
    res = small_release.run(
        "calibrate", "att_cal", calibrate_for="sft", gpu="H200", lineage_sha256="c" * 64, total_steps=2, sft_scored_tokens=999_999
    )
    receipt = cast("dict[str, object]", json.loads(small_release.receipt("att_cal").read_text(encoding="utf-8")))
    assert receipt.items() <= res.items()
    expected = {
        "probes_executed": ["sft"],
        "parent_sha256": sha256_file(small_release.parent_path),
        "build_id": "pt_nonfix",
        "world_size": 1,
        "batch_positions": 64,
        "sft_fp8": "off",
        "max_seq_len": 64,
        "lineage_sha256": "c" * 64,
        "gpu": "H200",
    }
    assert {key: receipt[key] for key in expected} == expected
    assert float(str(receipt["short_sft_pos_per_s"])) > 0.0
    assert receipt.keys().isdisjoint({"eval_tok_per_s", "rl_action_tok_per_s", "pref_pos_per_s"})


@pytest.mark.parametrize(("batch_positions", "timed_iters"), [(64, 2), (128, 4)])
def test_sft_calibration_times_optimizer_steps_with_accumulation(
    small_release: _SmallRelease, batch_positions: int, timed_iters: int
) -> None:
    """Rows of 64 tokens make 128 positions take two microbatches per step, so four iterations are two steps."""
    res = small_release.run(
        "calibrate", "att_cal", calibrate_for="sft", batch_positions=batch_positions, calibrate_timed_iters=timed_iters
    )
    assert res["steps_completed"] == 2
    assert res["consumed_tokens"] == 2 * batch_positions


def test_preference_calibration_runs_only_the_preference_probe(small_release: _SmallRelease) -> None:
    res = small_release.run("calibrate", "att_cal", calibrate_for="pref", pref_mode="simpo")
    assert res["probes_executed"] == ["pref"]
    assert res["build_id"] == "pt_nonfix"
    assert (res["world_size"], res["batch_positions"]) == (1, 64)
    assert float(str(res["pref_pos_per_s"])) > 0.0
    assert res.keys().isdisjoint({"short_sft_pos_per_s", "eval_tok_per_s"})
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = small_release.run("calibrate", "att_none", calibrate_for="pref", pref_mode="simpo", pref_pairs=0)


def test_calibration_that_overflows_or_times_out_publishes_no_receipt(small_release: _SmallRelease) -> None:
    late = small_release.run("calibrate", "att_late", stop_deadline_unix=1.0)
    assert late["truncated_by_deadline"] is True
    assert late["stopped_early_reason"] == "wall_clock_deadline_reached"
    assert not small_release.receipt("att_late").exists()

    with torch.no_grad():
        _ = small_release.parent.token_emb.mul_(1e20)
    overflow_p = small_release.root / "ovf_base.pt"
    overflow_sha = _save_parent(overflow_p, small_release.parent)
    failed = small_release.run(
        "calibrate", "att_nan", calibrate_for="sft", parent_checkpoint=str(overflow_p), parent_sha256=overflow_sha
    )
    assert failed["stopped_early_reason"] == "calibration_sft_probe_failed"
    assert failed["calibration_failed"] is True
    assert float(str(failed["final_loss"])) == pytest.approx(0.0)
    assert not small_release.receipt("att_nan").exists()


def test_eval_rejects_a_panel_that_the_release_did_not_exclude(small_release: _SmallRelease) -> None:
    """Training data is only known to avoid the seed and panel size that the release froze."""
    import hashlib  # noqa: PLC0415

    excl_fps = ["fp_a", "fp_b"]
    excl_sha = hashlib.sha256("\n".join(sorted(excl_fps)).encode("utf-8")).hexdigest()
    _ = (small_release.build_dir / "eval_exclusions.json").write_text(
        json.dumps({"seed": 42, "cases_per_domain": 128, "fingerprints": excl_fps}), encoding="utf-8"
    )
    man_json = cast("dict[str, object]", json.loads((small_release.build_dir / "manifest.json").read_text(encoding="utf-8")))
    man_json["exclusion_sha256"] = excl_sha
    man_json["exclusion_cases_per_domain"] = 128
    _ = (small_release.build_dir / "manifest.json").write_text(json.dumps(man_json), encoding="utf-8")
    comp_json = cast("dict[str, object]", json.loads((small_release.build_dir / "COMPLETE.json").read_text(encoding="utf-8")))
    comp_json["manifest_sha256"] = sha256_file(small_release.build_dir / "manifest.json")
    _ = (small_release.build_dir / "COMPLETE.json").write_text(json.dumps(comp_json), encoding="utf-8")
    with pytest.raises(ValueError, match=r"eval_exclusions\.json seed 42 != requested eval seed 43"):
        _ = small_release.run("eval", "att_seed43", seed=43, eval_cases_per_domain=1, eval_max_new_tokens=4)
    with pytest.raises(
        ValueError, match=r"eval_exclusions\.json froze 128 cases_per_domain < requested eval cases_per_domain=160"
    ):
        _ = small_release.run("eval", "att_cases160", seed=42, eval_cases_per_domain=160, eval_max_new_tokens=4)


@pytest.fixture
def pilot_payload(tmp_path: Path) -> dict[str, object]:
    tok = train_tiny_tokenizer([_BASIC_TEXT])
    tok.save(str(tmp_path / "tok.json"))
    ckpt_p = tmp_path / "base.pt"
    seed_all(42)
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(tok))
    return {
        "stage": "rl_pilot",
        "parent_checkpoint": str(ckpt_p),
        "parent_sha256": ckpt_sha,
        "tokenizer_path": str(tmp_path / "tok.json"),
        "attempt_relpath": "att_rl_pilot",
        "num_rollout_batches": 1,
        "prompts_per_batch": 2,
        "group_size": 2,
        "max_new_tokens": 1024,
        "sandbox_backend": "subprocess",
        "enforce_c8_contract": False,
    }


@pytest.mark.parametrize(("min_mixed_frac", "gate_passed"), [(0.5, True), (0.51, False)])
def test_rl_pilot_reports_each_stratum_and_gates_on_mixed_groups(
    pilot_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, min_mixed_frac: float, gate_passed: bool
) -> None:
    """Both code samples succeed and one of two chat samples does, so half of the groups are mixed."""
    from aro.data.chat_format import render_generation_prefix  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    batch = _rl_batch(tok, 0, prompts=2, max_new_tokens=1024, max_seq_len=2048)
    assert batch.strata == ["code_broad", "chat_broad"]
    code, chat = batch.tasks
    assert chat.reference_conversation is not None
    golden = _encode_turn(tok, f"```python\n{code.private_key['golden_solution']}\n```")
    good, bad = _encode_turn(tok, chat.reference_conversation.turns[-1].content), _encode_turn(tok, "wrong")
    prompts = [batch.prompt_ids.get(t.task_id) or (0, *render_generation_prefix(tok, t.prompt_turns)) for t in batch.tasks]
    sampler = _ScriptedSampler({prompts[0]: [golden, golden], prompts[1]: [good, bad]})
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    checkpoint = Path(str(pilot_payload["parent_checkpoint"]))
    before = checkpoint.read_bytes()
    ok, res = _run_payload({**pilot_payload, "min_mixed_frac": min_mixed_frac}, tmp_path, monkeypatch)
    assert ok is True
    assert sampler.unused_turns == 0
    assert (res["batches_completed"], res["total_groups"], res["total_mixed"]) == (1, 2, 1)
    assert res["mixed_group_frac"] == pytest.approx(0.5)
    assert (res["total_mixed_outcomes"], res["mixed_outcome_frac"]) == (1, 0.5)
    assert res["gate_passed"] is gate_passed
    shared = {"groups": 1, "all_zero": 0, "rollouts": 2, "truncation_rate": 0.0, "invalid_stop_rate": 0.0}
    assert res["strata"] == {
        "code_broad": {
            "successes": 2, "mixed_outcomes": 0,
            **shared, "mixed": 0, "mixed_rate": 0.0, "all_one": 1, "success_rate": 1.0,
            "mean_output_tokens": float(len(golden)), "top_failure_reasons": {},
        },
        "chat_broad": {
            "successes": 1, "mixed_outcomes": 1,
            **shared, "mixed": 1, "mixed_rate": 1.0, "all_one": 0, "success_rate": 0.5,
            "mean_output_tokens": (len(good) + len(bad)) / 2, "top_failure_reasons": {"wrong_sentence_count": 1},
        },
    }
    disk = cast("dict[str, object]", json.loads((tmp_path / "att_rl_pilot/rl_pilot_report.json").read_text(encoding="utf-8")))
    assert disk.items() <= res.items()
    _check_pilot_samples(tmp_path / "att_rl_pilot/rl_pilot_samples.json", res["samples_sha256"], prompts[1], bad)
    # A pilot measures the frozen policy, so it trains nothing.
    assert res["checkpoint_sha256"] == pilot_payload["parent_sha256"]
    assert checkpoint.read_bytes() == before
    assert list((tmp_path / "att_rl_pilot").glob("*.pt")) == []


def _check_pilot_samples(path: Path, digest: object, prompt: tuple[int, ...], last_answer: tuple[int, ...]) -> None:
    assert digest == sha256_file(path)
    samples = cast("list[dict[str, object]]", json.loads(path.read_text(encoding="utf-8")))
    assert [r["reward"] for r in samples] == [1.0, 1.0, 1.0, 0.0]
    assert samples[-1]["full_ids"] == [*prompt, *last_answer]
    assert samples[-1]["action_mask"] == [False] * len(prompt) + [True] * len(last_answer)


def test_rl_pilot_counts_invalid_controls_before_a_normal_stop(
    pilot_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aro.data.chat_format import render_generation_prefix  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    chat = _rl_batch(tok, 0, prompts=2, max_new_tokens=1024, max_seq_len=2048).tasks[1]
    assert chat.reference_conversation
    prompt = (0, *render_generation_prefix(tok, chat.prompt_turns))
    good = _encode_turn(tok, chat.reference_conversation.turns[-1].content)
    sampler = _ScriptedSampler({prompt: [good, (TOOL_CALL_CLOSE_ID, IM_END_ID)]})
    monkeypatch.setattr(StaticInferenceSession, "sample_actions", sampler)
    _, report = _run_payload(pilot_payload, tmp_path, monkeypatch)
    chat_results = cast("dict[str, dict[str, object]]", report["strata"])["chat_broad"]
    assert sampler.unused_turns == 0
    assert chat_results["top_failure_reasons"] == {"bad_stop:invalid_control": 1}
    assert chat_results["successes"] == 1
    assert chat_results["invalid_stop_rate"] == pytest.approx(0.5)
    assert chat_results["truncation_rate"] == pytest.approx(0.0)


def test_rl_pilot_bonus_variation_alone_does_not_pass(
    pilot_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_rollouts import RolloutBatch, RolloutTrajectory  # noqa: PLC0415

    draws = tuple(
        RolloutTrajectory(group, "math", "math_arithmetic", (1, 2), (False, True), (0.0,), reward, "im_end", None)
        for group in range(2) for reward in (0.95, 1.0)
    )

    def collect(*_args: object, **_kwargs: object) -> tuple[RolloutBatch, int]:
        return RolloutBatch(0, draws), 1

    monkeypatch.setattr(posttrain_worker, "_collect_rl_batch", collect)
    _, report = _run_payload(pilot_payload, tmp_path, monkeypatch)
    assert (report["total_mixed"], report["total_mixed_outcomes"]) == (2, 0)
    assert report["gate_passed"] is False
    draws = draws[:-1]
    with pytest.raises(ValueError, match="incomplete or inconsistent"):
        _ = _run_payload(pilot_payload, tmp_path, monkeypatch)


def test_rl_pilot_samples_the_real_policy(
    pilot_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, res = _run_payload({**pilot_payload, "max_new_tokens": 8}, tmp_path, monkeypatch)
    strata = cast("dict[str, dict[str, object]]", res["strata"])
    assert {name: (s["groups"], s["rollouts"]) for name, s in strata.items()} == {"code_broad": (1, 2), "chat_broad": (1, 2)}
    assert all(1.0 <= float(str(s["mean_output_tokens"])) <= 8.0 for s in strata.values())


def test_rl_pilot_after_the_deadline_fails_its_gate(
    pilot_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, res = _run_payload({**pilot_payload, "stop_deadline_unix": 1.0, "min_mixed_frac": 0.0}, tmp_path, monkeypatch)
    assert res["stopped_early_reason"] == "wall_clock_deadline_reached"
    assert res["gate_passed"] is False


def test_eval_domain_diagnostics_summary(  # noqa: PLR0912, PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public `stage='eval'` populates accurate math-level, grounding-variant, tool-chain, and KV diagnostics."""
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    ckpt_p = tmp_path / "base.pt"
    seed_all(42)
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(tok, max_seq_len=4096))

    # Build the exact dev panel (3 cases/domain + 8 grounding cases covering all 4 variants) to script deterministic outputs.
    panel, task_map, world_map, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=3,
        seed=42,
        max_new_tokens=1024,
        grounded_cases=8,
        model_max_seq_len=4096,
    )

    def _enc(text: str) -> tuple[int, ...]:
        return _encode_turn(tok, text)

    script: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    chat_answers: dict[str, str] = {}
    tools_seen = 0
    code_broad_seen = 0
    chat_broad_passed_set = False

    for c in panel.cases:
        task = task_map.get(c.case_id)
        if c.domain == "math" and task is not None:
            if c.case_id.startswith("math_l1_"):
                script[c.prompt_ids] = [_enc(f"\\boxed{{{task.private_key['expected_answer']}}}")]
            else:
                script[c.prompt_ids] = [_enc("\\boxed{-999999}")]
        elif c.domain == "grounding" and task is not None:
            var = str(task.private_key["variant"])
            if var == "missing":
                script[c.prompt_ids] = [_enc(json.dumps({"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}))]
            elif var == "normal":
                script[c.prompt_ids] = [_enc(
                    json.dumps({"answer": task.private_key["answer"], "evidence_ids": task.private_key["evidence_ids"]})
                )]
            elif var == "swapped":
                script[c.prompt_ids] = [_enc(
                    json.dumps({"answer": "WRONG_ANS", "evidence_ids": task.private_key["evidence_ids"]})
                )]
            else:
                script[c.prompt_ids] = [_enc(
                    json.dumps({"answer": task.private_key["answer"], "evidence_ids": ["DOC-999"]})
                )]
        elif c.domain == "tools":
            w = world_map[c.case_id]
            win = _winning_warehouse_turns(tok, w)
            script[c.prompt_ids] = [
                win,
                [*win[:-1], _enc(json.dumps({"total_cost": -1, "within_budget": False, "warehouse": "WRONG"}))],
                [_enc('{"total_cost":0,"within_budget":false,"warehouse":"x"}')],
            ][tools_seen]
            tools_seen += 1
        elif c.domain == "chat_broad" and task is not None:
            assert task.reference_conversation is not None
            gold = task.reference_conversation.turns[-1].content
            if not chat_broad_passed_set:
                answer = gold
                chat_broad_passed_set = True
            else:
                # Negating the actual owner retains every fact token and violates its binding.
                answer = gold.replace(": ", ": Not ", 1)
                assert answer != gold
            chat_answers[c.case_id] = answer
            script[c.prompt_ids] = [_enc(answer)]
        elif c.domain == "code_broad" and task is not None:
            if code_broad_seen == 0:
                script[c.prompt_ids] = [_enc(f"```python\n{task.private_key['golden_solution']}\n```")]
            elif code_broad_seen == 1:
                script[c.prompt_ids] = [_enc(f"```python\n{task.private_key['wrong_mutation']}\n```")]
            code_broad_seen += 1

    sampler = _ScriptedSampler(script)
    with monkeypatch.context() as mp:
        mp.setattr(StaticInferenceSession, "sample_actions", sampler)
        _, ev_out = _run_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 3,
                "eval_grounded_cases": 8,
                "eval_max_new_tokens": 1024,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "tokenizer_path": str(tok_path),
                "bootstrap_resamples": 100,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_diag_summary",
                "enforce_c8_contract": False,
            },
            tmp_path,
            monkeypatch,
        )

    assert sampler.unused_turns == 0
    diag = cast("dict[str, object]", ev_out["domain_diagnostics"])
    rep_cases = cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
    for dom in ("math", "grounding", "tools", "chat_broad", "code_broad", "python_tool"):
        dom_cases = [c for c in rep_cases if c["domain"] == dom]
        dom_d = cast("dict[str, object]", diag[dom])
        assert dom_d["total"] == len(dom_cases)
        assert dom_d["passed"] == sum(1 for c in dom_cases if bool(c["passed"]))

    math_d = cast("dict[str, object]", diag["math"])
    assert math_d["passed"] == 1
    assert math_d["total"] == 3
    assert math_d["all_levels_nonzero"] is False
    by_lvl = cast("dict[str, dict[str, object]]", math_d["by_level"])
    assert by_lvl["math_l1"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert by_lvl["math_l2"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert by_lvl["math_l3"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert math_d["failure_reasons"] == {"wrong_answer": 2}

    gr_d = cast("dict[str, object]", diag["grounding"])
    assert gr_d["passed"] == 6
    assert gr_d["total"] == 8
    assert gr_d["missing"] == {"passed": 2, "total": 2, "pass_rate": 1.0}
    assert gr_d["answerable"] == {"passed": 4, "total": 6, "pass_rate": pytest.approx(2.0 / 3.0)}
    assert gr_d["answerable_failure_reasons"] == {"wrong_evidence_set": 1, "wrong_grounded_answer": 1}
    by_var = cast("dict[str, dict[str, object]]", gr_d["by_variant"])
    assert by_var["normal"]["pass_rate"] == pytest.approx(1.0)
    assert by_var["swapped"]["pass_rate"] == pytest.approx(0.0)
    assert by_var["missing"]["pass_rate"] == pytest.approx(1.0)
    assert by_var["reordered"]["pass_rate"] == pytest.approx(0.0)

    tools_d = cast("dict[str, object]", diag["tools"])
    assert tools_d["passed"] == 1
    assert tools_d["chain_passed"] == 2
    assert tools_d["chain_pass_rate"] == pytest.approx(2.0 / 3.0)
    assert tools_d["json_mismatch_count"] == 1
    assert tools_d["failure_reasons"] == {
        "final_json_mismatch": 1,
        "transition_sequence_mismatch:[]": 1,
    }

    cb_d = cast("dict[str, object]", diag["chat_broad"])
    assert cb_d["passed"] == 1
    assert cb_d["failure_reasons"] == {"content_or_order": 2}
    cells = cast("dict[str, dict[str, object]]", ev_out["capabilities"])
    assert set(cells) == {c.domain for c in panel.cases}
    assert cells["chat_broad"]["family_mean"] == pytest.approx(1 / 3)
    ground_groups = cast("dict[str, dict[str, int]]", cells["grounding"]["families"])
    assert sum(cell["pairs"] for cell in ground_groups.values()) == 4
    # Both incomplete ledgers and their complete siblings passed. The two other pairs split.
    assert sum(cell["both_passed"] for cell in ground_groups.values()) == 2
    assert cells["grounding"]["neither_passed"] == 0
    assert cells["grounding"]["one_passed"] == 2
    assert cells["preference"]["pairs"] == 1
    assert cells["preference"]["groups"] == 2
    raw_report = cast("dict[str, object]", ev_out["report"])
    for key in ("passed", "valid_stop"):
        bad_report = {**raw_report, "cases": [{**rep_cases[0], key: "false"}, *rep_cases[1:]]}
        with pytest.raises(TypeError, match=key):
            _ = posttrain_worker._stage_eval_report_from_dict(bad_report)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(TypeError, match="truncated_by_deadline"):
        _ = posttrain_worker._stage_eval_report_from_dict(  # pyright: ignore[reportPrivateUsage]
            {**raw_report, "truncated_by_deadline": 0}
        )
    assert str(ev_out["verifier_version"]).startswith("capabilities_v2")

    code_b_d = cast("dict[str, object]", diag["code_broad"])
    assert code_b_d["passed"] == 1
    failures = cast("dict[str, int]", code_b_d["failure_reasons"])
    assert failures["bad_stop:invalid_control"] == 1
    assert sum(n for why, n in failures.items() if why.startswith("case_mismatch:")) == 1
    assert sum(failures.values()) == 2

    chat_tx_path = Path(str(ev_out["chat_transcripts_path"]))
    chat_tx = _read_jsonl(chat_tx_path)
    expected_chat_cases = [c for c in rep_cases if c["domain"] in {"chat", "chat_broad"}]
    assert [r["case_id"] for r in chat_tx] == [c["case_id"] for c in expected_chat_cases]
    assert [r["passed"] for r in chat_tx] == [c["passed"] for c in expected_chat_cases]
    assert [r["failure_reason"] for r in chat_tx] == [c["failure_reason"] for c in expected_chat_cases]
    prompt_ids = {c.case_id: c.prompt_ids for c in panel.cases}
    for r in chat_tx:
        case_id = str(r["case_id"])
        # Cases that the script leaves out answer with an immediate stop.
        (turn,) = script.get(prompt_ids[case_id], [(IM_END_ID,)])
        assert r["content"] == chat_answers.get(case_id, "")
        assert r["prompt"] == tok.decode(list(prompt_ids[case_id]), skip_special_tokens=False)
        assert r["raw_output"] == tok.decode(list(turn), skip_special_tokens=False)
    assert set(chat_answers) <= {str(r["case_id"]) for r in chat_tx}


def test_eval_stage_reference_report_path_and_generous_default_budget(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public `stage='eval'` wires `reference_report_path`/`reference_checkpoint` and uses a generous default budget."""
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer([_BASIC_TEXT])
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    seed_all(42)
    ckpt_p = tmp_path / "parent.pt"
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(tok))

    # 1. Real unmocked inference omitting `eval_max_new_tokens` uses a generous default budget (> 32 tokens).
    _, out_default = _run_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_default_budget",
            "enforce_c8_contract": False,
        },
        tmp_path,
        monkeypatch,
    )
    default_cases = cast("list[dict[str, object]]", cast("dict[str, object]", out_default["report"])["cases"])
    assert max(int(str(c["output_tokens"])) for c in default_cases) > 32

    # 1b. Omitting reference on SFT comparative eval rejects promotion with `reference_primary_delta=None`.
    _, out1 = _run_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_no_ref",
            "enforce_c8_contract": False,
        },
        tmp_path,
        monkeypatch,
    )
    promo1 = cast("dict[str, object]", out1["promotion"])
    assert out1["promoted"] is False
    assert promo1["promote"] is False
    assert promo1["reference_primary_delta"] is None
    assert "sft promotion requires reference_report for comparison" in cast("list[str]", promo1["reasons"])

    # 2. Passing `reference_checkpoint` reuses verified cache, persists `reference_report.json`, and populates delta.
    _, out_ref_ckpt = _run_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "reference_checkpoint": str(ckpt_p),
            "reference_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_ref_ckpt",
            "enforce_c8_contract": False,
        },
        tmp_path,
        monkeypatch,
    )
    assert out_ref_ckpt["baseline_cache_hit"] is True
    assert out_ref_ckpt["reference_cache_hit"] is True
    assert Path(str(out_ref_ckpt["reference_report_path"])).is_file()
    promo_rc = cast("dict[str, object]", out_ref_ckpt["promotion"])
    assert out_ref_ckpt["promoted"] is False
    ref_delta_rc = cast("dict[str, object]", promo_rc["reference_primary_delta"])
    assert float(str(ref_delta_rc["delta"])) == pytest.approx(0.0)

    # 3. Passing `reference_report_path` compares against that frozen reference report and populates `reference_primary_delta`.
    ref_payload: dict[str, object] = {
        "stage": "eval",
        "eval_stage": "sft",
        "eval_panel": "dev",
        "eval_cases_per_domain": 1,
        "eval_max_new_tokens": 4,
        "parent_checkpoint": str(ckpt_p),
        "parent_sha256": ckpt_sha,
        "baseline_checkpoint": str(ckpt_p),
        "baseline_sha256": ckpt_sha,
        "reference_report_path": str(out1["baseline_report_path"]),
        "tokenizer_path": str(tok_path),
        "bootstrap_resamples": 100,
        "sandbox_backend": "subprocess",
        "attempt_relpath": "att_ref_compare",
        "enforce_c8_contract": False,
        "reference_sha256": ckpt_sha,
    }

    def run_with_report(**overrides: object) -> dict[str, object]:
        _, result = _run_payload(
            {**ref_payload, **overrides}, tmp_path, monkeypatch
        )
        return result

    out2 = run_with_report()
    promo2 = cast("dict[str, object]", out2["promotion"])
    assert out2["promoted"] is False
    ref_delta2 = cast("dict[str, object]", promo2["reference_primary_delta"])
    assert float(str(ref_delta2["delta"])) == pytest.approx(0.0)

    # A matching wrapper cannot vouch for a different checkpoint in the scored report.
    wrapped = tmp_path / "wrapped.json"
    _ = wrapped.write_text(json.dumps(out1), encoding="utf-8")
    _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_wrapped")
    # The delta follows the frozen reference: a policy that solves the math case leaves the candidate behind.
    panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="aro_eval_dev_42", panel_kind="dev", cases_per_domain=1, seed=42, max_new_tokens=32
    )
    (math_case,) = (c for c in panel.cases if c.domain == "math")
    answer = str(tasks[math_case.case_id].private_key["expected_answer"])
    with monkeypatch.context() as mp:
        mp.setattr(
            StaticInferenceSession,
            "sample_actions",
            _ScriptedSampler({math_case.prompt_ids: [_encode_turn(tok, f"\\boxed{{{answer}}}")]}),
        )
        solved = run_with_report(eval_max_new_tokens=32, reference_report_path=None, attempt_relpath="att_solved_math")
    _ = wrapped.write_text(json.dumps(solved), encoding="utf-8")
    behind = run_with_report(
        eval_max_new_tokens=32, reference_report_path=str(wrapped), attempt_relpath="att_better_ref"
    )
    behind_delta = cast("dict[str, object]", cast("dict[str, object]", behind["promotion"])["reference_primary_delta"])
    # One of the three equally weighted SFT core cells differs.
    assert float(str(behind_delta["delta"])) == pytest.approx(-1 / 3)
    _ = wrapped.write_text(json.dumps(out1), encoding="utf-8")
    with pytest.raises(ValueError, match="reference_sha256"):
        _ = run_with_report(reference_sha256=None, attempt_relpath="att_unpinned")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _ = run_with_report(reference_sha256="b" * 64, attempt_relpath="att_wrong_sha")
    with pytest.raises(ValueError, match="same frozen panel"):
        _ = run_with_report(eval_max_new_tokens=5, attempt_relpath="att_wrong_budget")
    inner = cast("dict[str, object]", out1["report"])
    partial = {**inner, "cases": cast("list[object]", inner["cases"])[:-1]}
    _ = wrapped.write_text(json.dumps({**out1, "report": partial}), encoding="utf-8")
    with pytest.raises(ValueError, match="roster mismatch"):
        _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_missing_case")
    _ = wrapped.write_text(
        json.dumps({**out1, "report": {**inner, "checkpoint_sha256": "b" * 64}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_wrong_nested_sha")
    with pytest.raises(ValueError, match="Missing required reference_report_path"):
        _ = run_with_report(reference_report_path="does_not_exist.json", attempt_relpath="att_ref_missing")


@pytest.mark.parametrize("failure", ["reused_call_id", "unverified_python_result"])
def test_python_tool_failure_diagnostics_surface_exact_step_error(  # noqa: PLR0914
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """`python_tool` eval surfaces exact `step_python_tool_turn` errors in `failure_reason` and `domain_diagnostics`."""
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = train_tiny_tokenizer(['{"id":"c0","name":"run_python","arguments":{"code":"print(1)"}}', r"\boxed{1}"], vocab_size=320)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    ckpt_p = tmp_path / "base.pt"
    seed_all(42)
    ckpt_sha = _save_parent(ckpt_p, _tiny_model(tok))

    # Identify exact `python_tool` prompt prefix for the 1-case dev panel so scripted turns hit only `python_tool`.
    panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=512,
        model_max_seq_len=2048,
    )
    python_case = next(c for c in panel.cases if c.domain == "python_tool")

    if failure == "reused_call_id":
        scripted_turns = [_encode_call(tok, "c0", "run_python", {"code": f"print({n})"}) for n in (1, 2)]
    else:
        answer = tasks[python_case.case_id].private_key["expected_answer"]
        final = _encode_turn(tok, rf"\boxed{{{answer}}}")
        scripted_turns = [_encode_call(tok, "c0", "run_python", {"code": "raise ValueError()"}), final]
    expected_reason = f"invalid_intermediate_tool_call:{failure}"
    sampler = _ScriptedSampler({python_case.prompt_ids: scripted_turns})
    with monkeypatch.context() as mp:
        mp.setattr(StaticInferenceSession, "sample_actions", sampler)
        _, ev_out = _run_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 1,
                "eval_max_new_tokens": 512,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "tokenizer_path": str(tok_path),
                "bootstrap_resamples": 100,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_py_diag_reused_id",
                "enforce_c8_contract": False,
            },
            tmp_path,
            monkeypatch,
        )
    assert sampler.unused_turns == 0
    rep_cases = cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
    py_case = next(c for c in rep_cases if c["domain"] == "python_tool")
    assert py_case["passed"] is False
    assert py_case["failure_reason"] == expected_reason
    py_diag = cast("dict[str, object]", cast("dict[str, object]", ev_out["domain_diagnostics"])["python_tool"])
    assert py_diag["failure_reasons"] == {expected_reason: 1}


def test_sft_rejects_retired_compile_policy(tmp_path: Path) -> None:
    from aro.train import posttrain_worker as worker  # noqa: PLC0415

    model = _tiny_model(train_tiny_tokenizer([_CORPUS_TEXT]))
    with (
        pytest.raises(ValueError, match="execution policy"),
        worker._posttrain_compile_scope(  # pyright: ignore[reportPrivateUsage]
            model, stage="sft", bucket_lens=[2048], dev=torch.device("cpu"),
            payload={"sft_fp8": "off", "sft_execution": "reference-ieee-fp32-strict-no-fusion-mb2048-gap2-adamw-v3"},
            output_root=tmp_path, is_primary=True,
        ),
    ):
        pytest.fail("entered obsolete SFT runtime")
