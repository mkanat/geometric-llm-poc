"""Hopper training and isolated reference diagnostics for post-training."""

from __future__ import annotations

import importlib
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

import torch

from aro.kernels import (
    aro_runtime_mode,
    fast_hopper_enabled,
    fast_hopper_mode,
    flash_alg_attn_mode,
    geom_block_fusion_mode,
    get_flash_alg_attn,
    get_geom_block_fusion,
    hopper_fp8_mode,
    hopper_fp8_safe_enabled,
)
from aro.nn_utils import highest_precision_scope
from aro.train.posttrain_config import (
    CUDA_LONG_MICROBATCH_TOKENS,
    CUDA_MICROBATCH_TOKENS,
    sft_execution_policy,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from contextlib import AbstractContextManager

    from aro.models.aro_lm import AROLanguageModel


def microbatch_budget(row_len: int) -> int:
    """Use the v5 local batch budget for both calibration and production."""
    return CUDA_MICROBATCH_TOKENS if row_len <= 2048 else CUDA_LONG_MICROBATCH_TOKENS


def microbatch_rows(row_len: int, local_rows: int, dev: torch.device) -> int:
    """Keep short CUDA batches intact. CPU fixtures use one row to bound memory."""
    if dev.type != "cuda":
        return 1
    return max(1, min(local_rows, microbatch_budget(row_len) // row_len))


@contextmanager
def training_numerics(dev: torch.device, *, fp8: bool) -> Generator[None]:
    """Use selective BF16, fused Hopper kernels and FP32 masters even when scalar FP8 is off."""
    if dev.type != "cuda":
        yield
        return
    with highest_precision_scope(), fast_hopper_mode(), hopper_fp8_mode("safe" if fp8 else "off"):
        yield


def check_sft_execution(model: AROLanguageModel, execution: str) -> None:
    """Reject a stale training path even when a custom launcher skips the worker."""
    if model.token_emb.device.type != "cuda":
        return
    expected = sft_execution_policy("safe" if hopper_fp8_safe_enabled() else "off")
    fused = fast_hopper_enabled() and get_flash_alg_attn() and get_geom_block_fusion()
    if (
        execution != expected or not fused or not model.compiled_backbone_active
        or os.environ.get("TORCHINDUCTOR_NUMERICS") != "default" or os.environ.get("TRITON_DEFAULT_FP_FUSION") != "1"
    ):
        raise ValueError("CUDA SFT requires the compiled fast Hopper path")
    if (
        torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32 or model.cfg.readout_gap_version != 2
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("CUDA SFT requires FP32 master weights, readout v2, and TF32 and autocast disabled")


@contextmanager
def evaluation_numerics(dev: torch.device) -> Generator[None]:
    """Keep reference telemetry and evaluation independent of the enclosing training path."""
    if dev.type != "cuda":
        yield
        return
    env = {"TORCHINDUCTOR_NUMERICS": "strict", "TRITON_DEFAULT_FP_FUSION": "0"}
    saved = {key: os.environ.get(key) for key in env}
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        os.environ.update(env)
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
            torch.use_deterministic_algorithms(mode=True)
        config = importlib.import_module("torch._inductor.config")
        patch = cast("Callable[[dict[str, object]], AbstractContextManager[object]]", config.patch)
        with (
            highest_precision_scope(),
            aro_runtime_mode("reference"),
            hopper_fp8_mode("off"),
            flash_alg_attn_mode(enabled=False),
            geom_block_fusion_mode(enabled=False),
            patch({"numerics": "strict", "triton.enable_fp_fusion": False}),
        ):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        for key, old in saved.items():
            if old is None:
                _ = os.environ.pop(key, None)
            else:
                os.environ[key] = old
