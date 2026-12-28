"""Packed query-gradient kernel reproducer. Small integers make the expected answers exact."""

from pathlib import Path
import json, os, time
import modal
import torch
from aro import _triton_ops as tr
from aro.train import modal_train as mt
from aro.data.scaling_corpus import atomic_write_json, sha256_file

app = modal.App("aro-v10-dq03")
limit = 65


@app.function(
    image=mt.build_modal_image(),
    gpu="H100!",
    cpu=4,
    memory=16384,
    timeout=limit,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    env={
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "TORCHINDUCTOR_NUMERICS": "default",
    },
)
def measure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(1234)
    B, H, L, D = 4, 6, 2048, 128
    i = torch.arange(L, device="cuda")
    first = (
        torch.where(
            (i[None, :] + torch.arange(B, device="cuda")[:, None] * 7) % 257 == 0,
            i[None, :],
            0,
        )
        .cummax(1)
        .values.contiguous()
    )

    def small(shape):
        return torch.randint(-2, 3, shape, dtype=torch.int32, device="cuda").bfloat16()

    x = small((B, H, L, D))
    y = small(x.shape)
    a = small((B, H, L, L))
    a.masked_fill_((i > i[:, None]) | (i < first[:, None, :, None]), 0)
    z = torch.ones((B, H, L), device="cuda")
    ref = 2 * (
        a.float().sum(3, keepdim=True) * x.float()
        - torch.bmm(a.flatten(0, 1), y.flatten(0, 1), out_dtype=torch.float32).view_as(
            x
        )
    )
    v = []
    for bn, stages, nwarp in [
        (128, 3, 4),
        (128, 1, 4),
        (128, 2, 4),
        (64, 3, 4),
        (64, 1, 4),
        (128, 3, 8),
    ]:

        def run():
            out = x.new_empty(x.shape, dtype=torch.float32)
            tr._hopper_apply_kernel[(L // 64, D // bn, B * H)](
                a,
                x,
                y,
                z,
                out,
                first,
                H,
                L,
                D,
                False,
                True,
                False,
                False,
                False,
                bn,
                num_warps=nwarp,
                num_stages=stages,
                enable_fp_fusion=True,
            )
            return out

        s = run()
        tests = []
        for _ in range(12):
            t = run()
            tests.append(
                [
                    int((t != s).sum()),
                    int((t != ref).sum()),
                    float((t - ref).abs().max()),
                ]
            )
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            run()
        stop.record()
        stop.synchronize()
        ms = start.elapsed_time(stop) / 50
        row = dict(bn=bn, stages=stages, warps=nwarp, timing_ms=ms, examples=tests)
        print(json.dumps(row), flush=True)
        v.append(row)
    return v


@app.local_entrypoint()
def main():
    os.umask(0o077)
    out = Path(__file__).resolve().parent
    assert not (out / "replay03-request.json").exists()
    atomic_write_json(
        out / "replay03-request.json",
        {
            "app": app.app_id,
            "utc": time.time(),
            "source": sha256_file(Path(__file__)),
            "limit": limit,
        },
    )
    res = measure.remote()
    atomic_write_json(out / "replay03-result.json", {"rows": res})
