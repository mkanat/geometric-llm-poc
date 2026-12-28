"""Ephemeral in-memory replay on one H100. No writes to either mounted volume."""

import json
import os
import time
from pathlib import Path
import modal
import torch
from aro.data.posttrain_data import read_batch
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.kernels import get_triton_launch_counts, reset_triton_launch_counts
from aro.train import modal_train as mt
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext
from aro.train.posttrain_calibration import UpdateParity
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_losses import masked_nll
from aro.train.posttrain_observability import DomainLoss, UpdateSample
from aro.train.posttrain_runner import build_posttrain_optimizer, step_update
from aro.train.posttrain_state import resume_boundary
from aro.train.posttrain_worker import _posttrain_compile_scope
from aro.train.public_eval import load_strict_fp32_master

app = modal.App("aro-v10-replay01")
runs = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, version=2, create_if_missing=False)
img = mt.build_modal_image()
root = Path("/runs")
plan_sha = "e67663ebc104678e535272cc2b3fbc71e1969ed6fc5f907c719337e1b8865813"
limit = 230


@app.function(
    image=img,
    env={"CUBLAS_WORKSPACE_CONFIG":":4096:8", "OMP_NUM_THREADS":"4", "TORCHINDUCTOR_COMPILE_THREADS":"4"},
    gpu="H100!",
    cpu=4,
    memory=32768,
    timeout=limit,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/runs": runs.with_mount_options(read_only=True)},
)
def probe():
    t0 = time.perf_counter()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(mode=True)
    path = root / "posttrain/aro717-cd2-v10-hopper/plan.json"
    assert sha256_file(path) == plan_sha
    plan = json.loads(path.read_bytes())
    src = plan["continuation"]
    folder = root / "posttrain/aro717-cd2-v10/attempts" / src["attempt"]
    path = folder / f"resume_step_{src['step']:06d}.pt"
    data = root / plan["build_relpath"]
    assert sha256_file(data / "manifest.json") == plan["exposure"]["manifest_sha256"]
    model, _ = load_strict_fp32_master(
        root / plan["parent_checkpoint"], plan["parent_sha256"], dev
    )
    params = list(model.parameters())
    names = list(dict(model.named_parameters()))
    group = DistributedContext()
    reducer = CoalescedGradAllReducer(params, dev)
    results = []

    def stamp(tag, **values):
        rec = dict(tag=tag, elapsed=time.perf_counter() - t0, **values)
        results.append(rec)
        print(json.dumps(rec), flush=True)

    with _posttrain_compile_scope(
        model,
        stage="sft",
        bucket_lens=[2048],
        dev=dev,
        payload={"sft_fp8": "off", "sft_execution": sft_execution_policy("off")},
        output_root=Path("/tmp"),
        is_primary=False,
    ):
        opt = build_posttrain_optimizer(
            model, lr=plan["peak_lr"], weight_decay=plan["weight_decay"]
        )
        snap = resume_boundary(
            path,
            model,
            opt,
            dev=dev,
            expected_stage="sft",
            expected_pointer_sha256=src["pointer_sha256"],
            expected_lineage_sha256=src["lineage_sha256"],
            expected_parent_sha256=plan["parent_sha256"],
            expected_input_sha256=plan["exposure"]["manifest_sha256"],
            rank=0,
        )
        assert (
            snap.step == snap.data_cursor == src["step"]
            and snap.scored_tokens == src["scored_tokens"]
        )
        stamp(
            "loaded",
            step=snap.step,
            tokens=snap.scored_tokens,
            execution=plan["execution"],
        )

        def batch(step, rank):
            return read_batch(
                data,
                step,
                rank,
                world_size=4,
                bucket_len=2048,
                local_batch=8,
                allow_wrap=False,
            )

        def apply(mbs, monitored=False):
            lp = []
            attr = DomainLoss()

            def terms(b):
                s = model.forward_action_log_probs(
                    b.x.to(dev), b.y.to(dev), b.mask.to(dev), chunk_size=2048
                )
                lp.append(s.detach())
                if monitored:
                    attr.add(s, torch.zeros(s.shape, dtype=torch.long))
                return masked_nll(s)

            reset_triton_launch_counts()
            torch.cuda.synchronize()
            start = time.perf_counter()
            res = step_update(
                model,
                opt,
                reducer,
                group,
                mbs,
                terms,
                grad_clip=1.0,
                params=params,
                sample=UpdateSample(model) if monitored else None,
            )
            torch.cuda.synchronize()
            assert res.stepped
            wall = time.perf_counter() - start
            return torch.cat(lp), dict(
                sec=wall,
                rate=16384 * len(mbs) / wall,
                norm=res.grad_norm,
                loss=res.loss,
                count=res.global_count,
                allocated=torch.cuda.max_memory_allocated(),
                launches=get_triton_launch_counts(),
            )

        parity = UpdateParity(params, opt, resume_step=snap.step)
        mb = batch(snap.step, 0)
        prior = []
        init = None
        for idx in range(5):
            lp, meta = apply([mb], idx == 3)
            if idx == 0:
                init = lp.clone()
            if prior:
                diff = torch.stack(
                    [(x - p.grad).norm() for x, p in zip(prior, params, strict=True)]
                )
                ref = torch.stack([x.norm() for x in prior])
                top = diff.topk(5).indices.tolist()
                meta.update(
                    grad_rel=float(diff.norm() / ref.norm()),
                    gap=float((lp - init).abs().max()),
                    top=[(names[i], float(diff[i]), float(ref[i])) for i in top],
                    changed=int((diff != 0).sum()),
                )
            prior = [p.grad.detach().clone() for p in params]
            stamp(f"repeat{idx}", **meta)
            parity._reset()
        del prior
        # Reproduce the four complete batches sequentially. No simulated all-reduce time.
        for step in range(snap.step, snap.step + 4):
            mbs = [batch(step, r) for r in range(4)]
            lp, meta = apply(mbs)
            assert meta["count"] == sum(plan["exposure"]["update_domain_tokens"][step])
            stamp(f"full{step + 1}", **meta)
        stamp("done")
    return results


@app.local_entrypoint()
def main():
    os.umask(0o077)
    out = Path(__file__).resolve().parent
    if (out / "replay01-request.json").exists():
        raise RuntimeError("already dispatched")
    atomic_write_json(
        out / "replay01-request.json",
        {
            "app": app.app_id,
            "utc": time.time(),
            "limit": limit,
            "plan": plan_sha,
            "source": sha256_file(Path(__file__)),
        },
    )
    result = probe.remote()
    atomic_write_json(
        out / "replay01-result.json",
        {"app": app.app_id, "utc": time.time(), "rows": result},
    )
    print([(x["tag"], x.get("grad_rel"), x.get("rate")) for x in result])
