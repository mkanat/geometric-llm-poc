"""Ephemeral in-memory replay on one H100. No writes to either mounted volume."""

import json
import os
import time
from pathlib import Path
import modal
import torch
from aro.data.posttrain_data import read_batch
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.kernels import get_triton_launch_counts
from aro.train import modal_train as mt
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_runner import build_posttrain_optimizer
from aro.train.posttrain_state import resume_boundary
from aro.train.posttrain_worker import _posttrain_compile_scope
from aro.train.public_eval import load_strict_fp32_master

app = modal.App("aro-v10-replay02")
runs = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, version=2, create_if_missing=False)
img = mt.build_modal_image()
root = Path("/runs")
plan_sha = "e67663ebc104678e535272cc2b3fbc71e1969ed6fc5f907c719337e1b8865813"
limit = 175


@app.function(
    image=img,
    env={
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "4",
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
    },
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
    DistributedContext()
    CoalescedGradAllReducer(params, dev)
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

        from aro import kernels
        from collections import Counter
        from torch.utils._pytree import tree_leaves

        mb = batch(snap.step, 0)

        def scores():
            return model.forward_action_log_probs(
                mb.x.to(dev), mb.y.to(dev), mb.mask.to(dev), chunk_size=2048
            )

        def backward(s, keep=False):
            opt.zero_grad(set_to_none=True)
            (-s.sum()).backward(retain_graph=keep)
            torch.cuda.synchronize()

        backward(scores())
        stamp("compiled", launches=get_triton_launch_counts(), nparams=len(names))

        def tensors(x):
            return [v for v in tree_leaves(x) if isinstance(v, torch.Tensor)]

        def changes(xs, ys):
            return [
                (i, float((x - y).float().norm()), float(x.float().norm()))
                for i, (x, y) in enumerate(zip(xs, ys, strict=True))
                if not torch.equal(x, y)
            ]

        previous = {}
        counters = Counter()
        discrepancies = []

        def wrap(name, original):
            def traced(*a, **kw):
                res = original(*a, **kw)
                idx = counters[name]
                counters[name] += 1
                if idx < 1:
                    a1 = tensors((a, kw))
                    b1 = tensors(res)
                    if name not in previous:
                        previous[name] = (
                            [t.clone() for t in a1],
                            [t.clone() for t in b1],
                        )
                    else:
                        x, y = previous[name]
                        discrepancies.append([name, changes(x, a1), changes(y, b1)])
                    for _ in range(3):
                        double = original(*a, **kw)
                        delta = changes(b1, tensors(double))
                        if delta:
                            stamp("nonrepeatable", kernel=name, deltas=delta)
                            break
                return res

            return traced

        for name in tuple(dir(kernels)):
            if name.startswith("launch_") and (
                name.endswith("_bwd")
                or name.endswith("swiglu_packed")
                or name.endswith("segment_scan")
            ):
                setattr(kernels, name, wrap(name, getattr(kernels, name)))
        out = scores()
        backward(out)
        prior = [p.grad.clone() for p in params]
        stamp("first", calls=dict(counters))
        counters.clear()
        backward(scores())
        stamp("comparison", data=discrepancies)

        def summarize(tag, prior):
            norms = torch.stack(
                [(x - p.grad).norm() for x, p in zip(prior, params, strict=True)]
            ).tolist()
            ref = torch.stack([x.norm() for x in prior]).tolist()
            stamp(
                tag,
                changed=sum(x != 0 for x in norms),
                last=[
                    (n, v, w)
                    for n, v, w in zip(names, norms, ref, strict=True)
                    if not n.startswith("layers.") or n.startswith("layers.21.")
                ],
            )

        summarize("repeat_compiled", prior)
        previous.clear()
        discrepancies.clear()
        backward(scores())
        summarize("new_graph", prior)
        del prior, out
        # Run an isolated eager control using the same custom ops and shape.
        mb = read_batch(
            data,
            snap.step * 4,
            0,
            world_size=4,
            bucket_len=2048,
            local_batch=2,
            allow_wrap=False,
        )
        with model.eager_mode():
            s = scores()
            backward(s, True)
            prior = [p.grad.clone() for p in params]
            backward(s)
            summarize("eager", prior)
        del prior, s
        stamp("done")
    return results


@app.local_entrypoint()
def main():
    os.umask(0o077)
    out = Path(__file__).resolve().parent
    if (out / "replay02-request.json").exists():
        raise RuntimeError("already dispatched")
    atomic_write_json(
        out / "replay02-request.json",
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
        out / "replay02-result.json",
        {"app": app.app_id, "utc": time.time(), "rows": result},
    )
    print([(x["tag"], x.get("grad_rel"), x.get("rate")) for x in result])
