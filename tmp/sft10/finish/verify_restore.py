"""Verify the private packed copy or final checkpoint using the reviewed plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmp.sft10.finish.audit import PLAN_SHA, STATE
from tmp.sft10.train import contract


def verify_pack(root: Path):
    p = contract.read_json(STATE / "plan.json", expected_sha256=PLAN_SHA)
    contract.verify_plan(p)
    contract.validate_build(root, p, full=True)
    e = p["exposure"]
    return dict(
        verified=True,
        plan=PLAN_SHA,
        files=p["files"],
        windows=e["windows"],
        scored=e["scored_tokens"],
        steps=e["total_steps"],
        records=e["records"],
    )


def verify_checkpoint(attempt: str, model_path: Path):
    import torch

    from aro.train.public_eval import load_strict_fp32_master
    from tmp.sft10.finish.audit import audit

    chain = audit()
    assert (
        chain["steps"] == 4260
        and not chain["pending"]
        and chain["segments"][-1]["attempt"] == attempt
    )
    attempt_dir = STATE / "attempts" / contract.attempt_id(attempt)
    result = contract.read_json(attempt_dir / "settlement.json")
    assert result["status"] == "complete"
    rec = contract.read_json(
        attempt_dir / "completion.json", expected_sha256=result["completion_sha256"]
    )
    expected = rec["checkpoint_sha256"]
    assert expected == chain["segments"][-1]["checkpoint"]
    pointer = contract.read_json(
        attempt_dir / "latest_boundary.json", expected_sha256=rec["boundary_sha256"]
    )
    assert (
        rec["checkpoint_relpath"] == pointer["infer_path"]
        and model_path.name == Path(rec["checkpoint_relpath"]).name
    )
    torch.set_num_threads(4)
    model, meta = load_strict_fp32_master(model_path, expected, torch.device("cpu"))
    for key in (
        "stage",
        "step",
        "policy_version",
        "parent_sha256",
        "input_sha256",
        "lineage_sha256",
        "spend_usd",
    ):
        assert meta["summary"][key] == pointer["snapshot"][key], key
    assert (
        meta["summary"]["tokens_seen"] == chain["positions"]
        and meta["summary"]["stage"] == "sft"
    )
    assert meta["checkpoint_sha256_verified"] and meta["checkpoint_sha256"] == expected
    assert meta["checkpoint_tokenizer_sha256"] == contract.TOK_SHA
    assert meta["checkpoint_corpus_manifest_hash"] == contract.CORPUS_SHA
    count = sum(p.numel() for p in model.parameters())
    assert count == 717923913
    return dict(
        verified=True,
        remote="aro-runs/" + rec["checkpoint_relpath"],
        size=model_path.stat().st_size,
        sha256=expected,
        parameters=count,
        summary=meta["summary"],
        frame=meta["frame_contrasts_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--release", type=Path)
    group.add_argument("--checkpoint", type=Path)
    parser.add_argument("--attempt")
    args = parser.parse_args()
    assert __debug__
    if args.release:
        print(json.dumps(verify_pack(args.release), indent=2, sort_keys=True))
    else:
        print(
            json.dumps(
                verify_checkpoint(args.attempt, args.checkpoint),
                indent=2,
                sort_keys=True,
            )
        )
