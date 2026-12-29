"""Optional ARO adapter. Run with a trusted project checkout and local data."""

# Keep optional project dependencies out of CLI discovery and text-only checks.
# ruff: noqa: PLC0415
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import numpy as np
    from numpy.typing import NDArray
    from tokenizers import Tokenizer

    from aro.data.posttrain_preferences import Contrast
    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_eval import EvalCase


import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import audit_preferences
import preference_metrics
from audit_preferences import read, sample_lines, unique_keys
from preference_metrics import integer, number, text


def dump(path: Path, records: Iterable[object]) -> None:
    """Write exclusive JSONL output with finite numeric values."""
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=stream)


def sha(path: Path) -> str:
    """Hash an input or implementation file for the receipt."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def full_prefix(tokens: NDArray[np.uint16], start: int) -> list[int]:
    """Recover the shared prompt from the preceding document boundary."""
    from aro.data.chat_format import EOD_ID

    ids = tokens[:start].tolist()
    return ids[len(ids) - 1 - ids[::-1].index(EOD_ID) :]


def packed_pairs(
    build: Path,
    tokenizer_path: Path,
    out: Path,
    source_cache: Path | None = None,
    *,
    sft_build: Path | None = None,
) -> dict[str, object]:
    """Decode the two supervised responses from each packed slot."""
    from aro.data.chat_format import EOD_ID, IM_END_ID
    from aro.data.posttrain_data import read_pref_rows, verify_build_with_sha
    from aro.data.scaling_corpus import load_verified_tokenizer

    manifest, digest = verify_build_with_sha(
        build, require_complete=True, verify_masks=True
    )
    if not manifest.pref_pairs:
        raise ValueError("zero preference pairs in this build")
    tok = load_verified_tokenizer(
        tokenizer_path, expected_sha256=manifest.tokenizer_sha256
    )
    width = manifest.pref_slot_len
    meta = read(build / f"pref_L{width}/meta.jsonl", "pair metadata", [])
    if (
        len(meta) != manifest.pref_pairs
        or Counter(m["source"] for m in meta) != manifest.pref_source_counts
    ):
        raise ValueError("manifest and pair metadata disagree")

    labels, evidence = {}, {}
    if source_cache:
        labels, evidence = source_labels(build, source_cache, tok, meta, width)

    saved_prompts = []

    def decode() -> Iterator[dict[str, object]]:
        for start in range(0, len(meta), 128):
            rows = range(start, min(start + 128, len(meta)))
            x, y, left, right = read_pref_rows(build, rows, slot_len=width)
            for i, index in enumerate(rows):
                m = meta[index]
                record = {"id": m["pair_id"], "source": m["source"], "panel": digest}
                if m["source"].startswith("local_verified_"):
                    record["family"] = (
                        m["source"].removeprefix("local_verified_").split("_", 1)[0]
                    )
                prefixes = []
                for branch, mask in (("chosen", left[i]), ("rejected", right[i])):
                    lo, hi = m[branch + "_span"]
                    if (
                        not 1 <= lo < hi <= width + 1
                        or mask.sum() != hi - lo
                        or not mask[lo - 1 : hi - 1].all()
                    ):
                        raise ValueError(
                            f"shifted {branch} mask mismatch at pair {index}"
                        )
                    ids = y[i][mask].tolist()
                    if ids[-1] != IM_END_ID or EOD_ID in ids or IM_END_ID in ids[:-1]:
                        raise ValueError(f"invalid {branch} boundary at pair {index}")
                    record[branch] = tok.decode(ids[:-1], skip_special_tokens=False)
                    record[branch + "_tokens"] = len(ids)
                    prefixes.append(full_prefix(x[i], lo))
                if prefixes[0] != prefixes[1]:
                    raise ValueError(f"mismatched prompts at pair {index}")
                if sft_build:
                    saved_prompts.append(prefixes[0])
                record["prompt"] = tok.decode(prefixes[0], skip_special_tokens=False)
                record["group_id"] = hashlib.sha256(
                    record["prompt"].encode()
                ).hexdigest()
                record.update(labels.get(record["id"], {}))
                yield record

    dump(out / "pairs.jsonl", decode())
    result = {
        "manifest": digest,
        "tokenizer": manifest.tokenizer_sha256,
        "fixture": manifest.is_fixture,
        "slot_len": width,
        "pairs": manifest.pref_pairs,
        "sources": evidence,
    }
    if sft_build:
        result["sft_overlap"] = match_sft_users(
            sft_build, manifest.tokenizer_sha256, tok, saved_prompts, dev=False
        )
    return result


def preview(args: argparse.Namespace) -> dict[str, object]:
    """Build and inspect a local preference fixture."""
    from aro.train.posttrain_config import load_posttrain_config
    from tools.modal_build_posttrain import build_posttrain_release

    cfg = load_posttrain_config(args.config)
    if not cfg.data_config.targeted_preferences:
        raise ValueError("preview only supports the local targeted preference fixture")
    if not args.sft_build:
        raise ValueError(
            f"preview requires --sft-build pointing to the verified parent release {cfg.data_config.preference_parent_build_id}"
        )
    with tempfile.TemporaryDirectory() as scratch:
        _, receipt = build_posttrain_release(
            data_cfg=cfg.data_config,
            build_id="fixture",
            tokenizer_path=args.tokenizer,
            out_root=Path(scratch),
            public_eval_cache_dir=args.public_cache,
            preference_parent_dir=args.sft_build,
            is_fixture=True,
            eval_exclusion_cases=cfg.spec.dev_eval_cases_per_domain,
            local_count_per_domain=1,
            seed=cfg.spec.seed,
        )
        build = Path(scratch) / "posttrain/fixtures/fixture"
        result = packed_pairs(
            build,
            args.tokenizer,
            args.out,
            sft_build=args.sft_build,
        )
        result["public_cache_scan"] = receipt["decoded_shard_public_clearance"]
        result["preference_parent"] = receipt["preference_parent"]
        if result["sft_overlap"]["matches_by_pair_line"]:
            raise ValueError("packed preference prompts overlap the parent SFT release")
        if args.checkpoint:
            rescore_pairs(args, result, build)
        result["config"] = cfg.data_config.canonical_sha256()
        return result


def updates(args: argparse.Namespace) -> dict[str, object]:
    """Reconcile incremental telemetry with the final saved boundary."""
    inputs = []
    attempts = read(args.log, "pref telemetry", inputs)
    totals = {"consumed_tokens": 0, "scored_tokens": 0}

    def flatten() -> Iterator[dict[str, object]]:
        for step, row in enumerate(attempts, 1):
            if row["stage"] != "pref" or integer(row, "step") != step:
                raise ValueError(
                    f"need contiguous preference telemetry from step 1, missing {step}"
                )
            if type(row.get("stepped")) is not bool:
                raise ValueError(f"invalid step outcome at {step}")
            out = {key: row[key] for key in ("step", "stepped", "skipped_reason")}
            if row["stepped"]:
                metrics = row["metrics"]
                for key in ("consumed_tokens", "scored_tokens", "pair_count"):
                    value = number(metrics, key)
                    if int(value) != value:
                        raise ValueError(f"noninteger count for {key}")
                    out[key] = int(value)
                if out["pair_count"] != number(row, "global_count"):
                    raise ValueError("pair count disagrees with global denominator")
                for key in ("loss", "lr", "grad_norm"):
                    out[key] = number(row, key)
                for key in ("chosen_nll", "rejected_nll", "margin", "win_rate"):
                    out[key] = number(metrics, key)
            for key, prior in totals.items():
                totals[key] = prior + out.get(key, 0)
                if totals[key] != integer(row, key):
                    raise ValueError(f"cumulative {key} mismatch at step {step}")
            yield out

    dump(args.out / "updates.jsonl", flatten())
    receipt = {"inputs": inputs, "totals": totals}
    if args.boundary:
        boundary = json.loads(args.boundary.read_text(), object_pairs_hook=unique_keys)
        snapshot = boundary["snapshot"]
        if (
            snapshot["stage"] != "pref"
            or integer(snapshot, "step") != len(attempts)
            or any(integer(snapshot, k) != n for k, n in totals.items())
        ):
            raise ValueError("final boundary disagrees with telemetry")
        receipt.update(
            boundary_sha256=sha(args.boundary),
            checkpoint=text(boundary, "infer_sha256"),
            parent=text(snapshot, "parent_sha256"),
            manifest=text(snapshot, "input_sha256"),
            tokenizer=text(snapshot, "tokenizer_sha256"),
        )
    return receipt


def history(args: argparse.Namespace) -> dict[str, object]:
    """Recover observed generation results, excluding likelihood-only cases."""
    inputs = []
    for i, path in enumerate(args.reports):
        wrapper = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys
        )
        report = wrapper.get("report", wrapper)
        checkpoint = text(report, "checkpoint_sha256")
        if wrapper.get("checkpoint_sha256", checkpoint) != checkpoint:
            raise ValueError("nested checkpoint mismatch")
        if (
            report["truncated_by_deadline"] is not False
            or report["panel_kind"] != "dev"
        ):
            raise ValueError("requires a complete development report")
        panel = text(report, "panel_sha256")
        rows = report["cases"]
        expected = {
            name: integer(d, "eligible") for name, d in report["domains"].items()
        }
        if len({r["case_id"] for r in rows}) != len(rows) or Counter(
            r["domain"] for r in rows
        ) != Counter(expected):
            raise ValueError("report summaries do not reconcile to cases")
        roster, observations = [], []
        passed, stopped = Counter(), Counter()
        for row in rows:
            if any(type(row[field]) is not bool for field in ("passed", "valid_stop")):
                raise ValueError("expected Boolean verdict and stop flag")
            passed[row["domain"]] += row["passed"]
            stopped[row["domain"]] += row["valid_stop"]
            if row["domain"] == "preference":
                continue
            case = {
                "id": text(row, "case_id"),
                "panel": panel,
                "group_id": text(row, "group_id"),
                "domain": text(row, "domain"),
            }
            roster.append(case)
            observations.append(
                {
                    **case,
                    "checkpoint": checkpoint,
                    "protocol": args.protocol,
                    "passed": row["passed"],
                    "valid_stop": row["valid_stop"],
                    "output_tokens": integer(row, "output_tokens"),
                }
            )
        for name, summary in report["domains"].items():
            if integer(summary, "passed") != passed[name] or (
                expected[name]
                and abs(
                    number(summary, "valid_stop_rate") - stopped[name] / expected[name]
                )
                > 1e-8
            ):
                raise ValueError("verdict or stop count disagrees with report")
        if not roster:
            raise ValueError("no generation results")
        if i == 0:
            dump(args.out / "observed.jsonl", roster)
        dump(args.out / f"observations_{i}.jsonl", observations)
        inputs.append(
            {"sha256": sha(path), "checkpoint": checkpoint, "cases": len(rows)}
        )
    return {"inputs": inputs, "roster_basis": "observed only"}


def source_labels(  # noqa: PLR0912, PLR0914
    build: Path,
    cache: Path,
    tok: Tokenizer,
    meta: Sequence[dict[str, object]],
    width: int,
) -> tuple[dict, dict]:
    """Find source IDs, then compare every matched wire token and both masked spans."""
    import pyarrow.parquet as pq

    from aro.data.posttrain_data import pack_preference_pair, read_pref_rows
    from aro.data.posttrain_sources import adapt_pair

    receipt = json.loads(
        (build / "build_receipt.json").read_text(), object_pairs_hook=unique_keys
    )
    raw = json.loads(
        (build / "manifest.json").read_text(), object_pairs_hook=unique_keys
    )
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    if receipt["manifest_digest"] != hashlib.sha256(canonical).hexdigest():
        raise ValueError("source receipt does not identify the packed build")
    indices = {m["pair_id"]: i for i, m in enumerate(meta)}
    if len(indices) != len(meta):
        raise ValueError("duplicate packed pair ID")
    matches, manifest = {}, {}
    for name in ("ultrafeedback", "orca_dpo"):
        expected = {m["pair_id"] for m in meta if m["source"] == name}
        if not expected:
            continue
        info = json.loads(
            (cache / (name + ".json")).read_text(), object_pairs_hook=unique_keys
        )
        path = cache / (name + ".parquet")
        if (
            info["source"] != name
            or info["hf_revision"] != receipt["source_revisions"][name]
            or info["hf_split"] != "train_prefs"
            or len(info["files"]) != 1
            or info["total_bytes"] != path.stat().st_size
        ):
            raise ValueError(f"unmatched source metadata for {name}")
        seen = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for raw in batch.to_pylist():
                seen += 1
                # Recover ID independently of the active score and length cutoffs.
                pair = adapt_pair(
                    raw,
                    source=name,
                    min_score_gap=-float("inf"),
                    max_length_ratio=float("inf"),
                )
                if pair is None or pair.pair_id not in expected:
                    continue
                key = pair.pair_id
                if key in matches:
                    raise ValueError(f"ambiguous source match at {name} row {seen}")
                packed = pack_preference_pair(pair, tok, slot_len=width)
                if packed is None:
                    raise ValueError("source pair does not fit packed slot")
                x, y, cm, rm = read_pref_rows(build, [indices[key]], slot_len=width)
                if (
                    packed.ids != (int(x[(0, 0)]), *y[0].tolist())
                    or list(packed.chosen_mask[1:]) != cm[0].tolist()
                    or list(packed.rejected_mask[1:]) != rm[0].tolist()
                ):
                    raise ValueError(f"packed/source mismatch at {name} row {seen}")
                item = {"source_row": seen}
                if pair.score_gap is not None:
                    item.update(
                        chosen_score=raw["score_chosen"],
                        rejected_score=raw["score_rejected"],
                    )
                matches[key] = item
        missing = expected - matches.keys()
        if missing:
            raise ValueError(f"{len(missing)} missing {name} source labels")
        manifest[name] = {
            "revision": info["hf_revision"],
            "sha256": sha(path),
            "scanned": seen,
            "matched": len(expected),
        }
    if not manifest:
        raise ValueError("no UltraFeedback or Orca pairs in build")
    return matches, manifest


def load_policy(
    args: argparse.Namespace, receipt: dict[str, object], scorer: str
) -> AROLanguageModel:
    """Load the pinned CPU policy and verify its tokenizer."""
    import torch

    from aro.train.public_eval import load_strict_fp32_master

    torch.set_num_threads(args.threads)
    model, meta = load_strict_fp32_master(
        args.checkpoint, args.sha256, torch.device("cpu")
    )
    if (
        not meta["checkpoint_sha256_verified"]
        or meta["checkpoint_tokenizer_sha256"] != receipt["tokenizer"]
    ):
        raise ValueError("unverified checkpoint or tokenizer")
    protocol = {
        "scorer": scorer,
        "tokenizer": receipt["tokenizer"],
        "torch": torch.__version__,
        "threads": args.threads,
    }
    receipt.update(checkpoint=meta["checkpoint_sha256"], scoring=protocol)
    return model.eval()


def rank_sign(gap: float) -> int:
    """Distinguish strict wins, losses and ties."""
    return (gap > 0) - (gap < 0)


def rescore_pairs(  # noqa: PLR0914, PLR0915
    args: argparse.Namespace, receipt: dict[str, object], build: Path
) -> None:
    """Compare packed actions against independently replayed branches on the same sample."""
    import torch

    from aro.data.chat_format import IM_END_ID
    from aro.data.posttrain_data import read_pref_rows
    from aro.nn_utils import highest_precision_scope
    from aro.train import posttrain_runner
    from aro.train.public_eval import stable_digest

    pairs = read(args.out / "pairs.jsonl", "packed pairs", [])
    lines = sample_lines(pairs, "train", args.seed, args.sample)
    roster = []
    for item in lines:
        row = pairs[item["line"] - 1]
        case = {
            k: row[k]
            for k in ("id", "group_id", "source", "chosen_tokens", "rejected_tokens")
        }
        roster.append(dict(case, train_line=item["line"], manifest=receipt["manifest"]))
    panel = stable_digest(roster)
    for case in roster:
        case["panel"] = panel
    dump(args.out / "roster.jsonl", roster)
    model = load_policy(args, receipt, "fp32-packed-and-standalone-v1")
    protocol = stable_digest(receipt["scoring"])
    receipt.update(
        panel=panel, seed=args.seed, sample_per_source=args.sample, sampled=len(lines)
    )
    max_error = 0.0
    max_gap_error = 0.0
    rank_disagreements = 0
    readout = getattr(posttrain_runner, "preference_log_probs", None)
    results = []
    differences = []
    with highest_precision_scope(enabled=True), torch.no_grad():
        for case in roster:
            x, y, cm, rm = read_pref_rows(
                build, [case["train_line"] - 1], slot_len=receipt["slot_len"]
            )
            # Trim only the unused causal suffix after the final scored target.
            stop = int(rm[0].nonzero()[-1].item()) + 1
            packed = model.forward_action_log_probs(
                x[:, :stop], y[:, :stop], None, chunk_size=256
            )[0]
            # Change the preceding answer only. Keep EOD, positions, shape and kernel fixed.
            altered = x[:, :stop].clone()
            altered[0, 1:][cm[0, : stop - 1]] = IM_END_ID
            if torch.equal(altered, x[:, :stop]):
                raise ValueError("empty perturbation in packed prefix")
            other = model.forward_action_log_probs(
                altered, y[:, :stop], None, chunk_size=256
            )[0]
            if not torch.equal(packed[rm[0, :stop]], other[rm[0, :stop]]):
                raise ValueError(
                    f"preceding answer affected rejected scores on train line {case['train_line']}"
                )
            result = dict(case, checkpoint=receipt["checkpoint"], protocol=protocol)
            diff = {"train_line": case["train_line"]}
            standalone = {}
            if readout is not None:
                # Exercise the actual fixed-width SimPO path, including the padded suffix.
                selected = readout(model, x, y, cm, rm, mode="simpo", chunk_size=256)
                mask = cm | rm
                if selected.shape != x.shape or torch.count_nonzero(selected[~mask]):
                    raise ValueError(
                        f"bad SimPO readout layout at train line {case['train_line']}"
                    )
                diff["simpo_max_token_abs_difference"] = (
                    (selected[mask] - packed[mask[0, :stop]]).abs().max().item()
                )
                diff["simpo_gap"] = (
                    selected[cm].double().mean().item()
                    - selected[rm].double().mean().item()
                )
            for branch, mask in (("chosen", cm[0]), ("rejected", rm[0])):
                start = int(mask.nonzero()[0].item())
                prefix = full_prefix(x[0], start + 1)
                ids = prefix + y[0][mask].tolist()
                seq = torch.tensor([ids], dtype=torch.long)
                logp = -model.forward_token_nll(seq[:, :-1], seq[:, 1:])[
                    0, len(prefix) - 1 :
                ]
                actual = packed[mask[:stop]]
                diff[branch + "_max_token_abs_difference"] = err = (
                    (actual - logp).abs().max().item()
                )
                max_error = max(max_error, err)
                standalone[branch + "_sum"] = logp.double().sum().item()
                result[branch + "_sum"] = actual.double().sum().item()
            for name, scores in (("packed", result), ("standalone", standalone)):
                diff[name + "_gap"] = (
                    scores["chosen_sum"] / case["chosen_tokens"]
                    - scores["rejected_sum"] / case["rejected_tokens"]
                )
            max_gap_error = max(
                max_gap_error, abs(diff["packed_gap"] - diff["standalone_gap"])
            )
            rank_disagreements += rank_sign(diff["packed_gap"]) != rank_sign(
                diff["standalone_gap"]
            )
            differences.append(diff)
            results.append(result)
    receipt["simpo_selected_readout"] = (
        summarize_readout(differences) if readout is not None else {"checked": 0}
    )
    receipt.update(
        max_token_abs_difference=max_error,
        max_mean_gap_abs_difference=max_gap_error,
        rank_disagreements=rank_disagreements,
        unchanged_after_prefix_edit=len(differences),
    )
    dump(args.out / "isolation.jsonl", differences)
    dump(args.out / "scores.jsonl", results)


def summarize_readout(differences: Sequence[dict[str, float]]) -> dict[str, float]:
    """Compare the production SimPO readout to each dense packed score, counting ties separately."""
    return {
        "checked": len(differences),
        "max_token_abs_difference": max(
            d["simpo_max_token_abs_difference"] for d in differences
        ),
        "max_mean_gap_abs_difference": max(
            abs(d["simpo_gap"] - d["packed_gap"]) for d in differences
        ),
        "rank_disagreements": sum(
            rank_sign(d["simpo_gap"]) != rank_sign(d["packed_gap"]) for d in differences
        ),
    }


def score(model: AROLanguageModel, case: EvalCase) -> dict[str, object]:
    """Measure preference scores at the first divergent token and over each branch."""
    import torch

    from aro.data.chat_format import IM_END_ID

    result = {}
    for name, ids in (("chosen", case.chosen_ids), ("rejected", case.rejected_ids)):
        prefix = len(case.prompt_ids)
        if (
            ids[:prefix] != case.prompt_ids
            or ids[-1] != IM_END_ID
            or len(ids) <= prefix + 1
        ):
            raise ValueError("expected a shared prefix and nonempty stopped completion")
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logp = -model.forward_token_nll(x, y)[0, prefix - 1 :].double()
        result[name + "_sum"] = logp.sum().item()
        if name == "chosen":
            dense = model(x)[0, prefix - 1 :].double()
            observed = dense.gather(-1, y[0, prefix - 1 :].unsqueeze(-1)).flatten()
            torch.testing.assert_close(observed, logp, rtol=2e-5, atol=1e-5)
            # Evaluate both next tokens from one identical context and one normalization.
            different = next(
                i
                for i, (a, b) in enumerate(zip(ids, case.rejected_ids, strict=False))
                if a != b
            )
            for branch, target in (("chosen", ids), ("rejected", case.rejected_ids)):
                result[branch + "_next_logp"] = dense[
                    (different - prefix, target[different])
                ].item()
            result["stop_at_end"] = logp[-1].exp().item()
            result["stop_before_end"] = dense[:-1, IM_END_ID].exp().mean().item()
            result["entropy"] = (-dense.exp() * dense).sum(-1).mean().item()
    return result


def generate(
    model: AROLanguageModel, tok: Tokenizer, cases: Sequence[EvalCase], cap: int
) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield greedy answers with stop evidence in prompt length order."""
    from aro.data.chat_format import IM_END_ID, parse_assistant_turn_ids
    from aro.data.scaling_corpus import token_id_byte_table
    from aro.inference import StaticInferenceSession

    if max(len(c.prompt_ids) for c in cases) + cap > model.cfg.max_seq_len:
        raise ValueError("generation exceeds model context")
    table = token_id_byte_table(tok)
    session = StaticInferenceSession(model)
    ordered = sorted(cases, key=lambda c: len(c.prompt_ids))
    for start in range(0, len(ordered), 8):
        batch = ordered[start : start + 8]
        result = session.sample_actions(
            [c.prompt_ids for c in batch],
            max_new_tokens=cap,
            temperature=0.0,
            top_k=0,
            im_end_token_id=IM_END_ID,
        )
        for case, ids in zip(batch, result.action_ids, strict=True):
            parsed = parse_assistant_turn_ids(ids, table)
            yield (
                case.case_id,
                {
                    "generated": parsed.content,
                    "output_tokens": len(ids),
                    "stop_reason": parsed.stop_reason,
                    "valid_stop": parsed.stop_reason == "im_end",
                    "tool_calls": len(parsed.tool_calls),
                },
            )
        print(  # noqa: T201
            f"Generated {start + len(batch)}/{len(ordered)} dev answers",
            file=sys.stderr,
        )


def match_sft_users(
    build: Path,
    tokenizer_hash: str,
    tok: Tokenizer,
    prompts: Sequence[Sequence[int]],
    *,
    dev: bool,
) -> dict[str, object]:
    """Compare complete user turns from the actual wire prompts to earlier packed SFT."""
    import numpy as np

    from aro.data.chat_format import IM_END_ID, IM_START_ID, encode_literal
    from aro.data.posttrain_data import verify_build_with_sha

    manifest, digest = verify_build_with_sha(build)
    if tokenizer_hash != manifest.tokenizer_sha256:
        raise ValueError("prior SFT tokenizer mismatch")
    prefix = np.asarray([IM_START_ID, *encode_literal(tok, "user\n")], dtype="<u2")
    wanted = {}
    for line, prompt in enumerate(prompts, 1):
        ids = np.asarray(prompt, dtype="<u2")
        heads = [
            i
            for i in np.flatnonzero(ids == IM_START_ID)
            if np.array_equal(ids[i : i + len(prefix)], prefix)
        ]
        if not heads or (dev and (len(heads) != 1 or heads[0] != 1)):
            raise ValueError(f"unexpected user turn structure at prompt {line}")
        for start in heads:
            end = prompt.index(IM_END_ID, start)
            wanted.setdefault(ids[start : end + 1].tobytes(), set()).add(line)
    if dev and len(wanted) != len(prompts):
        raise ValueError("nonunique dev user turns")
    matches = Counter()
    total = 0
    for width, info in manifest.buckets.items():
        ids = np.memmap(
            build / f"sft_L{width}/ids.bin",
            mode="r",
            dtype="<u2",
            shape=(info.num_windows, width + 1),
        )
        for start in range(0, len(ids), 1024):
            chunk = ids[start : start + 1024].reshape(-1)
            heads = np.flatnonzero(chunk == IM_START_ID)
            heads = heads[heads <= len(chunk) - len(prefix)]
            for k, tid in enumerate(prefix[1:], 1):
                heads = heads[chunk[heads + k] == tid]
            ends = np.flatnonzero(chunk == IM_END_ID)
            offsets = np.searchsorted(ends, heads)
            if (offsets >= len(ends)).any() or (
                heads // (width + 1) != ends[offsets] // (width + 1)
            ).any():
                raise ValueError("unterminated SFT user turn")
            total += len(heads)
            for lo, hi in zip(heads, ends[offsets], strict=True):
                key = chunk[lo : hi + 1].tobytes()
                if key in wanted:
                    matches.update(wanted[key])
    return {
        "manifest": digest,
        "user_turns": total,
        "distinct_queries": len(wanted),
        ("matches_by_roster_line" if dev else "matches_by_pair_line"): dict(matches),
    }


def line_truncations(
    tok: Tokenizer, cases: Sequence[EvalCase], contrasts: Sequence[Contrast]
) -> tuple[list[EvalCase], list[Contrast]]:
    """Separate diagnostic for ending a two-line copy after the first line."""
    from aro.data.chat_format import IM_END_ID, encode_literal
    from aro.train.public_eval import stable_digest

    selected, rows = [], []
    for case, row in zip(cases, contrasts, strict=True):
        if row.kind != "lines":
            continue
        first, second = row.chosen.split("\n")
        if not first or not second:
            raise ValueError("expected two nonempty lines")
        variant = replace(row, rejected=first)
        selected.append(
            replace(
                case,
                case_id=case.case_id + "_truncated",
                rejected_ids=(*case.prompt_ids, *encode_literal(tok, first), IM_END_ID),
                private_digest=stable_digest(asdict(variant)),
            )
        )
        rows.append(variant)
    if not rows:
        raise ValueError("no two-line cases in requested dev panel")
    return selected, rows


def dev(args: argparse.Namespace) -> dict[str, object]:  # noqa: PLR0912, PLR0914, PLR0915
    """Export a pinned development panel with optional CPU policy scores."""
    import torch

    from aro.data.posttrain_preferences import (
        preference_generation_task,
        preference_panel,
        verify_contract_contrasts,
    )
    from aro.data.scaling_corpus import load_verified_tokenizer
    from aro.nn_utils import highest_precision_scope
    from aro.train.posttrain_worker import (
        score_preference_answer,
        targeted_preference_cases,
    )
    from aro.train.public_eval import stable_digest

    if bool(args.checkpoint) != bool(args.sha256) or (
        args.generate and not args.checkpoint
    ):
        raise ValueError("provide both --checkpoint and --sha256 to score or generate")
    if args.cases <= 0 or args.generate < 0 or args.threads <= 0:
        raise ValueError("invalid case count, generation budget or thread count")
    torch.set_num_threads(args.threads)
    tok = load_verified_tokenizer(args.tokenizer)
    contrasts = preference_panel(args.seed, "dev", args.cases)
    cases = targeted_preference_cases(tok, "dev", args.seed, contrasts)
    if args.line_truncations:
        cases, contrasts = line_truncations(tok, cases, contrasts)
    verify_contract_contrasts(contrasts)
    backend = None
    if args.generate and any(row.function for row in contrasts):
        from aro_local_verifier import qualified_verifier

        backend = qualified_verifier()
    panel = stable_digest([asdict(c) for c in cases])
    roster, wire = [], []
    for c, row in zip(cases, contrasts, strict=True):
        if args.generate:
            task = preference_generation_task(row, c.case_id, args.generate)
            good, _ = score_preference_answer(task, row.chosen, backend)
            bad, _ = score_preference_answer(task, row.rejected, backend)
            if good != 1 or bad != 0:
                raise ValueError(f"failed grading controls for {row.kind}")
        record = {
            "id": c.case_id,
            "panel": panel,
            "group_id": c.group_id,
            "domain": row.kind,
            "family": row.kind,
            "source": "dev",
            "prompt": row.prompt,
            "chosen": row.chosen,
            "rejected": row.rejected,
            "chosen_tokens": len(c.chosen_ids) - len(c.prompt_ids),
            "rejected_tokens": len(c.rejected_ids) - len(c.prompt_ids),
        }
        roster.append(record)
        prompt = tok.decode(list(c.prompt_ids), skip_special_tokens=False)
        wire.append(
            dict(
                record,
                prompt=prompt,
                group_id=hashlib.sha256(prompt.encode()).hexdigest(),
            )
        )
    dump(args.out / "roster.jsonl", roster)
    dump(args.out / "wire.jsonl", wire)
    receipt = {
        "tokenizer": sha(args.tokenizer),
        "panel": panel,
        "seed": args.seed,
        "requested_cases": args.cases,
        "line_truncations": args.line_truncations,
        "cases": len(roster),
    }
    if args.sft_build:
        receipt["sft_overlap"] = match_sft_users(
            args.sft_build,
            receipt["tokenizer"],
            tok,
            [case.prompt_ids for case in cases],
            dev=True,
        )
    if args.checkpoint is None:
        return receipt
    model = load_policy(args, receipt, "fp32-im_end-v1")
    score_protocol = receipt["scoring"]
    with highest_precision_scope(enabled=True), torch.no_grad():
        scores = []
        for c, row in zip(cases, roster, strict=True):
            item = {
                k: row[k] for k in ("id", "panel", "chosen_tokens", "rejected_tokens")
            }
            item.update(
                checkpoint=receipt["checkpoint"], protocol=stable_digest(score_protocol)
            )
            scores.append({**item, **score(model, c)})
        dump(args.out / "scores.jsonl", scores)
        if args.generate:
            from aro.data import posttrain_preferences
            from aro.train import posttrain_sandbox, posttrain_worker

            protocol = {
                **score_protocol,
                "decoder": "greedy-sorted-8",
                "cap": args.generate,
                "check": "preference-generation-v2",
                "grader_sources": {
                    module.__name__: sha(Path(module.__file__))
                    for module in (
                        posttrain_preferences,
                        posttrain_worker,
                        posttrain_sandbox,
                    )
                },
                "child": sha(posttrain_sandbox.CHILD_RUNNER_PATH),
                "local_verifier": sha(
                    Path(__file__).with_name("aro_local_verifier.py")
                ),
                "controls_per_label": len(contrasts),
            }
            raw = dict(generate(model, tok, cases, args.generate))
            results = []
            for row, obs in zip(contrasts, scores, strict=True):
                g = raw[obs["id"]]
                task = preference_generation_task(row, obs["id"], args.generate)
                if g["tool_calls"]:
                    reward, reason = 0, "unexpected_tool_call"
                else:
                    reward, reason = score_preference_answer(
                        task, g["generated"], backend
                    )
                results.append(
                    dict(
                        obs,
                        **g,
                        passed=reward == 1,
                        failure_reason=reason,
                        protocol=stable_digest(protocol),
                    )
                )
            receipt["generation"] = protocol
            dump(args.out / "both.jsonl", results)
    return receipt


def regrade(args: argparse.Namespace) -> dict[str, object]:  # noqa: PLR0912, PLR0914, PLR0915
    """Independently challenge a matched dev export without rerunning inference."""
    from aro_local_verifier import qualified_verifier
    from aro_regrade import check_content, grade_saved
    from preference_metrics import align, index, unique

    from aro.data import posttrain_preferences
    from aro.train import posttrain_worker

    if args.cases <= 0 or args.cap <= 0:
        raise ValueError("positive dev roster size and generation budget required")
    inputs = []
    roster = index(read(args.roster, "roster", inputs), "roster")
    panel = unique(roster.values(), "panel")
    cases = posttrain_preferences.preference_panel(args.seed, "dev", args.cases)
    expected = {f"dev_pref_v2_{c.kind}_{args.seed}_{i}": c for i, c in enumerate(cases)}
    if expected.keys() != roster.keys():
        raise ValueError("need the complete v2 dev roster for this seed and count")
    for i, (key, case) in enumerate(expected.items(), 1):
        row = roster[key]
        if row["family"] != case.kind or any(
            row[field] != getattr(case, field)
            for field in ("prompt", "chosen", "rejected")
        ):
            raise ValueError(f"dev case {i} does not match the project panel")
    policies = {}
    checkpoints = {}
    protocol = None
    for role, path in (("parent", args.parent), ("candidate", args.candidate)):
        if path is None:
            continue
        rows = read(path, role, inputs)
        protocol = protocol or unique(rows, "protocol")
        ckpt, aligned = align(rows, role, roster, panel, protocol)
        if ckpt in checkpoints.values():
            raise ValueError("duplicate checkpoint in regrade")
        checkpoints[role] = ckpt
        policies[role] = aligned
    sources = {
        "panel": sha(Path(posttrain_preferences.__file__)),
        "grader": sha(Path(posttrain_worker.__file__)),
    }
    backend = None
    if any(c.function for c in cases):
        from aro.train import posttrain_sandbox

        sources.update(
            sandbox=sha(Path(posttrain_sandbox.__file__)),
            child=sha(posttrain_sandbox.CHILD_RUNNER_PATH),
        )
        backend = qualified_verifier()
    tasks = {
        k: posttrain_preferences.preference_generation_task(case, k, args.cap)
        for k, case in expected.items()
    }

    def current(key: str, answer: str) -> bool:
        reward, _ = posttrain_worker.score_preference_answer(
            tasks[key], answer, backend
        )
        return reward == 1

    for key, c in expected.items():
        for answer, verdict in ((c.chosen, True), (c.rejected, False)):
            if (
                current(key, answer) != verdict
                or check_content(c, answer, backend) != verdict
            ):
                raise ValueError(f"grading controls failed for {c.kind}")
    dump(args.out / "roster.jsonl", roster.values())
    disagreements = {}
    project_changes = {}
    for role, observations in policies.items():
        checked = []
        for key in roster:
            row = observations[key]
            independent = grade_saved(expected[key], row, backend)
            if integer(row, "output_tokens") > args.cap:
                raise ValueError("observed answer exceeds configured generation budget")
            updated = not row["tool_calls"] and current(key, row["generated"])
            checked.append(
                dict(row, independent_passed=independent, current_passed=updated)
            )
        project_changes[role] = sum(r["current_passed"] != r["passed"] for r in checked)
        disagreements[role] = sum(
            r["passed"] != r["independent_passed"] for r in checked
        )
        dump(args.out / (role + ".jsonl"), checked)
    return {
        "inputs": inputs,
        "panel": panel,
        "protocol": protocol,
        "checkpoints": checkpoints,
        "seed": args.seed,
        "cases": len(cases),
        "cap": args.cap,
        "sources": sources,
        "disagreements": disagreements,
        "project_grade_changes": project_changes,
    }


def _document(path: Path, expected: str | None = None) -> dict:
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed assessment in {path.parent.name}")
    return json.loads(raw, object_pairs_hook=unique_keys)


def select_step(comparisons: dict[int, dict]) -> int | None:
    """Select the largest eligible generation count, then the earlier step."""
    eligible = (
        step for step, row in comparisons.items() if row["promotion"]["promote"]
    )
    return max(eligible, key=lambda s: (comparisons[s]["correct"], -s), default=None)


def select(args: argparse.Namespace) -> dict[str, object]:  # noqa: PLR0914
    """Replay the two dev decisions from small files, after independent weight verification."""
    from typing import get_args

    from aro.data.posttrain_preferences import preference_panel
    from aro.train.posttrain_config import load_posttrain_config
    from aro.train.posttrain_eval import EvalDomain, promotion_report
    from aro.train.posttrain_observability import validate_sft_receipts
    from aro.train.posttrain_worker import _stage_eval_report_from_dict as decode_report  # noqa: PLC2701

    spec = load_posttrain_config(args.config).spec
    if not spec.compact_simpo or spec.pref_steps != 64 or not spec.parent_sha256:
        raise ValueError("requires the targeted 64-update SimPO campaign")
    count = spec.dev_eval_cases_per_domain
    expected = dict.fromkeys(get_args(EvalDomain.__value__), count)
    families = {}
    for i, case in enumerate(preference_panel(spec.seed, "dev", count)):
        key = f"dev_pref_v2_{case.kind}_{spec.seed}_{i}"
        families[key] = families[key + "_generation"] = case.kind
    common = (
        "baseline_report.json",
        "dev_preference/roster.jsonl",
        "dev_preference/parent.jsonl",
    )
    shared = {name: sha(args.midpoint / name) for name in common}
    if any(sha(args.final / name) != digest for name, digest in shared.items()):
        raise ValueError("the two comparisons used different baselines or rosters")
    parent = decode_report(_document(args.midpoint / "baseline_report.json"))
    if parent.checkpoint_sha256 != spec.parent_sha256:
        raise ValueError("wrong preference parent")
    comparisons = {}
    lineage = None
    for step, path in ((32, args.midpoint), (64, args.final)):
        checkpoint = args.training / f"resume_step_{step:06d}.pt"
        meta = _document(checkpoint.with_suffix(".meta.json"))
        digest = meta["infer_sha256"]
        milestone = validate_sft_receipts(
            checkpoint, meta["resume_sha256"], digest, final=step == 64, preference=True
        )
        lineage = lineage or milestone["lineage"]
        if (
            lineage != milestone["lineage"]
            or lineage["parent"] != spec.parent_sha256
            or lineage["lineage"] != spec.phase_canonical_sha256("pref")
            or lineage["probe"] != spec.sft_probe_sha256
            or milestone["cumulative"]["pairs"] != step * spec.pref_batch_pairs
        ):
            raise ValueError("campaign and checkpoint lineage disagree")
        record = _document(path / "telemetry.json")
        identity = {
            "schema": "pref-eval-1",
            "status": "complete",
            "panel": "dev",
            "panel_sha256": lineage["probe"],
            "checkpoint_sha256": digest,
            "precision": "strict_fp32",
            "readout_gap_version": 2,
        }
        if not record["history"] or any(record[k] != v for k, v in identity.items()):
            raise ValueError("incomplete or incompatible preference assessment")
        assessment_sha = text(record["history"][-1]["details"], "assessment_sha256")
        result = _document(path / "assessment.json", assessment_sha)
        child = decode_report(result["report"])
        if child.checkpoint_sha256 != digest or result["checkpoint_sha256"] != digest:
            raise ValueError("assessment and training checkpoint disagree")
        for report in (parent, child):
            if (
                not report.retention_sha256
                or report.public_macro is None
                or report.raw_bpb is None
            ):
                raise ValueError("missing preference retention evidence")
            if (
                report.stage != "pref"
                or report.panel_kind != "dev"
                or report.truncated_by_deadline
                or {k: v.eligible for k, v in report.domains.items()} != expected
                or {
                    c.case_id for c in report.cases if c.domain.startswith("preference")
                }
                != families.keys()
            ):
                raise ValueError("incomplete preference dev panel")
        decision = promotion_report(
            "pref",
            parent,
            child,
            preference_families=families,
            require_reference=False,
            seed=spec.seed,
        )
        if json.loads(json.dumps(asdict(decision))) != result["promotion"]:
            raise ValueError("saved and replayed decisions disagree")
        comparisons[step] = {
            "assessment_sha256": assessment_sha,
            "checkpoint_sha256": digest,
            "correct": child.domains["preference_generation"].passed,
            "promotion": result["promotion"],
        }
    return {
        "lineage": lineage,
        "shared": shared,
        "panel": parent.panel_sha256,
        "parent_correct": parent.domains["preference_generation"].passed,
        "comparisons": comparisons,
        "public_comparison_step": select_step(comparisons),
    }


def main() -> None:  # noqa: PLR0915
    """Dispatch the local export and record its provenance."""
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="New private directory")
    tokens = argparse.ArgumentParser(add_help=False, parents=[common])
    tokens.add_argument("--tokenizer", type=Path, required=True)
    rescore = argparse.ArgumentParser(add_help=False, parents=[tokens])
    rescore.add_argument("--sample", type=int, help="Rescore up to N pairs per source")
    rescore.add_argument("--seed", type=int, default=1729)
    rescore.add_argument("--checkpoint", type=Path)
    rescore.add_argument("--sha256")
    rescore.add_argument("--threads", type=int, default=8)
    mode = modes.add_parser("pairs", parents=[rescore])
    mode.add_argument("--build", type=Path, required=True)
    mode.add_argument("--sft-build", type=Path)
    mode.add_argument("--source-cache", type=Path)
    mode = modes.add_parser("preview", parents=[rescore])
    mode.add_argument("--config", type=Path, required=True)
    mode.add_argument("--sft-build", type=Path)
    mode.add_argument("--public-cache", type=Path, required=True)
    mode = modes.add_parser("dev", parents=[tokens])
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--sha256")
    mode.add_argument("--cases", type=int, default=128)
    mode.add_argument(
        "--line-truncations",
        action="store_true",
        help="Separate first-line rejection probe for two-line copy cases",
    )
    mode.add_argument("--seed", type=int, default=42)
    mode.add_argument("--sft-build", type=Path)
    mode.add_argument("--threads", type=int, default=8)
    mode.add_argument("--generate", type=int, default=0, metavar="MAX_NEW_TOKENS")
    mode = modes.add_parser("regrade", parents=[common])
    mode.add_argument("--roster", type=Path, required=True)
    mode.add_argument("--parent", type=Path, required=True)
    mode.add_argument("--candidate", type=Path)
    mode.add_argument("--cases", type=int, default=128)
    mode.add_argument("--cap", type=int, default=1024)
    mode.add_argument("--seed", type=int, default=42)
    mode = modes.add_parser("updates", parents=[common])
    mode.add_argument("log", type=Path)
    mode.add_argument("--boundary", type=Path)
    mode = modes.add_parser("history", parents=[common])
    mode.add_argument("reports", nargs="+", type=Path)
    mode.add_argument("--protocol", required=True)
    mode = modes.add_parser("select", parents=[common])
    mode.add_argument("--config", type=Path, required=True)
    mode.add_argument("--training", type=Path, required=True)
    mode.add_argument("--midpoint", type=Path, required=True)
    mode.add_argument("--final", type=Path, required=True)
    args = p.parse_args()
    directory = Path(__file__).parent
    scripts = {
        "audit_preferences.py": sha(Path(audit_preferences.__file__)),
        "preference_metrics.py": sha(Path(preference_metrics.__file__)),
    } | {
        name: sha(directory / name)
        for name in (
            "aro_local_verifier.py",
            "aro_regrade.py",
            Path(__file__).name,
        )
    }
    if (
        args.mode in {"pairs", "preview"}
        and (args.sample is not None or args.sha256 is not None or args.checkpoint)
        and not (
            args.sample
            and args.sample > 0
            and args.checkpoint
            and args.sha256
            and args.threads > 0
        )
    ):
        raise ValueError(
            "rescore requires --checkpoint, --sha256, positive --sample and --threads"
        )
    args.out.mkdir(mode=0o700, parents=True)
    if args.mode == "pairs":
        receipt = packed_pairs(
            args.build,
            args.tokenizer,
            args.out,
            args.source_cache,
            sft_build=args.sft_build,
        )
        if args.checkpoint:
            rescore_pairs(args, receipt, args.build)
    else:
        receipt = {
            "preview": preview,
            "updates": updates,
            "history": history,
            "select": select,
            "dev": dev,
            "regrade": regrade,
        }[args.mode](args)
    receipt.update(
        mode=args.mode,
        exporter=scripts[Path(__file__).name],
        scripts=scripts,
        outputs={f.name: sha(f) for f in args.out.glob("*.jsonl")},
    )
    path = args.out / "receipt.json"
    path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(path)  # noqa: T201


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        ImportError,
        OSError,
        OverflowError,
        EOFError,
    ) as error:
        sys.exit(f"export failed: {error}")
