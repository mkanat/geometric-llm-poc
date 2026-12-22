"""Interactive local web explorer for inspecting and auditing public benchmark eval outputs.

Loads gzipped per-example prediction traces (`results/public_evals/<run_id>/predictions.jsonl.gz`)
for one or two models side-by-side (defaulting to ARO vs OLMo 3) and serves a zero-dependency
browser UI for drilling into wins, losses, raw-vs-norm flips, confident misses, search, and
human audit tagging ("eval the evals") persisted to `results/public_evals/audit_notes.json`.

Usage:
  uv run python tools/eval_explorer.py
  uv run python tools/eval_explorer.py --port 8765 --open
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, cast, final, override
from urllib.parse import parse_qs, urlparse

from aro.data.scaling_corpus import atomic_write_json

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tokenizers import Tokenizer
    from torch import Tensor

    from aro.inference import StaticInferenceSession
    from aro.models.aro_lm import AROLanguageModel

type JsonObject = dict[str, object]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS_DIR = _REPO_ROOT / "results/public_evals"
_DEFAULT_ARO_CKPT = _REPO_ROOT / "tmp/aro_3b_cooled.pt"
_DEFAULT_ARO717_CKPT = _REPO_ROOT / "tmp/aro_717m_7b_cooled.pt"
_DEFAULT_ARO717_21B_CKPT = _REPO_ROOT / "tmp/aro_717m_cd2_21b_cooled.pt"
_DEFAULT_OLMO3_CKPT = _REPO_ROOT / "tmp/olmo3_3b_cooled.pt"
_DEFAULT_TOKENIZER = _REPO_ROOT / "tmp/sota_v4_tokenizer.json"
_DEFAULT_V5_TOKENIZER = _REPO_ROOT / "tmp/sota_v5_tokenizer.json"
_UI_HTML_PATH = Path(__file__).resolve().with_name("eval_explorer_ui.html")

_PRIMARY_METRIC_BY_TASK: dict[str, str] = {
    "lambada_openai": "raw",
    "hellaswag": "norm",
    "piqa": "norm",
    "arc_easy": "raw",
    "arc_challenge": "norm",
    "sciq": "raw",
    "winogrande": "raw",
    "boolq": "raw",
    "wikitext103": "bpb",
}

_TASK_ORDER: tuple[str, ...] = (
    "lambada_openai",
    "sciq",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "hellaswag",
    "boolq",
    "wikitext103",
)

AUDIT_TAGS: tuple[dict[str, str], ...] = (
    {"id": "good_test", "label": "Good Test"},
    {"id": "ambiguous", "label": "Ambiguous"},
    {"id": "bad_label", "label": "Bad Gold Label"},
    {"id": "length_bias", "label": "Length/Norm Bias"},
    {"id": "prompt_artifact", "label": "Prompt Artifact"},
    {"id": "data_noise", "label": "Data Noise/Typo"},
    {"id": "model_error", "label": "Interesting Model Error"},
)
_VALID_TAG_IDS = frozenset(t["id"] for t in AUDIT_TAGS) | {
    "pref_aro",
    "pref_tie",
    "pref_baseline",
    "pref_olmo3",
}


def _item_key(task: str, index: int) -> str:
    return f"{task}:{index}"


def _effective_metric(task: str, metric_mode: str) -> str:
    if task == "wikitext103":
        return "bpb"
    if task == "lambada_openai":
        return "raw"
    if metric_mode in {"raw", "norm"}:
        return metric_mode
    return _PRIMARY_METRIC_BY_TASK.get(task, "norm")


def _record_correct(rec: JsonObject, eff_metric: str) -> bool:
    kind = str(rec.get("kind", ""))
    if kind == "lambada":
        return bool(rec.get("correct"))
    if kind == "choice":
        return bool(rec.get("correct_norm" if eff_metric == "norm" else "correct_raw"))
    return False


def _record_bpb(rec: JsonObject) -> float:
    kind = str(rec.get("kind", ""))
    if kind == "choice":
        return float(cast("float", rec["gold_bpb"]))
    if kind == "lambada":
        return float(cast("float", rec["bpb"]))
    lengths = cast("dict[str, dict[str, float]]", rec.get("lengths", {}))
    if "1024" in lengths:
        return float(lengths["1024"]["bpb"])
    return float(next(iter(lengths.values()))["bpb"]) if lengths else 0.0


def _record_margin(rec: JsonObject, eff_metric: str) -> float:
    kind = str(rec.get("kind", ""))
    if kind == "choice":
        key = "margin_norm" if eff_metric == "norm" else "margin_raw"
        return float(cast("float", rec[key]))
    if kind == "lambada":
        return -float(cast("float", rec["bpb"]))
    return -_record_bpb(rec)


def _has_raw_norm_flip(rec: JsonObject | None) -> bool:
    return rec is not None and str(rec.get("kind", "")) == "choice" and (
        bool(rec.get("correct_raw")) != bool(rec.get("correct_norm"))
    )


def _searchable_text(rec: JsonObject, audit: JsonObject | None) -> str:
    parts: list[str] = [str(rec.get("task", ""))]
    for field in ("prompt", "suffix", "target", "pred_text", "context_preview", "tail_text"):
        val = rec.get(field)
        if isinstance(val, str):
            parts.append(val)
    choices = rec.get("choices")
    if isinstance(choices, list):
        parts.extend(str(c) for c in cast("list[object]", choices))
    if audit is not None:
        note = audit.get("note")
        if isinstance(note, str):
            parts.append(note)
    return " ".join(parts).lower()


@final
class EvalStore:
    """In-memory index over gzipped prediction traces and persistent audit notes."""

    def __init__(self, results_dir: Path) -> None:
        """Load prediction traces and any persisted audit notes from `results_dir`."""
        self.results_dir = results_dir
        self.audit_path = results_dir / "audit_notes.json"
        self._runs: dict[str, dict[str, JsonObject]] = {}
        self._audit: dict[str, JsonObject] = self._load_audit()
        self.reload_runs()

    def _load_audit(self) -> dict[str, JsonObject]:
        if not self.audit_path.is_file():
            return {}
        raw = cast("dict[str, object]", json.loads(self.audit_path.read_text(encoding="utf-8")))
        return {k: cast("JsonObject", v) for k, v in raw.items() if isinstance(v, dict)}

    def reload_runs(self) -> None:
        """Scan `results_dir` for all runs containing `predictions.jsonl.gz`."""
        self._runs.clear()
        if not self.results_dir.is_dir():
            return
        for path in sorted(self.results_dir.glob("*/predictions.jsonl.gz")):
            run_id = path.parent.name
            by_key: dict[str, JsonObject] = {}
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = cast("JsonObject", json.loads(stripped))
                    key = _item_key(str(rec["task"]), int(cast("int", rec["index"])))
                    by_key[key] = rec
            self._runs[run_id] = by_key

    @property
    def run_ids(self) -> list[str]:
        """Sorted list of loaded run IDs."""
        return sorted(self._runs)

    def default_pair(self) -> tuple[str, str]:
        """Pick default Model A / Model B runs (preferring ARO 717M 21B vs Qwen3.5-0.8B-Base)."""
        ids = self.run_ids
        if not ids:
            return "", ""
        aro = (
            next((r for r in ids if "aro717" in r and "cd2" in r), None)
            or next((r for r in ids if "aro717" in r and "21b" in r), None)
            or next((r for r in ids if "aro717" in r), None)
            or ids[0]
        )
        baseline = (
            next((r for r in ids if "qwen3.5" in r and r != aro), "")
            or next((r for r in ids if "qwen3" in r and r != aro), "")
            or next((r for r in ids if "lfm2" in r and r != aro), "")
        )
        if not baseline and len(ids) > 1:
            baseline = next(r for r in ids if r != aro)
        return aro, baseline

    def tasks_for(self, run_a: str) -> list[str]:
        """Return tasks present in `run_a` in canonical display order."""
        seen = {str(rec["task"]) for rec in self._runs.get(run_a, {}).values()}
        ordered = [t for t in _TASK_ORDER if t in seen]
        ordered.extend(sorted(seen - set(ordered)))
        return ordered

    def update_audit(self, key: str, tags: list[str], note: str) -> JsonObject:
        """Persist updated audit tags and note for `key` to `audit_notes.json`."""
        clean_tags = sorted({t for t in tags if t in _VALID_TAG_IDS})
        clean_note = note.strip()
        if not clean_tags and not clean_note:
            _ = self._audit.pop(key, None)
            record: JsonObject = {"tags": [], "note": ""}
        else:
            record = {"tags": clean_tags, "note": clean_note}
            self._audit[key] = record
        _ = atomic_write_json(self.audit_path, self._audit)
        return record

    def audit_json_bytes(self) -> bytes:
        """Serialize all saved audit notes as pretty UTF-8 JSON bytes."""
        return json.dumps(self._audit, indent=2, sort_keys=True).encode("utf-8")

    def generations_payload(self) -> JsonObject:
        """Load pre-generated ARO 717M 21B vs comparable baseline completions."""
        gen_path = self.results_dir / "generations_21b.json"
        if not gen_path.is_file():
            return {"available": False, "items": [], "models": []}
        raw = cast("dict[str, object]", json.loads(gen_path.read_text(encoding="utf-8")))
        base_items = [dict(it) for it in cast("list[dict[str, object]]", raw.get("items", []))]
        items_out: list[JsonObject] = []
        for item in base_items:
            key = f"gen21b:{item['id']}"
            items_out.append({**item, "key": key, "audit": self._audit.get(key)})
        return {**raw, "available": True, "items": items_out}

    def summary(self, run_a: str, run_b: str, metric_mode: str) -> JsonObject:  # noqa: PLR0912, PLR0914, PLR0915
        """Build per-task head-to-head accuracy, BPB, contingency, and audit counts."""
        a_map = self._runs.get(run_a, {})
        b_map = self._runs.get(run_b, {}) if run_b else {}
        tasks = self.tasks_for(run_a)
        rows: list[JsonObject] = []
        tag_totals: dict[str, int] = {t["id"]: 0 for t in AUDIT_TAGS}
        total_audited = 0

        by_task: dict[str, list[tuple[str, JsonObject]]] = {}
        for key, ra in a_map.items():
            by_task.setdefault(str(ra["task"]), []).append((key, ra))

        for task in tasks:
            eff = _effective_metric(task, metric_mode)
            entries = by_task.get(task, [])
            kind = str(entries[0][1]["kind"]) if entries else "choice"
            both_r = a_only = b_only = both_w = flips = audited = 0
            a_hits = b_hits = 0
            a_bpb_sum = b_bpb_sum = 0.0
            for key, ra in entries:
                rb = b_map.get(key)
                a_bpb = _record_bpb(ra)
                a_bpb_sum += a_bpb
                b_bpb = _record_bpb(rb) if rb is not None else 0.0
                if rb is not None:
                    b_bpb_sum += b_bpb
                if _has_raw_norm_flip(ra) or _has_raw_norm_flip(rb):
                    flips += 1
                aud = self._audit.get(key)
                if aud is not None:
                    audited += 1
                    total_audited += 1
                    for tid in cast("list[str]", aud.get("tags", [])):
                        if tid in tag_totals:
                            tag_totals[tid] += 1
                if kind == "long_lm":
                    if rb is not None:
                        if a_bpb < b_bpb:
                            a_only += 1
                        elif b_bpb < a_bpb:
                            b_only += 1
                    continue
                a_ok = _record_correct(ra, eff)
                a_hits += int(a_ok)
                if rb is None:
                    if a_ok:
                        a_only += 1
                    else:
                        both_w += 1
                else:
                    b_ok = _record_correct(rb, eff)
                    b_hits += int(b_ok)
                    if a_ok and b_ok:
                        both_r += 1
                    elif a_ok:
                        a_only += 1
                    elif b_ok:
                        b_only += 1
                    else:
                        both_w += 1
            n = len(entries)
            rows.append(
                {
                    "task": task,
                    "kind": kind,
                    "metric_label": eff,
                    "n": n,
                    "a_acc": None if kind == "long_lm" or n == 0 else a_hits / n,
                    "b_acc": None if kind == "long_lm" or not run_b or n == 0 else b_hits / n,
                    "a_bpb": a_bpb_sum / n if n else None,
                    "b_bpb": b_bpb_sum / n if (n and run_b) else None,
                    "both_right": both_r,
                    "a_only": a_only,
                    "b_only": b_only,
                    "both_wrong": both_w,
                    "raw_norm_flips": flips,
                    "audited": audited,
                }
            )
        return {
            "rows": rows,
            "total_audited": total_audited,
            "audit_tag_totals": tag_totals,
        }

    def query_items(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
        self,
        *,
        run_a: str,
        run_b: str = "",
        task: str = "all",
        outcome: str = "all",
        metric_mode: str = "primary",
        tag: str = "",
        sort_mode: str = "index",
        query: str = "",
        seed: int = 42,
        offset: int = 0,
        limit: int = 25,
    ) -> JsonObject:
        """Filter, sort, and paginate paired per-example prediction records."""
        a_map = self._runs.get(run_a, {})
        b_map = self._runs.get(run_b, {}) if run_b else {}
        q_lower = query.strip().lower()
        matched: list[JsonObject] = []

        for key, ra in a_map.items():
            t = str(ra["task"])
            if task not in {"", "all"} and t != task:
                continue
            rb = b_map.get(key)
            eff = _effective_metric(t, metric_mode)
            kind = str(ra["kind"])
            a_ok = _record_correct(ra, eff) if kind != "long_lm" else False
            b_ok = _record_correct(rb, eff) if (rb is not None and kind != "long_lm") else False
            a_bpb = _record_bpb(ra)
            b_bpb = _record_bpb(rb) if rb is not None else a_bpb
            flip = _has_raw_norm_flip(ra) or _has_raw_norm_flip(rb)
            aud = self._audit.get(key)
            aud_tags = cast("list[str]", aud.get("tags", [])) if aud is not None else []

            if tag and tag not in aud_tags:
                continue
            if outcome == "a_wins":
                ok = (a_bpb < b_bpb) if kind == "long_lm" else (a_ok and (rb is None or not b_ok))
                if not ok:
                    continue
            elif outcome == "b_wins":
                ok = (rb is not None and b_bpb < a_bpb) if kind == "long_lm" else (rb is not None and b_ok and not a_ok)
                if not ok:
                    continue
            elif outcome == "disagree":
                if rb is None or (kind != "long_lm" and a_ok == b_ok):
                    continue
            elif outcome == "both_wrong":
                if kind == "long_lm" or a_ok or (rb is not None and b_ok):
                    continue
            elif outcome == "both_right":
                if kind == "long_lm" or not a_ok or (rb is not None and not b_ok):
                    continue
            elif outcome == "raw_norm_flip":
                if not flip:
                    continue
            elif outcome == "audited":
                if aud is None:
                    continue
            elif outcome == "flagged":
                if not any(x != "good_test" for x in aud_tags):
                    continue
            elif outcome == "unaudited" and aud is not None:
                continue

            if q_lower and q_lower not in _searchable_text(ra, aud):
                continue

            matched.append(
                {
                    "key": key,
                    "task": t,
                    "kind": kind,
                    "index": int(cast("int", ra["index"])),
                    "effective_metric": eff,
                    "a_ok": a_ok,
                    "b_ok": b_ok,
                    "a_bpb": a_bpb,
                    "b_bpb": b_bpb if rb is not None else None,
                    "a_margin": _record_margin(ra, eff),
                    "b_margin": _record_margin(rb, eff) if rb is not None else None,
                    "raw_norm_flip": flip,
                    "a": ra,
                    "b": rb,
                    "audit": aud,
                }
            )

        if sort_mode == "confident_miss_a":
            matched.sort(key=lambda r: (bool(r["a_ok"]), float(cast("float", r["a_margin"]))))
        elif sort_mode == "confident_miss_b":
            matched.sort(
                key=lambda r: (
                    r["b"] is None or bool(r["b_ok"]),
                    float(cast("float", r["b_margin"])) if r["b_margin"] is not None else 0.0,
                )
            )
        elif sort_mode == "a_advantage":
            matched.sort(
                key=lambda r: float(cast("float", r["a_bpb"]))
                - float(cast("float", r["b_bpb"]) if r["b_bpb"] is not None else cast("float", r["a_bpb"]))
            )
        elif sort_mode == "b_advantage":
            matched.sort(
                key=lambda r: float(cast("float", r["b_bpb"]) if r["b_bpb"] is not None else cast("float", r["a_bpb"]))
                - float(cast("float", r["a_bpb"]))
            )
        elif sort_mode == "hardest":
            matched.sort(key=lambda r: -float(cast("float", r["a_bpb"])))
        elif sort_mode == "random":
            matched.sort(
                key=lambda r: hashlib.blake2b(f"{seed}:{r['key']}".encode(), digest_size=8).digest()
            )

        safe_offset = max(0, offset)
        safe_limit = max(1, min(100, limit))
        return {
            "total": len(matched),
            "offset": safe_offset,
            "limit": safe_limit,
            "items": matched[safe_offset : safe_offset + safe_limit],
        }


@final
class LocalAROGenerator:
    """Lazy-loaded local CPU generator for interactive live ARO completions."""

    def __init__(self, ckpt_path: Path, tokenizer_path: Path) -> None:
        """Store checkpoint and tokenizer paths; weights load on first generation request."""
        self.ckpt_path = ckpt_path
        self.tokenizer_path = tokenizer_path
        self._lock = threading.Lock()
        self._model: AROLanguageModel | None = None
        self._session: StaticInferenceSession | None = None
        self._tok: Tokenizer | None = None

    @property
    def available(self) -> bool:
        """Whether both the local ARO checkpoint and tokenizer exist on disk."""
        return self.ckpt_path.is_file() and self.tokenizer_path.is_file()

    def stream_generate(  # noqa: PLR0913, PLR0914, PLR0915
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
        chat_mode: bool = False,
    ) -> Iterator[JsonObject]:
        """Yield incremental token updates from the local ARO checkpoint using KV-cached decode."""
        if not self.available:
            raise FileNotFoundError(
                f"Local ARO checkpoint ({self.ckpt_path}) or tokenizer ({self.tokenizer_path}) not found."
            )
        import torch  # noqa: PLC0415

        from aro.data.chat_format import (  # noqa: PLC0415
            EOD_ID,
            IM_END_ID,
            ChatTurn,
            render_generation_prefix,
        )
        from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415
        from aro.inference import StaticInferenceSession  # noqa: PLC0415
        from aro.models.checkpoint import load_checkpoint  # noqa: PLC0415
        from aro.nn_utils import sample_from_probs  # noqa: PLC0415

        with self._lock:
            if self._model is None or self._tok is None or self._session is None:
                loaded = load_checkpoint(self.ckpt_path)
                self._model = loaded.model.eval()
                self._session = StaticInferenceSession(self._model)
                summary = loaded.payload.get("summary")
                ckpt_tok_sha = (
                    str(cast("dict[str, object]", summary)["tokenizer_hash"])
                    if isinstance(summary, dict) and cast("dict[str, object]", summary).get("tokenizer_hash")
                    else None
                )
                self._tok = load_verified_tokenizer(
                    self.tokenizer_path,
                    expected_sha256=ckpt_tok_sha,
                    expected_vocab_size=self._model.cfg.vocab_size,
                    expected_eod_id=self._model.cfg.eod_token_id,
                )
            tok = self._tok
            model = self._model
            session = self._session
            if chat_mode:
                p_ids = list(render_generation_prefix(tok, (ChatTurn(role="user", content=prompt),)))
                stop_ids = {EOD_ID, IM_END_ID}
            else:
                p_ids = tok.encode(prompt, add_special_tokens=False).ids
                stop_ids = {EOD_ID}
            if not p_ids:
                raise ValueError("Prompt must contain at least one token.")
            max_len = model.cfg.max_seq_len
            p_trim = p_ids[-max_len:]
            n_new = max(1, min(384, max_new_tokens, max(1, max_len - len(p_trim))))
            inp = torch.tensor([p_trim], dtype=torch.long)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            temp = max(0.0, min(2.0, temperature))
            greedy = temp <= 0.0
            tk = max(1, min(200, top_k))

            t0 = time.perf_counter()
            cont_ids: list[int] = []
            stop_tok: int | None = None
            with torch.inference_mode():
                pts, state = session.prefill_points(inp, max_capacity=inp.shape[1] + n_new)
                for step in range(n_new):
                    probs = session.probs_from_points(pts, temperature=1.0 if greedy else temp).squeeze(1)
                    next_tok = sample_from_probs(probs, greedy=greedy, top_k=tk, generator=gen)
                    tid = int(next_tok.item())
                    if tid in stop_ids:
                        stop_tok = tid
                        break
                    cont_ids.append(tid)
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    yield {
                        "event": "token",
                        "completion": tok.decode(cont_ids),
                        "tokens": len(cont_ids),
                        "elapsed_s": round(elapsed, 2),
                        "tok_per_s": round(len(cont_ids) / elapsed, 1),
                    }
                    if step + 1 < n_new:
                        pts = session.decode_step_points(next_tok, state)
            elapsed = max(1e-6, time.perf_counter() - t0)
            yield {
                "event": "model_done",
                "prompt": prompt,
                "completion": tok.decode(cont_ids),
                "tokens": len(cont_ids),
                "stopped_on_eod": stop_tok is not None,
                "stop_token_id": stop_tok,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": round(len(cont_ids) / elapsed, 1),
            }

    def generate(  # noqa: PLR0913
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
        chat_mode: bool = False,
    ) -> JsonObject:
        """Generate a continuation from the local ARO checkpoint on CPU."""
        final_ev: JsonObject = {}
        for ev in self.stream_generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            chat_mode=chat_mode,
        ):
            final_ev = ev
        return {k: v for k, v in final_ev.items() if k != "event"}


@final
class LocalOLMo3Generator:
    """Lazy-loaded pure-PyTorch CPU generator for OLMo 3 checkpoints (KV-cached, zero HF deps)."""

    def __init__(self, ckpt_path: Path, tokenizer_path: Path) -> None:
        """Store checkpoint and tokenizer paths; weights load on first generation request."""
        self.ckpt_path = ckpt_path
        self.tokenizer_path = tokenizer_path
        self._lock = threading.Lock()
        self._sd: dict[str, Tensor] | None = None
        self._tok: Tokenizer | None = None

    @property
    def available(self) -> bool:
        """Whether both the local OLMo 3 checkpoint and tokenizer exist on disk."""
        return self.ckpt_path.is_file() and self.tokenizer_path.is_file()

    def stream_generate(  # noqa: PLR0914, PLR0915
        self, prompt: str, *, max_new_tokens: int, temperature: float, top_k: int, seed: int
    ) -> Iterator[JsonObject]:
        """Yield incremental token updates from the local OLMo 3 checkpoint on CPU with KV caching."""
        if not self.available:
            raise FileNotFoundError(
                f"Local OLMo 3 checkpoint ({self.ckpt_path}) or tokenizer ({self.tokenizer_path}) not found."
            )
        import torch  # noqa: PLC0415
        from torch.nn import functional as fn  # noqa: PLC0415

        from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415
        from aro.nn_utils import sample_from_probs  # noqa: PLC0415

        def rms(x: Tensor, w: Tensor) -> Tensor:
            return (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w

        inv_freq = 1.0 / (500_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

        def apply_rope(x: Tensor, pos: Tensor) -> Tensor:
            freqs = torch.outer(pos.float(), inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            c, s = emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]
            return x * c + torch.cat([-x[..., 32:], x[..., :32]], dim=-1) * s

        with self._lock:
            if self._sd is None or self._tok is None:
                ckpt = cast(
                    "dict[str, object]",
                    torch.load(self.ckpt_path, map_location="cpu", weights_only=True),
                )
                ckpt_tok_sha = str(ckpt["tokenizer_sha256"]) if ckpt.get("tokenizer_sha256") else None
                self._sd = cast("dict[str, Tensor]", ckpt["model_state"])
                emb_w = self._sd.get("model.embed_tokens.weight")
                exp_v = int(emb_w.shape[0]) if emb_w is not None else None
                adj_man = self.tokenizer_path.parent / "manifest.json"
                is_v5 = adj_man.is_file() and (
                    cast("dict[str, object]", json.loads(adj_man.read_text(encoding="utf-8"))).get("schema")
                    == "sota_v5"
                )
                if is_v5 and not ckpt_tok_sha:
                    raise ValueError("v5 OLMo checkpoint missing mandatory tokenizer_sha256 provenance")
                from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415

                self._tok = load_verified_tokenizer(
                    self.tokenizer_path,
                    expected_sha256=ckpt_tok_sha,
                    expected_vocab_size=exp_v,
                    expected_special_tokens=V5_SPECIAL_TOKENS if is_v5 else None,
                )
            tok = self._tok
            sd = self._sd
            p_ids = tok.encode(prompt, add_special_tokens=False).ids
            if not p_ids:
                raise ValueError("Prompt must contain at least one token.")
            n_new = max(1, min(384, max_new_tokens))
            inp = torch.tensor([p_ids[-2048:]], dtype=torch.long)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            temp = max(0.0, min(2.0, temperature))
            tk = max(1, min(200, top_k))

            k_cache: list[Tensor | None] = [None] * 16
            v_cache: list[Tensor | None] = [None] * 16

            def step_forward(token_ids: Tensor, start_pos: int) -> Tensor:  # noqa: PLR0914
                bsz, tlen = token_ids.shape
                x = fn.embedding(token_ids, sd["model.embed_tokens.weight"])
                pos = torch.arange(start_pos, start_pos + tlen)
                for i in range(16):
                    p = f"model.layers.{i}"
                    q = (
                        rms(fn.linear(x, sd[f"{p}.self_attn.q_proj.weight"]), sd[f"{p}.self_attn.q_norm.weight"])
                        .view(bsz, tlen, 12, 64)
                        .transpose(1, 2)
                    )
                    k = (
                        rms(fn.linear(x, sd[f"{p}.self_attn.k_proj.weight"]), sd[f"{p}.self_attn.k_norm.weight"])
                        .view(bsz, tlen, 12, 64)
                        .transpose(1, 2)
                    )
                    v = fn.linear(x, sd[f"{p}.self_attn.v_proj.weight"]).view(bsz, tlen, 12, 64).transpose(1, 2)
                    q, k = apply_rope(q, pos), apply_rope(k, pos)
                    prev_k, prev_v = k_cache[i], v_cache[i]
                    k_all = k if prev_k is None else torch.cat([prev_k, k], dim=2)
                    v_all = v if prev_v is None else torch.cat([prev_v, v], dim=2)
                    is_sliding = (i % 4) != 3
                    if is_sliding and k_all.shape[2] > 512 and tlen == 1:
                        k_all = k_all[:, :, -512:]
                        v_all = v_all[:, :, -512:]
                    k_cache[i], v_cache[i] = k_all, v_all
                    if tlen > 1:
                        diff = pos[:, None] - pos[None, :]
                        mask = ((diff >= 0) & (diff < 512)) if is_sliding else (diff >= 0)
                        a = fn.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask.unsqueeze(0).unsqueeze(0))
                    else:
                        a = fn.scaled_dot_product_attention(q, k_all, v_all)
                    a_flat = a.transpose(1, 2).reshape(bsz, tlen, 768)
                    x += rms(
                        fn.linear(a_flat, sd[f"{p}.self_attn.o_proj.weight"]),
                        sd[f"{p}.post_attention_layernorm.weight"],
                    )
                    g = fn.silu(fn.linear(x, sd[f"{p}.mlp.gate_proj.weight"])) * fn.linear(
                        x, sd[f"{p}.mlp.up_proj.weight"]
                    )
                    x += rms(
                        fn.linear(g, sd[f"{p}.mlp.down_proj.weight"]),
                        sd[f"{p}.post_feedforward_layernorm.weight"],
                    )
                return fn.linear(rms(x[:, -1:, :], sd["model.norm.weight"]), sd["lm_head.weight"])[:, 0, :]

            t0 = time.perf_counter()
            cont_ids: list[int] = []
            stopped_eod = False
            with torch.inference_mode():
                logits = step_forward(inp, 0)
                cur_pos = inp.shape[1]
                for _ in range(n_new):
                    if temp <= 0.0:
                        next_id = logits.argmax(dim=-1, keepdim=True)
                    else:
                        probs = torch.softmax(logits / temp, dim=-1)
                        next_id = sample_from_probs(probs, top_k=tk, generator=gen)
                    tid = int(next_id.item())
                    if tid == 0:
                        stopped_eod = True
                        break
                    cont_ids.append(tid)
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    yield {
                        "event": "token",
                        "completion": tok.decode(cont_ids),
                        "tokens": len(cont_ids),
                        "elapsed_s": round(elapsed, 2),
                        "tok_per_s": round(len(cont_ids) / elapsed, 1),
                    }
                    if len(cont_ids) < n_new:
                        logits = step_forward(next_id, cur_pos)
                        cur_pos += 1
            elapsed = max(1e-6, time.perf_counter() - t0)
            yield {
                "event": "model_done",
                "prompt": prompt,
                "completion": tok.decode(cont_ids),
                "tokens": len(cont_ids),
                "stopped_on_eod": stopped_eod,
                "stop_token_id": 0 if stopped_eod else None,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": round(len(cont_ids) / elapsed, 1),
            }

    def generate(
        self, prompt: str, *, max_new_tokens: int, temperature: float, top_k: int, seed: int
    ) -> JsonObject:
        """Generate a continuation from the local OLMo 3 checkpoint on CPU with KV caching."""
        final_ev: JsonObject = {}
        for ev in self.stream_generate(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, seed=seed
        ):
            final_ev = ev
        return {k: v for k, v in final_ev.items() if k != "event"}


@dataclass(frozen=True, slots=True)
class _GenerateRequest:
    prompt: str
    which: str
    max_new_tokens: int
    temperature: float
    top_k: int
    seed: int
    chat_mode: bool


def _parse_generate_request(raw: dict[str, object]) -> _GenerateRequest:
    return _GenerateRequest(
        prompt=str(raw.get("prompt", "")),
        which=str(raw.get("model", "aro717_21b")),
        max_new_tokens=int(cast("int", raw.get("max_new_tokens", 160))),
        temperature=float(cast("float", raw.get("temperature", 0.7))),
        top_k=int(cast("int", raw.get("top_k", 40))),
        seed=int(cast("int", raw.get("seed", 42))),
        chat_mode=bool(raw.get("chat_mode")),
    )


@dataclass(frozen=True, slots=True)
class _PlaygroundGenerators:
    aro717_21b: LocalAROGenerator
    aro717: LocalAROGenerator
    aro: LocalAROGenerator
    olmo: LocalOLMo3Generator


def _run_generate_request(raw: dict[str, object], gens: _PlaygroundGenerators) -> JsonObject:
    req = _parse_generate_request(raw)
    out_res: JsonObject = {"prompt": req.prompt, "chat_mode": req.chat_mode}
    if req.which in {"aro717_21b", "aro717_21b_vs_7b", "aro717_21b_vs_olmo3", "all"}:
        out_res["aro717_21b"] = gens.aro717_21b.generate(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
            chat_mode=req.chat_mode,
        )
    if req.which in {"aro717", "aro717_21b_vs_7b", "aro717_vs_aro", "aro717_vs_olmo3", "all"}:
        out_res["aro717"] = gens.aro717.generate(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
            chat_mode=req.chat_mode,
        )
    if req.which in {"aro", "both", "aro717_vs_aro", "all"}:
        out_res["aro"] = gens.aro.generate(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )
    if req.which in {"olmo3", "both", "aro717_21b_vs_olmo3", "aro717_vs_olmo3", "all"}:
        out_res["olmo3"] = gens.olmo.generate(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )
    return out_res


def _iter_stream_generate_request(raw: dict[str, object], gens: _PlaygroundGenerators) -> Iterator[JsonObject]:
    req = _parse_generate_request(raw)
    targets: list[tuple[str, Iterator[JsonObject]]] = []
    if req.which in {"aro717_21b", "aro717_21b_vs_7b", "aro717_21b_vs_olmo3", "all"}:
        targets.append(
            (
                "aro717_21b",
                gens.aro717_21b.stream_generate(
                    req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                    chat_mode=req.chat_mode,
                ),
            )
        )
    if req.which in {"aro717", "aro717_21b_vs_7b", "aro717_vs_aro", "aro717_vs_olmo3", "all"}:
        targets.append(
            (
                "aro717",
                gens.aro717.stream_generate(
                    req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                    chat_mode=req.chat_mode,
                ),
            )
        )
    if req.which in {"aro", "both", "aro717_vs_aro", "all"}:
        targets.append(
            (
                "aro",
                gens.aro.stream_generate(
                    req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                ),
            )
        )
    if req.which in {"olmo3", "both", "aro717_21b_vs_olmo3", "aro717_vs_olmo3", "all"}:
        targets.append(
            (
                "olmo3",
                gens.olmo.stream_generate(
                    req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                ),
            )
        )
    yield {
        "event": "start",
        "prompt": req.prompt,
        "models": [name for name, _ in targets],
        "chat_mode": req.chat_mode,
    }
    for name, stream in targets:
        yield {"event": "model_start", "model": name}
        for ev in stream:
            yield {**ev, "model": name}
    yield {"event": "done"}


def _make_handler(
    store: EvalStore,
    ui_html_path: Path,
    gens: _PlaygroundGenerators,
) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            _ = self.wfile.write(body)

        def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            def first(k: str, d: str = "") -> str:
                return qs.get(k, [d])[0]

            if parsed.path in {"/", "/index.html"}:
                self._send_bytes(ui_html_path.read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/meta":
                def_a, def_b = store.default_pair()
                self._send_json(
                    {
                        "runs": store.run_ids,
                        "default_run_a": def_a,
                        "default_run_b": def_b,
                        "tasks": store.tasks_for(def_a),
                        "audit_tags": list(AUDIT_TAGS),
                        "playground_aro717_21b_available": gens.aro717_21b.available,
                        "playground_aro717_available": gens.aro717.available,
                        "playground_aro_available": gens.aro.available,
                        "playground_olmo3_available": gens.olmo.available,
                    }
                )
                return
            if parsed.path == "/api/summary":
                self._send_json(
                    store.summary(first("run_a"), first("run_b"), first("metric", "primary"))
                )
                return
            if parsed.path == "/api/generations":
                self._send_json(store.generations_payload())
                return
            if parsed.path == "/api/items":
                self._send_json(
                    store.query_items(
                        run_a=first("run_a"),
                        run_b=first("run_b"),
                        task=first("task", "all"),
                        outcome=first("filter", "all"),
                        metric_mode=first("metric", "primary"),
                        tag=first("tag", ""),
                        sort_mode=first("sort", "index"),
                        query=first("q", ""),
                        seed=int(first("seed", "42")),
                        offset=int(first("offset", "0")),
                        limit=int(first("limit", "25")),
                    )
                )
                return
            if parsed.path == "/api/export_audit":
                body = store.audit_json_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="audit_notes.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                _ = self.wfile.write(body)
                return
            self._send_json({"error": f"Unknown path: {parsed.path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = cast("dict[str, object]", json.loads(self.rfile.read(length).decode("utf-8")))
            if parsed.path == "/api/audit":
                key = str(raw["key"])
                tags = [str(x) for x in cast("list[object]", raw.get("tags", []))]
                note = str(raw.get("note", ""))
                rec = store.update_audit(key, tags, note)
                self._send_json({"ok": True, "record": rec})
                return
            if parsed.path == "/api/generate":
                try:
                    out_res = _run_generate_request(raw, gens)
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(out_res)
                return
            if parsed.path == "/api/generate_stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    for ev in _iter_stream_generate_request(raw, gens):
                        _ = self.wfile.write((json.dumps(ev) + "\n").encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (FileNotFoundError, ValueError) as exc:
                    _ = self.wfile.write((json.dumps({"event": "error", "error": str(exc)}) + "\n").encode("utf-8"))
                    self.wfile.flush()
                return
            self._send_json({"error": f"Unknown path: {parsed.path}"}, HTTPStatus.NOT_FOUND)

    return _Handler


def main() -> None:
    """Launch the local Eval Explorer HTTP server."""
    parser = argparse.ArgumentParser(description="Interactive Eval Explorer for public benchmark traces.")
    _ = parser.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    _ = parser.add_argument("--aro717-21b-checkpoint", type=Path, default=_DEFAULT_ARO717_21B_CKPT)
    _ = parser.add_argument("--aro717-checkpoint", type=Path, default=_DEFAULT_ARO717_CKPT)
    _ = parser.add_argument("--aro-checkpoint", type=Path, default=_DEFAULT_ARO_CKPT)
    _ = parser.add_argument("--olmo3-checkpoint", type=Path, default=_DEFAULT_OLMO3_CKPT)
    _ = parser.add_argument("--tokenizer", type=Path, default=_DEFAULT_TOKENIZER)
    _ = parser.add_argument("--v5-tokenizer", type=Path, default=_DEFAULT_V5_TOKENIZER)
    _ = parser.add_argument("--host", default="127.0.0.1")
    _ = parser.add_argument("--port", type=int, default=8765)
    _ = parser.add_argument("--open", action="store_true", help="Open the UI in your default browser.")
    args = parser.parse_args()

    store = EvalStore(cast("Path", args.results_dir))
    if not store.run_ids:
        raise SystemExit(
            f"No predictions.jsonl.gz files found under {store.results_dir}. "
            + "Run public_eval.py with --save-predictions first."
        )
    gens = _PlaygroundGenerators(
        aro717_21b=LocalAROGenerator(cast("Path", args.aro717_21b_checkpoint), cast("Path", args.v5_tokenizer)),
        aro717=LocalAROGenerator(cast("Path", args.aro717_checkpoint), cast("Path", args.v5_tokenizer)),
        aro=LocalAROGenerator(cast("Path", args.aro_checkpoint), cast("Path", args.tokenizer)),
        olmo=LocalOLMo3Generator(cast("Path", args.olmo3_checkpoint), cast("Path", args.tokenizer)),
    )
    host = cast("str", args.host)
    port = cast("int", args.port)
    open_browser = cast("bool", args.open)
    server = ThreadingHTTPServer((host, port), _make_handler(store, _UI_HTML_PATH, gens))
    url = f"http://{host}:{port}/"
    _ = sys.stdout.write(
        f"[eval_explorer] Loaded {len(store.run_ids)} run(s): {', '.join(store.run_ids)}\n"
        + f"[eval_explorer] Live CPU playground: ARO717-21B={'ready' if gens.aro717_21b.available else 'unavailable'}, "
        + f"ARO717-7B={'ready' if gens.aro717.available else 'unavailable'}, "
        + f"ARO150={'ready' if gens.aro.available else 'unavailable'}, "
        + f"OLMo3={'ready' if gens.olmo.available else 'unavailable'}\n"
        + f"[eval_explorer] Serving at {url} (Ctrl-C to stop)\n"
    )
    _ = sys.stdout.flush()
    if open_browser:
        _ = webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _ = sys.stdout.write("\n[eval_explorer] Stopped.\n")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
