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
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast, final, override
from urllib.parse import parse_qs, urlparse

from aro.data.scaling_corpus import atomic_write_json

type JsonObject = dict[str, object]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS_DIR = _REPO_ROOT / "results/public_evals"
_UI_HTML_PATH = Path(__file__).resolve().with_name("eval_explorer_ui.html")

_PRIMARY_METRIC_BY_TASK: dict[str, str] = {
    "lambada_openai": "raw",
    "hellaswag": "norm",
    "piqa": "norm",
    "arc_easy": "raw",
    "arc_challenge": "norm",
    "sciq": "raw",
    "winogrande": "raw",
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
_VALID_TAG_IDS = frozenset(t["id"] for t in AUDIT_TAGS)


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
        self._order: dict[str, list[str]] = {}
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
        self._order.clear()
        if not self.results_dir.is_dir():
            return
        for path in sorted(self.results_dir.glob("*/predictions.jsonl.gz")):
            run_id = path.parent.name
            by_key: dict[str, JsonObject] = {}
            keys: list[str] = []
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = cast("JsonObject", json.loads(stripped))
                    key = _item_key(str(rec["task"]), int(cast("int", rec["index"])))
                    by_key[key] = rec
                    keys.append(key)
            self._runs[run_id] = by_key
            self._order[run_id] = keys

    @property
    def run_ids(self) -> list[str]:
        """Sorted list of loaded run IDs."""
        return sorted(self._runs)

    def default_pair(self) -> tuple[str, str]:
        """Pick default Model A / Model B runs (preferring ARO 3B vs OLMo 3)."""
        ids = self.run_ids
        if not ids:
            return "", ""
        aro = next((r for r in ids if "aro" in r and "3b" in r), ids[0])
        olmo = next((r for r in ids if "olmo3" in r and r != aro), "")
        if not olmo and len(ids) > 1:
            olmo = next(r for r in ids if r != aro)
        return aro, olmo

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

    def summary(self, run_a: str, run_b: str, metric_mode: str) -> JsonObject:  # noqa: PLR0912, PLR0914, PLR0915
        """Build per-task head-to-head accuracy, BPB, contingency, and audit counts."""
        a_map = self._runs.get(run_a, {})
        b_map = self._runs.get(run_b, {}) if run_b else {}
        tasks = self.tasks_for(run_a)
        rows: list[JsonObject] = []
        tag_totals: dict[str, int] = {t["id"]: 0 for t in AUDIT_TAGS}
        total_audited = 0

        for task in tasks:
            eff = _effective_metric(task, metric_mode)
            keys = [k for k in self._order.get(run_a, []) if str(a_map[k]["task"]) == task]
            kind = str(a_map[keys[0]]["kind"]) if keys else "choice"
            both_r = a_only = b_only = both_w = flips = audited = 0
            a_hits = b_hits = 0
            a_bpb_sum = b_bpb_sum = 0.0
            for key in keys:
                ra = a_map[key]
                rb = b_map.get(key)
                a_bpb_sum += _record_bpb(ra)
                if rb is not None:
                    b_bpb_sum += _record_bpb(rb)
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
                        if _record_bpb(ra) < _record_bpb(rb):
                            a_only += 1
                        elif _record_bpb(rb) < _record_bpb(ra):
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
            n = len(keys)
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

        for key in self._order.get(run_a, []):
            ra = a_map[key]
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


def _make_handler(store: EvalStore, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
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
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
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
                    }
                )
                return
            if parsed.path == "/api/summary":
                self._send_json(
                    store.summary(first("run_a"), first("run_b"), first("metric", "primary"))
                )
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
            if parsed.path != "/api/audit":
                self._send_json({"error": f"Unknown path: {parsed.path}"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = cast("dict[str, object]", json.loads(self.rfile.read(length).decode("utf-8")))
            key = str(raw["key"])
            tags = [str(x) for x in cast("list[object]", raw.get("tags", []))]
            note = str(raw.get("note", ""))
            rec = store.update_audit(key, tags, note)
            self._send_json({"ok": True, "record": rec})

    return _Handler


def main() -> None:
    """Launch the local Eval Explorer HTTP server."""
    parser = argparse.ArgumentParser(description="Interactive Eval Explorer for public benchmark traces.")
    _ = parser.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    _ = parser.add_argument("--host", default="127.0.0.1")
    _ = parser.add_argument("--port", type=int, default=8765)
    _ = parser.add_argument("--open", action="store_true", help="Open the UI in your default browser.")
    args = parser.parse_args()

    results_dir = cast("Path", args.results_dir)
    host = cast("str", args.host)
    port = cast("int", args.port)
    open_browser = cast("bool", args.open)

    store = EvalStore(results_dir)
    if not store.run_ids:
        raise SystemExit(
            f"No predictions.jsonl.gz files found under {results_dir}. "
            + "Run public_eval.py or modal_train_olmo3.py with --save-predictions first."
        )
    html_bytes = _UI_HTML_PATH.read_bytes()
    server = ThreadingHTTPServer((host, port), _make_handler(store, html_bytes))
    url = f"http://{host}:{port}/"
    _ = sys.stdout.write(
        f"[eval_explorer] Loaded {len(store.run_ids)} run(s): {', '.join(store.run_ids)}\n"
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
