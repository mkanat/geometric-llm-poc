"""Generate matched multi-paragraph side-by-side completions from ARO 717M 21B and OLMo 3 3B locally on CPU.

Reuses `LocalAROGenerator` and `LocalOLMo3Generator` from `tools/eval_explorer.py` (zero HF
dependencies, zero cloud cost) and saves `results/public_evals/generations_21b_vs_olmo3.json`.

Usage:
  uv run python tools/generate_compare.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast

import torch

from aro.data.scaling_corpus import atomic_write_json, load_verified_tokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.eval_explorer import LocalAROGenerator, LocalOLMo3Generator  # noqa: E402

_DEFAULT_ARO_CKPT = _REPO_ROOT / "tmp/aro_717m_cd2_21b_cooled.pt"
_DEFAULT_OLMO3_CKPT = _REPO_ROOT / "tmp/olmo3_3b_cooled.pt"
_DEFAULT_TOKENIZER = _REPO_ROOT / "tmp/sota_v4_tokenizer.json"
_DEFAULT_ARO_TOKENIZER = _REPO_ROOT / "tmp/sota_v5_tokenizer.json"
_DEFAULT_OUT = _REPO_ROOT / "results/public_evals/generations_21b_vs_olmo3.json"

_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "sci_photosynthesis",
        "category": "Science",
        "title": "Photosynthesis explanation",
        "prompt": "Photosynthesis is the biological process by which plants, algae, and certain bacteria convert sunlight into chemical energy. Inside the chloroplasts,",
    },
    {
        "id": "sci_black_holes",
        "category": "Science",
        "title": "Black holes & event horizons",
        "prompt": "A black hole is a region of spacetime where gravity is so intense that nothing, not even light, can escape past the event horizon. Astronomers detect black holes by",
    },
    {
        "id": "sci_antibiotics",
        "category": "Science",
        "title": "Antibiotic resistance",
        "prompt": "Antibiotics revolutionized twentieth-century medicine by turning once-fatal bacterial infections into treatable conditions. However, overusing antibiotics has led to",
    },
    {
        "id": "hist_apollo11",
        "category": "History",
        "title": "Apollo 11 Moon landing",
        "prompt": "In July 1969, astronauts Neil Armstrong, Buzz Aldrin, and Michael Collins launched aboard Apollo 11 toward the Moon. After entering lunar orbit,",
    },
    {
        "id": "hist_printing_press",
        "category": "History",
        "title": "Gutenberg printing press",
        "prompt": "Around 1440, Johannes Gutenberg introduced movable-type printing to Europe. Within a few decades, the printing press transformed society because",
    },
    {
        "id": "fiction_clockmaker",
        "category": "Fiction",
        "title": "The mountain clockmaker",
        "prompt": "Once upon a time in a quiet mountain village, a young clockmaker named Clara discovered a brass pocket watch buried beneath the floorboards of her workshop. When she wound the spring,",
    },
    {
        "id": "fiction_lighthouse",
        "category": "Fiction",
        "title": "Storm at the lighthouse",
        "prompt": "The rain hammered against the glass dome of the lighthouse as Marcus checked the barometer. It had dropped twelve millibars since noon. Far out beyond the breakwater, a faint red flare rose into the fog,",
    },
    {
        "id": "fiction_detective",
        "category": "Fiction",
        "title": "Locked-room mystery",
        "prompt": "Inspector Vance stepped into the study and immediately noticed two things: the window was latched from the inside, and the grandfather clock had stopped at exactly 11:14. He knelt beside the desk and",
    },
    {
        "id": "dialogue_bakery",
        "category": "Dialogue",
        "title": "Two friends opening a bakery",
        "prompt": '"Are you sure we have enough flour for the Saturday rush?" Elena asked, wiping her hands on her apron.\n"Relax," Sam replied, glancing at the shelves. "',
    },
    {
        "id": "code_fibonacci",
        "category": "Python Code",
        "title": "Fibonacci function",
        "prompt": 'def fibonacci(n: int) -> list[int]:\n    """Return a list containing the first n Fibonacci numbers."""\n    if n <= 0:\n        return []\n',
    },
    {
        "id": "code_binary_search",
        "category": "Python Code",
        "title": "Binary search implementation",
        "prompt": 'def binary_search(nums: list[int], target: int) -> int:\n    """Return the index of target in sorted list nums, or -1 if not found."""\n    left, right = 0, len(nums) - 1\n',
    },
    {
        "id": "math_word_problem",
        "category": "Reasoning / Math",
        "title": "Train distance problem",
        "prompt": "Problem: A train leaves Chicago at 9:00 AM traveling east at 60 miles per hour. Two hours later, a second train leaves the same station traveling east on a parallel track at 90 miles per hour. When will the second train catch up to the first?\n\nSolution: Let's solve this step by step.\n",
    },
    {
        "id": "reasoning_essay",
        "category": "Essay",
        "title": "Why cities form near rivers",
        "prompt": "Throughout human history, many of the world's largest cities have grown up along major rivers. There are three main reasons for this geographic pattern. First,",
    },
    {
        "id": "recall_long_needle",
        "category": "Long-Context Recall",
        "title": "Buried fact recall (~650 tokens back)",
        "prompt": (
            "Field Expedition Log — Northern Archipelago Survey, Entry 1.\n"
            + "The primary radio callsign assigned to the coastal research vessel is SILVER-HERON-7, "
            + "and the lead marine biologist on board is Dr. Nadia Okafor. Her team is mapping cold-water "
            + "coral reefs along the eastern shelf using autonomous gliders.\n\n"
            + (
                "During the third week of the survey, weather buoys recorded steady westerly swells between "
                + "two and three meters, accompanied by intermittent fog banks that drifted across the outer "
                + "channels shortly after dawn. Salinity measurements from the surface sensors remained stable "
                + "at thirty-four parts per thousand, while subsurface thermistors detected a mild cold layer "
                + "descending below forty meters each afternoon. Deck crews inspected the winch cables, "
                + "recalibrated the acoustic transponders, and logged routine sightings of migrating shearwaters "
                + "and harbor porpoises near the basalt headlands. Sample jars were labeled by depth and stored "
                + "in chilled lockers for transport back to the mainland laboratory at the end of the month.\n\n"
            )
            * 4
            + "Entry 12 — Final Summary.\n"
            + "Before transmitting the final dataset back to headquarters, the duty officer checked the log "
            + "to confirm the ship's radio callsign, which was"
        ),
    },
)


def _run_model_worker(
    args: tuple[str, str, str, list[dict[str, str]], int, int],
) -> tuple[str, dict[str, dict[str, str]]]:
    model_kind, ckpt_str, tok_str, prompts, max_new, threads = args
    torch.set_num_threads(threads)
    ckpt_p = Path(ckpt_str)
    tok_p = Path(tok_str)
    gen: LocalAROGenerator | LocalOLMo3Generator = (
        LocalAROGenerator(ckpt_p, tok_p)
        if model_kind == "aro"
        else LocalOLMo3Generator(ckpt_p, tok_p)
    )
    modes: tuple[tuple[str, float, int, int], ...] = (
        ("sampled", 0.7, 40, 42),
        ("greedy", 0.0, 1, 42),
    )
    out: dict[str, dict[str, str]] = {}
    for p in prompts:
        pid = p["id"]
        out[pid] = {}
        for m_name, temp, top_k, seed in modes:
            res = gen.generate(p["prompt"], max_new_tokens=max_new, temperature=temp, top_k=top_k, seed=seed)
            out[pid][m_name] = str(res["completion"])
    return model_kind, out


def _append_wikitext_prompts(
    prompts: list[dict[str, str]], tok_path: Path, max_new: int
) -> list[dict[str, str]]:
    """Append up to 2 real WikiText-103 articles if cached under `tmp/public_eval_cache/`."""
    wt_path = _REPO_ROOT / "tmp/public_eval_cache/wikitext103.json"
    if not wt_path.is_file():
        return prompts
    tok = load_verified_tokenizer(tok_path)
    wt_raw = cast("dict[str, object]", json.loads(wt_path.read_text(encoding="utf-8")))
    wt_items = cast("list[dict[str, object]]", wt_raw.get("items", []))
    out = list(prompts)
    added = 0
    for idx, row in enumerate(wt_items):
        text = str(row["text"])
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= 950:
            title = text.splitlines()[0].strip("= ").strip() or f"WikiText doc #{idx}"
            out.append(
                {
                    "id": f"wikitext_doc_{idx}",
                    "category": "WikiText-103 Continuation",
                    "title": f"Wikipedia: {title[:60]} (~750 tok ctx)",
                    "prompt": tok.decode(ids[:750]),
                    "reference": tok.decode(ids[750 : 750 + max_new]),
                }
            )
            added += 1
            if added >= 2:
                break
    return out


def main() -> None:  # noqa: PLR0914
    """Generate 14-16 side-by-side ARO vs OLMo 3 completions locally on CPU in parallel."""
    parser = argparse.ArgumentParser(description="Generate side-by-side ARO vs OLMo 3 completions on CPU.")
    _ = parser.add_argument("--aro-checkpoint", type=Path, default=_DEFAULT_ARO_CKPT)
    _ = parser.add_argument("--olmo3-checkpoint", type=Path, default=_DEFAULT_OLMO3_CKPT)
    _ = parser.add_argument("--tokenizer", type=Path, default=_DEFAULT_TOKENIZER)
    _ = parser.add_argument("--aro-tokenizer", type=Path, default=_DEFAULT_ARO_TOKENIZER)
    _ = parser.add_argument("--olmo3-tokenizer", type=Path, default=None)
    _ = parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    _ = parser.add_argument("--max-new-tokens", type=int, default=160)
    _ = parser.add_argument("--threads-per-worker", type=int, default=8)
    args = parser.parse_args()

    t0 = time.monotonic()
    aro_ckpt = cast("Path", args.aro_checkpoint)
    olmo_ckpt = cast("Path", args.olmo3_checkpoint)
    tok_path = cast("Path", args.tokenizer)
    aro_tok = cast("Path", args.aro_tokenizer)
    olmo_tok = cast("Path | None", args.olmo3_tokenizer) or tok_path
    out_path = cast("Path", args.out)
    max_new = cast("int", args.max_new_tokens)
    threads = cast("int", args.threads_per_worker)

    prompts = _append_wikitext_prompts(list(_PROMPTS), aro_tok, max_new)
    mid = len(prompts) // 2
    jobs: list[tuple[str, str, str, list[dict[str, str]], int, int]] = [
        ("aro", str(aro_ckpt), str(aro_tok), prompts[:mid], max_new, threads),
        ("aro", str(aro_ckpt), str(aro_tok), prompts[mid:], max_new, threads),
        ("olmo3", str(olmo_ckpt), str(olmo_tok), prompts[:mid], max_new, threads),
        ("olmo3", str(olmo_ckpt), str(olmo_tok), prompts[mid:], max_new, threads),
    ]
    merged: dict[str, dict[str, dict[str, str]]] = {"aro": {}, "olmo3": {}}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for kind, part in pool.map(_run_model_worker, jobs):
            merged[kind].update(part)

    items: list[dict[str, object]] = [
        {
            "id": p["id"],
            "category": p["category"],
            "title": p["title"],
            "prompt": p["prompt"],
            "reference": p.get("reference"),
            "aro": merged["aro"][p["id"]],
            "olmo3": merged["olmo3"][p["id"]],
        }
        for p in prompts
    ]

    payload: dict[str, object] = {
        "aro_checkpoint": str(aro_ckpt),
        "olmo3_checkpoint": str(olmo_ckpt),
        "tokenizer": str(tok_path),
        "aro_tokenizer": str(aro_tok),
        "olmo3_tokenizer": str(olmo_tok),
        "max_new_tokens": max_new,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "items": items,
    }
    _ = atomic_write_json(out_path, payload)
    _ = sys.stdout.write(
        f"[generate_compare] saved {len(items)} side-by-side prompts in {payload['elapsed_s']}s -> {out_path}\n"
    )


if __name__ == "__main__":
    main()
