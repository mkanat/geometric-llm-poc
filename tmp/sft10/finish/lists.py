"""Post hoc CPU check for two-item formatting. No checkpoint selection or training."""
from __future__ import annotations

import gc
import os
from pathlib import Path

import torch

from aro.data.chat_format import EOD_ID, ChatTurn, render_generation_prefix
from aro.data.scaling_corpus import sha256_file
from aro.inference import StaticInferenceSession
from aro.train.posttrain_worker import load_verified_tokenizer
from aro.train.public_eval import load_strict_fp32_master
from tmp.sft10.train import contract

ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    ("Library", "The library opens at noon.", "The reading room is closed."),
    ("Kitchen", "We need eggs.", "We have enough rice."),
    ("Garden", "The roses need water.", "The beans are ready."),
    ("Delivery", "The boxes arrived.", "One lid is missing."),
    ("Concert", "Doors open at six.", "Admission is free."),
    ("Workshop", "Mia will bring the drills.", "Leo will bring the paint."),
    ("Commute", "The bridge is open.", "The bus is late."),
    ("Practice", "The field is wet.", "Practice moved indoors."),
]


def make_pairs():
    for header in (False, True):
        for i, (topic, left, right) in enumerate(EXAMPLES):
            heading = (
                [
                    f"Put the title `{topic}` alone on the line before the bullets. ",
                    f"Start with a single line that says `{topic}`, then give the list. ",
                ][i % 2]
                if header
                else "Do not include a heading. "
            )
            task = [
                'Copy the two sentences below into exactly two bullet points. Use one sentence per bullet and begin each with "- ". ',
                'Make a list of exactly two items from these sentences. Start each line with "- " and keep the words and punctuation unchanged. ',
                'Please turn these sentences into two separate bullets, preserving the text exactly. Use "- " to mark both bullets. ',
                'Format the following as a two-item list. Copy one sentence per line and prefix each with "- ". ',
            ][i % 4]
            prompt = (
                task
                + heading
                + "Keep the original order. Add nothing else.\n\n"
                + left
                + "\n"
                + right
            )
            yield dict(
                prompt=prompt, topic=topic, header=header, left=left, right=right
            )


def classify(row, text, stop):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    head = [row["topic"]] if row["header"] else []
    bullets = [s[2:] for s in lines if s.startswith("- ") and len(s) > 2]
    shape = (
        stop == "im_end"
        and lines[: len(head)] == head
        and len(lines) == len(head) + 2
        and len(bullets) == 2
    )
    return dict(
        text=text,
        stop=stop,
        bullets=len(bullets),
        shape=shape,
        distinct=shape and len(set(bullets)) == 2,
        exact=shape and bullets == [row["left"], row["right"]],
    )


def run():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    source = Path(__file__)
    tok_path = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
    assert sha256_file(tok_path) == contract.TOK_SHA
    tok = load_verified_tokenizer(tok_path)
    pairs = list(make_pairs())
    dest = ROOT / "list-diagnostic"
    dest.mkdir(exist_ok=True)
    contract.write_once(
        dest / "inputs.json", dict(script=sha256_file(source), limit=96, pairs=pairs)
    )
    for name, step, sha in (
        (
            "v5",
            3970,
            "f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643",
        ),
        ("v10", 4260, contract.read_json(ROOT / "verified-checkpoint.json")["sha256"]),
    ):
        path = Path(f"tmp/sft_{name}_data/checkpoint_step_{step:06d}.pt")
        model, meta = load_strict_fp32_master(path, sha, torch.device("cpu"))
        assert meta["checkpoint_tokenizer_sha256"] == contract.TOK_SHA
        model.eval()
        sess = StaticInferenceSession(model)
        for i in (0, 8):
            rows = pairs[i : i + 8]
            ids = [
                (
                    EOD_ID,
                    *render_generation_prefix(tok, (ChatTurn("user", r["prompt"]),)),
                )
                for r in rows
            ]
            batch = sess.sample_actions(
                ids, max_new_tokens=96, temperature=0.0, check_every=4
            )
            results = []
            for row, out, stop in zip(
                rows, batch.action_ids, batch.stop_reasons, strict=True
            ):
                text = tok.decode(list(out), skip_special_tokens=False).removesuffix(
                    "<|im_end|>"
                )
                results.append(classify(row, text, stop))
            contract.write_once(
                dest / f"{name}-{i}.json", dict(checkpoint=sha, results=results)
            )
            print(
                name,
                i,
                {k: sum(r[k] for r in results) for k in ("shape", "distinct", "exact")},
                flush=True,
            )
        del model, meta, sess
        gc.collect()


if __name__ == "__main__":
    os.umask(0o077)
    run()
