"""Count the two observed status lines and simple list layouts in the fixed chat slice."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import struct
from collections import Counter
from pathlib import Path

from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train.posttrain_worker import load_verified_tokenizer

home = Path(__file__).resolve().parent
os.umask(0o077)
tok_file = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
assert (
    sha256_file(tok_file)
    == "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
)
tok = load_verified_tokenizer(tok_file)
db = sqlite3.connect(
    f"file:{home.parent}/selection04.sqlite?mode=ro&immutable=1", uri=True
)
counts = Counter()
formats = Counter()
pattern = re.compile(rb"\x01+")
observed = (
    "The update has been reviewed and approved.",
    "The update has been sent to all team members.",
)
for tokens, mask, wire in db.execute(
    "SELECT tokens,mask,wire FROM selected WHERE domain='chat'"
):
    assert hashlib.sha256(tokens + mask).digest() == wire
    counts["rows"] += 1
    counts["targets"] += mask.count(1)
    for match in pattern.finditer(mask):
        a, b = match.span()
        ids = struct.unpack_from(f"<{b - a}H", tokens, a * 2)
        text = tok.decode(list(ids), skip_special_tokens=False).removesuffix(
            "<|im_end|>"
        )
        counts["actions"] += 1
        for i, phrase in enumerate(observed):
            counts[f"verbatim_phrase_{i}"] += int(phrase in text)
        if "\n- " not in text:
            continue
        lines = [s.strip() for s in text.splitlines() if s.strip()]
        if (
            len(lines) > 1
            and not lines[0].startswith("- ")
            and all(s.startswith("- ") for s in lines[1:])
        ):
            formats[str(len(lines) - 1)] += 1
            if len(lines) == 3 and lines[1] != lines[2]:
                counts["leading_line_and_two_distinct_dash_lines"] += 1
assert counts["rows"] == 315716 and counts["targets"] == 27374076
result = dict(counts=dict(counts), dash_bullets_after_single_line=dict(formats))
print(result)
atomic_write_json(home / "status-shapes.json", result)
