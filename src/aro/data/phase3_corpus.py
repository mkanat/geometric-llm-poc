"""Byte-exact ByteLevel tokenizer helpers (`src/aro/SCALING.md` §4).

  - Exact UTF-8 byte prefixes for tokenizer fitting without splitting characters.
  - Exact per-token UTF-8 byte lengths using the inverse ByteLevel alphabet map (exact even
    across partial multi-byte UTF-8 token fragments) and `encode_special_tokens = True` on load
    so literal marker text round-trips as ordinary bytes without injecting boundary IDs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tokenizers import Tokenizer

from aro.data.scaling_corpus import EOD_MARKER

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path


def byte_level_unicode_to_byte() -> dict[str, int]:
    """Return the exact GPT-2 ByteLevel unicode-character to raw byte (`0..255`) mapping."""
    raw_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    codepoints = list(raw_bytes)
    extra = 0
    for byte_val in range(256):
        if byte_val not in raw_bytes:
            raw_bytes.append(byte_val)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(cp): byte_val for byte_val, cp in zip(raw_bytes, codepoints, strict=True)}


def token_id_byte_table(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[bytes, ...]:
    """Map every token ID `0..V-1` to its exact raw UTF-8 byte sequence (`b''` for special IDs)."""
    u2b = byte_level_unicode_to_byte()
    v_size = int(tokenizer.get_vocab_size())
    spec: set[int] = set(special_ids) if special_ids is not None else set()
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is not None:
        spec.add(int(eod_id))
    table: list[bytes] = []
    for tid in range(v_size):
        if tid in spec:
            table.append(b"")
            continue
        tok_str = tokenizer.id_to_token(tid) or ""
        table.append(bytes(u2b[ch] for ch in tok_str))
    return tuple(table)


def token_utf8_byte_lengths(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[int, ...]:
    """Return exact UTF-8 byte length for each token ID (`0` for boundary special tokens)."""
    return tuple(len(raw) for raw in token_id_byte_table(tokenizer, special_ids=special_ids))


def decode_token_ids_to_bytes(ids: Sequence[int], byte_table: Sequence[bytes]) -> bytes:
    """Concatenate exact raw bytes for `ids` (lossless even across invalid UTF-8 split points)."""
    return b"".join(byte_table[int(tid)] for tid in ids)


def require_eod_token_id(tokenizer: Tokenizer) -> int:
    """Return the tokenizer's `<|endoftext|>` ID, raising if the tokenizer has none."""
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is None:
        raise ValueError(f"tokenizer has no {EOD_MARKER!r} token")
    return int(eod_id)


def load_phase3_tokenizer(path: Path) -> Tokenizer:
    """Load a Phase 3 tokenizer with literal special-token encoding enabled."""
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def collect_exact_utf8_byte_prefix(texts: Iterable[str], max_utf8_bytes: int) -> tuple[list[str], int]:
    """Collect up to `max_utf8_bytes` UTF-8 bytes from `texts`, ending at the last complete char."""
    if max_utf8_bytes <= 0:
        raise ValueError("max_utf8_bytes must be positive")
    out: list[str] = []
    total = 0
    for text in texts:
        if not text:
            continue
        raw = text.encode("utf-8")
        rem = max_utf8_bytes - total
        if len(raw) <= rem:
            out.append(text)
            total += len(raw)
        else:
            # Trim at a valid UTF-8 character boundary without exceeding `rem` bytes.
            cut = rem
            while cut > 0 and (raw[cut] & 0xC0) == 0x80:
                cut -= 1
            if cut > 0:
                out.append(raw[:cut].decode("utf-8"))
                total += cut
            break
        if total >= max_utf8_bytes:
            break
    return out, total


def verify_byte_roundtrip_cases(
    tokenizer: Tokenizer,
    cases: Sequence[str],
    *,
    eod_id: int,
    byte_table: Sequence[bytes],
    byte_lengths: Sequence[int],
) -> tuple[str, ...]:
    """Verify byte-exact encoding, no boundary ID injection, and exact byte-length sums."""
    rt_fail: list[str] = []
    for case in cases:
        ids = tokenizer.encode(case, add_special_tokens=False).ids
        raw_expected = case.encode("utf-8")
        raw_actual = decode_token_ids_to_bytes(ids, byte_table)
        byte_sum = sum(byte_lengths[tid] for tid in ids)
        if eod_id in ids or raw_actual != raw_expected or byte_sum != len(raw_expected):
            rt_fail.append(case[:60])
    return tuple(rt_fail)
