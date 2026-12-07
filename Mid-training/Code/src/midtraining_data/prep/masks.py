from __future__ import annotations

from array import array
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
from operator import index
from typing import Any

import numpy as np


@dataclass
class TokenDocument:
    id: str
    input_ids: list[int] | array
    # Token-aligned here, NOT shifted to label positions yet.
    token_mask: list[int] | bytes
    provenance: dict[str, Any] = field(default_factory=dict)
    # Bound to the complete document. Raw splitting creates fresh documents.
    packing_hashes: tuple[str, str] | None = None


def checked_spans(text: str, spans: list[dict]) -> list[tuple[int, int, bool]]:
    """Validate a complete UTF-8 byte partition; merge adjacent equal policies."""
    if not isinstance(spans, list) or (text and not spans):
        raise ValueError("loss_spans must cover the complete text")
    encoded = text.encode("utf-8")
    length = len(encoded)
    result: list[tuple[int, int, bool]] = []
    expected = 0
    for s in spans:
        start, end, loss = s["start"], s["end"], s["loss"]
        if type(start) is not int or type(end) is not int or type(loss) is not bool:
            raise ValueError("Span offsets must be integers and loss must be boolean")
        # A boundary inside valid UTF-8 cannot start on a continuation byte.
        if (
            start != expected
            or end <= start
            or end > length
            or (end < length and encoded[end] & 0xC0 == 0x80)
        ):
            raise ValueError(
                "Spans must be contiguous, nonempty and end on UTF-8 character boundaries"
            )
        if result and result[-1][2] == loss:
            result[-1] = (result[-1][0], end, loss)
        else:
            result.append((start, end, loss))
        expected = end
    if expected != length:
        raise ValueError("loss_spans do not cover the complete text")
    return result


def tokenize_text(
    tokenizer, text: str, spans: list[dict] | None
) -> tuple[list[int], list[int], dict]:
    """Tokenize once. Only supervise tokens fully contained in a trainable byte region.

    HF fast-tokenizer offsets are character positions in the original string.
    Byte-level fallback tokens can share offsets; each is handled independently.
    """
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=spans is not None,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = list(encoded["input_ids"])
    if spans is None:
        return (
            ids,
            [1] * len(ids),
            {"boundary_masked_tokens": 0, "zero_offset_tokens": 0},
        )

    offsets = encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer returned mismatched offsets")
    regions = checked_spans(text, spans)
    if not ids:
        return ids, [], {"boundary_masked_tokens": 0, "zero_offset_tokens": 0}

    if text.isascii():
        ends = [end for _, end, _ in regions]
    else:
        # Decode each disjoint region once to map its end to character space.
        # This also works for non-monotonic or overlapping tokenizer offsets.
        utf8 = text.encode("utf-8")
        ends = list(accumulate(len(utf8[a:b].decode("utf-8")) for a, b, _ in regions))

    # Array setup costs more than a few binary searches for short records.
    if len(ids) <= 64:
        mask = []
        boundary = zero = 0
        for a, b in offsets:
            a, b = index(a), index(b)
            if not 0 <= a <= b <= len(text):
                raise ValueError(
                    "Tokenizer offsets are not original-text character offsets"
                )
            if a == b:
                mask.append(0)
                zero += 1
                continue
            region = bisect_right(ends, a)
            fits = b <= ends[region]
            mask.append(int(fits and regions[region][2]))
            boundary += not fits
        return (
            ids,
            mask,
            {"boundary_masked_tokens": boundary, "zero_offset_tokens": zero},
        )

    ends = np.asarray(ends, dtype=np.intp)
    positions = np.asarray(offsets)
    if positions.shape != (len(ids), 2) or positions.dtype.kind not in "iu":
        raise ValueError("Invalid tokenizer offset mapping")
    start, end = positions.T
    if np.any(start < 0) or np.any(end < start) or np.any(end > len(text)):
        raise ValueError("Tokenizer offsets are not original-text character offsets")
    # A zero-width token can also occur at EOF (even in an empty string).
    nonempty = start != end
    mask = np.zeros(len(ids), dtype=np.uint8)
    idx = np.searchsorted(ends, start[nonempty], side="right")
    fits = end[nonempty] <= ends[idx]
    train = np.asarray([loss for _, _, loss in regions], dtype=np.bool_)
    mask[nonempty] = fits & train[idx]
    return (
        ids,
        mask.tolist(),
        {
            "boundary_masked_tokens": int(np.count_nonzero(~fits)),
            "zero_offset_tokens": len(ids) - int(np.count_nonzero(nonempty)),
        },
    )


def append_eos(document: TokenDocument, eos_id: int, *, supervise: bool) -> None:
    if not document.input_ids or document.input_ids[-1] != eos_id:
        document.input_ids.append(eos_id)
        document.token_mask.append(int(supervise))


def split_raw_document(document: TokenDocument, max_input_slots: int):
    """One-token carry preserves every next-token target across raw-text chunks."""
    start, index = 0, 0
    while start < len(document.input_ids) - 1:
        end = min(start + max_input_slots + 1, len(document.input_ids))
        yield TokenDocument(
            f"{document.id}::chunk-{index}",
            document.input_ids[start:end],
            document.token_mask[start:end],
            {
                **document.provenance,
                "parent_id": document.id,
                "chunk_index": index,
                "token_start": start,
                "token_end": end,
                "split_policy": "raw_one_token_carry",
            },
        )
        start = end - 1
        index += 1
