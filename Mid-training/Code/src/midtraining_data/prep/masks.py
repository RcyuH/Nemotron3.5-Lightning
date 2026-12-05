from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenDocument:
    id: str
    input_ids: list[int]
    # Token-aligned here, NOT shifted to label positions yet.
    token_mask: list[int]
    provenance: dict[str, Any] = field(default_factory=dict)


def checked_spans(text: str, spans: list[dict]) -> list[tuple[int, int, bool]]:
    """Validate a complete UTF-8 byte partition; merge adjacent equal policies."""
    if not isinstance(spans, list) or (text and not spans):
        raise ValueError("loss_spans must cover the complete text")
    byte_boundaries = {0}
    pos = 0
    for c in text:
        pos += len(c.encode("utf-8"))
        byte_boundaries.add(pos)
    result: list[tuple[int, int, bool]] = []
    expected = 0
    for s in spans:
        start, end, loss = s["start"], s["end"], s["loss"]
        if type(start) is not int or type(end) is not int or type(loss) is not bool:
            raise ValueError("Span offsets must be integers and loss must be boolean")
        if start != expected or end <= start or end not in byte_boundaries:
            raise ValueError(
                "Spans must be contiguous, nonempty and end on UTF-8 character boundaries"
            )
        if result and result[-1][2] == loss:
            result[-1] = (result[-1][0], end, loss)
        else:
            result.append((start, end, loss))
        expected = end
    if expected != pos:
        raise ValueError("loss_spans do not cover the complete text")
    return result


def tokenize_text(
    tokenizer, text: str, spans: list[dict] | None
) -> tuple[list[int], list[int], dict]:
    """Tokenize once. Only supervise tokens fully contained in a trainable byte region.

    HF fast-tokenizer offsets are character positions in the original string.
    Byte-level fallback tokens can share offsets; each is handled independently.
    """
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer returned mismatched offsets")
    if spans is None:
        return (
            ids,
            [1] * len(ids),
            {"boundary_masked_tokens": 0, "zero_offset_tokens": 0},
        )
    regions = checked_spans(text, spans)
    ends = [r[1] for r in regions]
    char_to_byte = [0]
    for c in text:
        char_to_byte.append(char_to_byte[-1] + len(c.encode("utf-8")))
    mask, boundary, zero = [], 0, 0
    for start, end in offsets:
        if not (0 <= start <= end <= len(text)):
            raise ValueError(
                "Tokenizer offsets are not original-text character offsets"
            )
        if start == end:
            mask.append(0)
            zero += 1
            continue
        a, b = char_to_byte[start], char_to_byte[end]
        i = bisect_right(ends, a)
        if i >= len(regions):
            raise ValueError("Token offset exceeds loss spans")
        fits = b <= regions[i][1]
        mask.append(int(fits and regions[i][2]))
        boundary += int(not fits)
    return ids, mask, {"boundary_masked_tokens": boundary, "zero_offset_tokens": zero}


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
