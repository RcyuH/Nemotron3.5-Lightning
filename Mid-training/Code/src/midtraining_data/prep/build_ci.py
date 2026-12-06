"""Convert sparse, masked character intervals in Build/CI logs to byte loss spans.

Input offsets are zero-based Python Unicode code-point offsets, [start, end).
They address the decoded text exactly as supplied: no stripping/newline changes.
"""

from __future__ import annotations

import hashlib
import json


def masked_char_spans(text: str, masked_spans: list) -> tuple[list[dict], dict]:
    if not isinstance(masked_spans, list):
        raise ValueError("masked_spans must be a list of [start, end] character pairs")
    intervals = []
    for index, pair in enumerate(masked_spans):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"masked_spans[{index}] must be a [start, end] pair")
        start, end = pair
        if type(start) is not int or type(end) is not int:
            raise ValueError(
                f"masked_spans[{index}] offsets must be integers (not bool)"
            )
        if not 0 <= start <= end <= len(text):
            raise ValueError(
                f"masked_spans[{index}] must satisfy 0 <= start <= end <= {len(text)} characters"
            )
        if start != end:
            intervals.append((start, end))

    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # Construct the complement (loss=True), then convert boundaries to UTF-8
    # bytes for the shared conservative whole-text token mask implementation.
    spans = []
    char_cursor = byte_cursor = 0
    for start, end in merged:
        next_byte = byte_cursor + len(text[char_cursor:start].encode("utf-8"))
        if start > char_cursor:
            spans.append({"start": byte_cursor, "end": next_byte, "loss": True})
        byte_end = next_byte + len(text[start:end].encode("utf-8"))
        spans.append({"start": next_byte, "end": byte_end, "loss": False})
        char_cursor, byte_cursor = end, byte_end
    if char_cursor < len(text):
        spans.append(
            {
                "start": byte_cursor,
                "end": byte_cursor + len(text[char_cursor:].encode("utf-8")),
                "loss": True,
            }
        )
    stats = {
        "span_policy": "build_ci_masked_char_spans_v1",
        "span_offset_unit": "unicode_code_points",
        "span_end_exclusive": True,
        "masked_spans_input_count": len(masked_spans),
        "masked_spans_merged_count": len(merged),
        "masked_characters": sum(end - start for start, end in merged),
        "text_characters": len(text),
        "masked_spans_sha256": hashlib.sha256(
            json.dumps(merged, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return spans, stats
