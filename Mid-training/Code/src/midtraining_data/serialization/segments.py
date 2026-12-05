from __future__ import annotations

from dataclasses import dataclass

from ..models import LossSpan
from ..utils import merge_ranges


@dataclass(slots=True)
class _Segment:
    text: str
    kind: str
    loss: bool


class SegmentBuilder:
    def __init__(self) -> None:
        self._segments: list[_Segment] = []

    def add(self, text: str, *, kind: str, loss: bool) -> None:
        if text:
            self._segments.append(_Segment(text=text, kind=kind, loss=loss))

    def section(self, title: str) -> None:
        prefix = "\n" if self._segments else ""
        self.add(f"{prefix}===== {title} =====\n", kind="section_header", loss=False)

    def file(
        self, path: str, text: str, *, loss: bool, kind: str = "file_content"
    ) -> None:
        self.add(f"--- FILE: {path} ---\n", kind="file_header", loss=False)
        self.add(text, kind=kind, loss=loss)
        if not text.endswith("\n"):
            self.add("\n", kind="formatting", loss=False)

    def line_scored_file(
        self,
        path: str,
        text: str,
        scored_ranges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    ) -> None:
        self.add(f"--- FILE: {path} ---\n", kind="file_header", loss=False)
        ranges = merge_ranges(scored_ranges)
        for line_number, line in enumerate(text.splitlines(keepends=True), start=1):
            scored = any(start <= line_number < end for start, end in ranges)
            self.add(
                line,
                kind="result_file_changed_context" if scored else "result_file_context",
                loss=scored,
            )
        if text and not text.endswith(("\n", "\r")):
            # splitlines(keepends=True) already included the final line.
            pass

    def build(self) -> tuple[str, list[LossSpan]]:
        pieces: list[str] = []
        spans: list[LossSpan] = []
        offset = 0
        for segment in self._segments:
            encoded_length = len(segment.text.encode("utf-8"))
            pieces.append(segment.text)
            spans.append(
                LossSpan(
                    start=offset,
                    end=offset + encoded_length,
                    loss=segment.loss,
                    kind=segment.kind,
                )
            )
            offset += encoded_length
        return "".join(pieces), spans
