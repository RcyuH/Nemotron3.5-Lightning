from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..utils import merge_ranges


DIFF_RE = re.compile(r"^diff --git a/(.+) b/(.+)$")
HUNK_RE = re.compile(
    r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? \+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@"
)


@dataclass(slots=True)
class ParsedPatchFile:
    old_path: str
    new_path: str
    new_line_ranges: list[tuple[int, int]] = field(default_factory=list)


def parse_patch_ranges(
    patch: str, context: int = 2
) -> dict[str, list[tuple[int, int]]]:
    files: dict[str, ParsedPatchFile] = {}
    current: ParsedPatchFile | None = None
    for line in patch.splitlines():
        match = DIFF_RE.match(line)
        if match:
            current = ParsedPatchFile(match.group(1), match.group(2))
            files[current.new_path] = current
            continue
        if current is None:
            continue
        if line.startswith("rename from "):
            current.old_path = line[len("rename from ") :]
            continue
        if line.startswith("rename to "):
            new_path = line[len("rename to ") :]
            files.pop(current.new_path, None)
            current.new_path = new_path
            files[new_path] = current
            continue
        hunk = HUNK_RE.match(line)
        if not hunk:
            continue
        start = int(hunk.group("new"))
        count = int(hunk.group("new_count") or "1")
        if count == 0:
            range_start = max(1, start - context)
            range_end = start + context + 1
        else:
            range_start = max(1, start - context)
            range_end = start + count + context
        current.new_line_ranges.append((range_start, range_end))
    return {path: merge_ranges(value.new_line_ranges) for path, value in files.items()}
