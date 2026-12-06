from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from ..utils import estimate_tokens, word_count


class SampleError(ValueError):
    """A JSONL row cannot be interpreted as an ``id``/``text`` sample."""


def iter_jsonl_paths(inputs: Sequence[Path]) -> Iterator[Path]:
    """Yield deterministic JSONL files from files or directories.

    Hidden files and the output of a previous run are not special-cased here;
    callers should pass a clean input root. Files are de-duplicated by their
    resolved path while preserving lexical order.
    """

    paths: set[Path] = set()
    for raw in inputs:
        path = raw.expanduser().resolve()
        if path.is_file():
            if path.suffix == ".jsonl":
                paths.add(path)
        elif path.is_dir():
            paths.update(p.resolve() for p in path.rglob("*.jsonl") if p.is_file())
        else:
            raise FileNotFoundError(path)
    yield from sorted(paths, key=lambda p: p.as_posix())


def sample_category(path: Path) -> str:
    """Infer a stable corpus category from a final-data path."""

    parts = path.parts
    for name in ("issue_pr", "repository"):
        if name in parts:
            return name
    if "diff" in parts:
        index = parts.index("diff")
        if index + 1 < len(parts) and parts[index + 1] in {
            "multi_file",
            "code_evolution",
        }:
            return f"diff/{parts[index + 1]}"
        return "diff"
    return path.parent.name or "unknown"


def iter_samples(
    path: Path, *, on_error: str = "raise", errors: list[str] | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream samples as ``(one_based_line, row)`` pairs.

    The canonical format is JSONL, but v0.1 contains a few legacy shards with
    one pretty-printed JSON object per file. Those are accepted too so an
    analysis run does not fail merely because a shard's serializer used
    indentation. Splitter output is always canonical one-line JSONL.
    """

    if on_error not in {"raise", "skip"}:
        raise ValueError("on_error must be 'raise' or 'skip'")
    with path.open("r", encoding="utf-8") as stream:
        first_line = next(stream, "")
        if not first_line:
            return
        if first_line.strip() != "{":
            lines = [first_line]
            lines.extend(stream)
            for line_number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = _validate_sample(json.loads(line))
                except (json.JSONDecodeError, SampleError) as exc:
                    if on_error == "raise":
                        raise SampleError(f"{path}:{line_number}: {exc}") from exc
                    if errors is not None:
                        errors.append(f"{path}:{line_number}: {exc}")
                    continue
                yield line_number, row
            return

    # Pretty-printed legacy object (or a concatenation of complete JSON
    # objects) is parsed outside the line loop. Reading one shard at a time is
    # bounded by the largest sample and is preferable to silently miscounting
    # every continuation line as a separate malformed record.
    raw = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position >= len(raw):
            break
        line_number = raw.count("\n", 0, position) + 1
        try:
            value, end = decoder.raw_decode(raw, position)
            row = _validate_sample(value)
        except (json.JSONDecodeError, SampleError) as exc:
            if on_error == "raise":
                raise SampleError(f"{path}:{line_number}: {exc}") from exc
            if errors is not None:
                errors.append(f"{path}:{line_number}: {exc}")
            break
        yield line_number, row
        position = end


def _validate_sample(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SampleError("row must be a JSON object")
    if not isinstance(value.get("id"), str) or not value["id"]:
        raise SampleError("row.id must be a non-empty string")
    if not isinstance(value.get("text"), str):
        raise SampleError("row.text must be a string")
    return value


class TokenCounter:
    """Token counter supporting a real HF tokenizer or explicit estimates."""

    def __init__(self, tokenizer: Any | None = None, estimator: str = "chars4"):
        self.tokenizer = tokenizer
        self.estimator = estimator
        if tokenizer is None and estimator not in {"chars4", "words"}:
            raise ValueError("estimator must be 'chars4' or 'words'")

    @property
    def source(self) -> str:
        if self.tokenizer is not None:
            name = getattr(self.tokenizer, "name_or_path", None)
            return f"tokenizer:{name or type(self.tokenizer).__name__}"
        return f"estimate:{self.estimator}"

    def encode(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            encoded = self.tokenizer(text, add_special_tokens=False)
            return list(encoded["input_ids"])
        if self.estimator == "words":
            return list(range(word_count(text)))
        return list(range(estimate_tokens(text)))

    def count(self, text: str) -> int:
        return len(self.encode(text))


@dataclass(slots=True, frozen=True)
class LengthRecord:
    id: str
    source: str
    category: str
    line: int
    characters: int
    words: int
    tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "category": self.category,
            "line": self.line,
            "characters": self.characters,
            "words": self.words,
            "tokens": self.tokens,
        }


@dataclass(slots=True)
class LengthSummary:
    source: str
    count: int = 0
    token_total: int = 0
    word_total: int = 0
    character_total: int = 0
    token_lengths: list[int] = field(default_factory=list)
    over_threshold: int = 0
    errors: int = 0

    def add(self, record: LengthRecord, threshold: int | None = None) -> None:
        self.count += 1
        self.token_total += record.tokens
        self.word_total += record.words
        self.character_total += record.characters
        self.token_lengths.append(record.tokens)
        if threshold is not None and record.tokens > threshold:
            self.over_threshold += 1

    @staticmethod
    def _percentile(values: list[int], fraction: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        lower, upper = math.floor(position), math.ceil(position)
        if lower == upper:
            return float(ordered[lower])
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    def as_dict(self) -> dict[str, Any]:
        values = self.token_lengths
        return {
            "source": self.source,
            "samples": self.count,
            "token_total": self.token_total,
            "word_total": self.word_total,
            "character_total": self.character_total,
            "mean_tokens": (self.token_total / self.count) if self.count else 0.0,
            "median_tokens": statistics.median(values) if values else 0.0,
            "p90_tokens": self._percentile(values, 0.90),
            "p95_tokens": self._percentile(values, 0.95),
            "p99_tokens": self._percentile(values, 0.99),
            "min_tokens": min(values) if values else 0,
            "max_tokens": max(values) if values else 0,
            "over_threshold": self.over_threshold,
            "errors": self.errors,
        }


class SampleLengthCounter:
    """Streaming length analyzer used by the visualization script."""

    def __init__(self, counter: TokenCounter, threshold: int | None = None):
        self.counter = counter
        self.threshold = threshold

    def scan(
        self, inputs: Sequence[Path], *, on_error: str = "raise"
    ) -> tuple[list[LengthRecord], dict[str, LengthSummary]]:
        records: list[LengthRecord] = []
        summaries: dict[str, LengthSummary] = {}
        for path in iter_jsonl_paths(inputs):
            source = path.as_posix()
            file_errors: list[str] = []
            for line, row in iter_samples(path, on_error=on_error, errors=file_errors):
                text = row["text"]
                record = LengthRecord(
                    id=row["id"],
                    source=source,
                    category=sample_category(path),
                    line=line,
                    characters=len(text),
                    words=word_count(text),
                    tokens=self.counter.count(text),
                )
                records.append(record)
                summary = summaries.setdefault(source, LengthSummary(source=source))
                summary.add(record, self.threshold)
            summaries[source].errors = len(file_errors)
        return records, summaries


@dataclass(slots=True, frozen=True)
class SplitChunk:
    id: str
    text: str
    parent_id: str
    chunk_index: int
    tokens: int
    character_start: int
    character_end: int

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text}

    def manifest_dict(self, source: str, line: int) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "chunk_index": self.chunk_index,
            "tokens": self.tokens,
            "characters": len(self.text),
            "character_start": self.character_start,
            "character_end": self.character_end,
            "source": source,
            "line": line,
        }


def _offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "splitting requires a fast tokenizer with offset mappings; "
            "use a fast tokenizer checkpoint"
        )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    if len(ids) != len(offsets):
        raise ValueError("tokenizer returned mismatched input_ids/offset_mapping")
    return ids, offsets


def _count_slice(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def split_text_by_token_limit(
    text: str,
    sample_id: str,
    tokenizer: Any,
    max_tokens: int,
) -> list[SplitChunk]:
    """Split text without dropping characters and verify every output chunk.

    Candidate cuts come from the original fast-tokenizer offsets. Each slice is
    re-tokenized because BPE/SentencePiece tokenization can change at a new
    document boundary. The cut is moved left until the resulting slice is at
    most ``max_tokens``. This remains an explicit mechanical fallback;
    semantic splitting lives in ``analysis.semantic``.
    """

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    ids, offsets = _offsets(tokenizer, text)
    if len(ids) <= max_tokens:
        return [SplitChunk(sample_id, text, sample_id, 0, len(ids), 0, len(text))]
    if not text:
        return [SplitChunk(sample_id, text, sample_id, 0, 0, 0, 0)]

    chunks: list[SplitChunk] = []
    token_start = 0
    char_start = 0
    chunk_index = 0
    n_tokens = len(ids)
    while token_start < n_tokens:
        token_end = min(token_start + max_tokens, n_tokens)
        # Prefer an original token end, but always include the unassigned text
        # between the previous cut and the candidate end.
        candidate_end = offsets[token_end - 1][1]
        if candidate_end <= char_start:
            candidate_end = min(len(text), char_start + 1)

        while candidate_end > char_start:
            piece = text[char_start:candidate_end]
            piece_tokens = _count_slice(tokenizer, piece)
            if piece_tokens <= max_tokens:
                break
            token_end -= 1
            if token_end <= token_start:
                # A pathological tokenizer boundary can make one original
                # token expand when isolated. Search for a valid character cut.
                lo, hi, best = char_start + 1, candidate_end - 1, None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    count = _count_slice(tokenizer, text[char_start:mid])
                    if count <= max_tokens:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best is None:
                    raise ValueError(
                        f"cannot produce a <= {max_tokens}-token chunk near "
                        f"character {char_start} of sample {sample_id!r}"
                    )
                candidate_end = best
                piece = text[char_start:candidate_end]
                piece_tokens = _count_slice(tokenizer, piece)
                break
            candidate_end = offsets[token_end - 1][1]
            if candidate_end <= char_start:
                candidate_end = char_start + 1
        else:  # pragma: no cover - defensive guard for an empty slice
            raise ValueError(f"empty split at character {char_start}")

        if candidate_end == len(text):
            next_token_start = n_tokens
        else:
            # Advance to the first original token whose end is beyond the cut.
            next_token_start = token_start + 1
            while (
                next_token_start < n_tokens
                and offsets[next_token_start - 1][1] <= candidate_end
            ):
                next_token_start += 1
            if next_token_start <= token_start:
                next_token_start = token_start + 1

        chunk_id = f"{sample_id}::chunk-{chunk_index:05d}"
        chunks.append(
            SplitChunk(
                chunk_id,
                text[char_start:candidate_end],
                sample_id,
                chunk_index,
                piece_tokens,
                char_start,
                candidate_end,
            )
        )
        chunk_index += 1
        char_start = candidate_end
        token_start = next_token_start
        if char_start >= len(text):
            break

    # Some tokenizers expose zero-width/trailing offsets. Keep any remaining
    # source characters instead of silently dropping them, then verify the
    # same hard limit as ordinary chunks.
    if char_start < len(text):
        tail = text[char_start:]
        tail_tokens = _count_slice(tokenizer, tail)
        if tail_tokens > max_tokens:
            raise ValueError(
                f"trailing text expands to {tail_tokens} tokens, above the "
                f"limit {max_tokens} for sample {sample_id!r}"
            )
        chunks.append(
            SplitChunk(
                f"{sample_id}::chunk-{chunk_index:05d}",
                tail,
                sample_id,
                chunk_index,
                tail_tokens,
                char_start,
                len(text),
            )
        )

    if "".join(chunk.text for chunk in chunks) != text:
        raise AssertionError(f"splitter lost text for sample {sample_id!r}")
    if any(chunk.tokens > max_tokens for chunk in chunks):
        raise AssertionError(f"splitter exceeded token limit for sample {sample_id!r}")
    return chunks
