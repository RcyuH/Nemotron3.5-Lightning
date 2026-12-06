#!/usr/bin/env python3
"""Measure JSONL sample lengths and render a paper-style log histogram.

Examples:
  python scripts/visualize_lengths.py \
    --input ../Data/final_data \
    --tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 \
    --output-dir ../Data/reports/lengths-v01 --threshold 256000

Without ``--tokenizer`` the script uses the explicitly labelled fast estimate
``ceil(utf8_bytes / 4)`` (or ``--estimator words``). This is useful for a quick
scan, but the resulting counts must not be used as a hard context-limit check.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from midtraining_data.analysis.samples import (  # noqa: E402
    SampleLengthCounter,
    TokenCounter,
)


def load_tokenizer(name: str, *, local_files_only: bool, trust_remote_code: bool):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "--tokenizer requires transformers; install the tokenizer extra"
        ) from exc
    return AutoTokenizer.from_pretrained(
        name,
        use_fast=True,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def render_plot(records, output: Path, threshold: int | None) -> None:
    grouped = defaultdict(list)
    for record in records:
        if record.tokens > 0:
            grouped[record.category].append(record.tokens)
    values = [value for values in grouped.values() for value in values]
    if not values:
        raise ValueError("no non-empty samples found; cannot render a histogram")
    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
    # Log-spaced bins mirror the paper's Figure 2 and remain useful for a
    # corpus containing both short PRs and very long repositories.
    lo, hi = max(1, min(values)), max(values)
    if lo == hi:
        bins = [max(0.5, lo - 0.5), hi + 0.5]
    else:
        import numpy as np

        bins = np.geomspace(lo, hi, 60)
    colors = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2"]
    for index, category in enumerate(sorted(grouped)):
        ax.hist(
            grouped[category],
            bins=bins,
            histtype="step",
            linewidth=1.8,
            color=colors[index % len(colors)],
            label=category,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Sample length (tokens, tokenizer without special tokens)")
    ax.set_ylabel("Number of samples")
    ax.set_title("Mid-training sample length distribution")
    ax.grid(axis="y", alpha=0.25)
    if len(grouped) > 1:
        ax.legend(title="source")
    if threshold is not None:
        ax.axvline(
            threshold,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label=f"threshold={threshold:,}",
        )
        ax.legend(title="source" if len(grouped) > 1 else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", help="HF model id or local tokenizer path")
    parser.add_argument(
        "--estimator",
        choices=["chars4", "words"],
        default="chars4",
        help="Used only when --tokenizer is omitted (default: chars4)",
    )
    parser.add_argument("--threshold", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--on-error", choices=["raise", "skip"], default="raise")
    args = parser.parse_args()
    if args.threshold is not None and args.threshold < 1:
        parser.error("--threshold must be positive")

    tokenizer = None
    if args.tokenizer:
        tokenizer = load_tokenizer(
            args.tokenizer,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
        )
    counter = TokenCounter(tokenizer, estimator=args.estimator)
    scanner = SampleLengthCounter(counter, threshold=args.threshold)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    records, per_file = scanner.scan(args.input, on_error=args.on_error)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths_path = args.output_dir / "sample_lengths.jsonl"
    with lengths_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")

    from midtraining_data.analysis.samples import LengthSummary  # noqa: E402

    combined = LengthSummary(source="__all__")
    by_category: dict[str, LengthSummary] = {}
    for record in records:
        combined.add(record, args.threshold)
        by_category.setdefault(
            record.category, LengthSummary(source=record.category)
        ).add(record, args.threshold)
    combined.errors = sum(summary.errors for summary in per_file.values())
    summary = {
        "token_count_source": counter.source,
        "tokenizer": args.tokenizer,
        "estimator": None if args.tokenizer else args.estimator,
        "threshold": args.threshold,
        "samples": len(records),
        "files": len(per_file),
        "overall": combined.as_dict(),
        "per_category": [by_category[key].as_dict() for key in sorted(by_category)],
        "per_file": [per_file[key].as_dict() for key in sorted(per_file)],
        "outputs": {
            "sample_lengths": str(lengths_path),
            "plot": str(args.output_dir / "length_histogram.png"),
        },
    }
    write_json(args.output_dir / "summary.json", summary)
    render_plot(records, args.output_dir / "length_histogram.png", args.threshold)
    logging.info(
        "measured %d samples; total=%d tokens; over_threshold=%d",
        len(records),
        combined.token_total,
        combined.over_threshold,
    )
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
