#!/usr/bin/env python3
"""Count documents per pack in packed Parquet data and flag packs that are too
large for Transformer Engine's THD context-parallel kernels.

Those kernels copy cu_seqlens into CUDA dynamic shared memory: 4 bytes per
boundary against the default 48 KiB limit, i.e. at most 12288 boundaries.
Megatron-Bridge emits documents + 1 boundaries, plus one more when the pack has
tail padding, so a pack with more than 12286 documents can fail with
"thd_get_partitioned_indices: CUDA Error: invalid argument".

Only the seq_start_id column is read, so this is fast and needs no GPU.

Usage:
  python check_pack_documents.py PACKED_ROOT [PACKED_ROOT ...]
  python check_pack_documents.py PACKED_ROOT ... --train-log master.log --indices 464-479

PACKED_ROOT is a packed-data folder (with one sub-folder per source) or a single
source folder that directly holds part-*.parquet files.

With --train-log, the blend order of GPTSFTBlendDataset is rebuilt from the
"prepacked_blends:" line of a training log and the packs drawn at the given
global sample indices are printed with their document counts.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

TE_MAX_BOUNDARIES = 48 * 1024 // 4  # 12288
MAX_DOCUMENTS = TE_MAX_BOUNDARIES - 2  # leading 0 and a possible tail-padding boundary


def source_dirs(root: Path) -> list[Path]:
    if any(root.glob("part-*.parquet")):
        return [root]
    return sorted(
        d for d in root.iterdir() if d.is_dir() and any(d.glob("part-*.parquet"))
    )


def document_counts(source: Path) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Documents per pack in loader order (sorted shards), plus (shard, row) per pack."""
    counts, where = [], []
    for shard in sorted(source.glob("part-*.parquet")):
        row = 0
        for batch in pq.ParquetFile(shard).iter_batches(
            batch_size=256, columns=["seq_start_id"]
        ):
            lengths = pc.list_value_length(batch.column(0)).to_numpy(
                zero_copy_only=False
            )
            counts.append(lengths.astype(np.int64))
            where.extend((shard.name, row + i) for i in range(len(lengths)))
            row += len(lengths)
    return (np.concatenate(counts) if counts else np.zeros(0, dtype=np.int64)), where


def blend_order(
    blends: list[dict], size: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Same mapping as megatron.bridge GPTSFTBlendDataset._build_indices."""
    weights = np.asarray([b["weight"] for b in blends], dtype=np.float64)
    weights /= weights.sum()
    weights = np.asarray(weights.tolist(), dtype=np.float64)
    dataset_index = np.empty(size, dtype=np.int16)
    current = np.zeros(len(blends), dtype=np.int64)
    for i in range(size):
        d = int(np.argmax(weights * max(float(i), 1.0) - current))
        dataset_index[i] = d
        current[d] += 1
    rows = np.empty(size, dtype=np.int64)
    for d, blend in enumerate(blends):
        positions = np.flatnonzero(dataset_index == d)
        if len(positions) == 0:
            continue
        rng = np.random.default_rng(seed + d)
        order, remaining = [], len(positions)
        while remaining > 0:
            permutation = rng.permutation(blend["packs"])
            order.append(permutation[:remaining])
            remaining -= len(permutation)
        rows[positions] = np.concatenate(order)[: len(positions)]
    return dataset_index, rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--limit",
        type=int,
        default=MAX_DOCUMENTS,
        help=f"documents per pack (default {MAX_DOCUMENTS})",
    )
    parser.add_argument(
        "--show", type=int, default=20, help="offending packs to list per source"
    )
    parser.add_argument(
        "--train-log", type=Path, help="training log that prints 'prepacked_blends:'"
    )
    parser.add_argument(
        "--indices", default=None, help="global sample index range, e.g. 464-479"
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    by_source: dict[str, tuple[np.ndarray, list[tuple[str, int]]]] = {}
    total_bad = 0
    print(f"limit: {args.limit} documents per pack\n")
    print(
        f"{'source':45s} {'packs':>7s} {'median':>8s} {'max docs':>9s} {'over limit':>10s}"
    )
    for root in args.roots:
        for source in source_dirs(root):
            counts, where = document_counts(source)
            by_source[str(source.resolve())] = (counts, where)
            bad = np.flatnonzero(counts > args.limit)
            total_bad += len(bad)
            median = int(np.median(counts)) if len(counts) else 0
            biggest = int(counts.max()) if len(counts) else 0
            print(
                f"{source.name:45s} {len(counts):7d} {median:8d} {biggest:9d} {len(bad):10d}"
            )
            for row in bad[: args.show]:
                shard, shard_row = where[row]
                print(
                    f"    pack row {int(row):6d}  {shard} row {shard_row}: {int(counts[row])} documents"
                )
            if len(bad) > args.show:
                print(f"    ... and {len(bad) - args.show} more")
    print(f"\npacks over the limit: {total_bad}")

    if args.train_log and args.indices:
        low, _, high = args.indices.partition("-")
        low, high = int(low), int(high or low)
        with args.train_log.open(errors="replace") as stream:
            line = next((text for text in stream if "prepacked_blends:" in text), None)
        if line is None:
            raise SystemExit(f"No 'prepacked_blends:' line in {args.train_log}")
        blends = ast.literal_eval(line.split("prepacked_blends:", 1)[1].strip())[
            "train"
        ]
        dataset_index, rows = blend_order(blends, high + 1, args.seed)
        print(f"\npacks drawn at global sample indices {low}..{high} (0-based):")
        for i in range(low, high + 1):
            blend = blends[int(dataset_index[i])]
            folder = str(Path(re.sub(r"/part-[^/]*$", "", blend["path"])).resolve())
            name = Path(folder).name
            entry = by_source.get(folder)
            if entry is None:
                # Fall back to the source name when the log path is mounted elsewhere.
                entry = next(
                    (v for k, v in by_source.items() if Path(k).name == name), None
                )
            documents = (
                int(entry[0][rows[i]])
                if entry is not None and rows[i] < len(entry[0])
                else None
            )
            flag = (
                "  <-- OVER LIMIT"
                if documents is not None and documents > args.limit
                else ""
            )
            print(
                f"  index {i}: {name} pack row {int(rows[i])}: {documents} documents{flag}"
            )


if __name__ == "__main__":
    main()
