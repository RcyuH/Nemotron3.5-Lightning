from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import PrepConfig
from .masks import TokenDocument


SCHEMA = pa.schema(
    [
        ("input_ids", pa.list_(pa.int32())),
        ("loss_mask", pa.list_(pa.uint8())),
        ("seq_start_id", pa.list_(pa.int32())),
    ]
)


def digest_json(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def model_slots(document: TokenDocument, alignment: int) -> int:
    return ((len(document.input_ids) - 1 + alignment - 1) // alignment) * alignment


def pack_buffer(documents: list[TokenDocument], cfg: PrepConfig, rng: random.Random):
    """Bounded best-fit decreasing, with seeded ties and pack order.

    Capacity is measured AFTER each document's next-token shift. Bridge removes
    one stored token per document, not one token per entire pack.
    """
    shuffled = list(documents)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda d: model_slots(d, cfg.alignment), reverse=True)
    bins: list[tuple[int, list[TokenDocument]]] = []
    for doc in shuffled:
        size = model_slots(doc, cfg.alignment)
        if size <= 0 or size > cfg.sequence_length:
            raise ValueError(
                "Document cannot fit; handle oversize documents before packing"
            )
        candidates = [
            (free - size, i) for i, (free, _) in enumerate(bins) if free >= size
        ]
        if candidates:
            free, i = min(candidates)
            bins[i][1].append(doc)
            bins[i] = free, bins[i][1]
        else:
            bins.append((cfg.sequence_length - size, [doc]))
    rng.shuffle(bins)
    for _, docs in bins:
        yield docs


def materialize(
    documents: list[TokenDocument], cfg: PrepConfig, eos_id: int
) -> tuple[dict, dict]:
    ids, masks, starts, entries = [], [], [], []
    slots = 0
    for doc in documents:
        if len(doc.input_ids) != len(doc.token_mask) or len(doc.input_ids) < 2:
            raise ValueError("Invalid token document")
        if any(type(t) is not int or not 0 <= t < 2**31 for t in doc.input_ids):
            raise ValueError("Token IDs must fit int32")
        if any(m not in (0, 1) for m in doc.token_mask):
            raise ValueError("Mask must be binary")
        n = len(doc.input_ids)
        size = model_slots(doc, cfg.alignment)
        padding = size - (n - 1)
        start = len(ids)
        starts.append(start)
        ids.extend(doc.input_ids)
        ids.extend([eos_id] * padding)
        # Exactly one shift, within each document. Last stored position has no label.
        shifted = doc.token_mask[1:] + [0] * (padding + 1)
        masks.extend(shifted)
        entries.append(
            {
                "id": doc.id,
                "start": start,
                "end": len(ids),
                "original_tokens": n,
                "model_tokens": n - 1,
                "alignment_padding": padding,
                "supervised_tokens": sum(doc.token_mask[1:]),
                "token_ids_sha256": digest_json(doc.input_ids),
                "target_mask_sha256": digest_json(doc.token_mask[1:]),
                "provenance": doc.provenance,
            }
        )
        slots += size
    if slots > cfg.sequence_length:
        raise ValueError("Packed row exceeds model sequence length")
    row = {"input_ids": ids, "loss_mask": masks, "seq_start_id": starts}
    metadata = {
        "documents": entries,
        "model_slots": slots,
        "model_tokens": sum(e["model_tokens"] for e in entries),
        "supervised_tokens": sum(masks),
        "stored_tokens": len(ids),
    }
    return row, metadata


class PackedWriter:
    """Write bounded row groups; callers publish the complete source atomically."""

    def __init__(self, directory: Path, cfg: PrepConfig, eos_id: int):
        self.directory, self.cfg, self.eos_id = directory, cfg, eos_id
        self.writer = None
        self.sidecar = None
        self.rows: list[dict] = []
        self.shard_index = -1
        self.shard_rows = 0
        self.total_packs = 0
        self.max_documents = 0
        self.max_document_slots = 0
        self.min_packed_slots = cfg.sequence_length
        self.model_tokens = self.supervised_tokens = self.alignment_padding = (
            self.model_slots_total
        ) = 0

    def write(self, documents: list[TokenDocument]) -> None:
        if self.writer is None or self.shard_rows >= self.cfg.packs_per_shard:
            self.close_shard()
            self.shard_index += 1
            self.shard_rows = 0
            stem = f"part-{self.shard_index:06d}"
            self.writer = pq.ParquetWriter(
                self.directory / f"{stem}.parquet", SCHEMA, compression="zstd"
            )
            self.sidecar = (self.directory / f"{stem}.provenance.jsonl").open(
                "w", encoding="utf-8"
            )
        row, meta = materialize(documents, self.cfg, self.eos_id)
        meta.update({"pack_index": self.total_packs, "shard_row": self.shard_rows})
        self.sidecar.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.shard_rows += 1
        self.total_packs += 1
        self.max_documents = max(self.max_documents, len(documents))
        self.max_document_slots = max(
            self.max_document_slots,
            *(model_slots(d, self.cfg.alignment) for d in documents),
        )
        self.min_packed_slots = min(self.min_packed_slots, meta["model_slots"])
        self.model_tokens += meta["model_tokens"]
        self.supervised_tokens += meta["supervised_tokens"]
        self.model_slots_total += meta["model_slots"]
        self.alignment_padding += meta["model_slots"] - meta["model_tokens"]
        if len(self.rows) >= self.cfg.row_group_size:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMA))
            self.rows.clear()

    def close_shard(self) -> None:
        if self.writer is not None:
            self.flush()
            self.writer.close()
            self.sidecar.close()
            self.writer = self.sidecar = None

    def close(self) -> dict:
        self.close_shard()
        # Bridge expects a LIST of dictionaries when pad_cu_seqlens=True.
        (self.directory / "packing_metadata.json").write_text(
            json.dumps(
                [
                    {
                        "max_samples_per_bin": self.max_documents,
                        "packed_sequence_size": self.cfg.sequence_length,
                        "dataset_max_seqlen": self.max_document_slots,
                        "min_packed_seqlen": self.min_packed_slots,
                    }
                ],
                indent=2,
            )
            + "\n"
        )
        capacity = self.total_packs * self.cfg.sequence_length
        return {
            "packs": self.total_packs,
            "shards": self.shard_index + 1,
            "model_tokens": self.model_tokens,
            "supervised_tokens": self.supervised_tokens,
            "alignment_padding_tokens": self.alignment_padding,
            "tail_padding_tokens": capacity - self.model_slots_total,
            "token_slots": capacity,
            "packing_efficiency": self.model_tokens / capacity if capacity else 0,
            "supervised_fraction": self.supervised_tokens / self.model_tokens
            if self.model_tokens
            else 0,
        }
