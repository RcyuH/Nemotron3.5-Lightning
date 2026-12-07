from __future__ import annotations

from array import array
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
from pydantic_core import to_json
import pyarrow as pa
import pyarrow.parquet as pq

from .config import PrepConfig
from .masks import TokenDocument
from ._nemotron_packing_algorithms import get_packer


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
    """Reuse Nemotron's exact first-fit algorithms on aligned MODEL lengths.

    Capacity is measured AFTER each document's next-token shift. Bridge removes
    one stored token per document, not one token per entire pack.
    """
    shuffled = list(documents)
    rng.shuffle(shuffled)
    lengths = [model_slots(doc, cfg.alignment) for doc in shuffled]
    for size in lengths:
        if size <= 0 or size > cfg.sequence_length:
            raise ValueError(
                "Document cannot fit; handle oversize documents before packing"
            )
    # Upstream accepts overlong inputs by counting them as truncated. Our guard
    # above forbids that: tokenization/oversize policy is the only place to split.
    packer = get_packer(
        cfg.packing_algorithm, cfg.sequence_length, seed=rng.getrandbits(64)
    )
    bins, metrics = packer.pack(lengths)
    if metrics.num_truncated:
        raise ValueError("Nemotron packer attempted to truncate a document")
    rng.shuffle(bins)
    for indices in bins:
        yield [shuffled[i] for i in indices]


class RollingPacker:
    """Keep underfilled documents across batches; bound retained token payloads.

    Each round invokes Nemotron over carry + new documents. Only sufficiently
    filled packs are emitted immediately. Under memory pressure the fullest
    remaining packs are emitted until BOTH carry budgets hold. End-of-source
    emits every remainder, never drops/duplicates/truncates data.
    """

    def __init__(self, cfg: PrepConfig, rng: random.Random):
        self.cfg, self.rng = cfg, rng
        self.pending = []
        self.pending_tokens = 0
        self.finished = False
        self.stats = {
            "packing_rounds": 0,
            "packing_emitted_fill": 0,
            "packing_emitted_pressure": 0,
            "packing_emitted_tail": 0,
            "packing_peak_carry_tokens": 0,
            "packing_peak_carry_documents": 0,
        }

    def drain(self, documents, *, final=False):
        if self.finished:
            raise RuntimeError("Cannot add data after source finalization")
        combined = self.pending + list(documents)
        self.pending, self.pending_tokens = [], 0
        self.stats["packing_rounds"] += 1
        threshold = math.ceil(
            self.cfg.sequence_length * self.cfg.packing_min_fill_ratio
        )
        retained = []
        retained_tokens = retained_documents = 0
        for pack in pack_buffer(combined, self.cfg, self.rng):
            slots = sum(model_slots(doc, self.cfg.alignment) for doc in pack)
            if final or slots >= threshold:
                reason = "tail" if final and slots < threshold else "fill"
                self.stats[f"packing_emitted_{reason}"] += 1
                yield pack
            else:
                tokens = sum(len(doc.input_ids) for doc in pack)
                retained.append((slots, tokens, pack))
                retained_tokens += tokens
                retained_documents += len(pack)
        # Remove fullest candidates first; shorter remainders are easier to fill
        # with later documents. Stable ties follow the seeded upstream output.
        retained.sort(key=lambda item: item[0], reverse=True)
        for _, tokens, pack in retained:
            if (
                retained_tokens > self.cfg.packing_carry_tokens
                or retained_documents > self.cfg.packing_carry_documents
            ):
                retained_tokens -= tokens
                retained_documents -= len(pack)
                self.stats["packing_emitted_pressure"] += 1
                yield pack
            else:
                self.pending.extend(pack)
        self.pending_tokens = retained_tokens
        self.stats["packing_peak_carry_tokens"] = max(
            self.stats["packing_peak_carry_tokens"], retained_tokens
        )
        self.stats["packing_peak_carry_documents"] = max(
            self.stats["packing_peak_carry_documents"], len(self.pending)
        )
        if final:
            self.finished = True


def token_hashes(ids, mask) -> tuple[str, str]:
    # Pydantic's native JSON encoder emits the same compact integer lists as
    # digest_json. Keep the existing on-disk hashes and notebook validator.
    ids_list = ids if isinstance(ids, list) else ids.tolist()
    targets = mask[1:] if isinstance(mask, list) else list(memoryview(mask)[1:])
    return hashlib.sha256(to_json(ids_list)).hexdigest(), hashlib.sha256(
        to_json(targets)
    ).hexdigest()


def compact_document(doc: TokenDocument, *, hash_limit: int) -> TokenDocument:
    if any(type(t) is not int or not 0 <= t < 2**31 for t in doc.input_ids):
        raise ValueError("Token IDs must fit int32")
    if any(m not in (0, 1) for m in doc.token_mask):
        raise ValueError("Mask must be binary")
    hashes = (
        token_hashes(doc.input_ids, doc.token_mask)
        if len(doc.input_ids) <= hash_limit
        else None
    )
    return TokenDocument(
        doc.id, array("i", doc.input_ids), bytes(doc.token_mask), doc.provenance, hashes
    )


def materialize(
    documents: list[TokenDocument], cfg: PrepConfig, eos_id: int, *, arrow_buffers=False
) -> tuple[dict, dict]:
    ids, masks, starts, entries = array("i"), bytearray(), [], []
    slots = 0
    for doc in documents:
        if len(doc.input_ids) != len(doc.token_mask) or len(doc.input_ids) < 2:
            raise ValueError("Invalid token document")
        # Workers already validated and compacted their buffers. Serial input
        # takes the same path here, after drop/split decisions.
        if not isinstance(doc.input_ids, array) or not isinstance(
            doc.token_mask, bytes
        ):
            doc = compact_document(doc, hash_limit=cfg.sequence_length + 1)
        token_hash, mask_hash = doc.packing_hashes or token_hashes(
            doc.input_ids, doc.token_mask
        )
        n = len(doc.input_ids)
        size = model_slots(doc, cfg.alignment)
        padding = size - (n - 1)
        start = len(ids)
        starts.append(start)
        ids.extend(doc.input_ids)
        ids.extend(array("i", [eos_id]) * padding)
        # Shift within the document and append a zero-loss boundary and padding.
        masks.extend(memoryview(doc.token_mask)[1:])
        masks.extend(bytes(padding + 1))
        entries.append(
            {
                "id": doc.id,
                "start": start,
                "end": len(ids),
                "original_tokens": n,
                "model_tokens": n - 1,
                "alignment_padding": padding,
                "supervised_tokens": doc.token_mask.count(1, 1),
                "token_ids_sha256": token_hash,
                "target_mask_sha256": mask_hash,
                "provenance": doc.provenance,
            }
        )
        slots += size
    if slots > cfg.sequence_length:
        raise ValueError("Packed row exceeds model sequence length")
    row = {
        "input_ids": np.asarray(ids) if arrow_buffers else ids.tolist(),
        "loss_mask": np.frombuffer(masks, dtype=np.uint8)
        if arrow_buffers
        else list(masks),
        "seq_start_id": starts,
    }
    metadata = {
        "documents": entries,
        "model_slots": slots,
        "model_tokens": sum(e["model_tokens"] for e in entries),
        "supervised_tokens": sum(e["supervised_tokens"] for e in entries),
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
        self.underfilled_packs = 0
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
        row, meta = materialize(documents, self.cfg, self.eos_id, arrow_buffers=True)
        meta.update({"pack_index": self.total_packs, "shard_row": self.shard_rows})
        self.sidecar.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.shard_rows += 1
        self.total_packs += 1
        if meta["model_slots"] < math.ceil(
            self.cfg.sequence_length * self.cfg.packing_min_fill_ratio
        ):
            self.underfilled_packs += 1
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
            "underfilled_packs": self.underfilled_packs,
            "underfilled_pack_fraction": self.underfilled_packs / self.total_packs
            if self.total_packs
            else 0,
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
