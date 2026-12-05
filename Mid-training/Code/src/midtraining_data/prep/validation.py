from __future__ import annotations

import json
from itertools import zip_longest
from pathlib import Path

import pyarrow.parquet as pq

from .adapters import records
from .packing import SCHEMA, digest_json
from .pipeline import verify_files


def validate_prepared(output: Path) -> dict:
    """Check packed content and reconstruct target masks without GPU dependencies."""
    run = json.loads((output / "run.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["fingerprint"] != run["fingerprint"]:
        raise ValueError("Manifest/run fingerprint mismatch")
    length, alignment = manifest["sequence_length"], manifest["pad_seq_to_mult"]
    eos, vocab = run["tokenizer"]["eos_token_id"], run["tokenizer"]["vocab_size"]
    counts = {"packs": 0, "documents": 0, "supervised_tokens": 0, "model_tokens": 0}
    for source in manifest["sources"]:
        root = output / source["name"]
        receipt = json.loads((root / "receipt.json").read_text())
        if receipt["fingerprint"] != run["fingerprint"]:
            raise ValueError("Source receipt fingerprint mismatch")
        verify_files(root, receipt)
        expected = sorted(
            f["name"] for f in receipt["files"] if f["name"].endswith(".parquet")
        )
        if expected != sorted(p.name for p in root.glob("*.parquet")):
            raise ValueError("Unexpected or missing Parquet shards")
        local = {k: 0 for k in counts}
        for name in expected:
            path = root / name
            if not pq.ParquetFile(path).schema_arrow.equals(SCHEMA):
                raise ValueError(f"Unexpected schema: {path}")
            sidecar = path.with_suffix(".provenance.jsonl")
            for row, meta in zip_longest(records(path), records(sidecar)):
                if row is None or meta is None:
                    raise ValueError("Packed row/provenance count mismatch")
                ids, mask, starts = (
                    row["input_ids"],
                    row["loss_mask"],
                    row["seq_start_id"],
                )
                if len(ids) != len(mask) or not starts or starts[0] != 0:
                    raise ValueError("Invalid packed lengths or first boundary")
                if any(t < 0 or t >= vocab for t in ids) or any(
                    m not in (0, 1) for m in mask
                ):
                    raise ValueError("Invalid token ID or mask")
                if starts != sorted(set(starts)) or starts[-1] >= len(ids):
                    raise ValueError("Invalid document boundaries")
                boundaries = starts + [len(ids)]
                if len(meta["documents"]) != len(starts):
                    raise ValueError("Document count mismatch")
                slots = model_tokens = supervised = 0
                for start, end, doc in zip(
                    boundaries, boundaries[1:], meta["documents"]
                ):
                    n = doc["original_tokens"]
                    if (
                        doc["start"] != start
                        or doc["end"] != end
                        or not 2 <= n <= end - start
                    ):
                        raise ValueError("Bad document range")
                    if (end - start - 1) % alignment:
                        raise ValueError("Model input length violates alignment")
                    original = ids[start : start + n]
                    target_mask = mask[start : start + n - 1]
                    if (
                        digest_json(original) != doc["token_ids_sha256"]
                        or digest_json(target_mask) != doc["target_mask_sha256"]
                    ):
                        raise ValueError(
                            "Original tokens or target mask changed during packing"
                        )
                    if any(mask[start + n - 1 : end]) or any(
                        t != eos for t in ids[start + n : end]
                    ):
                        raise ValueError(
                            "Nonzero padding/boundary loss or wrong padding ID"
                        )
                    if sum(target_mask) != doc["supervised_tokens"] or not any(
                        target_mask
                    ):
                        raise ValueError("Incorrect or empty document supervision")
                    if (
                        doc["alignment_padding"] != end - start - n
                        or doc["model_tokens"] != n - 1
                    ):
                        raise ValueError("Incorrect document accounting")
                    slots += end - start - 1
                    model_tokens += n - 1
                    supervised += sum(target_mask)
                if (
                    slots > length
                    or slots != meta["model_slots"]
                    or model_tokens != meta["model_tokens"]
                    or supervised != meta["supervised_tokens"]
                ):
                    raise ValueError("Invalid packed-row accounting")
                local["packs"] += 1
                local["documents"] += len(starts)
                local["model_tokens"] += model_tokens
                local["supervised_tokens"] += supervised
        stats = source["stats"]
        for key, value in local.items():
            stat_key = "output_documents" if key == "documents" else key
            if value != stats[stat_key] or value != receipt["stats"][stat_key]:
                raise ValueError(f"Source statistics mismatch: {source['name']}/{key}")
            counts[key] += value
    return {"valid": True, **counts, "sources": len(manifest["sources"])}


def inspect_pack(
    output: Path, source: str, pack_index: int = 0, max_tokens: int = 200
) -> dict:
    from transformers import AutoTokenizer

    manifest = json.loads((output / "manifest.json").read_text())
    if source not in {s["name"] for s in manifest["sources"]}:
        raise ValueError("Unknown source")
    tokenizer = AutoTokenizer.from_pretrained(
        output / "tokenizer", local_files_only=True
    )
    index = 0
    for path in sorted((output / source).glob("*.parquet")):
        for row, meta in zip(
            records(path), records(path.with_suffix(".provenance.jsonl"))
        ):
            if index != pack_index:
                index += 1
                continue
            preview, remaining = [], max_tokens
            for doc in meta["documents"]:
                a, n = doc["start"], doc["original_tokens"]
                groups = []
                # Report TARGET text: packed mask[j] supervises input_ids[j+1].
                tokens, masks = (
                    row["input_ids"][a + 1 : a + n],
                    row["loss_mask"][a : a + n - 1],
                )
                j = 0
                while j < len(tokens) and remaining > 0:
                    k = j + 1
                    while (
                        k < len(tokens) and masks[k] == masks[j] and k - j < remaining
                    ):
                        k += 1
                    groups.append(
                        {
                            "loss": bool(masks[j]),
                            "target_tokens": k - j,
                            "text": tokenizer.decode(
                                tokens[j:k], skip_special_tokens=False
                            ),
                        }
                    )
                    remaining -= k - j
                    j = k
                preview.append(
                    {
                        "id": doc["id"],
                        "supervised_tokens": doc["supervised_tokens"],
                        "target_preview": groups,
                    }
                )
                if remaining <= 0:
                    break
            return {
                "source": source,
                "pack_index": pack_index,
                "metadata": meta,
                "preview": preview,
            }
    raise IndexError("Pack index out of range")
