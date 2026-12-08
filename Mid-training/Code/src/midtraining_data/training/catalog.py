from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..prep.validation import validate_prepared
from .config import TrainConfig
from .sampling import BlendIndex


def read_json(path: Path):
    return json.loads(path.read_text())


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_catalog(config: TrainConfig, *, verify: bool = True) -> dict:
    roots = {}
    sources = []
    identity = None
    for requested in config.sources:
        root = requested.manifest.parent
        if root not in roots:
            manifest = read_json(requested.manifest)
            run = read_json(root / "run.json")
            if (
                manifest["format_version"] != "midtraining-packed-v1"
                or manifest["loss_mask_alignment"] != "label_aligned_per_document"
            ):
                raise ValueError("Unsupported packed-data contract")
            if manifest["fingerprint"] != run["fingerprint"]:
                raise ValueError("Manifest/run fingerprint mismatch")
            if verify:
                validate_prepared(root)
            current = (
                manifest["sequence_length"],
                run["tokenizer"],
                manifest["pad_seq_to_mult"],
            )
            if identity is not None and identity != current:
                raise ValueError(
                    "All manifests must share sequence length, tokenizer identity and packed alignment"
                )
            identity = current
            if manifest["pad_seq_to_mult"] % config.parallel.alignment:
                raise ValueError(
                    "Packed alignment is incompatible with TP/SP/CP; re-pack data"
                )
            if manifest["sequence_length"] % config.parallel.alignment:
                raise ValueError("Sequence length violates TP/SP/CP alignment")
            roots[root] = (manifest, run)
        manifest, run = roots[root]
        matches = [s for s in manifest["sources"] if s["name"] == requested.source]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous source: {requested.source}")
        source = matches[0]
        if source["split"] not in ("train", "valid"):
            raise ValueError("Training never consumes the test split")
        if source["stats"]["packs"] <= 0:
            raise ValueError(
                f"Empty source: {requested.source}; remove it from this blend"
            )
        sources.append(
            {
                "name": source["name"],
                "split": source["split"],
                "weight": requested.weight,
                "fingerprint": manifest["fingerprint"],
                "parquet": str(root / source["parquet_glob"]),
                "metadata": str(root / source["pack_metadata_file"]),
                "alignment": manifest["pad_seq_to_mult"],
                "packs": source["stats"]["packs"],
                "model_tokens": source["stats"]["model_tokens"],
                "supervised_tokens": source["stats"]["supervised_tokens"],
            }
        )
    train = [s for s in sources if s["split"] == "train"]
    valid = [s for s in sources if s["split"] == "valid"]
    if not train or bool(config.eval_iters) != bool(valid):
        raise ValueError(
            "Need train sources; valid sources and eval_iters>0 must be enabled together"
        )
    # Model identity is local-only. The local checkpoint and frozen tokenizer
    # snapshot are authoritative; no Hugging Face name/revision is required.
    length, tokenizer, _ = identity
    snapshot = next(iter(roots)) / "tokenizer"
    hashes = {p.name: file_hash(p) for p in sorted(snapshot.iterdir()) if p.is_file()}
    if "tokenizer.json" not in hashes:
        raise ValueError("Missing frozen tokenizer snapshot")
    # Canonicalize the saved JSON without importing/version-reserializing tokenizers.
    backend = json.dumps(
        read_json(snapshot / "tokenizer.json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if hashlib.sha256(backend.encode()).hexdigest() != tokenizer["backend_sha256"]:
        raise ValueError("Tokenizer backend differs from the packed-data fingerprint")
    # Serialized backend can differ between tokenizer library versions; compare assets directly.
    for root in roots:
        other = {
            p.name: file_hash(p)
            for p in sorted((root / "tokenizer").iterdir())
            if p.is_file()
        }
        if hashes != other:
            raise ValueError("Tokenizer snapshot files differ across manifests")
    probabilities = BlendIndex(train, config.seed).probabilities
    expected = sum(
        p * s["model_tokens"] / s["packs"] for p, s in zip(probabilities, train)
    )
    supervised = sum(
        p * s["supervised_tokens"] / s["packs"] for p, s in zip(probabilities, train)
    )
    return {
        "format": "midtraining-train-v1",
        "estimated_supervised_tokens": supervised
        * config.global_batch_size
        * config.train_iters,
        "sequence_length": length,
        "tokenizer": tokenizer,
        "tokenizer_path": str(snapshot),
        "tokenizer_files": hashes,
        "sources": sources,
        "train_pack_probabilities": probabilities,
        "sampling": f"{config.sampler}_input_token_weights_v1",
        "estimated_input_tokens": expected
        * config.global_batch_size
        * config.train_iters,
        "training_token_slots": length * config.global_batch_size * config.train_iters,
    }


def check_world(config: TrainConfig, world_size: int) -> int:
    dp = config.parallel.data_parallel_size(world_size)
    if config.global_batch_size % dp:
        raise ValueError(
            "global_batch_size must be divisible by data parallel size (microbatch=1)"
        )
    return dp


def validation_inventory(config: TrainConfig) -> dict:
    """Fast cache identity on an immutable shared dataset (size and nanosecond mtime).

    This is an optimization after full validation, not an adversarial integrity check.
    Regenerate the validation report whenever files are copied or modified.
    """
    return {
        str(p): [p.stat().st_size, p.stat().st_mtime_ns]
        for root in sorted({s.manifest.parent for s in config.sources})
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def validate_cached_plan(
    path: Path,
    config: TrainConfig,
    catalog: dict,
    world_size: int,
    *,
    verify_inventory: bool = True,
):
    """Check a full plan; filesystem inventory checks are offline-only at launch.

    Training passes verify_inventory=False to avoid recursively stat-ing a shared
    corpus before distributed initialization. Keep prepared files immutable.
    """
    report = read_json(path)
    if (
        report.get("config") != config.model_dump(mode="json")
        or report.get("catalog") != catalog
        or report.get("world_size") != world_size
        or report.get("full_data_validation") is not True
        or (
            verify_inventory
            and report.get("validation_inventory") != validation_inventory(config)
        )
    ):
        raise ValueError(
            "Validation report is stale or does not match; rerun full 'plan --report'"
        )
