from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import random
import shutil
import sqlite3
import stat
import tempfile
import time
from contextlib import closing
from itertools import islice
from pathlib import Path

from ..utils import atomic_write_json
from . import FORMAT_VERSION
from .adapters import input_rows, records, sidecar_path
from .config import PrepConfig, SourceConfig
from .errors import SampleFailure
from .masks import split_raw_document
from .packing import PackedWriter, RollingPacker, digest_json, model_slots
from .parallel import document_builder
from .progress import PrepProgress

logger = logging.getLogger(__name__)


def file_sha256(path: Path, *, on_chunk=None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            if on_chunk is not None:
                on_chunk(len(chunk))
    return h.hexdigest()


def discover(source: SourceConfig) -> list[Path]:
    paths: set[Path] = set()
    for pattern in source.paths:
        found = [
            Path(p).resolve()
            for p in glob.glob(pattern, recursive=True)
            if Path(p).is_file()
        ]
        if not found:
            raise FileNotFoundError(f"No files matched source {source.name}: {pattern}")
        for p in found:
            if not str(p).endswith((".jsonl", ".jsonl.gz", ".parquet", ".pq")):
                raise ValueError(f"Unsupported input format: {p}")
            paths.add(p)
    return sorted(paths)


def inventory(
    paths: list[Path], *, progress_mode="off", interval=10.0, source=""
) -> list[dict]:
    result = []
    snapshots = [(path, path.stat()) for path in paths]
    details = {"files": f"0/{len(paths)}", "file": "-"}
    with PrepProgress(
        f"Hash {source}",
        mode=progress_mode,
        interval=interval,
        total=sum(s.st_size for _, s in snapshots),
        unit="bytes",
        metrics=lambda: details,
    ) as progress:
        for path, before in snapshots:
            details["file"] = path.name
            digest = file_sha256(path, on_chunk=progress.advance)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ValueError(
                    f"Input changed while hashing: {path}; use completed immutable shards"
                )
            result.append(
                {
                    "path": str(path),
                    "bytes": after.st_size,
                    "mtime_ns": after.st_mtime_ns,
                    "sha256": digest,
                }
            )
            details["files"] = f"{len(result)}/{len(paths)}"
    return result


def filter_missing_sidecars(
    source: SourceConfig,
    paths: list[Path],
    policy: str,
    *,
    progress_mode="off",
    interval=10.0,
):
    """Skip whole unpaired input shards before inventory or pilot row counting.

    Only absence is recoverable here. Permission errors, non-files and files
    disappearing after this preflight remain fatal.
    """
    if source.format != "masked_text":
        return paths, []
    kept, skipped = [], []
    with PrepProgress(
        f"Sidecars {source.name}",
        mode=progress_mode,
        interval=interval,
        total=len(paths),
        unit="shards",
        metrics=lambda: {"missing": len(skipped)},
    ) as progress:
        for path in paths:
            sidecar = sidecar_path(source, path)
            try:
                info = sidecar.stat()
            except FileNotFoundError:
                if policy != "skip":
                    raise
                record = {
                    "source_name": source.name,
                    "path": str(path),
                    "sidecar_path": str(sidecar),
                    "reason": "missing_sidecar",
                    "error_type": "FileNotFoundError",
                    "error": "Required loss-mask sidecar is missing; entire input shard skipped",
                }
                skipped.append(record)
                logger.error(
                    "Skipping input shard %s: missing sidecar %s", path, sidecar
                )
                progress.advance()
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Sidecar is not a regular file: {sidecar}")
            kept.append(path)
            progress.advance()
    return kept, skipped


def load_tokenizer(cfg: PrepConfig):
    from transformers import AutoTokenizer

    name, revision = cfg.tokenizer.name, cfg.tokenizer.revision
    local = Path(name).is_dir()
    if not local and not cfg.tokenizer.local_files_only:
        from huggingface_hub import HfApi

        revision = HfApi().model_info(name, revision=revision).sha
    elif not local and (
        len(revision) != 40
        or any(c not in "0123456789abcdef" for c in revision.lower())
    ):
        raise ValueError("Offline HF tokenizer requires an immutable commit SHA")
    tokenizer = AutoTokenizer.from_pretrained(
        name,
        revision=revision,
        use_fast=True,
        trust_remote_code=False,
        local_files_only=cfg.tokenizer.local_files_only,
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with original-text offsets is required")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id")
    # Persist the exact tokenizer used, including added tokens and normalizer.
    info = {
        "name": name,
        "revision": revision if not local else None,
        "backend_sha256": hashlib.sha256(
            tokenizer.backend_tokenizer.to_str().encode()
        ).hexdigest(),
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "special_tokens_map": tokenizer.special_tokens_map,
    }
    return tokenizer, info


def template_text(cfg: PrepConfig) -> str:
    path = (
        Path(__file__).parent / "templates/lightning35.jinja"
        if cfg.chat_template == "lightning35"
        else Path(cfg.chat_template)
    )
    text = path.read_text(encoding="utf-8")
    if any(s.enabled and s.format == "messages" for s in cfg.sources):
        if "generation" not in text or "endgeneration" not in text:
            raise ValueError(
                "Chat template must mark assistant turns with Jinja generation blocks"
            )
    return text


def prepare(cfg: PrepConfig, *, resume: bool = False) -> dict:
    """Process each source transactionally; resume completed sources, never mix runs."""
    cfg.output.mkdir(parents=True, exist_ok=True)
    # Exclusive lock prevents concurrent writers; stale locks require explicit inspection/removal.
    lock = cfg.output / ".prep.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Prep output is locked: {lock}. Check the owning process before removing a stale lock."
        ) from exc
    try:
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return _prepare_locked(cfg, resume=resume)
    finally:
        lock.unlink(missing_ok=True)


def _prepare_locked(cfg: PrepConfig, *, resume: bool) -> dict:
    import tokenizers
    import transformers

    tokenizer, tokenizer_info = load_tokenizer(cfg)
    template = template_text(cfg)
    source_paths = {}
    skipped_shards = {}
    inputs = []
    for source in cfg.sources:
        if not source.enabled:
            continue
        paths = discover(source)
        if any(p.is_relative_to(cfg.output) for p in paths):
            raise ValueError("Inputs must be outside the output directory")
        paths, skipped_shards[source.name] = filter_missing_sidecars(
            source,
            paths,
            cfg.sample_error_policy,
            progress_mode=cfg.progress,
            interval=cfg.progress_interval_seconds,
        )
        if source.max_records is not None:
            # A pilot must not hash an entire multi-terabyte corpus to read 32 rows.
            # Freeze only the deterministic prefix of files that will be consumed.
            selected, remaining = [], source.max_records
            for path in paths:
                selected.append(path)
                remaining -= sum(
                    1
                    for _ in islice(
                        records(path, skip_errors=cfg.sample_error_policy == "skip"),
                        remaining,
                    )
                )
                if remaining <= 0:
                    break
            paths = selected
        source_paths[source.name] = paths
        files = paths + (
            [sidecar_path(source, p) for p in paths]
            if source.format == "masked_text"
            else []
        )
        logger.info("Hashing %d input files for %s", len(files), source.name)
        inputs.append(
            {
                "source": source.name,
                "files": inventory(
                    files,
                    progress_mode=cfg.progress,
                    interval=cfg.progress_interval_seconds,
                    source=source.name,
                ),
                "skipped_shards": skipped_shards[source.name],
            }
        )
    code = {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    contract = {
        "format_version": FORMAT_VERSION,
        "config": cfg.model_dump(
            mode="json", exclude={"progress", "progress_interval_seconds"}
        ),
        "tokenizer": tokenizer_info,
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "versions": {
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "code": code,
        "inputs": inputs,
    }
    fingerprint = digest_json(contract)
    run_path = cfg.output / "run.json"
    if run_path.exists():
        if not resume:
            raise FileExistsError(
                "Output already contains a run; use --resume or a new output directory"
            )
        if json.loads(run_path.read_text())["fingerprint"] != fingerprint:
            raise ValueError(
                "Resume fingerprint mismatch: config, tokenizer, code or inputs changed; use a new output"
            )
    else:
        if any(p.name != ".prep.lock" for p in cfg.output.iterdir()):
            raise FileExistsError(
                "Refusing to write into a nonempty output without run.json"
            )
        tokenizer.save_pretrained(cfg.output / "tokenizer")
        (cfg.output / "chat_template.jinja").write_text(template, encoding="utf-8")
        atomic_write_json(run_path, {"fingerprint": fingerprint, **contract})

    results = []
    with document_builder(cfg, tokenizer, template) as builder:
        for source in cfg.sources:
            if not source.enabled:
                continue
            target = cfg.output / source.name
            receipt_path = target / "receipt.json"
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt["fingerprint"] != fingerprint:
                    raise ValueError(f"Receipt fingerprint mismatch: {target}")
                verify_files(target, receipt)
                logger.info("Resuming: verified completed source %s", source.name)
            else:
                if target.exists():
                    raise FileExistsError(
                        f"Incomplete target without receipt: {target}"
                    )
                stage = Path(
                    tempfile.mkdtemp(prefix=f".{source.name}.staging-", dir=cfg.output)
                )
                try:
                    stats = prepare_source(
                        source,
                        source_paths[source.name],
                        stage,
                        cfg,
                        tokenizer,
                        builder,
                        skipped_shards[source.name],
                    )
                    # Check inputs still have the size/mtime that was fingerprinted.
                    for source_input in inputs:
                        if source_input["source"] == source.name:
                            for f in source_input["files"]:
                                stat = Path(f["path"]).stat()
                                if (stat.st_size, stat.st_mtime_ns) != (
                                    f["bytes"],
                                    f["mtime_ns"],
                                ):
                                    raise ValueError(
                                        f"Input changed during processing: {f['path']}"
                                    )
                    receipt = {
                        "source": source.name,
                        "split": source.split,
                        "weight": source.weight,
                        "fingerprint": fingerprint,
                        "stats": stats,
                        "files": [
                            {
                                "name": p.name,
                                "bytes": p.stat().st_size,
                                "sha256": file_sha256(p),
                            }
                            for p in sorted(stage.iterdir())
                            if p.is_file()
                        ],
                    }
                    atomic_write_json(stage / "receipt.json", receipt)
                    stage.rename(target)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)
            results.append(receipt)
    manifest = {
        "format_version": FORMAT_VERSION,
        "fingerprint": fingerprint,
        "sequence_length": cfg.sequence_length,
        "pad_seq_to_mult": cfg.alignment,
        "loss_mask_alignment": "label_aligned_per_document",
        "blend_weights_basis": "requested_input_token_weights_not_applied_during_prep",
        "bridge_requirements": {
            "answer_only_loss": True,
            "micro_batch_size": 1,
            "pad_to_max_length": True,
            "return_cu_seqlen": True,
        },
        "sources": [
            {
                "name": r["source"],
                "split": r["split"],
                "weight": r["weight"],
                "parquet_glob": f"{r['source']}/part-*.parquet",
                "pack_metadata_file": f"{r['source']}/packing_metadata.json",
                "stats": r["stats"],
            }
            for r in results
        ],
    }
    atomic_write_json(cfg.output / "manifest.json", manifest)
    return manifest


def verify_files(directory: Path, receipt: dict) -> None:
    for f in receipt["files"]:
        path = directory / f["name"]
        if (
            not path.is_file()
            or path.stat().st_size != f["bytes"]
            or file_sha256(path) != f["sha256"]
        ):
            raise ValueError(f"Output checksum mismatch: {path}")


def prepare_source(
    source: SourceConfig,
    paths: list[Path],
    stage: Path,
    cfg: PrepConfig,
    tokenizer,
    builder,
    skipped_shards: list[dict],
) -> dict:
    started = time.monotonic()
    stats = {
        "input_records": 0,
        "accepted_records": 0,
        "output_documents": 0,
        "dropped_oversize": 0,
        "dropped_no_targets": 0,
        "dropped_errors": 0,
        "dropped_duplicate_ids": 0,
        "skipped_missing_sidecar_shards": len(skipped_shards),
        "split_records": 0,
        "boundary_masked_tokens": 0,
        "zero_offset_tokens": 0,
    }
    rng = random.Random(f"{cfg.seed}:{source.name}")
    writer = PackedWriter(stage, cfg, tokenizer.eos_token_id)
    packer = RollingPacker(cfg, rng)
    buffer, buffered_tokens = [], 0
    db_path = stage / ".ids.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY)")

    pack_write_seconds = 0.0

    def flush(*, final=False):
        nonlocal buffer, buffered_tokens, pack_write_seconds
        start_flush = time.monotonic()
        for docs in packer.drain(buffer, final=final):
            writer.write(docs)
        buffer, buffered_tokens = [], 0
        pack_write_seconds += time.monotonic() - start_flush

    try:
        with (stage / "rejected_shards.jsonl").open("w", encoding="utf-8") as stream:
            for record in skipped_shards:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        with (
            PrepProgress(
                f"Prep {source.name}",
                mode=cfg.progress,
                interval=cfg.progress_interval_seconds,
                unit="samples",
                metrics=lambda: {
                    "accepted": stats["accepted_records"],
                    "rejected": stats["input_records"] - stats["accepted_records"],
                    "errors": stats["dropped_errors"],
                    "packs": writer.total_packs,
                    "packed_tokens": writer.model_tokens,
                    "carry_tokens": packer.pending_tokens,
                    "carry_docs": len(packer.pending),
                    "pressure_packs": packer.stats["packing_emitted_pressure"],
                    "pack_write_s": round(pack_write_seconds, 1),
                    "missing_sidecars": len(skipped_shards),
                },
            ) as progress,
            (stage / "rejected.jsonl").open("w", encoding="utf-8") as rejected,
            closing(
                builder.documents(
                    input_rows(
                        source,
                        paths,
                        skip_errors=cfg.sample_error_policy == "skip",
                        defer_json=cfg.num_workers > 1,
                    ),
                    source,
                )
            ) as documents,
        ):

            def reject_error(record):
                if cfg.sample_error_policy == "raise":
                    raise ValueError(
                        f"{source.name} {record.get('path')} row {record.get('row_index')}: "
                        f"{record['error_type']}: {record['error']}"
                    )
                stats["dropped_errors"] += 1
                rejected.write(json.dumps(record, ensure_ascii=False) + "\n")
                logger.error(
                    "Skipping sample source=%s id=%s path=%s row=%s: %s: %s",
                    source.name,
                    record.get("id"),
                    record.get("path"),
                    record.get("row_index"),
                    record["error_type"],
                    record["error"],
                )

            for doc in documents:
                try:
                    stats["input_records"] += 1
                    if isinstance(doc, SampleFailure):
                        reject_error(doc.record)
                        continue
                    location = {k: doc.provenance[k] for k in ("path", "row_index")}
                    try:
                        db.execute("INSERT INTO ids VALUES (?)", (doc.id,))
                    except sqlite3.IntegrityError as exc:
                        reject_error(
                            {
                                "id": doc.id,
                                "source_name": source.name,
                                **location,
                                "reason": "duplicate_id",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                        )
                        stats["dropped_duplicate_ids"] += 1
                        continue
                    for key in ("boundary_masked_tokens", "zero_offset_tokens"):
                        stats[key] += doc.provenance.get(key, 0)
                    if len(doc.input_ids) < 2 or 1 not in doc.token_mask[1:]:
                        stats["dropped_no_targets"] += 1
                        rejected.write(
                            json.dumps(
                                {
                                    "id": doc.id,
                                    **location,
                                    "reason": "no_trainable_targets",
                                }
                            )
                            + "\n"
                        )
                        continue
                    if model_slots(doc, cfg.alignment) > cfg.sequence_length:
                        if source.oversize == "error":
                            reject_error(
                                {
                                    "id": doc.id,
                                    "source_name": source.name,
                                    **location,
                                    "reason": "oversize",
                                    "error_type": "ValueError",
                                    "error": f"{len(doc.input_ids)} tokens exceed capacity {cfg.sequence_length}",
                                    "tokens": len(doc.input_ids),
                                }
                            )
                            stats["dropped_oversize"] += 1
                            continue
                        if source.oversize == "drop":
                            stats["dropped_oversize"] += 1
                            rejected.write(
                                json.dumps(
                                    {
                                        "id": doc.id,
                                        **location,
                                        "reason": "oversize",
                                        "tokens": len(doc.input_ids),
                                    }
                                )
                                + "\n"
                            )
                            continue
                        docs = split_raw_document(doc, cfg.sequence_length)
                        stats["split_records"] += 1
                    else:
                        docs = iter([doc])
                    stats["accepted_records"] += 1
                    for part in docs:
                        if part is not doc and 1 not in part.token_mask[1:]:
                            raise ValueError(
                                "Raw split unexpectedly produced no supervised targets"
                            )
                        if buffer and (
                            buffered_tokens + len(part.input_ids)
                            > cfg.packing_buffer_tokens
                            or len(buffer) >= cfg.packing_buffer_documents
                        ):
                            flush()
                        buffer.append(part)
                        buffered_tokens += len(part.input_ids)
                        stats["output_documents"] += 1
                finally:
                    progress.advance()
            flush(final=True)
            close_started = time.monotonic()
            stats.update(writer.close())
            pack_write_seconds += time.monotonic() - close_started
            stats.update(packer.stats)
        if not stats["output_documents"] and not source.allow_empty:
            if cfg.sample_error_policy == "skip" and (
                stats["dropped_errors"] or skipped_shards
            ):
                logger.warning(
                    "Source %s has no trainable documents after sample/shard errors; publishing an empty receipt",
                    source.name,
                )
            else:
                raise ValueError(
                    f"Source {source.name} produced no trainable documents"
                )
        elapsed = time.monotonic() - started
        logger.info(
            "Finished %s: %d documents, %d model tokens in %.1fs (%.0f tokens/s), packing and writing %.1fs",
            source.name,
            stats["output_documents"],
            writer.model_tokens,
            elapsed,
            writer.model_tokens / max(elapsed, 1e-9),
            pack_write_seconds,
        )
    finally:
        writer.close_shard()
        db.close()
        db_path.unlink(missing_ok=True)
    return stats
