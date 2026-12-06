#!/usr/bin/env python3
"""Split generated samples at semantic boundaries.

The default ``semantic`` strategy never cuts through a file, Issue/PR section,
multi-file change, or commit history unit. It requires matching auxiliary
provenance and writes a projected sidecar for every output chunk. The old
token-boundary splitter remains available as ``--strategy generic`` for an
explicit last-resort fallback.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from midtraining_data.analysis.samples import (  # noqa: E402
    SplitChunk,
    iter_jsonl_paths,
    iter_samples,
    split_text_by_token_limit,
)
from midtraining_data.analysis.semantic import (  # noqa: E402
    SemanticSplitError,
    build_chunk_auxiliary,
    iter_json_objects,
    split_semantically,
)


def load_tokenizer(name: str, *, local_files_only: bool, trust_remote_code: bool):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit("splitting requires transformers") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        name,
        use_fast=True,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise SystemExit("the selected tokenizer is not a fast tokenizer")
    return tokenizer


def inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def relative_source(source: Path, input_paths: list[Path]) -> Path:
    for input_path in input_paths:
        if input_path.is_dir():
            try:
                return source.relative_to(input_path)
            except ValueError:
                continue
    for category in ("issue_pr", "repository", "diff"):
        if category in source.parts:
            index = source.parts.index(category)
            tail = source.parts[index :]
            return Path(*tail)
    return Path(source.name)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def auxiliary_path(source: Path, input_paths: list[Path], root: Path) -> Path:
    """Resolve one matching sidecar without scanning the whole corpus."""

    candidates: list[Path] = []
    if input_paths[0].is_dir():
        try:
            relative = source.relative_to(input_paths[0])
            candidates.extend([root / relative, root / "provenance" / relative])
        except ValueError:
            pass
    for category in ("issue_pr", "repository", "diff"):
        if category in source.parts:
            category_parts = [category]
            if category == "diff":
                index = source.parts.index(category)
                if index + 1 < len(source.parts):
                    category_parts.append(source.parts[index + 1])
            category_relative = Path(*category_parts) / source.name
            candidates.extend(
                [
                    root / category_relative,
                    root / "provenance" / category_relative,
                ]
            )
            break
    candidates.extend([root / source.name, root / "provenance" / source.name])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"matching auxiliary sidecar not found for {source}")


def load_auxiliary_for_source(
    source: Path, input_paths: list[Path], root: Path
) -> dict[str, dict]:
    path = auxiliary_path(source, input_paths, root)
    index: dict[str, dict] = {}
    for line, row in iter_json_objects(path):
        sample_id = row.get("id")
        if not isinstance(sample_id, str):
            raise ValueError(f"{path}:{line}: auxiliary row has no string id")
        if sample_id in index:
            raise ValueError(f"duplicate auxiliary id in {path}: {sample_id}")
        index[sample_id] = row
    return index


def subtype_for(row: dict, source: Path) -> str:
    value = row.get("subtype")
    if isinstance(value, str) and value:
        return value
    parts = set(source.parts)
    if "issue_pr" in parts:
        return "issue_pr"
    if "repository" in parts:
        return "repository"
    if "code_evolution" in parts:
        return "diff_evolution"
    if "multi_file" in parts:
        return "diff_multi_file"
    raise ValueError(f"cannot infer subtype for auxiliary row {row.get('id')!r}")


def emit_chunk(
    out_final,
    out_aux,
    manifest,
    row: dict,
    auxiliary: dict,
    chunk,
    source: Path,
    line: int,
    subtype: str,
    *,
    generic: bool = False,
) -> None:
    out_final.write(
        json.dumps({"id": chunk.id, "text": chunk.text}, ensure_ascii=False) + "\n"
    )
    if out_aux is not None:
        aux = build_chunk_auxiliary(auxiliary, chunk, auxiliary["loss_spans"])
        out_aux.write(json.dumps(aux, ensure_ascii=False) + "\n")
    manifest.write(
        json.dumps(
            {
                "id": chunk.id,
                "parent_id": row["id"],
                "source": source.as_posix(),
                "line": line,
                "subtype": subtype,
                "strategy": "generic" if generic else "semantic",
                "tokens": chunk.tokens,
                "byte_start": chunk.byte_start,
                "byte_end": chunk.byte_end,
                "unit_labels": list(getattr(chunk, "unit_labels", ())),
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--threshold-length", required=True, type=int)
    parser.add_argument(
        "--strategy", choices=["semantic", "generic"], default="semantic"
    )
    parser.add_argument(
        "--auxiliary-dir",
        type=Path,
        help="matching provenance root; required for semantic splitting",
    )
    parser.add_argument(
        "--auxiliary-output-dir",
        type=Path,
        help="where projected provenance is written (defaults to output-dir/auxiliary)",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--on-error", choices=["raise", "skip"], default="raise")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow existing output files; otherwise fail before writing",
    )
    args = parser.parse_args()
    if args.threshold_length < 1:
        parser.error("--threshold-length must be positive")
    if args.strategy == "semantic" and args.auxiliary_dir is None:
        parser.error("semantic strategy requires --auxiliary-dir")

    output = args.output_dir.expanduser().resolve()
    input_paths = [path.expanduser().resolve() for path in args.input]
    input_dirs = [path for path in input_paths if path.is_dir()]
    if any(inside(output, path) for path in input_dirs):
        parser.error("output-dir cannot be inside an input directory")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error("output-dir is non-empty; pass --overwrite to replace files")
    auxiliary_output = (
        args.auxiliary_output_dir.expanduser().resolve()
        if args.auxiliary_output_dir
        else output / "auxiliary"
    )
    if args.strategy == "semantic" and any(
        inside(auxiliary_output, path) for path in input_dirs
    ):
        parser.error("auxiliary-output-dir cannot be inside an input directory")

    tokenizer = load_tokenizer(
        args.tokenizer,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    aux_root = args.auxiliary_dir.expanduser().resolve() if args.auxiliary_dir else None
    files = list(iter_jsonl_paths(input_paths))
    output.mkdir(parents=True, exist_ok=True)
    if args.strategy == "semantic":
        auxiliary_output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "split_manifest.jsonl"
    report = {
        "strategy": args.strategy,
        "tokenizer": args.tokenizer,
        "threshold_length": args.threshold_length,
        "input_files": len(files),
        "input_samples": 0,
        "output_samples": 0,
        "split_samples": 0,
        "max_output_tokens": 0,
        "skipped_errors": 0,
        "unsplittable_samples": 0,
        "repository_component_metadata_missing": 0,
        "manifest": str(manifest_path),
        "auxiliary_output": str(auxiliary_output)
        if args.strategy == "semantic"
        else None,
    }
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for source in files:
            source_aux = (
                load_auxiliary_for_source(source, input_paths, aux_root)
                if args.strategy == "semantic" and aux_root is not None
                else {}
            )
            relative = relative_source(source, input_paths)
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and not args.overwrite:
                parser.error(f"output file already exists: {destination}")
            aux_destination = auxiliary_output / relative
            if args.strategy == "semantic":
                aux_destination.parent.mkdir(parents=True, exist_ok=True)
                if aux_destination.exists() and not args.overwrite:
                    parser.error(
                        f"auxiliary output file already exists: {aux_destination}"
                    )
            final_temp = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            aux_temp = (
                aux_destination.with_name(f".{aux_destination.name}.{os.getpid()}.tmp")
                if args.strategy == "semantic"
                else None
            )
            source_errors: list[str] = []
            with final_temp.open("w", encoding="utf-8") as out_final:
                out_aux_context = (
                    aux_temp.open("w", encoding="utf-8")
                    if aux_temp is not None
                    else None
                )
                try:
                    for line, row in iter_samples(
                        source, on_error=args.on_error, errors=source_errors
                    ):
                        report["input_samples"] += 1
                        auxiliary = {}
                        if args.strategy == "semantic":
                            auxiliary = source_aux.get(row["id"])
                            if auxiliary is None:
                                raise ValueError(
                                    f"missing auxiliary row for {row['id']}"
                                )
                            subtype = subtype_for(auxiliary, source)
                            if subtype == "repository" and not (
                                isinstance(auxiliary.get("attributes"), dict)
                                and auxiliary["attributes"].get("component_ranges")
                            ):
                                report["repository_component_metadata_missing"] += 1
                            try:
                                chunks = split_semantically(
                                    row["text"],
                                    row["id"],
                                    subtype,
                                    auxiliary["loss_spans"],
                                    tokenizer,
                                    args.threshold_length,
                                    auxiliary.get("attributes"),
                                )
                            except SemanticSplitError:
                                report["unsplittable_samples"] += 1
                                if args.on_error == "raise":
                                    raise
                                source_errors.append(
                                    f"{source}:{line}: unsplittable sample"
                                )
                                continue
                        else:
                            generic_chunks = split_text_by_token_limit(
                                row["text"], row["id"], tokenizer, args.threshold_length
                            )
                            chunks = [
                                SplitChunk(
                                    chunk.id,
                                    chunk.text,
                                    chunk.parent_id,
                                    chunk.chunk_index,
                                    chunk.tokens,
                                    chunk.character_start,
                                    chunk.character_end,
                                )
                                for chunk in generic_chunks
                            ]
                            subtype = "unknown"
                        if len(chunks) > 1:
                            report["split_samples"] += 1
                        for chunk in chunks:
                            report["output_samples"] += 1
                            report["max_output_tokens"] = max(
                                report["max_output_tokens"], chunk.tokens
                            )
                            emit_chunk(
                                out_final,
                                out_aux_context,
                                manifest,
                                row,
                                auxiliary,
                                chunk,
                                source,
                                line,
                                subtype,
                                generic=args.strategy == "generic",
                            )
                finally:
                    if out_aux_context is not None:
                        out_aux_context.close()
            report["skipped_errors"] += len(source_errors)
            os.replace(final_temp, destination)
            if aux_temp is not None:
                os.replace(aux_temp, aux_destination)

    write_json(output / "split_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
