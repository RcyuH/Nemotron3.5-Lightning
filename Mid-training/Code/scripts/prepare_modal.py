"""Freeze a local baseline and export only the metadata and remaining work.

The local supervisor must be stopped first. Completed local data stays local;
the checksummed manifest is the contract for combining local and cloud shards.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

from midtraining_data.config import load_config
from midtraining_data.metadata.index import MetadataIndex
from midtraining_data.orchestration.pipeline import cached_repository_summary, load_exclusions
from midtraining_data.utils import atomic_write_json


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(config_path: Path, destination: Path) -> dict:
    config = load_config(config_path)
    # Fail closed: never freeze a baseline while local workers can publish shards.
    with (config.paths.state / "full-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        destination.mkdir(parents=True, exist_ok=False)
        database = config.paths.state / "metadata.sqlite3"
        index = MetadataIndex(database)
        excluded = load_exclusions(config.quality.benchmark_exclusion_manifest)
        repos = [r for r in index.repositories() if r not in excluded]
        if config.limits.max_repositories is not None:
            repos = repos[:config.limits.max_repositories]
        completed, pending = [], []
        for repo in repos:
            summary = cached_repository_summary(config, index, repo)
            if summary is None:
                pending.append(repo)
                continue
            for output in summary.get("outputs", []):
                for path_key, hash_key in (("path", "sha256"), ("sidecar_path", "sidecar_sha256")):
                    if digest(Path(output[path_key])) != output[hash_key]:
                        raise ValueError(f"Baseline checksum mismatch: {output[path_key]}")
            completed.append({"key": repo, "summary": summary})
        atomic_write_json(destination / "pending.json", pending)
        remote = config.model_dump(mode="json")
        remote["sources"]["metadata_paths"] = []  # Already indexed, never rebuild from raw files.
        remote["paths"] = {
            "cloned_repo": "/tmp/midtraining/cloned_repo",
            "final_data": "/data/final_data/full-v0.1-modal",
            "auxiliary": "/data/auxiliary/full-v0.1-modal",
            "state": "/data/state",
            "staging": "/data/staging",
            "reports": "/data/reports",
        }
        if config.quality.benchmark_exclusion_manifest:
            shutil.copyfile(config.quality.benchmark_exclusion_manifest, destination / "exclusions.txt")
            remote["quality"]["benchmark_exclusion_manifest"] = "/data/input/exclusions.txt"
        (destination / "config.yaml").write_text(yaml.safe_dump(remote, sort_keys=False))
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "local_config": config.model_dump(mode="json"),
            "local_completed": completed,
            "pending_repositories": pending,
            "metadata_sha256": digest(database),
            "remote_config_sha256": digest(destination / "config.yaml"),
            "pending_sha256": digest(destination / "pending.json"),
            "note": "Keep local baseline immutable. Cloud output contains only pending repositories; combine both, excluding pilot data.",
        }
        atomic_write_json(destination / "baseline-manifest.json", manifest)
        print(f"Baseline: {len(completed)} completed; {len(pending)} pending. Compressing metadata.", flush=True)
        with database.open("rb") as source, gzip.open(destination / "metadata.sqlite3.gz", "wb", compresslevel=1) as target:
            shutil.copyfileobj(source, target, length=8 * 1024**2)
        atomic_write_json(destination / "READY.json", {"manifest_sha256": digest(destination / "baseline-manifest.json")})
        return {"completed": len(completed), "pending": len(pending), "bundle": str(destination)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.destination)))
