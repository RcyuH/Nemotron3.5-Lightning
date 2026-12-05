"""Upload a frozen bundle, refusing stale baselines and concurrent local runs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import modal

from midtraining_data.config import PipelineConfig
from midtraining_data.metadata.index import MetadataIndex
from midtraining_data.orchestration.pipeline import cached_repository_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--volume", default="nemotron-midtraining-v01-20261203")
    args = parser.parse_args()
    ready = json.loads((args.bundle / "READY.json").read_text())
    manifest_path = args.bundle / "baseline-manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != ready["manifest_sha256"]:
        raise ValueError("Invalid bundle manifest")
    manifest = json.loads(manifest_path.read_text())
    config = PipelineConfig.model_validate(manifest["local_config"])
    with (config.paths.state / "full-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = MetadataIndex(config.paths.state / "metadata.sqlite3")
        for repo in manifest["pending_repositories"]:
            if cached_repository_summary(config, index, repo) is not None:
                raise ValueError(f"Stale bundle: local run has completed {repo}; regenerate before uploading")
        for completed in manifest["local_completed"]:
            if cached_repository_summary(config, index, completed["key"]) != completed["summary"]:
                raise ValueError(f"Local baseline changed: {completed['key']}")
        volume = modal.Volume.from_name(args.volume, create_if_missing=True, version=2)
        # No force: an existing cloud handoff must never be silently overwritten.
        with volume.batch_upload() as batch:
            batch.put_directory(args.bundle, "/input")
    print(f"Uploaded {args.bundle} to {args.volume}:/input")


if __name__ == "__main__":
    main()
