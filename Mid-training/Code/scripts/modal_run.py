"""Bounded, resumable CPU run. Upload a prepare_modal.py bundle before launch.

modal run --detach scripts/modal_run.py --seconds 3600
Each invocation costs at most its bounded compute allocation plus setup/storage;
there is no automatic retry, scheduled run, or self-relaunch.
"""
from pathlib import Path

import modal

CODE = Path(__file__).resolve().parents[1]
VOLUME_NAME = "nemotron-midtraining-v02-20261204"
app = modal.App("nemotron-midtraining-v01")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("git", "procps", "ca-certificates")
    .pip_install("httpx==0.28.1", "networkx==3.0", "pyarrow==22.0.0", "pydantic==2.12.5", "PyYAML==6.0.3", "rich==14.2.0", "typer==0.20.0")
    .add_local_file(CODE / "pyproject.toml", "/opt/code/pyproject.toml", copy=True)
    .add_local_file(CODE / "README.md", "/opt/code/README.md", copy=True)
    .add_local_dir(CODE / "src", "/opt/code/src", copy=True, ignore=["**/__pycache__/**", "*.pyc"])
    .run_commands("python -m pip install /opt/code")
)


@app.function(
    image=image, volumes={"/data": volume},
    cpu=(4.0, 4.0), memory=(16384, 16384),
    max_containers=1, min_containers=0, buffer_containers=0,
    scaledown_window=2, retries=0, timeout=4200,
)
def run_batch(seconds: int = 3600):
    import fcntl
    import gzip
    import hashlib
    import json
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    from datetime import datetime, timezone

    from midtraining_data.utils import atomic_write_json

    if not 60 <= seconds <= 3600:
        raise ValueError("Pilot seconds must be between 60 and 3600")
    started = time.monotonic()
    input_dir = Path("/data/input")
    state = Path("/data/state")
    reports = Path("/data/reports")
    state.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    with (state / "cloud-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = json.loads((input_dir / "READY.json").read_text())
        if digest(input_dir / "baseline-manifest.json") != ready["manifest_sha256"]:
            raise ValueError("Incomplete or modified input bundle")
        manifest = json.loads((input_dir / "baseline-manifest.json").read_text())
        for filename, key in (("config.yaml", "remote_config_sha256"), ("pending.json", "pending_sha256")):
            if digest(input_dir / filename) != manifest[key]:
                raise ValueError(f"Input checksum mismatch: {filename}")
        pending_path = input_dir / "pending-cloud.json"
        if not pending_path.is_file():
            pending_path = input_dir / "pending.json"
        # SQLite random reads stay on ephemeral SSD; checkpoints/output stay durable.
        local_db = Path("/tmp/midtraining/metadata.sqlite3")
        local_db.parent.mkdir(parents=True, exist_ok=True)
        metadata_archive = input_dir / "metadata.sqlite3.gz"
        metadata_parts = sorted(input_dir.glob("metadata.sqlite3.gz.part-*"))
        if not metadata_archive.is_file() and metadata_parts:
            # Large Volume uploads are split into independently retryable parts.
            metadata_archive = Path("/tmp/midtraining/metadata.sqlite3.gz")
            with metadata_archive.open("wb") as target:
                for part in metadata_parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, target, length=8 * 1024**2)
        if not metadata_archive.is_file():
            raise FileNotFoundError("No metadata.sqlite3.gz or split archive parts in /data/input")
        with gzip.open(metadata_archive, "rb") as source, local_db.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024**2)
        if digest(local_db) != manifest["metadata_sha256"]:
            raise ValueError("Metadata checksum mismatch")
        database = state / "metadata.sqlite3"
        if database.is_symlink():
            database.unlink()
        elif database.exists():
            raise ValueError("Unexpected database file: refusing to overwrite")
        database.symlink_to(local_db)
        info = {
            "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
            "seconds_limit": seconds, "cpu_limit": 4, "memory_limit_mib": 16384,
            "local_completed": len(manifest["local_completed"]),
            "pending_at_handoff": len(manifest["pending_repositories"]),
            "pending_for_this_run": len(json.loads(pending_path.read_text())),
            "baseline_manifest_sha256": ready["manifest_sha256"],
        }
        atomic_write_json(reports / "cloud-run.json", info)
        proc = None
        try:
            proc = subprocess.Popen([
                sys.executable, "-u", "-m", "midtraining_data.orchestration.parallel",
                "--config", str(input_dir / "config.yaml"),
                "--repository-list", str(pending_path),
                "--workers", "4", "--worker-memory-gib", "3.5",
                "--repo-timeout-seconds", "7200",
            ], start_new_session=True)
            last_commit = 0.0
            while proc.poll() is None and time.monotonic() - started < seconds:
                if time.monotonic() - last_commit >= 60:
                    volume.commit()
                    last_commit = time.monotonic()
                time.sleep(5)
            info["status"] = "time_limit" if proc.poll() is None else "finished"
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                # Supervisor terminates worker process groups before exiting.
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            info.update(
                exit_code=proc.returncode if proc else None,
                elapsed_seconds=round(time.monotonic() - started, 1),
                ended_at=datetime.now(timezone.utc).isoformat(),
            )
            if info["status"] == "running":
                info["status"] = "failed"
            atomic_write_json(reports / "cloud-run.json", info)
            volume.commit()
        return info


@app.local_entrypoint()
def main(seconds: int = 3600):
    if not 60 <= seconds <= 3600:
        raise ValueError("Pilot seconds must be between 60 and 3600")
    call = run_batch.spawn(seconds)
    print(f"Function call: {call.object_id}", flush=True)
    print(call.get(), flush=True)
