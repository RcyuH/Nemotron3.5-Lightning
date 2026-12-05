from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from midtraining_data.config import load_config
from midtraining_data.git.clone import CloneManager, OWNER_MARKER
from midtraining_data.metadata.index import MetadataIndex, build_index
from midtraining_data.orchestration.pipeline import (
    cached_repository_summary,
    job_fingerprint,
)
from midtraining_data.utils import stable_digest


def setup_run(root: Path, fixture) -> Path:
    metadata = root / "SWE-rebench-V2/data.jsonl"
    metadata.parent.mkdir(parents=True)
    rows = [
        {
            "repo": f"owner/{name}",
            "instance_id": f"owner__{name}-1",
            "base_commit": fixture.base,
            "patch": fixture.patch,
            "test_patch": "",
            "problem_statement": "Fix connected computation.",
            "pr_description": "Fix both modules.",
            "license": "MIT",
            "language": "python",
            "meta": {},
        }
        for name in ("one", "two")
    ]
    metadata.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    paths = {
        name: str(root / name)
        for name in (
            "cloned_repo",
            "final_data",
            "auxiliary",
            "state",
            "staging",
            "reports",
        )
    }
    config = root / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "sources": {
                    "metadata_paths": [str(metadata)],
                    "revisions": {"SWE-rebench-V2": "test"},
                },
                "paths": paths,
            }
        )
    )
    build_index([metadata], {"SWE-rebench-V2": "test"}, root / "state/metadata.sqlite3")
    manager = CloneManager(root / "cloned_repo")
    for row in rows:
        target = manager.path_for(row["repo"])
        shutil.copytree(fixture.path, target)
        (target / OWNER_MARKER).write_text(
            json.dumps({"owner": "midtraining-data", "repository": row["repo"]})
        )
    return config


def invoke(config, workers, *extra):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "midtraining_data.orchestration.parallel",
            "--config",
            str(config),
            "--workers",
            str(workers),
            *extra,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def records(root):
    return {
        r["id"]: r
        for path in (root / "final_data").rglob("*.jsonl")
        for r in map(json.loads, path.read_text().splitlines())
    }


def test_two_workers_match_serial_and_resume_without_cloning(tmp_path, git_fixture):
    serial = setup_run(tmp_path / "serial", git_fixture)
    parallel = setup_run(tmp_path / "parallel", git_fixture)
    a = invoke(serial, 1)
    b = invoke(parallel, 2)
    assert a.returncode == b.returncode == 0, (a.stdout, b.stdout)
    assert records(serial.parent) == records(parallel.parent)

    def provenance(root):
        return {
            r["id"]: r
            for p in (root / "auxiliary/provenance").rglob("*.jsonl")
            for r in map(json.loads, p.read_text().splitlines())
        }

    assert provenance(serial.parent) == provenance(parallel.parent)
    events = [
        line for line in b.stdout.splitlines() if " START " in line or " END " in line
    ]
    assert " START " in events[0] and " START " in events[1]
    assert not list((parallel.parent / "cloned_repo").iterdir())
    assert not (parallel.parent / "reports/latest-run.json").exists()
    before = {
        p: p.stat().st_mtime_ns
        for p in (parallel.parent / "final_data").rglob("*.jsonl")
    }
    resumed = invoke(parallel, 2)
    assert resumed.returncode == 0, resumed.stdout
    state = json.loads((parallel.parent / "reports/progress.json").read_text())
    assert state["resumed_repositories"] == 2 and state["completed_this_run"] == 0
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in before.items())

    cfg = load_config(parallel)
    index = MetadataIndex(parallel.parent / "state/metadata.sqlite3")
    rs = list(index.records_for_repo("owner/one"))
    legacy = stable_digest(
        json.dumps(cfg.model_dump(mode="json"), sort_keys=True),
        *(r.record_id for r in rs),
        length=40,
    )
    assert job_fingerprint(cfg, [r.record_id for r in rs]) == legacy
    assert cached_repository_summary(cfg, index, "owner/one") is not None
    cfg.limits.max_tasks_per_repo = 1
    assert cached_repository_summary(cfg, index, "owner/one") is None


def test_resource_failure_does_not_mark_repo_completed(tmp_path, git_fixture):
    config = setup_run(tmp_path / "limited", git_fixture)
    result = invoke(config, 2, "--worker-memory-gib", "0.000001")
    assert result.returncode == 1, result.stdout
    report = json.loads((config.parent / "reports/full-run.json").read_text())
    assert report["status"] == "completed_with_errors"
    assert len(report["failures"]) == 2
    assert not list((config.parent / "cloned_repo").iterdir())
    assert not records(config.parent)


def test_failed_repository_does_not_stop_other_worker(tmp_path, git_fixture):
    config = setup_run(tmp_path / "failure", git_fixture)
    manager = CloneManager(config.parent / "cloned_repo")
    # An unowned clone must be rejected without deleting it.
    marker = manager.path_for("owner/one") / OWNER_MARKER
    marker.write_text(json.dumps({"owner": "someone-else"}))
    result = invoke(config, 2)
    assert result.returncode == 1, result.stdout
    report = json.loads((config.parent / "reports/full-run.json").read_text())
    assert len(report["failures"]) == 1
    assert report["failures"][0]["repository"] == "owner/one"
    assert any(s.get("documents", 0) > 0 for s in report["summaries"])
    assert marker.exists()


def test_cloud_handoff_skips_verified_baseline(tmp_path, git_fixture):
    import importlib.util

    script = Path(__file__).parents[1] / "scripts/prepare_modal.py"
    spec = importlib.util.spec_from_file_location("prepare_modal", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = setup_run(tmp_path / "handoff", git_fixture)
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(["owner/one"]))
    first = invoke(config, 1, "--repository-list", str(selected))
    assert first.returncode == 0, first.stdout
    bundle = tmp_path / "bundle"
    result = module.prepare(config, bundle)
    assert result["completed"] == result["pending"] == 1
    assert json.loads((bundle / "pending.json").read_text()) == ["owner/two"]
    second = invoke(config, 1, "--repository-list", str(bundle / "pending.json"))
    assert second.returncode == 0, second.stdout
    report = json.loads((config.parent / "reports/full-run.json").read_text())
    assert report["repositories_selected"] == 1
    assert [s["repository"] for s in report["summaries"]] == ["owner/two"]
    # A corrupted baseline must never silently exclude a repository from cloud work.
    shard = next((config.parent / "final_data").rglob("*.jsonl"))
    shard.write_text("corrupted\n")
    import pytest
    with pytest.raises(ValueError, match="checksum mismatch"):
        module.prepare(config, tmp_path / "bad-bundle")


def test_repository_list_rejects_unknown_repository(tmp_path, git_fixture):
    config = setup_run(tmp_path / "unknown", git_fixture)
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(["owner/not-in-index"]))
    result = invoke(config, 1, "--repository-list", str(selected))
    assert result.returncode != 0
    assert "absent, or excluded" in result.stdout
    assert not records(config.parent)
