"""Bounded per-repository processes; only the supervisor publishes run reports."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..config import load_config
from ..git import CloneManager
from ..metadata.index import MetadataIndex, ensure_query_indexes
from ..reporting import corpus_report
from ..storage import StateStore, validate_output_tree
from ..utils import atomic_write_json, safe_slug, stable_digest
from .pipeline import PipelineRunner, cached_repository_summary, load_exclusions


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def process_tree_rss() -> dict[int, int]:
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
    own, parent = {}, {}
    for row in rows.splitlines():
        pid, ppid, kib = map(int, row.split())
        own[pid], parent[pid] = kib * 1024, ppid
    total = dict(own)
    for pid, size in own.items():
        seen = {pid}
        ancestor = parent[pid]
        while ancestor in parent and ancestor not in seen:
            seen.add(ancestor)
            total[ancestor] = total.get(ancestor, 0) + size
            ancestor = parent[ancestor]
    return total


@dataclass
class Job:
    repo: str
    name: str
    process: subprocess.Popen
    result_path: Path
    started: float
    started_at: str
    rss: int = 0


def terminate_job(job: Job) -> None:
    # Worker and Git descendants are in a separate session/process group.
    try:
        os.killpg(job.process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        job.process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(job.process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    job.process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-memory-gib", type=float, default=4)
    parser.add_argument("--repo-timeout-seconds", type=int, default=7200)
    parser.add_argument("--repository-list", type=Path, help="JSON array of repository keys to process")
    parser.add_argument("--worker-repository", help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1 or args.worker_memory_gib <= 0 or args.repo_timeout_seconds < 1:
        parser.error("Worker count, memory budget and timeout must be positive")
    config = load_config(args.config)
    database = config.paths.state / "metadata.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(database)
    if args.worker_repository:
        if args.worker_result is None:
            parser.error("Missing worker result path")
        result = PipelineRunner(config, database).run(
            repository=args.worker_repository, write_report=False
        )
        atomic_write_json(args.worker_result, result)
        return 0
    config.paths.reports.mkdir(parents=True, exist_ok=True)
    with (config.paths.state / "full-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another full-run driver already holds the lock")
        ensure_query_indexes(database)
        index = MetadataIndex(database)
        exclusions = load_exclusions(config.quality.benchmark_exclusion_manifest)
        repos = [r for r in index.repositories() if r not in exclusions]
        if args.repository_list is not None:
            requested = json.loads(args.repository_list.read_text())
            if not isinstance(requested, list) or not all(isinstance(r, str) for r in requested):
                raise ValueError("repository-list must be a JSON array of strings")
            if len(set(requested)) != len(requested) or set(requested) - set(repos):
                raise ValueError("repository-list contains duplicate, absent, or excluded repositories")
            requested_keys = set(requested)
            repos = [r for r in repos if r in requested_keys]
        if config.limits.max_repositories is not None:
            repos = repos[: config.limits.max_repositories]
        session = config.paths.reports / "workers" / uuid4().hex
        session.mkdir(parents=True)
        summaries, failures, pending = [], [], deque()
        rejections = Counter()
        active: dict[str, Job] = {}
        progress = {
            "status": "planning",
            "pid": os.getpid(),
            "started_at": now(),
            "config": str(args.config.resolve()),
            "workers": args.workers,
            "worker_memory_gib": args.worker_memory_gib,
            "repo_timeout_seconds": args.repo_timeout_seconds,
            "repositories_selected": len(repos),
            "repositories_attempted": 0,
            "resumed_repositories": 0,
            "completed_this_run": 0,
        }

        def checkpoint(status, *, aggregate=True):
            progress.update(
                status=status,
                updated_at=now(),
                failures=len(failures),
                current_repository=next(iter(active), None),
                active_repositories=[
                    {
                        "repository": j.repo,
                        "pid": j.process.pid,
                        "started_at": j.started_at,
                        "rss_bytes": j.rss,
                        "elapsed_seconds": round(time.monotonic() - j.started, 1),
                    }
                    for j in active.values()
                ],
                queued_repositories=len(pending),
            )
            atomic_write_json(config.paths.reports / "progress.json", progress)
            if not aggregate:
                return
            atomic_write_json(
                config.paths.reports / "full-run.json",
                {
                    **progress,
                    "summaries": summaries,
                    "failures": failures,
                    "rejections": dict(rejections),
                },
            )

        def fail_job(job, reason):
            terminate_job(job)
            failure = {
                "repository": job.name,
                "error_type": "WorkerFailure",
                "error": reason,
            }
            failures.append(failure)
            StateStore(config.paths.state).update(
                job.name, "failed", error_type="WorkerFailure", error=reason
            )
            try:
                CloneManager(config.paths.cloned_repo).cleanup(job.name)
            except Exception as exc:
                failure["cleanup_error"] = str(exc)[:500]
            print(f"{now()} FAILED {job.repo}: {reason}", flush=True)

        def interrupted(_signal, _frame):
            raise KeyboardInterrupt("Supervisor interrupted")

        signal.signal(signal.SIGTERM, interrupted)
        checkpoint("planning")
        try:
            for repo in repos:
                cached = cached_repository_summary(config, index, repo)
                if cached is not None:
                    summaries.append(cached)
                    progress["resumed_repositories"] += 1
                    progress["repositories_attempted"] += 1
                else:
                    pending.append(repo)
            print(
                f"{now()} RESUME {progress['resumed_repositories']} cached; {len(pending)} queued; workers={args.workers}",
                flush=True,
            )
            checkpoint("running")
            while pending or active:
                if shutil.disk_usage(config.paths.state).free < (
                    config.limits.min_free_disk_bytes or 0
                ):
                    for job in list(active.values()):
                        fail_job(job, "free_disk_below_minimum")
                    progress["repositories_attempted"] += len(active)
                    active.clear()
                    checkpoint("stopped_disk_limit")
                    return 2
                while pending and len(active) < args.workers:
                    repo = pending.popleft()
                    name = index.record_identities_for_repo(
                        repo, config.limits.max_tasks_per_repo
                    )[0][0]
                    result_path = (
                        session / f"{safe_slug(repo)}-{stable_digest(repo)}.json"
                    )
                    with result_path.with_suffix(".log").open("ab", buffering=0) as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-u",
                                "-m",
                                "midtraining_data.orchestration.parallel",
                                "--config",
                                str(args.config.resolve()),
                                "--worker-repository",
                                repo,
                                "--worker-result",
                                str(result_path),
                            ],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                        )
                    active[repo] = Job(
                        repo, name, proc, result_path, time.monotonic(), now()
                    )
                    print(f"{now()} START {repo} pid={proc.pid}", flush=True)
                    checkpoint("running")
                memory = process_tree_rss()
                for repo, job in list(active.items()):
                    job.rss = memory.get(job.process.pid, 0)
                    code = job.process.poll()
                    reason = None
                    if code is None and job.rss > args.worker_memory_gib * 1024**3:
                        reason = (
                            f"Worker tree RSS exceeded {args.worker_memory_gib} GiB"
                        )
                    elif (
                        code is None
                        and time.monotonic() - job.started > args.repo_timeout_seconds
                    ):
                        reason = (
                            f"Repository exceeded {args.repo_timeout_seconds}s deadline"
                        )
                    if reason:
                        fail_job(job, reason)
                    elif code is None:
                        continue
                    elif code != 0 or not job.result_path.is_file():
                        fail_job(
                            job,
                            f"Worker exited {code} without successful report; see {job.result_path.with_suffix('.log')}",
                        )
                    else:
                        result = json.loads(job.result_path.read_text())
                        terminate_job(
                            job
                        )  # Reap any Git descendants left by a timeout.
                        summaries.extend(result["summaries"])
                        failures.extend(result["failures"])
                        rejections.update(result["rejections"])
                        print(
                            f"{now()} END {repo} documents={sum(s.get('documents', 0) for s in result['summaries'])} failures={len(result['failures'])} seconds={time.monotonic() - job.started:.1f}",
                            flush=True,
                        )
                    del active[repo]
                    progress["repositories_attempted"] += 1
                    progress["completed_this_run"] += 1
                    checkpoint("running")
                checkpoint("running", aggregate=False)
                if active:
                    time.sleep(2)
            checkpoint("validating")
            validation = validate_output_tree(
                config.paths.final_data, config.paths.auxiliary
            )
            atomic_write_json(config.paths.reports / "validation.json", validation)
            atomic_write_json(
                config.paths.reports / "corpus-report.json",
                corpus_report(config.paths.final_data, config.paths.auxiliary),
            )
            status = (
                "completed"
                if validation["valid"] and not failures
                else "completed_with_errors"
            )
            checkpoint(status)
            print(f"{now()} {status}: {validation['records']} records", flush=True)
            return 0 if status == "completed" else 1
        except BaseException as exc:
            for job in list(active.values()):
                terminate_job(
                    job
                )  # Keep owned clones for resume on operator interruption.
            active.clear()
            progress["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            checkpoint("interrupted")
            raise


if __name__ == "__main__":
    raise SystemExit(main())
