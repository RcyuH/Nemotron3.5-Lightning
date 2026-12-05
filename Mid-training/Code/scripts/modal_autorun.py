"""Resume Modal data jobs, pull committed shards, and stop before paid usage.

This controller is intentionally conservative: it never merges cloud output
into the local baseline, never launches when billing cannot be read, and stops
when the configured credit ceiling or any billed cost is observed. The Modal
function remains detached; this process only coordinates completed cycles.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any


MODAL = "/Users/rcyuh/code/base_venv/bin/modal"
VOLUME = "nemotron-midtraining-v01-20261203"
PROFILE = "duytungihb"
APP_SCRIPT = Path(__file__).resolve().parent / "modal_run.py"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = PROJECT_ROOT / "Data/modal-transfer/modal-transfer-20261203-113037"
DEFAULT_DOWNLOAD = PROJECT_ROOT / "Data/cloud_download/modal-pilot-20261203-113037"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def run_cli(args: list[str], *, timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [MODAL, *args], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=timeout, check=False,
    )


class Controller:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.download = args.download.resolve()
        self.log_path = args.log.resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, message: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        self.log.write(line + "\n")

    def modal(self, args: list[str], *, timeout: int = 1800) -> str:
        result = run_cli(["--profile", PROFILE, *args], timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"Modal command failed ({result.returncode}): {result.stdout[-2000:]}")
        return result.stdout

    def app_rows(self) -> list[dict[str, Any]]:
        raw = self.modal(["app", "list", "--json"], timeout=120)
        rows = json.loads(raw)
        if not isinstance(rows, list):
            raise ValueError("Modal app list did not return an array")
        return rows

    def wait_for_stopped(self, app_id: str) -> None:
        while True:
            rows = {row.get("app_id"): row for row in self.app_rows()}
            row = rows.get(app_id)
            if row is None:
                raise RuntimeError(f"App disappeared before completion: {app_id}")
            state = str(row.get("state", ""))
            tasks = row.get("tasks")
            self.write(f"WAIT app={app_id} state={state} tasks={tasks}")
            if state in {"stopped", "terminated", "failed"}:
                return
            time.sleep(self.args.poll_seconds)

    def list_files(self, remote_dir: str) -> dict[str, int]:
        output = self.modal(["volume", "ls", VOLUME, remote_dir, "--json"], timeout=180)
        rows = json.loads(output)
        prefix = remote_dir.strip("/") + "/"
        return {
            row["filename"][len(prefix):]: int(row["size"])
            for row in rows
            if row.get("type") == "file" and row.get("filename", "").startswith(prefix)
        }

    def download_file(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "--profile", PROFILE, "volume", "get", "--force", VOLUME,
            remote, str(local),
        ]
        last_output = ""
        for attempt in range(4):
            result = run_cli(command, timeout=1800)
            if result.returncode == 0:
                return
            last_output = result.stdout[-2000:]
            if attempt < 3:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Download failed for {remote}: {last_output}")

    def sync_tree(self, remote_dir: str, local_dir: Path) -> int:
        remote_files = self.list_files(remote_dir)
        pending: list[tuple[str, int, Path]] = []
        for relative, size in sorted(remote_files.items()):
            local = local_dir / relative
            if local.is_file() and local.stat().st_size == size:
                continue
            pending.append((relative, size, local))
        downloaded = 0
        workers = min(4, max(1, len(pending)))
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        self.download_file,
                        "/" + remote_dir.strip("/") + "/" + relative,
                        local,
                    ): relative
                    for relative, _size, local in pending
                }
                for future in as_completed(futures):
                    future.result()
                    downloaded += 1
        if downloaded:
            self.write(f"SYNC {remote_dir} downloaded={downloaded} total={len(remote_files)}")
        return downloaded

    def sync_outputs(self) -> dict[str, Any]:
        final = self.download / "final_data" / "full-v0.1-modal"
        auxiliary = self.download / "auxiliary" / "full-v0.1-modal" / "provenance"
        mappings = [
            ("final_data/full-v0.1-modal/repository", final / "repository"),
            ("final_data/full-v0.1-modal/issue_pr", final / "issue_pr"),
            ("final_data/full-v0.1-modal/diff/code_evolution", final / "diff" / "code_evolution"),
            ("final_data/full-v0.1-modal/diff/multi_file", final / "diff" / "multi_file"),
        ]
        total_downloaded = 0
        for remote_dir, local_dir in mappings:
            total_downloaded += self.sync_tree(remote_dir, local_dir)
            relative = remote_dir.removeprefix("final_data/full-v0.1-modal/")
            total_downloaded += self.sync_tree(
                "auxiliary/full-v0.1-modal/provenance/" + relative,
                auxiliary / relative,
            )
        total_downloaded += self.sync_tree(
            "state/repositories", self.download / "state" / "repositories"
        )
        # Reports are small and include the newest checkpoint and worker logs.
        reports_parent = self.download
        result = run_cli(
            ["--profile", PROFILE, "volume", "get", "--force", VOLUME,
             "/reports", str(reports_parent)], timeout=1800
        )
        if result.returncode:
            raise RuntimeError(f"Report download failed: {result.stdout[-2000:]}")
        self.write(f"SYNC complete downloaded_files={total_downloaded}")
        return {"downloaded_files": total_downloaded}

    def validate(self) -> dict[str, Any]:
        sys.path.insert(0, str(PROJECT_ROOT / "Code" / "src"))
        from midtraining_data.storage import validate_output_tree

        result = validate_output_tree(
            self.download / "final_data" / "full-v0.1-modal",
            self.download / "auxiliary" / "full-v0.1-modal",
        )
        self.write(f"VALIDATE valid={result['valid']} records={result['records']} failures={len(result['failures'])}")
        if not result["valid"]:
            raise RuntimeError("Downloaded cloud tree failed validation: " + str(result["failures"][:5]))
        return result

    def billing_guard(self) -> dict[str, Any]:
        summary = json.loads(self.modal(["billing", "summary", "--json"], timeout=180))
        billed = Decimal(str(summary.get("billed_cost", "0")))
        breakdown = summary.get("metered_cost_breakdown", {})
        required = {"ephemeral_apps", "deployed_apps", "network_egress"}
        if not required.issubset(breakdown):
            raise RuntimeError("Billing summary omitted compute breakdown; refusing another run")
        used = sum(Decimal(str(value)) for key, value in breakdown.items() if key != "volumes")
        remaining = self.args.credit_limit - used
        result = {
            "metered_cost": str(summary.get("metered_cost")),
            "billed_cost": str(billed),
            "compute_used": str(used),
            "credit_limit": str(self.args.credit_limit),
            "remaining_estimate": str(remaining),
        }
        self.write("BILLING " + json.dumps(result, sort_keys=True))
        if billed > 0:
            raise RuntimeError("Billed cost is non-zero; stopping before out-of-pocket usage")
        if remaining < self.args.next_run_reserve:
            raise RuntimeError(
                f"Remaining estimated credit {remaining} is below next-run reserve {self.args.next_run_reserve}"
            )
        return result

    def launch(self, cycle: int) -> str:
        name = f"nemotron-midtraining-auto-{utc_stamp()}-{cycle}"
        log = self.log_path.parent / f"{name}.modal.log"
        stream = log.open("ab", buffering=0)
        process = subprocess.Popen(
            [MODAL, "run", "--profile", PROFILE, "--detach", "--timestamps",
             "--name", name, str(APP_SCRIPT), "--seconds", str(self.args.seconds)],
            cwd=str(APP_SCRIPT.parent.parent), stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.write(f"LAUNCH name={name} launcher_pid={process.pid} log={log}")
        deadline = time.monotonic() + self.args.launch_timeout_seconds
        app_id = None
        while time.monotonic() < deadline:
            for row in self.app_rows():
                if row.get("description") == name:
                    app_id = row.get("app_id")
                    break
            if app_id:
                break
            time.sleep(5)
        if not app_id:
            raise RuntimeError(f"Could not find launched Modal app {name}")
        self.write(f"LAUNCHED app_id={app_id} name={name}")
        return str(app_id)

    def run(self) -> None:
        current = self.args.start_app_id
        for cycle in range(self.args.max_cycles or 10**9):
            self.write(f"CYCLE {cycle} waiting app={current}")
            self.wait_for_stopped(current)
            self.sync_outputs()
            self.validate()
            self.billing_guard()
            current = self.launch(cycle + 1)
        self.write("STOP max_cycles reached")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-app-id", required=True)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--launch-timeout-seconds", type=int, default=600)
    parser.add_argument("--credit-limit", type=Decimal, default=Decimal("30"))
    parser.add_argument("--next-run-reserve", type=Decimal, default=Decimal("0.60"))
    parser.add_argument("--download", type=Path, default=DEFAULT_DOWNLOAD)
    parser.add_argument("--log", type=Path, default=PROJECT_ROOT / "Data/reports/modal-autorun.log")
    args = parser.parse_args()
    if not 60 <= args.seconds <= 3600:
        parser.error("seconds must be between 60 and 3600")
    if args.max_cycles < 0 or args.poll_seconds < 5:
        parser.error("max-cycles must be non-negative and poll-seconds at least 5")
    Controller(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
