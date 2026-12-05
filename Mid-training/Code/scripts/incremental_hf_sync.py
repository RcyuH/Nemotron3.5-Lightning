"""Incrementally upload stable final-data shards and reclaim verified local space."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi


def remote_files(api: HfApi, repo_id: str) -> set[str]:
    return {item.rfilename for item in (api.dataset_info(repo_id).siblings or [])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--stable-seconds", type=int, default=900)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    api = HfApi()
    args.stage_dir.mkdir(parents=True, exist_ok=True)

    while True:
        cutoff = time.time() - args.stable_seconds
        staged: list[tuple[Path, Path]] = []
        if args.stage_dir.exists():
            shutil.rmtree(args.stage_dir)
        args.stage_dir.mkdir(parents=True)
        for source in sorted(args.data_dir.rglob("*.jsonl")):
            try:
                if source.stat().st_mtime > cutoff:
                    continue
                relative = source.relative_to(args.data_dir)
                target = args.stage_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(source)
                staged.append((source, relative))
            except FileNotFoundError:
                continue
        if not staged:
            if args.once:
                return 0
            time.sleep(args.poll_seconds)
            continue
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=args.stage_dir,
            allow_patterns=["**/*.jsonl"],
            commit_message="Incremental upload of stable Nemotron data shards",
        )
        uploaded = remote_files(api, args.repo_id)
        removed = 0
        for source, relative in staged:
            if str(relative).replace("\\", "/") not in uploaded:
                continue
            try:
                source.unlink()
                removed += 1
            except FileNotFoundError:
                pass
        print(json.dumps({"staged": len(staged), "verified_remote": sum(str(r).replace("\\", "/") in uploaded for _, r in staged), "removed": removed}), flush=True)
        shutil.rmtree(args.stage_dir, ignore_errors=True)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
