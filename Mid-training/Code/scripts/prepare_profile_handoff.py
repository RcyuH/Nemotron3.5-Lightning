"""Prepare a resumable Modal input list from a downloaded cloud state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pending", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pending = json.loads(args.pending.read_text())
    completed = {
        json.loads(path.read_text()).get("repository")
        for path in args.state_dir.glob("*.json")
    }
    remaining = [repo for repo in pending if repo not in completed]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(remaining, indent=2) + "\n")
    print(json.dumps({"pending": len(pending), "completed": len(completed), "remaining": len(remaining)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
