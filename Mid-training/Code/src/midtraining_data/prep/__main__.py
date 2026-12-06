from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import PrepConfig, load_prep_config
from .pipeline import prepare
from .validation import inspect_pack, validate_prepared


def main():
    parser = argparse.ArgumentParser(
        description="CPU mid-training data preparation and Bridge packing"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument(
        "--num-workers", type=int, help="Override CPU document workers in YAML"
    )
    run.add_argument(
        "--progress",
        choices=["auto", "bar", "log", "off"],
        help="Progress on stderr: terminal bar, periodic log lines, or off",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="Verify and reuse completed sources from an identical run",
    )
    valid = subs.add_parser("validate")
    valid.add_argument("--output", required=True, type=Path)
    inspect = subs.add_parser("inspect")
    inspect.add_argument("--output", required=True, type=Path)
    inspect.add_argument("--source", required=True)
    inspect.add_argument("--pack-index", type=int, default=0)
    inspect.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.command == "run":
        cfg = load_prep_config(args.config)
        overrides = {}
        if args.num_workers is not None:
            if args.num_workers < 1:
                parser.error("num-workers must be positive")
            overrides["num_workers"] = args.num_workers
        if args.progress is not None:
            overrides["progress"] = args.progress
        cfg = PrepConfig.model_validate({**cfg.model_dump(), **overrides})
        result = prepare(cfg, resume=args.resume)
    elif args.command == "validate":
        result = validate_prepared(args.output)
    else:
        if args.max_tokens < 1 or args.pack_index < 0:
            parser.error("max-tokens must be positive and pack-index nonnegative")
        result = inspect_pack(
            args.output, args.source, args.pack_index, args.max_tokens
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
