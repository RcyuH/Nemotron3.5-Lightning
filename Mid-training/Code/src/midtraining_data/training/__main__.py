"""CPU plan and torch.distributed.run entry point."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from .catalog import (
    build_catalog,
    check_world,
    file_hash,
    validation_inventory,
    validate_cached_plan,
)
from .config import load_config, export_config
from .recipe import build_recipe, check_initial_checkpoint

logger = logging.getLogger(__name__)

DOWNLOAD_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16"
DOWNLOAD_REVISION = "434456c9a6753f29d24e23c95d622aaf17111b3b"


def launch_catalog(config, args, world):
    """Full corpus checks belong to the standalone CPU plan, never torchrun.

    All ranks take the same lightweight metadata path during training. Bridge
    owns distributed initialization, tokenizer construction and dataset setup.
    """
    catalog = build_catalog(
        config, verify=args.command == "plan" and not args.metadata_only
    )
    if args.command == "run" and args.validated_plan is not None:
        validate_cached_plan(
            args.validated_plan, config, catalog, world, verify_inventory=False
        )
    return catalog


def contract(config, catalog, world_size):
    versions = {}
    for name in (
        "torch",
        "megatron-bridge",
        "megatron-core",
        "transformers",
        "transformer-engine",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    repositories = {}
    for module_name in ("megatron.bridge", "megatron.core"):
        module = sys.modules.get(module_name)
        origin = getattr(module, "__file__", None)
        if origin:
            directory = str(Path(origin).parent)
            revision = subprocess.run(
                ["git", "-C", directory, "rev-parse", "HEAD"], capture_output=True
            )
            if revision.returncode == 0:
                import hashlib

                diff = subprocess.run(
                    ["git", "-C", directory, "diff", "HEAD", "--binary"],
                    capture_output=True,
                    check=True,
                )
                repositories[module_name] = {
                    "commit": revision.stdout.decode().strip(),
                    "tracked_diff_sha256": hashlib.sha256(diff.stdout).hexdigest(),
                }
    model_config = config.hf_config or config.pretrained_checkpoint
    model_assets = {}
    if model_config is not None:
        model_assets = {
            p.name: file_hash(p) for p in sorted(model_config.glob("*.json"))
        }
    return {
        "config": config.model_dump(mode="json"),
        "repositories": repositories,
        "model_config_files": model_assets,
        "catalog": catalog,
        "world_size": world_size,
        "versions": versions,
        "training_code": {
            p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


@contextlib.contextmanager
def run_guard(output: Path, expected: dict, *, resume: bool):
    """Single writer; never overwrite a previous run or silently start over."""
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "training-contract.json"
        markers = [
            output / "checkpoints" / name
            for name in ("latest_train_state.pt", "latest_checkpointed_iteration.txt")
        ]
        has_checkpoint = any(p.is_file() for p in markers)
        if resume and (not path.is_file() or not has_checkpoint):
            raise ValueError(
                "--resume requires an existing contract and checkpoint tracker"
            )
        if not resume and has_checkpoint:
            raise ValueError(
                "Run already has a checkpoint; use --resume or a new output"
            )
        if path.exists() and json.loads(path.read_text()) != expected:
            raise ValueError(
                "Run contract changed (data/model/optimizer/topology/code); use a new output"
            )
        if not path.exists():
            temporary = output / ".training-contract.tmp"
            temporary.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
            temporary.replace(path)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--config", type=Path, required=True)
        if command == "plan":
            cmd.add_argument("--world-size", type=int, default=1)
            cmd.add_argument(
                "--metadata-only",
                action="store_true",
                help="Skip full shard/mask validation",
            )
            cmd.add_argument("--report", type=Path)
        else:
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument(
                "--validated-plan",
                type=Path,
                help="Check a previous full plan against config/catalog; training never scans corpus contents or file inventory",
            )
            cmd.add_argument(
                "--stop-after",
                type=int,
                help="Exit at an iteration multiple; preserve total LR schedule for resume tests",
            )
    export = sub.add_parser(
        "export-config",
        help="Export all supported settings and defaults without reading data or importing Bridge",
    )
    export.add_argument("--config", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    download = sub.add_parser("download-base")
    download.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "download-base":
        from huggingface_hub import snapshot_download

        snapshot_download(
            DOWNLOAD_MODEL,
            revision=DOWNLOAD_REVISION,
            local_dir=args.output,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"],
        )
        logger.info("Downloaded pinned Base snapshot to %s", args.output)
        return
    config = load_config(args.config)
    if args.command == "export-config":
        export_config(config, args.output)
        logger.info("Exported complete config to %s", args.output)
        return
    rank = int(os.environ.get("RANK", "0"))
    world = (
        args.world_size
        if args.command == "plan"
        else int(os.environ.get("WORLD_SIZE", "1"))
    )
    dp = check_world(config, world)
    catalog = launch_catalog(config, args, world)
    if args.command == "plan":
        result = {
            "config": config.model_dump(mode="json"),
            "catalog": catalog,
            "world_size": world,
            "data_parallel_size": dp,
            "gradient_accumulation_steps": config.global_batch_size // dp,
            "full_data_validation": not args.metadata_only,
            "validation_inventory": validation_inventory(config)
            if not args.metadata_only
            else None,
        }
        encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(encoded)
        logger.info("Training plan:\n%s", encoded)
        return
    if args.stop_after is not None and not 0 < args.stop_after <= config.train_iters:
        parser.error("--stop-after must lie in [1, train_iters]")
    check_initial_checkpoint(config, resume=args.resume)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Training requires NVIDIA CUDA GPUs; use 'plan' for CPU validation"
        )
    # Bridge constructs the frozen local tokenizer during setup. The catalog
    # has already checked the snapshot's fingerprint; do not instantiate it twice.
    cfg = build_recipe(config, catalog, resume=args.resume, stop_after=args.stop_after)
    from megatron.bridge.training.gpt_step import forward_step
    from megatron.bridge.training.pretrain import pretrain
    from .accounting import SourceAccountingCallback

    accounting_interval = config.source_accounting_log_interval or config.save_interval
    accounting_callback = SourceAccountingCallback(
        [s for s in catalog["sources"] if s["split"] == "train"],
        seed=config.seed,
        output=config.output,
        log_interval=accounting_interval,
    )

    guard = (
        run_guard(config.output, contract(config, catalog, world), resume=args.resume)
        if rank == 0
        else contextlib.nullcontext()
    )
    with guard:
        pretrain(
            cfg,
            forward_step_func=forward_step,
            callbacks=[accounting_callback],
        )


if __name__ == "__main__":
    main()
