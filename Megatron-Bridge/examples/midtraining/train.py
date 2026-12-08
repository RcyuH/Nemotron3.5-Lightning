# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Nemotron 3.5 Lightning mid-training on offline packed Parquet sources."""

import argparse
import json
import logging
import math
from pathlib import Path

import yaml


def read_json(path):
    """Read an offline manifest, HF config or progress contract."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_packs(directory, data, model, eval_iters):
    """Resolve the small prep manifests. The Bridge builder opens shards after distributed init."""
    sources, roots = [], {}
    identity = None
    cp = model["context_parallel_size"]
    tp = model["tensor_model_parallel_size"]
    multiple = math.lcm(2 * cp if cp > 1 else 1, cp * tp if model["sequence_parallel"] else 1)
    for selection in data["sources"]:
        path = (directory / (selection.get("manifest") or data["manifest"])).resolve()
        if path not in roots:
            manifest = read_json(path)
            run = read_json(path.parent / "run.json")
            if (manifest["format_version"], manifest["loss_mask_alignment"]) != (
                "midtraining-packed-v1",
                "label_aligned_per_document",
            ) or manifest["fingerprint"] != run["fingerprint"]:
                raise ValueError(f"Incompatible packed manifest or run.json: {path}")
            length, alignment = manifest["sequence_length"], manifest["pad_seq_to_mult"]
            if alignment <= 0 or length <= 0 or alignment % multiple or length % multiple:
                raise ValueError(
                    f"{path}: sequence_length={length}, pad_seq_to_mult={alignment}; "
                    f"this TP/SP/CP topology requires multiples of {multiple}"
                )
            tokenizer = path.parent / "tokenizer"
            if not (tokenizer / "tokenizer.json").is_file():
                raise FileNotFoundError(tokenizer / "tokenizer.json")
            current = length, alignment, run["tokenizer"]["backend_sha256"], run["tokenizer"]["eos_token_id"]
            if identity is not None and identity != current:
                raise ValueError("Selected manifests must share sequence length, alignment and tokenizer")
            identity = current
            roots[path] = manifest
        manifest = roots[path]
        name, weight = selection["source"], selection["weight"]
        matches = [s for s in manifest["sources"] if s["name"] == name]
        if len(matches) != 1 or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Unknown/ambiguous source or invalid weight: {selection}")
        row = matches[0]
        split, stats = row["split"], row["stats"]
        if split not in {"train", "valid"} or any((s["name"], s["split"]) == (name, split) for s in sources):
            raise ValueError(f"Unsupported split or duplicate source: {split}/{name}")
        if stats["packs"] <= 0 or stats["model_tokens"] <= 0:
            raise ValueError(f"No training tokens in {name}")
        sources.append(
            dict(
                name=name,
                split=split,
                path=str(path.parent / row["parquet_glob"]),
                packs=stats["packs"],
                tokens=stats["model_tokens"],
                supervised=stats["supervised_tokens"],
                weight=weight,
                fingerprint=manifest["fingerprint"],
            )
        )
    splits = {s["split"] for s in sources}
    if "train" not in splits or ("valid" in splits) != (eval_iters > 0):
        raise ValueError("Select train sources; select valid sources exactly when eval_iters > 0")
    return identity[0], identity[1], next(iter(roots)).parent / "tokenizer", sources


def atomic_json(path, value):
    """Publish a complete rank-zero snapshot for concurrent readers."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def progress_callbacks(output, sources, interval, contract):
    """Count packs from the native global schedule up to Bridge's consumed sample cursor."""
    import numpy as np

    from megatron.bridge.training.callbacks import CallbackManager
    from megatron.bridge.utils.common_utils import get_rank_safe

    callbacks = CallbackManager()
    if get_rank_safe() != 0:
        return callbacks
    train = [s for s in sources if s["split"] == "train"]
    total_weight = sum(s["weight"] for s in train)
    cursor = 0
    counts = np.zeros(len(train), dtype=np.int64)

    def record(ctx, event):
        nonlocal cursor, counts
        state = ctx.state.train_state
        if event == "step" and (state.step == 0 or state.step % interval):
            return
        end = state.consumed_train_samples
        schedule = ctx.state.cfg.dataset._train_source_index
        if end > len(schedule):
            raise ValueError("Consumed sample count exceeds the native blend schedule")
        if end < cursor:
            counts.fill(0)
            cursor = 0
        counts += np.bincount(schedule[cursor:end], minlength=len(train))
        cursor = end
        rows = []
        for s, count in zip(train, counts.tolist()):
            epochs = count / s["packs"]
            rows.append(
                dict(
                    source=s["name"],
                    packs_seen=count,
                    unique_tokens=s["tokens"],
                    target_token_share=s["weight"] / total_weight,
                    estimated_tokens_seen=round(epochs * s["tokens"]),
                    estimated_supervised_tokens=round(epochs * s["supervised"]),
                    estimated_epochs=epochs,
                )
            )
        total = sum(row["estimated_tokens_seen"] for row in rows)
        for row in rows:
            row["estimated_token_share"] = row["estimated_tokens_seen"] / total if total else 0.0
        report = dict(
            event=event, step=state.step, consumed_train_samples=end, estimated_tokens_seen=total, sources=rows
        )
        if event == "train_start":
            output.mkdir(parents=True, exist_ok=True)
            atomic_json(output / "blend-contract.json", contract)
        atomic_json(output / "source-progress.json", report)
        with (output / "source-progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report) + "\n")

    for hook, event in (
        ("on_train_start", "train_start"),
        ("on_train_step_start", "step"),
        ("on_checkpoint_save", "checkpoint"),
        ("on_train_end", "train_end"),
    ):
        callbacks.register(hook, lambda ctx, event=event: record(ctx, event))
    return callbacks


def run(directory, *, hf_config, pretrained_checkpoint, output, freeze_router, data, bridge, resume, check_data):
    """Configure the Lightning pretrain recipe and launch the Bridge training loop."""
    model = bridge["model"]
    length, alignment, tokenizer, sources = load_packs(directory, data, model, bridge["validation"]["eval_iters"])
    if check_data:
        logging.info(
            "Packed manifests OK: %d sources, sequence length %d, alignment %d", len(sources), length, alignment
        )
        return

    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing import PackedSequenceSpecs
    from megatron.bridge.recipes.nemotronh import nemotron_3_5_lightning_pretrain_config
    from megatron.bridge.training.gpt_step import forward_step
    from megatron.bridge.training.pretrain import pretrain
    from megatron.bridge.training.utils.checkpoint_utils import checkpoint_exists, is_hf_checkpoint_dir
    from megatron.bridge.training.utils.omegaconf_utils import apply_overrides
    from megatron.bridge.training.utils.train_utils import freeze_moe_router

    cfg = nemotron_3_5_lightning_pretrain_config()
    for group, fields in bridge.items():
        section = getattr(cfg, group)
        for key in fields:
            if not hasattr(section, key):
                raise ValueError(f"Unknown Bridge config field: {group}.{key}")
    apply_overrides(cfg, bridge, {})
    hf = (directory / hf_config).resolve()
    base = str((directory / pretrained_checkpoint).resolve())
    output = (directory / output).resolve()
    checkpoint = str(output / "checkpoints")
    if resume != checkpoint_exists(checkpoint):
        raise ValueError(
            f"Use --resume only with an existing native checkpoint in {checkpoint}. "
            "For a new run choose a fresh output directory."
        )
    if not resume and not (checkpoint_exists(base) or is_hf_checkpoint_dir(base)):
        raise FileNotFoundError(f"No native or Hugging Face base checkpoint at {base}")
    hf_model = read_json(hf / "config.json")
    if hf_model["hidden_size"] != cfg.model.hidden_size or hf_model["num_hidden_layers"] != cfg.model.num_layers:
        raise ValueError(f"{hf}/config.json is incompatible with the Lightning recipe")
    cfg.model.hf_model_id = str(hf)
    cfg.model.hf_model_revision = None
    cfg.model.vocab_size = hf_model["vocab_size"]
    cfg.model.seq_length = length
    cfg.tokenizer.tokenizer_model = str(tokenizer)
    cfg.tokenizer.use_tokenizer_vocab_size = False
    cfg.tokenizer.hf_tokenizer_kwargs = {"local_files_only": True, "trust_remote_code": False}
    if freeze_router:
        cfg.model.register_pre_wrap_hook(freeze_moe_router)
    cfg.checkpoint.save = checkpoint
    cfg.checkpoint.load = checkpoint if resume else None
    cfg.checkpoint.pretrained_checkpoint = None if resume else base
    cfg.checkpoint.hf_source_path = str(hf)
    cfg.checkpoint.exit_on_missing_checkpoint = True
    cfg.scheduler.override_opt_param_scheduler = not resume
    cfg.scheduler.use_checkpoint_opt_param_scheduler = resume
    cfg.logger.tensorboard_dir = str(output / "tensorboard")
    cfg.logger.save_config_filepath = str(output / "run_config.yaml")
    blends = {}
    for s in sources:
        # The Bridge blend selects packs. Convert target token weights using each source's mean pack length.
        blends.setdefault(s["split"], []).append(
            dict(path=s["path"], packs=s["packs"], weight=s["weight"] * s["packs"] / s["tokens"])
        )
    cfg.dataset = GPTSFTDatasetConfig(
        dataset_root=tokenizer.parent,
        seq_length=length,
        seed=cfg.rng.seed,
        prepacked_blends=blends,
        dataloader_type="single",
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=length, pad_seq_to_mult=alignment),
        do_validation="valid" in blends,
        do_test=False,
        dataset_kwargs={"pad_to_max_length": True, "return_padding_mask": True, "pad_seq_length_to_mult": 1},
    )
    contract = dict(
        sampler="GPTSFTBlendDataset-v1",
        seed=cfg.rng.seed,
        sources=[{k: s[k] for k in ("name", "split", "packs", "tokens", "weight", "fingerprint")} for s in sources],
    )
    if resume and read_json(output / "blend-contract.json") != contract:
        raise ValueError("Resume requires the original packed inputs, source order, weights and seed")
    interval = data.get("progress_interval", cfg.checkpoint.save_interval or cfg.logger.log_interval)
    if not isinstance(interval, int) or interval < 1:
        raise ValueError("data.progress_interval must be a positive number of training steps")
    callbacks = progress_callbacks(output, sources, interval, contract)
    pretrain(cfg, forward_step_func=forward_step, callbacks=callbacks)


def main():
    """Launch training or check the selected packed manifests on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--resume", action="store_true", help="Continue from this launcher's native checkpoint")
    parser.add_argument("--check-data", action="store_true", help="Validate manifest metadata and topology on CPU")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    path = args.config.resolve()
    run(path.parent, **yaml.safe_load(path.read_text()), resume=args.resume, check_data=args.check_data)


if __name__ == "__main__":
    main()
