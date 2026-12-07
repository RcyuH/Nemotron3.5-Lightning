from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TokenizerConfig(StrictModel):
    name: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16"
    revision: str = "main"
    local_files_only: bool = False


class MaskedRootPair(StrictModel):
    final_root: Path
    auxiliary_root: Path


class SourceConfig(StrictModel):
    name: str
    format: Literal["raw_text", "masked_text", "messages", "build_ci_logs"]
    paths: list[str] = Field(min_length=1)
    enabled: bool = True
    split: Literal["train", "valid", "test"] = "train"
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    text_field: str = "text"
    id_field: str = "id"
    messages_field: str = "messages"
    tools_field: str = "tools"
    # For masked_text, sidecars mirror each path relative to final_root.
    final_root: Path | None = None
    auxiliary_root: Path | None = None
    root_pairs: list[MaskedRootPair] | None = Field(default=None, min_length=1)
    log_loss_policy: Literal["all_text", "explicit_spans", "masked_spans"] | None = None
    masked_spans_field: str = "masked_spans"
    append_eos: bool | None = None  # default true for text, false for messages
    oversize: Literal["error", "drop", "split_raw"] = "error"
    max_records: int | None = Field(default=None, gt=0)
    allow_empty: bool = False

    @model_validator(mode="after")
    def check(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name):
            raise ValueError("Source name must be a safe directory name")
        if self.root_pairs is not None:
            if self.format != "masked_text":
                raise ValueError("root_pairs is only supported for masked_text")
            if self.final_root is not None or self.auxiliary_root is not None:
                raise ValueError(
                    "Use root_pairs OR final_root/auxiliary_root, not both"
                )
            # Relative paths resolve against the YAML folder in load_prep_config.
            if all(pair.final_root.is_absolute() for pair in self.root_pairs):
                self.check_root_pairs()
        elif self.format == "masked_text" and (
            self.final_root is None or self.auxiliary_root is None
        ):
            raise ValueError(
                "masked_text requires final_root and auxiliary_root, or root_pairs"
            )
        if self.format == "build_ci_logs" and self.log_loss_policy is None:
            raise ValueError(
                "Build/CI logs require an explicit log_loss_policy; no inferred masking"
            )
        if self.oversize == "split_raw" and self.format != "raw_text":
            raise ValueError(
                "split_raw is only valid for raw_text, never trajectories/diffs/log windows"
            )
        return self

    def check_root_pairs(self):
        roots = []
        for pair in self.root_pairs or []:
            root = pair.final_root.expanduser().resolve()
            if any(
                root.is_relative_to(other) or other.is_relative_to(root)
                for other in roots
            ):
                raise ValueError(
                    "root_pairs final_root paths must be distinct and non-overlapping: "
                    f"{root} overlaps another root (including resolved symlink aliases)"
                )
            roots.append(root)


class PrepConfig(StrictModel):
    output: Path
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    sources: list[SourceConfig] = Field(min_length=1)
    # Number of MODEL input slots, AFTER per-document next-token shift.
    sequence_length: int = Field(default=8192, ge=16)
    context_parallel_size: int = Field(default=1, ge=1)
    tensor_parallel_size: int = Field(default=1, ge=1)
    sequence_parallel: bool = False
    pad_to_multiple_of: int = Field(default=1, ge=1)
    packing_buffer_tokens: int = Field(default=1048576, ge=16)
    packing_buffer_documents: int = Field(default=1024, ge=1)
    packing_algorithm: Literal["first_fit_decreasing", "first_fit_shuffle"] = (
        "first_fit_decreasing"
    )
    packing_min_fill_ratio: float = Field(default=0.95, gt=0, le=1, allow_inf_nan=False)
    packing_carry_tokens: int = Field(default=4194304, ge=0)
    packing_carry_documents: int = Field(default=16384, ge=0)
    num_workers: int = Field(default=1, ge=1)
    progress: Literal["auto", "bar", "log", "off"] = "auto"
    progress_interval_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    sample_error_policy: Literal["skip", "raise"] = "skip"
    max_in_flight: int | None = Field(default=None, ge=1)
    max_in_flight_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    packs_per_shard: int = Field(default=128, ge=1)
    row_group_size: int = Field(default=4, ge=1)
    seed: int = 1234
    # Bundled copy of Nemotron's Lightning template with generation tags only.
    chat_template: str = "lightning35"

    @property
    def alignment(self) -> int:
        cp = 2 * self.context_parallel_size if self.context_parallel_size > 1 else 1
        sp = (
            self.context_parallel_size * self.tensor_parallel_size
            if self.sequence_parallel
            else 1
        )
        return math.lcm(cp, sp, self.pad_to_multiple_of)

    @model_validator(mode="after")
    def check(self):
        keys = [s.name for s in self.sources]
        if len(keys) != len(set(keys)):
            raise ValueError(
                "Source names must be unique (use different names for different splits)"
            )
        if not any(s.enabled for s in self.sources):
            raise ValueError("At least one source must be enabled")
        if self.sequence_length % self.alignment:
            raise ValueError(
                "sequence_length must be divisible by the CP/TP/SP/padding alignment"
            )
        if self.row_group_size > self.packs_per_shard:
            raise ValueError("row_group_size must not exceed packs_per_shard")
        return self


def load_prep_config(path: Path) -> PrepConfig:
    config = PrepConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    base = path.resolve().parent

    def resolve(value: str | Path) -> Path:
        p = Path(value).expanduser()
        return (base / p).resolve() if not p.is_absolute() else p.resolve()

    config.output = resolve(config.output)
    if config.chat_template != "lightning35":
        config.chat_template = str(resolve(config.chat_template))
    local_tokenizer = resolve(config.tokenizer.name)
    if local_tokenizer.is_dir():
        config.tokenizer.name = str(local_tokenizer)
    for source in config.sources:
        source.paths = [str(resolve(p)) for p in source.paths]
        for key in ("final_root", "auxiliary_root"):
            if getattr(source, key) is not None:
                setattr(source, key, resolve(getattr(source, key)))
        for pair in source.root_pairs or []:
            pair.final_root = resolve(pair.final_root)
            pair.auxiliary_root = resolve(pair.auxiliary_root)
        source.check_root_pairs()
    return config
