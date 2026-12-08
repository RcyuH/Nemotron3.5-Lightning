from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from ..prep.config import StrictModel


class Source(StrictModel):
    manifest: Path
    source: str
    weight: float = Field(gt=0, allow_inf_nan=False)


class Parallelism(StrictModel):
    tensor: int = Field(default=1, ge=1)
    pipeline: int = Field(default=1, ge=1)
    context: int = Field(default=1, ge=1)
    expert: int = Field(default=1, ge=1)
    expert_tensor: int = Field(default=1, ge=1)
    sequence: bool = False

    @property
    def alignment(self) -> int:
        return math.lcm(
            2 * self.context if self.context > 1 else 1,
            self.context * self.tensor if self.sequence else 1,
        )

    def data_parallel_size(self, world_size: int) -> int:
        if world_size < 1:
            raise ValueError("WORLD_SIZE must be positive")
        model_parallel = self.tensor * self.pipeline * self.context
        if world_size % model_parallel:
            raise ValueError("WORLD_SIZE must be divisible by TP * PP * CP")
        # Expert parallelism uses a different partition of the same world.
        if world_size % (self.expert * self.expert_tensor * self.pipeline):
            raise ValueError("WORLD_SIZE must be divisible by EP * ETP * PP")
        return world_size // model_parallel


class TrainConfig(StrictModel):
    output: Path
    sources: list[Source] = Field(min_length=1)
    # A local HF snapshot (config + weights) or a native Bridge checkpoint.
    pretrained_checkpoint: Path | None = None
    # Local HF config directory, needed for native Megatron initialization.
    hf_config: Path | None = None
    mode: Literal["base", "tiny_smoke"] = "base"
    train_iters: int = Field(default=1000, ge=1)
    global_batch_size: int = Field(default=64, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0, allow_inf_nan=False)
    min_learning_rate: float = Field(default=5e-5, ge=0, allow_inf_nan=False)
    lr_schedule: Literal["constant", "cosine", "linear"] = "constant"
    warmup_iters: int = Field(default=50, ge=0)
    weight_decay: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    clip_grad: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # CPT-style default: let routing and expert-bias adaptation continue.
    # Set true only for a deliberate frozen-router ablation.
    freeze_router: bool = False
    # Keep the routing objective's force-load-balancing switch explicit.
    # The official Lightning CPT recipe leaves this disabled.
    moe_router_force_load_balancing: bool = False
    mtp_layers: int = Field(default=2, ge=0, le=2)
    mtp_loss_scaling_factor: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    parallel: Parallelism = Field(default_factory=Parallelism)
    seed: int = Field(default=1234, ge=0)
    sampler: Literal["with_replacement", "source_epoch"] = "with_replacement"
    num_workers: int = Field(default=2, ge=0)
    save_interval: int = Field(default=100, ge=1)
    eval_interval: int = Field(default=100, ge=1)
    eval_iters: int = Field(default=0, ge=0)
    log_interval: int = Field(default=1, ge=1)
    # Persist source exposure snapshots alongside checkpoints.  ``None`` uses
    # save_interval, which keeps the sidecar cheap on long production runs.
    source_accounting_log_interval: int | None = Field(default=None, ge=1)
    recompute: Literal["none", "full", "selective"] = "full"
    recompute_method: Literal["uniform", "block"] = "uniform"
    recompute_num_layers: int = Field(default=1, ge=1)
    recompute_modules: list[str] | None = None
    adam_beta1: float = Field(default=0.9, ge=0, lt=1, allow_inf_nan=False)
    adam_beta2: float = Field(default=0.95, ge=0, lt=1, allow_inf_nan=False)
    adam_eps: float = Field(default=1e-8, gt=0, allow_inf_nan=False)
    lr_warmup_init: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    use_distributed_optimizer: bool = True
    skip_nonfinite_loss_and_grad: bool = False
    check_for_nan_in_loss: bool = True
    check_for_nan_in_grad: bool = True
    grad_reduce_in_fp32: bool = True
    overlap_grad_reduce: bool = False
    overlap_param_gather: bool = False
    attention_backend: Literal["fused", "auto"] = "fused"
    apply_rope_fusion: bool = False
    use_fused_weighted_squared_relu: bool = True
    # None preserves the Base provider's values.
    hidden_dropout: float | None = Field(default=None, ge=0, lt=1, allow_inf_nan=False)
    attention_dropout: float | None = Field(
        default=None, ge=0, lt=1, allow_inf_nan=False
    )
    cp_comm_type: Literal["p2p", "all_gather", "a2a"] | None = None
    # None keeps the Lightning recipe's provider-specific MoE settings.
    moe_token_dispatcher_type: Literal["alltoall", "allgather", "flex"] | None = None
    moe_flex_dispatcher_backend: Literal["deepep", "hybridep", "ncclep"] | None = None
    moe_shared_expert_overlap: bool | None = None
    moe_grouped_gemm: bool | None = None
    mtp_detach_heads: bool = False
    pin_memory: bool = True
    persistent_workers: bool = True
    distributed_timeout_minutes: int = Field(default=10, ge=1)
    async_save: bool = False
    fully_parallel_save: bool = True
    save_rng_state_per_dp_rank: bool = False
    save_retain_interval: int | None = Field(default=None, ge=1)
    tensorboard_log_interval: int = Field(default=1, ge=1)
    log_timers_to_tensorboard: bool = True
    log_memory_to_tensorboard: bool = False
    log_throughput: bool = False
    wandb_project: str | None = None
    wandb_exp_name: str | None = None
    wandb_entity: str | None = None

    @model_validator(mode="after")
    def check(self):
        if self.lr_warmup_init > self.learning_rate:
            raise ValueError("lr_warmup_init exceeds learning_rate")
        if self.recompute == "selective" and not self.recompute_modules:
            raise ValueError("selective recompute requires explicit recompute_modules")
        if self.recompute != "selective" and self.recompute_modules is not None:
            raise ValueError("recompute_modules is only used with selective recompute")
        if self.overlap_param_gather and not self.use_distributed_optimizer:
            raise ValueError("overlap_param_gather requires use_distributed_optimizer")
        if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in (
            None,
            "alltoall",
        ):
            raise ValueError("moe_shared_expert_overlap requires alltoall dispatcher")
        if self.warmup_iters >= self.train_iters:
            raise ValueError("warmup_iters must be smaller than train_iters")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate exceeds learning_rate")
        if (
            self.lr_schedule == "constant"
            and self.min_learning_rate != self.learning_rate
        ):
            raise ValueError("constant LR requires min_learning_rate == learning_rate")
        if self.parallel.sequence and self.parallel.tensor == 1:
            raise ValueError("Sequence parallelism requires TP > 1")
        if self.mode == "tiny_smoke":
            if self.mtp_layers or self.parallel != Parallelism():
                raise ValueError(
                    "tiny_smoke requires MTP=0 and all model parallel sizes=1"
                )
            if self.pretrained_checkpoint is not None:
                raise ValueError(
                    "tiny_smoke uses random initialization, never Base weights"
                )
        if len({(s.manifest, s.source) for s in self.sources}) != len(self.sources):
            raise ValueError("Duplicate source in blend")
        return self


def load_config(path: Path) -> TrainConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    for key in ("output", "pretrained_checkpoint", "hf_config"):
        if raw.get(key) is not None:
            raw[key] = (path.parent / raw[key]).resolve()
    for source in raw.get("sources", []):
        source["manifest"] = (path.parent / source["manifest"]).resolve()
    return TrainConfig.model_validate(raw)


def export_config(config: TrainConfig, path: Path) -> None:
    """Write all supported settings, including defaults and resolved absolute paths."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing config: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Fully expanded mid-training config; paths are absolute.\n"
        "# null preserves inherited model settings where documented in TRAINING.md.\n"
        + yaml.safe_dump(
            config.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        )
    )
