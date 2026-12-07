from .config import TrainConfig


def assign(obj, **values):
    """Fail on incompatible Bridge versions instead of creating phantom fields."""
    for key, value in values.items():
        if not hasattr(obj, key):
            raise ValueError(
                f"Installed Bridge does not support {type(obj).__name__}.{key}"
            )
        setattr(obj, key, value)


def build_recipe(
    config: TrainConfig,
    catalog: dict,
    *,
    resume: bool = False,
    stop_after: int | None = None,
):
    import torch
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.models import AutoBridge
    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.bridge.recipes.common import _sft_common
    from megatron.bridge.recipes.nemotronh.h100.nemotron_3_nano import (
        nemotron_3_5_lightning_pretrain_config,
    )

    from .provider import MidtrainingDatasetProvider

    # Start from NVIDIA's model-specific Lightning pretrain recipe.  The
    # local snapshot below is authoritative for weights/config/tokenizer; all
    # run-specific values are then applied explicitly from TrainConfig.
    cfg = (
        _sft_common()
        if config.mode == "tiny_smoke"
        else nemotron_3_5_lightning_pretrain_config()
    )
    length = catalog["sequence_length"]
    if config.mode == "tiny_smoke":
        model = GPTModelProvider(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            ffn_hidden_size=512,
            seq_length=length,
            position_embedding_type="rope",
        )
    else:
        source = config.hf_config or config.pretrained_checkpoint
        if source is None or not (source / "config.json").is_file():
            raise ValueError(
                "Base mode needs a local HF config: set hf_config or pretrained_checkpoint"
            )
        model = AutoBridge.from_hf_pretrained(
            str(source), trust_remote_code=False
        ).to_megatron_provider(load_weights=False)
        if (model.num_layers, model.hidden_size, model.num_moe_experts) != (
            52,
            2688,
            128,
        ):
            raise ValueError("Expected Nemotron 3.5 Lightning 30B-A3B architecture")
        if config.mtp_layers and (
            not model.mtp_num_layers or model.mtp_hybrid_override_pattern != "*E"
        ):
            raise ValueError("Base config is missing the Lightning MTP block")
        assign(
            model,
            mtp_num_layers=config.mtp_layers or None,
            mtp_use_repeated_layer=True,
            keep_mtp_spec_in_bf16=True,
            mtp_loss_scaling_factor=config.mtp_loss_scaling_factor,
            mtp_detach_heads=config.mtp_detach_heads,
            freeze_base_model_for_mtp=False,
            moe_router_force_load_balancing=config.moe_router_force_load_balancing,
            use_fused_weighted_squared_relu=config.use_fused_weighted_squared_relu,
        )
        if config.moe_token_dispatcher_type is not None:
            assign(
                model,
                moe_token_dispatcher_type=config.moe_token_dispatcher_type,
            )
        if config.moe_flex_dispatcher_backend is not None:
            assign(
                model,
                moe_flex_dispatcher_backend=config.moe_flex_dispatcher_backend,
            )
        if config.moe_shared_expert_overlap is not None:
            assign(
                model,
                moe_shared_expert_overlap=config.moe_shared_expert_overlap,
            )
    if config.freeze_router and config.mode == "base":
        from .router import freeze_routers

        # Freeze only MCore Router modules (including MoE routers in MTP).
        # The hook also marks expert_bias frozen, but deliberately leaves
        # shared-expert gates and auxiliary/z losses untouched.
        model.register_pre_wrap_hook(freeze_routers)
    p = config.parallel
    assign(
        model,
        seq_length=length,
        tensor_model_parallel_size=p.tensor,
        pipeline_model_parallel_size=p.pipeline,
        virtual_pipeline_model_parallel_size=None,
        context_parallel_size=p.context,
        expert_model_parallel_size=p.expert,
        expert_tensor_parallel_size=p.expert_tensor,
        sequence_parallel=p.sequence,
        pipeline_dtype=torch.bfloat16,
        calculate_per_token_loss=True,
        attention_backend=config.attention_backend,
        apply_rope_fusion=config.apply_rope_fusion,
        cuda_graph_impl="none",
        recompute_granularity=None if config.recompute == "none" else config.recompute,
        recompute_method=config.recompute_method
        if config.recompute == "full"
        else None,
        recompute_num_layers=config.recompute_num_layers
        if config.recompute == "full"
        else None,
        recompute_modules=config.recompute_modules,
    )
    if config.hidden_dropout is not None:
        assign(model, hidden_dropout=config.hidden_dropout)
    if config.attention_dropout is not None:
        assign(model, attention_dropout=config.attention_dropout)
    if config.cp_comm_type is not None:
        assign(model, cp_comm_type=config.cp_comm_type)
    if config.moe_grouped_gemm is not None:
        assign(model, moe_grouped_gemm=config.moe_grouped_gemm)
    cfg.model = model
    assign(
        cfg.train,
        train_iters=config.train_iters,
        global_batch_size=config.global_batch_size,
        micro_batch_size=1,
        exit_interval=stop_after,
        skip_nonfinite_loss_and_grad=config.skip_nonfinite_loss_and_grad,
    )
    assign(
        cfg.validation, eval_iters=config.eval_iters, eval_interval=config.eval_interval
    )
    assign(
        cfg.optimizer,
        lr=config.learning_rate,
        min_lr=config.min_learning_rate,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_eps=config.adam_eps,
        weight_decay=config.weight_decay,
        clip_grad=config.clip_grad,
        use_distributed_optimizer=config.use_distributed_optimizer,
    )
    assign(
        cfg.scheduler,
        lr_decay_style=config.lr_schedule,
        lr_warmup_iters=config.warmup_iters,
        lr_warmup_init=config.lr_warmup_init,
        lr_decay_iters=config.train_iters,
        start_weight_decay=config.weight_decay,
        end_weight_decay=config.weight_decay,
        weight_decay_incr_style="constant",
        override_opt_param_scheduler=not resume,
        use_checkpoint_opt_param_scheduler=resume,
    )
    assign(
        cfg.ddp,
        use_distributed_optimizer=config.use_distributed_optimizer,
        average_in_collective=False,
        check_for_nan_in_grad=config.check_for_nan_in_grad
        and not config.skip_nonfinite_loss_and_grad,
        grad_reduce_in_fp32=config.grad_reduce_in_fp32,
        overlap_grad_reduce=config.overlap_grad_reduce,
        overlap_param_gather=config.overlap_param_gather,
    )
    assign(
        cfg.rerun_state_machine,
        check_for_nan_in_loss=config.check_for_nan_in_loss
        and not config.skip_nonfinite_loss_and_grad,
    )
    assign(cfg.dist, distributed_timeout_minutes=config.distributed_timeout_minutes)
    cfg.dataset = MidtrainingDatasetProvider(
        seq_length=length,
        sources=catalog["sources"],
        seed=config.seed,
        num_workers=config.num_workers,
        persistent_workers=config.persistent_workers and config.num_workers > 0,
        pin_memory=config.pin_memory,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=length,
            pad_seq_to_mult=p.alignment,
            pad_cu_seqlens=False,
        ),
    )
    cfg.tokenizer.tokenizer_model = catalog["tokenizer_path"]
    cfg.tokenizer.hf_tokenizer_kwargs = {
        "local_files_only": True,
        "trust_remote_code": False,
    }
    cfg.tokenizer.use_tokenizer_vocab_size = True
    checkpoint_dir = str(config.output / "checkpoints")
    assign(
        cfg.checkpoint,
        save=checkpoint_dir,
        load=checkpoint_dir if resume else None,
        pretrained_checkpoint=None
        if resume or config.mode == "tiny_smoke"
        else str(config.pretrained_checkpoint),
        hf_source_path=str(config.hf_config or config.pretrained_checkpoint)
        if config.mode == "base"
        else None,
        hf_trust_remote_code=False,
        save_interval=config.save_interval,
        ckpt_format="torch_dist",
        async_save=config.async_save,
        fully_parallel_save=config.fully_parallel_save,
        save_rng_state_per_dp_rank=config.save_rng_state_per_dp_rank,
        save_retain_interval=config.save_retain_interval,
        exit_on_missing_checkpoint=config.mode == "base" or resume,
        load_optim=True,
        load_rng=True,
        finetune=False,
        dist_ckpt_strictness="raise_unexpected",
    )
    assign(
        cfg.logger,
        log_interval=config.log_interval,
        tensorboard_log_interval=config.tensorboard_log_interval,
        log_timers_to_tensorboard=config.log_timers_to_tensorboard,
        log_memory_to_tensorboard=config.log_memory_to_tensorboard,
        log_throughput=config.log_throughput,
        wandb_project=config.wandb_project,
        wandb_exp_name=config.wandb_exp_name,
        wandb_entity=config.wandb_entity,
        tensorboard_dir=str(config.output / "tensorboard"),
    )
    cfg.rng.seed = config.seed
    cfg.peft = None
    return cfg


def check_initial_checkpoint(config: TrainConfig, *, resume: bool):
    if resume or config.mode == "tiny_smoke":
        return
    path = config.pretrained_checkpoint
    if path is None or not path.is_dir():
        raise ValueError(
            "Set pretrained_checkpoint to downloaded Base weights or a native Bridge checkpoint"
        )
    hf_index = path / "model.safetensors.index.json"
    if (path / "config.json").exists():
        import json

        if hf_index.exists():
            shards = set(json.loads(hf_index.read_text())["weight_map"].values())
            if not shards or any(not (path / s).is_file() for s in shards):
                raise ValueError("Incomplete Hugging Face weight snapshot")
        elif not (path / "model.safetensors").is_file():
            raise ValueError("HF directory contains config but no model weights")
    elif not any(
        (path / marker).exists()
        for marker in (
            "latest_train_state.pt",
            "latest_checkpointed_iteration.txt",
            ".metadata",
        )
    ):
        raise ValueError("Unrecognized native Bridge checkpoint")
