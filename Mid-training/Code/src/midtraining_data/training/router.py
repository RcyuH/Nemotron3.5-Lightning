"""Freeze MoE routing without blocking gradients into the backbone."""

import logging

logger = logging.getLogger(__name__)


def freeze_router_modules(models, router_type):
    """Run before DDP/optimizer construction, including MTP router modules.

    Frozen expert_bias remains in the state dict and is used for routing. Its
    non-gradient load-balancing update is disabled using MCore's native flag.
    Forward is deliberately NOT wrapped in no_grad: backbone gradients survive.
    """
    names = []
    seen = set()
    for chunk, model in enumerate(models):
        for name, module in model.named_modules():
            if not isinstance(module, router_type) or id(module) in seen:
                continue
            seen.add(id(module))
            if not hasattr(module, "frozen_expert_bias"):
                raise RuntimeError("MCore Router lacks frozen_expert_bias support")
            module.requires_grad_(False)
            module.frozen_expert_bias = True
            names.append(f"chunk{chunk}.{name}")
    # PP stages can legitimately contain no MoE layer. Log per-rank inventory.
    logger.info(
        "Frozen %d router modules (parameters + expert bias): %s", len(names), names
    )
    return models


def freeze_routers(models):
    from megatron.core.transformer.moe.router import Router

    return freeze_router_modules(models, Router)
