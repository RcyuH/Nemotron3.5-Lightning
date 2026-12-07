# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import patch

import torch

from megatron.bridge.training.utils.train_utils import LinearForLastLayer, freeze_moe_router, make_value_model


def test_linear_for_last_layer_matches_megatron_output_contract():
    layer = LinearForLastLayer(input_size=3, output_size=2, sequence_parallel=False)
    output, bias = layer(torch.ones(4, 3), weight=torch.empty(0), runtime_gather_output=True)

    assert output.shape == (4, 2)
    assert output.dtype == torch.float32
    assert bias is None


def test_linear_for_last_layer_gathers_sequence_parallel_output():
    tp_group = object()
    layer = LinearForLastLayer(
        input_size=3,
        output_size=2,
        sequence_parallel=True,
        tp_group=tp_group,
    )
    gathered = torch.randn(8, 2)

    with patch(
        "megatron.bridge.models.common.heads.tensor_parallel.gather_from_sequence_parallel_region",
        return_value=gathered,
    ) as gather:
        output, _ = layer(torch.ones(4, 3))

    assert output is gathered
    assert layer.weight.sequence_parallel is True
    gather.assert_called_once()
    assert gather.call_args.kwargs == {
        "tensor_parallel_output_grad": False,
        "group": tp_group,
    }


def test_freeze_moe_router_does_not_freeze_shared_expert_gate():
    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.bias = torch.nn.Parameter(torch.ones(1))
            self.frozen_expert_bias = False

    class SharedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_weight = torch.nn.Parameter(torch.ones(1))
            self.gate_bias = torch.nn.Parameter(torch.ones(1))

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = Router()
            self.shared_experts = SharedExperts()

    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.decoder.layers[0].mlp = MLP()

    result = freeze_moe_router(model, router_type=Router)
    router = model.decoder.layers[0].mlp.router
    shared = model.decoder.layers[0].mlp.shared_experts

    assert result == [model]
    assert not router.weight.requires_grad
    assert not router.bias.requires_grad
    assert router.frozen_expert_bias is True
    assert shared.gate_weight.requires_grad
    assert shared.gate_bias.requires_grad


def test_make_value_model_replaces_output_layer_on_last_pipeline_stage():
    model = SimpleNamespace(output_layer=None)

    with (
        patch(
            "megatron.bridge.models.common.heads.parallel_state.get_pipeline_model_parallel_world_size",
            return_value=1,
        ),
        patch(
            "megatron.bridge.models.common.heads.parallel_state.get_virtual_pipeline_model_parallel_world_size",
            return_value=None,
        ),
        patch(
            "megatron.bridge.models.common.heads.parallel_state.is_pipeline_last_stage",
            return_value=True,
        ),
    ):
        result = make_value_model(hidden_size=4, sequence_parallel=False)(model)

    assert result == [model]
    assert isinstance(model.output_layer, LinearForLastLayer)
    assert model.output_layer.in_features == 4
    assert model.output_layer.out_features == 1
