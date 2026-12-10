from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from midtraining_data.training.__main__ import launch_catalog, run_guard
from midtraining_data.training.accounting import SourceAccounting
from midtraining_data.training.catalog import build_catalog, check_world
from midtraining_data.training.config import (
    TrainConfig,
    Source,
    Parallelism,
    load_config,
)
from midtraining_data.training.recipe import assign, check_initial_checkpoint
from midtraining_data.training.sampling import BlendIndex, MixedPackedDataset


def sources():
    return [
        dict(weight=2, packs=100, model_tokens=10000),
        dict(weight=1, packs=100, model_tokens=100000),
    ]


def test_token_weighted_blend_and_resume():
    data = sources()
    index = BlendIndex(data, 42)
    draws = [index.locate(i) for i in range(50000)]
    tokens = [
        sum(s == j for s, _ in draws) * data[j]["model_tokens"] / data[j]["packs"]
        for j in (0, 1)
    ]
    assert tokens[0] / tokens[1] == pytest.approx(2, rel=0.06)
    # Fresh process at checkpoint offset reproduces exactly; ranks partition indices.
    resumed = BlendIndex(data, 42)
    assert [resumed.locate(i) for i in range(1234, 1250)] == draws[1234:1250]
    sharded = {
        i: resumed.locate(i) for rank in range(4) for i in range(1236 + rank, 1252, 4)
    }
    assert [sharded[i] for i in sorted(sharded)] == draws[1236:1252]
    assert BlendIndex(data, 43).locate(500) != index.locate(500)
    assert BlendIndex(data, 42, "valid").locate(500) != index.locate(500)


def test_source_accounting_is_deterministic_and_restores(tmp_path):
    data = [
        dict(name="issue_pr", weight=2, packs=5, model_tokens=500),
        dict(name="repository", weight=1, packs=10, model_tokens=1000),
    ]
    first = SourceAccounting(data, seed=7, output=tmp_path, log_interval=2)
    first.restore(37)
    report = first.snapshot(step=3, skipped_train_samples=4, event="checkpoint")
    first.write(report, append_history=True)

    resumed = SourceAccounting(data, seed=7, output=tmp_path, log_interval=2)
    resumed.restore(37)
    assert resumed.counts == first.counts
    assert resumed.accounted_samples == 37
    assert sum(resumed.counts) == 37
    assert report["sources"][0]["estimated_epochs"] == pytest.approx(
        resumed.counts[0] / 5
    )

    # A sidecar from a later async finalization must not be used for an older
    # checkpoint; the deterministic cursor rebuilds the older prefix.
    first.advance_to(53)
    first.write(
        first.snapshot(step=4, skipped_train_samples=4, event="checkpoint"),
        append_history=False,
    )
    older = SourceAccounting(data, seed=7, output=tmp_path, log_interval=2)
    older.restore(37)
    expected = SourceAccounting(
        data, seed=7, output=tmp_path / "missing", log_interval=2
    )
    expected.restore(37)
    assert older.counts == expected.counts


def test_blend_preserves_samples_and_checks_rows():
    class Dataset:
        def __len__(self):
            return 100

        def __getitem__(self, i):
            return {"input_ids": [i, 7, 9], "loss_mask": [0, 1, 0]}

        def collate_fn(self, batch):
            return batch

    datasets = [Dataset(), Dataset()]
    mixed = MixedPackedDataset(datasets, sources(), 64, 1, "train")
    for i in range(64):
        source, row = mixed.index.locate(i)
        assert mixed[i] == datasets[source][row]
        assert mixed.collate_fn([mixed[i]])[0]["loss_mask"] == [0, 1, 0]
    with pytest.raises(IndexError):
        mixed[-1]
    with pytest.raises(ValueError, match="micro_batch"):
        mixed.collate_fn([mixed[0], mixed[1]])
    with pytest.raises(ValueError, match="row count"):
        MixedPackedDataset(
            datasets, [dict(sources()[0], packs=3), sources()[1]], 64, 1, "train"
        )


def test_blend_skips_packs_with_too_many_documents(caplog):
    class Dataset:
        """Even rows hold 5 documents, odd rows hold 2."""

        def __init__(self, oversized=lambda i: i % 2 == 0):
            self.oversized = oversized

        def __len__(self):
            return 100

        def __getitem__(self, i):
            documents = 5 if self.oversized(i) else 2
            return {"row": i, "seq_boundaries": list(range(documents + 1))}

        def collate_fn(self, batch):
            return batch

    data = [dict(s, name=n) for s, n in zip(sources(), ("short", "long"))]
    datasets = [Dataset(), Dataset()]
    mixed = MixedPackedDataset(datasets, data, 200, 1, "train", max_documents=4)
    replaced = 0
    with caplog.at_level("WARNING"):
        for i in range(200):
            source, row = mixed.index.locate(i)
            item = mixed[i]
            assert len(item["seq_boundaries"]) - 1 <= 4
            if row % 2:
                assert item == datasets[source][row]
            else:
                replaced += 1
                # The substitute stays in the scheduled source's row range.
                assert item["row"] % 2 == 1
    assert replaced
    assert "Skipping pack" in caplog.text
    # Same substitutes for another worker/rank and after resume.
    again = MixedPackedDataset(datasets, data, 200, 1, "train", max_documents=4)
    assert [again[i] for i in range(199, -1, -1)] == [
        mixed[i] for i in range(199, -1, -1)
    ]
    # Exactly at the limit is kept; None disables the guard.
    exact = MixedPackedDataset(datasets, data, 200, 1, "train", max_documents=5)
    unlimited = MixedPackedDataset(datasets, data, 200, 1, "train", max_documents=None)
    for i in range(200):
        source, row = mixed.index.locate(i)
        assert exact[i] == unlimited[i] == datasets[source][row]
    hopeless = MixedPackedDataset(
        [Dataset(lambda i: True), Dataset(lambda i: True)],
        data,
        200,
        1,
        "train",
        max_documents=4,
    )
    with pytest.raises(RuntimeError, match="re-pack"):
        hopeless[0]


def test_checkpoint_contract(tmp_path):
    output = tmp_path / "run"
    expected = {"seed": 42, "sources": ["a"]}
    with pytest.raises(ValueError, match="requires"):
        with run_guard(output, expected, resume=True):
            pass
    with run_guard(output, expected, resume=False):
        with pytest.raises(BlockingIOError):
            with run_guard(output, expected, resume=False):
                pass
    (output / "checkpoints").mkdir()
    (output / "checkpoints/latest_train_state.pt").write_bytes(b"test")
    with run_guard(output, expected, resume=True):
        pass
    with pytest.raises(ValueError, match="changed"):
        with run_guard(output, dict(expected, seed=43), resume=True):
            pass
    with pytest.raises(ValueError, match="already"):
        with run_guard(output, expected, resume=False):
            pass


def make_catalog_fixture(tmp_path):
    root = tmp_path / "prepared"
    (root / "tokenizer").mkdir(parents=True)
    (root / "tokenizer/tokenizer.json").write_text("{}")
    tokenizer = dict(
        name="local-checkpoint",
        revision="local",
        vocab_size=12,
        eos_token_id=11,
        backend_sha256="44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    )
    (root / "run.json").write_text(
        json.dumps(dict(fingerprint="abc", tokenizer=tokenizer))
    )
    manifest = dict(
        format_version="midtraining-packed-v1",
        loss_mask_alignment="label_aligned_per_document",
        sequence_length=128,
        pad_seq_to_mult=4,
        fingerprint="abc",
        sources=[
            dict(
                name="raw",
                split="train",
                parquet_glob="raw/*.parquet",
                pack_metadata_file="raw/metadata.json",
                stats=dict(packs=3, model_tokens=300, supervised_tokens=280),
            )
        ],
    )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg = TrainConfig(
        output=tmp_path / "output",
        sources=[Source(manifest=path, source="raw", weight=1)],
    )
    return cfg, path, manifest


def test_catalog_guards(tmp_path):
    cfg, path, manifest = make_catalog_fixture(tmp_path)
    assert build_catalog(cfg, verify=False)["estimated_input_tokens"] == 100 * 64 * 1000
    manifest["sources"][0]["stats"]["packs"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Empty"):
        build_catalog(cfg, verify=False)
    manifest["sources"][0]["stats"]["packs"] = 3
    manifest["sources"][0]["split"] = "test"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="test split"):
        build_catalog(cfg, verify=False)


@pytest.mark.parametrize("rank", ["0", "1", "31"])
@pytest.mark.parametrize("use_report", [False, True])
def test_run_never_scans_corpus_before_bridge(tmp_path, monkeypatch, rank, use_report):
    from midtraining_data.training import catalog as catalog_module

    cfg, _, _ = make_catalog_fixture(tmp_path)
    expected = build_catalog(cfg, verify=False)
    report = tmp_path / "plan.json"
    report.write_text(
        json.dumps(
            dict(
                config=cfg.model_dump(mode="json"),
                catalog=expected,
                world_size=32,
                full_data_validation=True,
                validation_inventory={},
            )
        )
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Training startup must not scan the corpus")

    monkeypatch.setenv("RANK", rank)
    monkeypatch.setattr(catalog_module, "validate_prepared", forbidden)
    monkeypatch.setattr(catalog_module, "validation_inventory", forbidden)
    args = SimpleNamespace(command="run", validated_plan=report if use_report else None)
    assert launch_catalog(cfg, args, 32) == expected
    if use_report:
        cfg.seed += 1
        with pytest.raises(ValueError, match="stale"):
            launch_catalog(cfg, args, 32)


def test_plan_keeps_full_validation(tmp_path, monkeypatch):
    from midtraining_data.training import catalog as catalog_module

    cfg, _, _ = make_catalog_fixture(tmp_path)
    visited = []
    monkeypatch.setattr(catalog_module, "validate_prepared", visited.append)
    launch_catalog(cfg, SimpleNamespace(command="plan", metadata_only=False), 1)
    assert visited == [cfg.sources[0].manifest.parent]
    visited.clear()
    launch_catalog(cfg, SimpleNamespace(command="plan", metadata_only=True), 1)
    assert visited == []


def test_alignment_world_and_eval_guards(tmp_path):
    cfg, _, _ = make_catalog_fixture(tmp_path)
    cfg.parallel = Parallelism(tensor=2, context=2, expert=4, sequence=True)
    assert check_world(cfg, 16) == 4
    assert build_catalog(cfg, verify=False)["sequence_length"] == 128
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        check_world(cfg, 6)
    cfg.global_batch_size = 3
    with pytest.raises(ValueError, match="global_batch"):
        check_world(cfg, 16)
    cfg.parallel = Parallelism(context=4)
    with pytest.raises(ValueError, match="alignment"):
        build_catalog(cfg, verify=False)
    cfg.parallel = Parallelism()
    cfg.eval_iters = 1
    with pytest.raises(ValueError, match="valid sources"):
        build_catalog(cfg, verify=False)


def test_initial_checkpoint_must_have_weights(tmp_path):
    cfg, _, _ = make_catalog_fixture(tmp_path)
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        check_initial_checkpoint(cfg, resume=False)
    checkpoint = tmp_path / "base"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    cfg.pretrained_checkpoint = checkpoint
    with pytest.raises(ValueError, match="no model weights"):
        check_initial_checkpoint(cfg, resume=False)
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "missing.safetensors"}})
    )
    with pytest.raises(ValueError, match="Incomplete"):
        check_initial_checkpoint(cfg, resume=False)


def test_relative_config_and_typo_guard(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "output: out\nsources:\n  - manifest: data/manifest.json\n    source: raw\n    weight: 1\n"
    )
    cfg = load_config(path)
    assert cfg.output == tmp_path / "out"
    assert cfg.sources[0].manifest == tmp_path / "data/manifest.json"
    assert cfg.freeze_router is False
    assert cfg.moe_router_force_load_balancing is False
    with pytest.raises(ValueError):
        TrainConfig.model_validate(dict(cfg.model_dump(), frozen_router=True))
    with pytest.raises(ValueError, match="does not support"):
        assign(SimpleNamespace(existing=1), typo=2)


@pytest.fixture
def freeze_router_modules():
    """Run the checkout Bridge hook itself without loading the CUDA stack."""
    import __future__
    import logging

    torch = pytest.importorskip("torch")
    path = (
        Path(__file__).resolve().parents[3]
        / "Megatron-Bridge/src/megatron/bridge/training/utils/train_utils.py"
    )
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "freeze_moe_router"
    )
    scope = dict(
        torch=torch,
        logger=logging.getLogger(__name__),
        ensure_model_list=lambda model: model if isinstance(model, list) else [model],
    )
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return lambda models, router_type: scope["freeze_moe_router"](
        models, router_type=router_type
    )


def test_freeze_router_preserves_backbone_gradient_and_excludes_optimizer(
    freeze_router_modules,
):
    torch = pytest.importorskip("torch")

    class Router(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 2)
            self.frozen_expert_bias = False
            self.register_buffer("expert_bias", torch.tensor([0.1, -0.1]))

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), Router())
    mtp = Router()
    model.add_module("mtp_router", mtp)
    # Shared repeated MTP head appears once in named_modules.
    model.mtp_repeated = mtp
    initial = {name: p.clone() for name, p in model[1].named_parameters()}
    freeze_router_modules([model], Router)
    assert model[1].frozen_expert_bias and mtp.frozen_expert_bias
    assert not any(p.requires_grad for p in model[1].parameters())
    assert not any(p.requires_grad for p in mtp.parameters())
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    loss = model[1](model[0](torch.ones(2, 4))).square().sum()
    loss.backward()
    assert model[0].weight.grad is not None and model[0].weight.grad.abs().sum() > 0
    optimizer.step()
    for name, parameter in model[1].named_parameters():
        assert parameter.grad is None
        assert torch.equal(parameter, initial[name])
    assert torch.equal(model[1].expert_bias, torch.tensor([0.1, -0.1]))


def test_freeze_router_does_not_freeze_shared_expert_gate(freeze_router_modules):
    torch = pytest.importorskip("torch")

    class Router(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 2)
            self.frozen_expert_bias = False

    class SharedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_weight = torch.nn.Parameter(torch.ones(2, 2))
            self.gate_bias = torch.nn.Parameter(torch.ones(2))

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = Router()
            self.shared_experts = SharedExperts()

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()

    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([Layer()])
    freeze_router_modules([model], Router)

    assert all(
        not parameter.requires_grad
        for parameter in model.decoder.layers[0].mlp.router.parameters()
    )
    assert model.decoder.layers[0].mlp.shared_experts.gate_weight.requires_grad
    assert model.decoder.layers[0].mlp.shared_experts.gate_bias.requires_grad


def test_checked_in_mcore_skips_frozen_expert_bias():
    """Execute upstream bias-update function on CPU, not a reproduction of it."""
    torch = pytest.importorskip("torch")
    path = (
        Path(__file__).resolve().parents[3]
        / "Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/distributed/finalize_model_grads.py"
    )
    if not path.exists():
        pytest.skip("Adjacent MCore unavailable")
    tree = ast.parse(path.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_update_router_expert_bias"
    )
    node.returns = None
    for arg in node.args.args:
        arg.annotation = None
    scope = {"torch": torch, "get_attr_wrapped_model": getattr}

    def forbidden(*args, **kwargs):
        raise AssertionError("Frozen bias must not enter update/allreduce")

    scope["get_updated_expert_bias"] = forbidden
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(path),
            "exec",
        ),
        scope,
    )
    module = torch.nn.Linear(2, 2)
    module.expert_bias = torch.tensor([0.1, -0.1])
    module.frozen_expert_bias = True
    scope["_update_router_expert_bias"](
        [module], SimpleNamespace(moe_router_bias_update_rate=0)
    )
    assert torch.equal(module.expert_bias, torch.tensor([0.1, -0.1]))


def test_cp_sp_alignment_uses_cp_times_tp(tmp_path):
    cfg, _, _ = make_catalog_fixture(tmp_path)
    cfg.parallel = Parallelism(tensor=4, context=2, sequence=True)
    assert cfg.parallel.alignment == 8
    with pytest.raises(ValueError, match="alignment"):
        build_catalog(cfg, verify=False)


def test_cached_validation_rejects_changed_data(tmp_path):
    from midtraining_data.training.catalog import (
        validation_inventory,
        validate_cached_plan,
    )

    cfg, _, _ = make_catalog_fixture(tmp_path)
    catalog = build_catalog(cfg, verify=False)
    report = tmp_path / "plan.json"
    report.write_text(
        json.dumps(
            {
                "config": cfg.model_dump(mode="json"),
                "catalog": catalog,
                "world_size": 1,
                "full_data_validation": True,
                "validation_inventory": validation_inventory(cfg),
            }
        )
    )
    validate_cached_plan(report, cfg, catalog, 1)
    (cfg.sources[0].manifest.parent / "new-file").write_text("changed")
    with pytest.raises(ValueError, match="stale"):
        validate_cached_plan(report, cfg, catalog, 1)


def test_changed_tokenizer_rejected_even_in_metadata_plan(tmp_path):
    cfg, _, _ = make_catalog_fixture(tmp_path)
    (cfg.sources[0].manifest.parent / "tokenizer/tokenizer.json").write_text(
        '{"changed": true}'
    )
    with pytest.raises(ValueError, match="backend differs"):
        build_catalog(cfg, verify=False)


def test_recipe_fields_exist_in_checked_in_bridge():
    """Static API compatibility check; does not claim to execute CUDA recipe."""
    from midtraining_data.training import recipe

    workspace = Path(__file__).resolve().parents[3]
    bridge = workspace / "Megatron-Bridge"
    if not bridge.exists():
        pytest.skip("Adjacent Bridge unavailable")
    paths = [
        bridge / "src/megatron/bridge/training/config.py",
        bridge / "src/megatron/bridge/models/gpt_provider.py",
        bridge / "src/megatron/bridge/models/hybrid/hybrid_provider.py",
        bridge / "3rdparty/Megatron-LM/megatron/core/transformer/transformer_config.py",
        bridge / "3rdparty/Megatron-LM/megatron/core/model_parallel_config.py",
        bridge / "3rdparty/Megatron-LM/megatron/core/optimizer/optimizer_config.py",
        bridge
        / "3rdparty/Megatron-LM/megatron/core/distributed/distributed_data_parallel_config.py",
        bridge / "3rdparty/Megatron-LM/megatron/training/config/training_config.py",
        bridge / "3rdparty/Megatron-LM/megatron/training/config/common_config.py",
        bridge / "3rdparty/Megatron-LM/megatron/training/config/resilience_config.py",
    ]
    fields = {}
    for path in paths:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                fields.setdefault(node.name, set()).update(
                    n.target.id
                    for n in node.body
                    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                )
    types = {
        "cfg.train": ["TrainingConfig"],
        "cfg.validation": ["ValidationConfig"],
        "cfg.optimizer": ["OptimizerConfig"],
        "cfg.scheduler": ["SchedulerConfig"],
        "cfg.ddp": ["DistributedDataParallelConfig"],
        "cfg.checkpoint": ["CheckpointConfig"],
        "cfg.logger": ["LoggerConfig"],
        "cfg.dist": ["DistributedInitConfig"],
        "cfg.rerun_state_machine": ["RerunStateMachineConfig"],
        "model": [
            "GPTModelProvider",
            "HybridModelProvider",
            "TransformerConfig",
            "ModelParallelConfig",
        ],
    }
    for node in ast.walk(ast.parse(Path(recipe.__file__).read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "assign"
        ):
            target = ast.unparse(node.args[0])
            allowed = set().union(*(fields[name] for name in types[target]))
            assert {k.arg for k in node.keywords} <= allowed, (
                target,
                {k.arg for k in node.keywords} - allowed,
            )


def test_actual_bridge_packed_constructor_and_blend_cpu(tmp_path):
    """Run real class bodies with CUDA-only imports replaced, not dataset logic."""
    import __future__
    import glob
    import logging
    import re
    import bisect
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from midtraining_data.training.sampling import packed_dataset_options

    torch = pytest.importorskip("torch")
    root = (
        Path(__file__).resolve().parents[3] / "Megatron-Bridge/src/megatron/bridge/data"
    )
    if not root.exists():
        pytest.skip("Adjacent Bridge unavailable")
    scope = dict(
        np=np,
        torch=torch,
        json=json,
        re=re,
        bisect=bisect,
        Path=Path,
        Dataset=torch.utils.data.Dataset,
        logger=logging.getLogger("bridge-cpu-test"),
        MultiStorageClientFeature=SimpleNamespace(is_enabled=lambda: False),
        _lazy_import_pyarrow=lambda: (pa, pq),
        _resolve_parquet_paths=lambda pattern: sorted(glob.glob(pattern)),
    )
    for filename, name in (
        ("datasets/gpt_sft.py", "GPTSFTDataset"),
        ("packing/gpt_sft.py", "GPTSFTPackedDataset"),
        ("packing/parquet.py", "GPTSFTPackedParquetDataset"),
    ):
        tree = ast.parse((root / filename).read_text())
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name
        )
        scope["REQUIRED_COLUMNS"] = {"input_ids", "seq_start_id", "loss_mask"}
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                str(root / filename),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            scope,
        )
    row = dict(
        input_ids=[3, 4, 11, 5, 6, 11],
        seq_start_id=[0, 3],
        loss_mask=[0, 1, 0, 1, 1, 0],
    )
    parquet = tmp_path / "part-000.parquet"
    pq.write_table(pa.Table.from_pylist([row]), parquet)
    metadata = tmp_path / "metadata.json"
    metadata.write_text("[]")
    source = dict(
        parquet=str(parquet),
        metadata=str(metadata),
        alignment=1,
        packs=1,
        model_tokens=4,
        weight=1,
    )
    dataset = scope["GPTSFTPackedParquetDataset"](
        tokenizer=SimpleNamespace(eos_id=11), **packed_dataset_options(source, 16, 42)
    )
    mixed = MixedPackedDataset([dataset], [source], 8, 42, "train")
    batch = mixed.collate_fn([mixed[4]])
    assert batch["labels"][batch["loss_mask"].bool()].tolist() == [11, 6, 11]
    assert batch["tokens"].shape == (1, 16)
    assert batch["loss_mask"].sum() == 3
    assert batch["cu_seqlens_q"][0, :3].tolist() == [0, 2, 4]


def test_export_config_roundtrip_and_reference_is_minimal(tmp_path):
    import yaml
    from midtraining_data.training.config import export_config

    path = tmp_path / "original.yaml"
    path.write_text(
        "output: out\nsources:\n  - manifest: data/manifest.json\n    source: raw\n    weight: 1\n"
    )
    cfg = load_config(path)
    destination = tmp_path / "subdir/exported.yaml"
    export_config(cfg, destination)
    assert load_config(destination) == cfg
    assert set(yaml.safe_load(destination.read_text())) == set(TrainConfig.model_fields)
    with pytest.raises(FileExistsError):
        export_config(cfg, destination)
    reference = Path(__file__).resolve().parents[1] / "configs/train-midtraining.yaml"
    reference_keys = set(yaml.safe_load(reference.read_text()))
    assert reference_keys <= set(TrainConfig.model_fields)
    assert {
        "output",
        "pretrained_checkpoint",
        "hf_config",
        "train_iters",
        "global_batch_size",
        "sources",
    } <= reference_keys


@pytest.mark.parametrize("skip", [False, True])
def test_recipe_nonfinite_flag_wiring(tmp_path, skip):
    """Execute the actual config assignment calls, without importing CUDA modules."""
    from midtraining_data.training import recipe

    cfg_input, _, _ = make_catalog_fixture(tmp_path)
    cfg_input.skip_nonfinite_loss_and_grad = skip
    cfg_input.adam_beta2 = 0.97
    cfg_input.lr_warmup_init = 1e-6
    cfg_input.use_distributed_optimizer = False
    cfg_input.distributed_timeout_minutes = 45
    cfg_input.log_throughput = True
    tree = ast.parse(Path(recipe.__file__).read_text())
    destinations = {
        "cfg.train",
        "cfg.ddp",
        "cfg.rerun_state_machine",
        "cfg.optimizer",
        "cfg.scheduler",
        "cfg.dist",
        "cfg.logger",
    }
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "assign"
        and ast.unparse(n.args[0]) in destinations
    ]
    cfg = SimpleNamespace(
        **{name.split(".")[1]: SimpleNamespace() for name in destinations}
    )
    for call in calls:
        target = getattr(cfg, ast.unparse(call.args[0]).split(".")[1])
        # Fields are separately checked against checked-in dataclasses by the API test.
        target.__dict__.update({kw.arg: None for kw in call.keywords})
    scope = dict(
        cfg=cfg, config=cfg_input, assign=assign, stop_after=None, resume=False
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[ast.Expr(value=c) for c in calls], type_ignores=[])
            ),
            "<actual-recipe-config-calls>",
            "exec",
        ),
        scope,
    )
    assert cfg.train.skip_nonfinite_loss_and_grad == skip
    # ConfigContainer.finalize owns precedence of nonfatal skip over fatal checks.
    assert cfg.ddp.check_for_nan_in_grad is cfg_input.check_for_nan_in_grad
    assert (
        cfg.rerun_state_machine.check_for_nan_in_loss is cfg_input.check_for_nan_in_loss
    )
    assert cfg.optimizer.adam_beta2 == cfg_input.adam_beta2
    assert cfg.scheduler.lr_warmup_init == cfg_input.lr_warmup_init
    assert cfg.ddp.use_distributed_optimizer == cfg_input.use_distributed_optimizer
    assert cfg.optimizer.use_distributed_optimizer is False
    assert cfg.dist.distributed_timeout_minutes == 45
    assert cfg.logger.log_throughput is True


@pytest.fixture
def actual_nonfinite_guard():
    import __future__
    import math
    from collections.abc import Mapping

    torch = pytest.importorskip("torch")
    path = (
        Path(__file__).resolve().parents[3]
        / "Megatron-Bridge/src/megatron/bridge/training/train.py"
    )
    if not path.exists():
        pytest.skip("Adjacent Bridge unavailable")
    names = {
        "_loss_value_is_nonfinite",
        "_losses_are_missing_or_nonfinite",
        "_optimizer_step_with_nonfinite_guard",
        "_discard_step_gradients",
    }
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(nodes) == len(names)
    scope = dict(torch=torch, math=math, Mapping=Mapping, print_rank_0=lambda *_: None)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return scope


@pytest.mark.parametrize(
    "loss,invalid",
    [(1.0, False), (float("nan"), True), (float("inf"), True), (None, True)],
)
def test_actual_nonfinite_loss_guard(actual_nonfinite_guard, loss, invalid):
    guard = actual_nonfinite_guard["_losses_are_missing_or_nonfinite"]
    assert guard([{"lm loss": loss}]) is invalid
    assert guard([]) is True


@pytest.mark.parametrize(
    "norm,mtp_norm,expected",
    [
        (1.0, 2.0, True),
        (float("nan"), 2.0, False),
        (1.0, float("inf"), False),
        (None, 2.0, False),
    ],
)
def test_actual_nonfinite_optimizer_guard(
    actual_nonfinite_guard, norm, mtp_norm, expected
):
    from unittest.mock import Mock

    class Optimizer:
        def __init__(self):
            self.preparations = self.steps = self.clears = 0

        def prepare_grads(self):
            self.preparations += 1
            return False

        def get_grad_norm(self):
            return norm

        def _compute_grad_norms_by_group(self):
            return {"mtp": mtp_norm}

        def step(self):
            self.prepare_grads()
            self.steps += 1
            return True, self.get_grad_norm(), 0

        def zero_grad(self):
            self.clears += 1

    optimizer = Optimizer()
    model = Mock()
    result = actual_nonfinite_guard["_optimizer_step_with_nonfinite_guard"](
        optimizer, [model]
    )
    assert result[0] is expected
    assert optimizer.steps == int(expected)
    assert optimizer.preparations == 1
    assert optimizer.clears == int(not expected)
    assert model.zero_grad_buffer.call_count == int(not expected)
    assert "prepare_grads" not in vars(optimizer)
    assert "get_grad_norm" not in vars(optimizer)


@pytest.mark.parametrize(
    "overrides",
    [
        {"recompute": "selective"},
        {"recompute": "full", "recompute_modules": ["core_attn"]},
        {"use_distributed_optimizer": False, "overlap_param_gather": True},
        {"moe_token_dispatcher_type": "allgather", "moe_shared_expert_overlap": True},
        {"adam_beta2": 1.0},
    ],
)
def test_extended_config_rejects_invalid_combinations(tmp_path, overrides):
    cfg, _, _ = make_catalog_fixture(tmp_path)
    with pytest.raises(ValueError):
        TrainConfig.model_validate({**cfg.model_dump(), **overrides})
