from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from midtraining_data.prep import _nemotron_packing_algorithms as upstream
from midtraining_data.prep.config import PrepConfig, SourceConfig
from midtraining_data.prep.masks import TokenDocument
from midtraining_data.prep.packing import (
    RollingPacker,
    materialize,
    model_slots,
    pack_buffer,
)


def config(tmp_path, **kwargs):
    return PrepConfig(
        output=tmp_path,
        sources=[SourceConfig(name="test", format="raw_text", paths=["unused"])],
        sequence_length=100,
        **kwargs,
    )


def document(name, slots):
    return TokenDocument(name, list(range(slots + 1)), [0] + [1] * slots)


def test_vendored_module_is_exact_pinned_nemotron_source():
    path = Path(upstream.__file__)
    provenance = json.loads(path.with_name("nemotron_packing_source.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == provenance["sha256"]
    assert path.with_name("NEMOTRON_PACKING_LICENSE").is_file()
    workspace = Path(__file__).resolve().parents[3]
    original = workspace / "nemotron/src/nemotron/data_prep/packing/algorithms.py"
    if original.exists():
        assert original.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("algorithm", ["first_fit_decreasing", "first_fit_shuffle"])
def test_adapter_actually_calls_upstream_packer(tmp_path, monkeypatch, algorithm):
    cfg = config(tmp_path, packing_algorithm=algorithm)
    factory = upstream.get_packer(algorithm, cfg.sequence_length).__class__
    original = factory.pack
    calls = []

    def checked(self, lengths):
        calls.append(lengths[:])
        return original(self, lengths)

    monkeypatch.setattr(factory, "pack", checked)
    docs = [document(str(i), size) for i, size in enumerate([70, 30, 50, 50])]
    packs = list(pack_buffer(docs, cfg, random.Random(12)))
    assert calls and sorted(calls[0]) == [30, 50, 50, 70]
    assert sorted(d.id for p in packs for d in p) == ["0", "1", "2", "3"]


def test_short_tail_survives_many_buffers(tmp_path):
    cfg = config(tmp_path, packing_min_fill_ratio=1, packing_carry_tokens=2000)
    packer = RollingPacker(cfg, random.Random(1))
    output = []
    for i in range(30):
        output.extend(packer.drain([document(str(i), 10)]))
        assert len(packer.pending) <= 9
    output.extend(packer.drain([], final=True))
    assert len(output) == 3
    assert all(sum(model_slots(d, 1) for d in p) == 100 for p in output)
    assert sorted(int(d.id) for p in output for d in p) == list(range(30))
    assert (
        packer.stats["packing_emitted_pressure"]
        == packer.stats["packing_emitted_tail"]
        == 0
    )
    assert not packer.pending


def test_first_fit_can_fill_previous_buffer_bins(tmp_path):
    cfg = config(tmp_path, packing_min_fill_ratio=1)
    packer = RollingPacker(cfg, random.Random(1))
    assert list(packer.drain([document("a", 90), document("b", 90), document("c", 10)]))
    assert sum(model_slots(d, 1) for d in packer.pending) == 90
    output = list(packer.drain([document("d", 10)]))
    assert len(output) == 1 and sum(model_slots(d, 1) for d in output[0]) == 100
    assert list(packer.drain([], final=True)) == []


@pytest.mark.parametrize("algorithm", ["first_fit_decreasing", "first_fit_shuffle"])
@pytest.mark.parametrize("alignment", [1, 4])
@pytest.mark.parametrize("carry_tokens,carry_docs", [(0, 0), (150, 2), (10000, 100)])
def test_bounded_carry_conserves_every_target_once(
    tmp_path, algorithm, alignment, carry_tokens, carry_docs
):
    cfg = config(
        tmp_path,
        packing_algorithm=algorithm,
        pad_to_multiple_of=alignment,
        packing_carry_tokens=carry_tokens,
        packing_carry_documents=carry_docs,
    )
    docs = [document(str(i), random.Random(i).randint(1, 95)) for i in range(80)]
    packer = RollingPacker(cfg, random.Random(2))
    output = []
    for start in range(0, len(docs), 3):
        output.extend(packer.drain(docs[start : start + 3]))
        assert packer.pending_tokens <= carry_tokens
        assert len(packer.pending) <= carry_docs
        assert packer.pending_tokens == sum(len(d.input_ids) for d in packer.pending)
    output.extend(packer.drain([], final=True))
    assert sorted(d.id for p in output for d in p) == sorted(d.id for d in docs)
    assert len(output) == sum(
        packer.stats[k]
        for k in (
            "packing_emitted_fill",
            "packing_emitted_pressure",
            "packing_emitted_tail",
        )
    )
    reconstructed = {}
    for p in output:
        row, meta = materialize(p, cfg, eos_id=999)
        for entry in meta["documents"]:
            a, n = entry["start"], entry["original_tokens"]
            reconstructed[entry["id"]] = (
                row["input_ids"][a : a + n],
                row["loss_mask"][a : a + n - 1],
            )
    for d in docs:
        assert reconstructed[d.id] == (d.input_ids, d.token_mask[1:])
    with pytest.raises(RuntimeError, match="finalization"):
        list(packer.drain([document("late", 1)]))


def test_pressure_and_final_tail_are_explicit(tmp_path):
    cfg = config(tmp_path, packing_carry_tokens=100, packing_carry_documents=100)
    packer = RollingPacker(cfg, random.Random(0))
    result = list(packer.drain([document("a", 70), document("b", 60)]))
    assert len(result) == 1 and result[0][0].id == "a"
    assert packer.stats["packing_emitted_pressure"] == 1
    tail = list(packer.drain([], final=True))
    assert len(tail) == 1 and tail[0][0].id == "b"
    assert packer.stats["packing_emitted_tail"] == 1


def test_adapter_never_uses_upstream_silent_truncation(tmp_path):
    cfg = config(tmp_path)
    with pytest.raises(ValueError, match="oversize"):
        list(pack_buffer([document("too-big", 101)], cfg, random.Random(0)))


@pytest.mark.parametrize(
    "key,value",
    [
        ("packing_min_fill_ratio", 0),
        ("packing_min_fill_ratio", 1.1),
        ("packing_min_fill_ratio", float("nan")),
        ("packing_carry_tokens", -1),
        ("packing_carry_documents", -1),
        ("packing_algorithm", "unknown"),
    ],
)
def test_invalid_packing_config(tmp_path, key, value):
    with pytest.raises(ValueError):
        config(tmp_path, **{key: value})
