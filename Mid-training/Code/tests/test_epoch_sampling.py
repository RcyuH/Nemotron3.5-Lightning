import pickle

import pytest

from midtraining_data.training.sampling import (
    BlendIndex,
    EpochBlendIndex,
    MixedPackedDataset,
)
from midtraining_data.training.budget import plan_budget
from midtraining_data.training.config import TrainConfig


def sources():
    return [
        dict(name="a", packs=17, model_tokens=1700, supervised_tokens=900, weight=2),
        dict(name="b", packs=7, model_tokens=1400, supervised_tokens=700, weight=1),
        dict(name="c", packs=1, model_tokens=20, supervised_tokens=10, weight=0.1),
    ]


def test_each_source_exhausted_before_repeat_and_weights_unchanged():
    index = EpochBlendIndex(sources(), 42, 1000)
    legacy = BlendIndex(sources(), 42)
    rows = [[] for _ in sources()]
    for i in range(1000):
        source, row = index.locate(i)
        assert source == legacy.locate(i)[0]
        rows[source].append(row)
    for s, sampled in zip(sources(), rows):
        n = s["packs"]
        for start in range(0, len(sampled), n):
            epoch = sampled[start : start + n]
            assert len(set(epoch)) == len(epoch)
            if len(epoch) == n:
                assert sorted(epoch) == list(range(n))
    assert rows[0][:17] != rows[0][17:34]
    assert len(index.permutations) <= 2 * len(sources())


def test_resume_worker_order_and_rank_partition():
    original = EpochBlendIndex(sources(), 123, 500)
    expected = [original.locate(i) for i in range(500)]
    # Fresh process, different final length and arbitrary access order: same prefix.
    restored = EpochBlendIndex(sources(), 123, 700)
    assert [restored.locate(i) for i in range(499, 124, -1)] == expected[499:124:-1]
    for rank in range(4):
        worker = pickle.loads(pickle.dumps(restored))
        indices = list(range(128 + rank, 500, 4))
        assert [worker.locate(i) for i in indices] == [expected[i] for i in indices]
    for invalid in (-1, 700):
        with pytest.raises(IndexError):
            restored.locate(invalid)
    assert [
        EpochBlendIndex(sources(), 124, 10).locate(i) for i in range(10)
    ] != expected[:10]


def test_dataset_and_budget_agree():
    class Dataset:
        def __init__(self, size):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, i):
            return i

    data = sources()
    dataset = MixedPackedDataset(
        [Dataset(s["packs"]) for s in data], data, 200, 99, "train", "source_epoch"
    )
    seen = [set() for _ in data]
    counts = [0] * len(data)
    for i in range(200):
        source, row = dataset.index.locate(i)
        assert dataset[i] == row
        seen[source].add(row)
        counts[source] += 1
    report = plan_budget(data, 10, train_iters=20, sampler="source_epoch", seed=99)
    for i, row in enumerate(report["sources"]):
        assert row["scheduled_pack_draws"] == counts[i]
        assert row["scheduled_unique_packs"] == len(seen[i])
        assert row["scheduled_equivalent_epochs"] == counts[i] / data[i]["packs"]
    assert report["sources"][0]["expected_pack_coverage_fraction"] is None


def test_single_source_one_epoch_full_coverage():
    report = plan_budget(sources()[:1], 1, train_iters=17, sampler="source_epoch")
    assert report["sources"][0]["scheduled_pack_coverage_fraction"] == 1
    assert report["sources"][0]["scheduled_equivalent_epochs"] == 1
    assert report["sources"][0]["scheduled_unique_packs"] == 17


def test_config_rejects_bad_sampler_and_keeps_legacy_default(tmp_path):
    cfg = dict(
        output=tmp_path,
        sources=[dict(manifest=tmp_path / "manifest.json", source="a", weight=1)],
    )
    assert TrainConfig(**cfg).sampler == "with_replacement"
    assert TrainConfig(**cfg, sampler="source_epoch").sampler == "source_epoch"
    with pytest.raises(ValueError):
        TrainConfig(**cfg, sampler="typo")
