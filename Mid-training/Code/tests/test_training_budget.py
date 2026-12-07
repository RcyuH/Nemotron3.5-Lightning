import json
import math

import pytest

from midtraining_data.training.budget import main, plan_budget, read_sources


def manifest():
    return {
        "sequence_length": 256,
        "sources": [
            {
                "name": "issue_pr",
                "split": "train",
                "weight": 2,
                "stats": {
                    "packs": 100,
                    "model_tokens": 10000,
                    "supervised_tokens": 5000,
                },
            },
            {
                "name": "repository",
                "split": "train",
                "weight": 1,
                "stats": {
                    "packs": 50,
                    "model_tokens": 10000,
                    "supervised_tokens": 2500,
                },
            },
            {"name": "valid", "split": "valid", "stats": {"packs": 0}},
        ],
    }


def sources(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest()))
    return read_sources([path])[0]


def test_token_target_and_epoch_cap(tmp_path):
    data = sources(tmp_path)
    # Different pack fill: 2:1 token weights imply 4:1 pack probabilities.
    report = plan_budget(data, 10, target_tokens=12001, sequence_length=256)
    assert report["train_iters"] == 11
    assert report["expected_input_tokens_per_iteration"] == pytest.approx(1200)
    assert report["expected_input_tokens"] == pytest.approx(13200)
    a, b = report["sources"]
    assert a["pack_probability"] == pytest.approx(0.8)
    assert a["expected_input_tokens"] / b["expected_input_tokens"] == pytest.approx(2)
    assert a["equivalent_epochs"] == pytest.approx(0.88)
    assert b["equivalent_epochs"] == pytest.approx(0.44)
    assert report["training_token_slots"] == 11 * 10 * 256
    capped = plan_budget(data, 10, max_epochs=1)
    assert capped["train_iters"] == 12
    assert capped["first_sources_to_reach_epoch_cap"] == ["issue_pr"]
    assert max(s["equivalent_epochs"] for s in capped["sources"]) <= 1
    assert (
        max(
            s["equivalent_epochs"]
            for s in plan_budget(data, 10, train_iters=13)["sources"]
        )
        > 1
    )


def test_supervised_budget_and_global_batch(tmp_path):
    data = sources(tmp_path)
    report = plan_budget(
        data, 10, target_tokens=12000, token_basis="supervised", data_parallel_size=2
    )
    assert report["train_iters"] == 24
    assert report["gradient_accumulation_steps"] == 5
    assert report["expected_supervised_tokens"] == pytest.approx(12000)
    assert report["expected_input_tokens"] == pytest.approx(28800)
    with pytest.raises(ValueError, match="divisible"):
        plan_budget(data, 10, target_tokens=12000, data_parallel_size=3)
    data[0]["supervised_tokens"] = None
    assert (
        plan_budget(data, 10, target_tokens=12000)["expected_supervised_tokens"] is None
    )
    with pytest.raises(ValueError, match="Supervised budget"):
        plan_budget(data, 10, target_tokens=12000, token_basis="supervised")


def test_with_replacement_coverage(tmp_path):
    data = sources(tmp_path)[:1]
    report = plan_budget(data, 1, max_epochs=1)
    row = report["sources"][0]
    assert row["equivalent_epochs"] == 1
    assert row["expected_pack_coverage_fraction"] == pytest.approx(1 - 0.99**100)
    assert row["expected_repeat_draws"] == pytest.approx(100 * 0.99**100)
    data[0]["packs"] = 1
    report = plan_budget(data, 1, train_iters=2)
    assert report["sources"][0]["expected_unique_packs"] == 1
    assert report["sources"][0]["expected_repeat_draws"] == 1


def test_jsonl_and_weight_override(tmp_path):
    path = tmp_path / "manifest.jsonl"
    rows = manifest()["sources"]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    data, length = read_sources([path], weights={"issue_pr": 20, "repository": 10})
    assert length is None
    report = plan_budget(data, 10, target_tokens=12000)
    assert report["train_iters"] == 10
    assert report["training_token_slots"] is None
    assert read_sources([path], selected=["repository"])[0][0]["name"] == "repository"
    with pytest.raises(ValueError, match="Unknown"):
        read_sources([path], weights={"typo": 1})
    with pytest.raises(ValueError, match="Duplicate"):
        read_sources([path, path])


@pytest.mark.parametrize(
    "field,value",
    [
        ("packs", 0),
        ("packs", 0.5),
        ("model_tokens", -2),
        ("model_tokens", 1000000),
        ("supervised_tokens", 10001),
        ("token_slots", 123),
    ],
)
def test_invalid_stats(tmp_path, field, value):
    doc = manifest()
    doc["sources"][0]["stats"][field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_sources([path])


def test_invalid_goals(tmp_path):
    data = sources(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        plan_budget(data, 10)
    with pytest.raises(ValueError, match="exactly one"):
        plan_budget(data, 10, target_tokens=100, max_epochs=1)
    for value in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            plan_budget(data, 10, target_tokens=value)
    with pytest.raises(ValueError, match="already exceeds"):
        plan_budget(data, 1000, max_epochs=1)


def test_flat_jsonl_stats_and_sequence_length_conflict(tmp_path):
    path = tmp_path / "flat.jsonl"
    row = {
        "source": "raw",
        "split": "train",
        "packs": 10,
        "model_tokens": 900,
        "token_slots": 1000,
    }
    path.write_text(json.dumps(row))
    data, length = read_sources([path])
    assert length == 100
    assert data[0]["weight"] == 1
    other = {**row, "source": "other", "token_slots": 2000}
    path.write_text(json.dumps(row) + "\n" + json.dumps(other))
    with pytest.raises(ValueError, match="different sequence lengths"):
        read_sources([path])


def test_boundary_rounding_does_not_lose_small_extra_budget(tmp_path):
    data = sources(tmp_path)
    assert plan_budget(data, 10, target_tokens=12000)["train_iters"] == 10
    assert plan_budget(data, 10, target_tokens=12000.001)["train_iters"] == 11
    assert plan_budget(data[:1], 1, max_epochs=1)["train_iters"] == 100


def test_cli_jsonl_suffixes_and_report(tmp_path, capsys):
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(manifest()) + "\n")
    output = tmp_path / "budget.json"
    args = [
        "--manifest",
        str(path),
        "--batch-size",
        "10",
        "--target-tokens",
        "12K",
        "--report",
        str(output),
    ]
    main(args)
    assert "train_iters: 10" in capsys.readouterr().out
    report = json.loads(output.read_text())
    assert report["expected_input_tokens"] == pytest.approx(12000)
    assert len(report["sources"]) == 2
    with pytest.raises(SystemExit):
        main(args)
    assert json.loads(output.read_text()) == report
