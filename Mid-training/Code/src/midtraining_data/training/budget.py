"""CPU-only iteration and source-exposure planner for the packed blend sampler."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .sampling import BlendIndex


def positive_number(value: str) -> float:
    """Accept decimal K/M/B/T suffixes, e.g. 31.5B or 2e9."""
    value = value.strip()
    scale = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
    multiplier = scale.get(value[-1:].lower(), 1)
    number = float(value[:-1] if multiplier != 1 else value) * multiplier
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a finite positive number")
    return number


def _integer(value, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _step_boundary(value: float) -> float | int:
    """Ignore a few floating-point ULPs at exact integer step boundaries."""
    if not math.isfinite(value):
        raise ValueError("Requested iteration count exceeds numerical range")
    nearest = round(value)
    if nearest > 0 and abs(value - nearest) <= 8 * math.ulp(value):
        return nearest
    return value


def _records(path: Path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_number}: {exc}") from exc
    else:
        yield json.loads(path.read_text(encoding="utf-8"))


def read_sources(
    manifests: list[Path],
    *,
    weights: dict[str, float] | None = None,
    selected: list[str] | None = None,
) -> tuple[list[dict], int | None]:
    """Read pipeline manifests or JSONL source summaries, excluding valid/test.

    JSONL rows accept name/source, split, weight and stats with packs,
    model_tokens, supervised_tokens. Stats may also be placed at row level.
    A row containing a complete pipeline manifest is supported as well.
    Duplicate train source names are rejected instead of double-counted.
    """
    weights = weights or {}
    found = {}
    lengths = set()
    for path in manifests:
        for record in _records(path):
            if not isinstance(record, dict):
                raise ValueError(f"{path}: expected a JSON object")
            rows = record.get("sources", [record])
            if not isinstance(rows, list):
                raise ValueError(f"{path}: sources must be a list")
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: source must be an object")
                split = row.get("split")
                if split in ("valid", "validation", "test"):
                    continue
                if split != "train":
                    raise ValueError(
                        f"{path}: source must declare split=train/valid/test"
                    )
                name = row.get("name", row.get("source"))
                if not isinstance(name, str) or not name:
                    raise ValueError(f"{path}: missing source name")
                if selected is not None and name not in selected:
                    continue
                if name in found:
                    raise ValueError(f"Duplicate train source: {name}")
                stats = row.get("stats", row)
                if not isinstance(stats, dict):
                    raise ValueError(f"{name}: stats must be an object")
                packs = _integer(stats.get("packs"), f"{name}.packs", minimum=1)
                tokens = _integer(
                    stats.get("model_tokens"), f"{name}.model_tokens", minimum=1
                )
                supervised = stats.get("supervised_tokens")
                if supervised is not None:
                    _integer(supervised, f"{name}.supervised_tokens")
                    if supervised > tokens:
                        raise ValueError(
                            f"{name}: supervised_tokens exceeds model_tokens"
                        )
                weight = weights.get(name, row.get("weight", 1.0))
                if isinstance(weight, bool):
                    raise ValueError(f"{name}: weight must be finite and positive")
                weight = positive_number(str(weight))
                length = row.get("sequence_length", record.get("sequence_length"))
                slots = stats.get("token_slots")
                if slots is not None:
                    _integer(slots, f"{name}.token_slots", minimum=1)
                    if slots % packs:
                        raise ValueError(
                            f"{name}: token_slots must be divisible by packs"
                        )
                    if length is None:
                        length = slots // packs
                    if slots != packs * length:
                        raise ValueError(
                            f"{name}: token_slots disagrees with sequence_length"
                        )
                if length is not None:
                    _integer(length, f"{name}.sequence_length", minimum=1)
                    if tokens > packs * length:
                        raise ValueError(f"{name}: model_tokens exceeds pack capacity")
                    lengths.add(length)
                found[name] = dict(
                    name=name,
                    manifest=str(path.resolve()),
                    packs=packs,
                    model_tokens=tokens,
                    supervised_tokens=supervised,
                    weight=weight,
                )
    if not found:
        raise ValueError("No nonempty train sources selected")
    unknown = (set(weights) | set(selected or [])) - found.keys()
    if unknown:
        raise ValueError(f"Unknown/unselected train sources: {sorted(unknown)}")
    if len(lengths) > 1:
        raise ValueError("Selected sources have different sequence lengths")
    return list(found.values()), next(iter(lengths), None)


def plan_budget(
    sources: list[dict],
    batch_size: int,
    *,
    target_tokens: float | None = None,
    max_epochs: float | None = None,
    train_iters: int | None = None,
    token_basis: str = "input",
    sequence_length: int | None = None,
    data_parallel_size: int | None = None,
    sampler: str = "with_replacement",
    seed: int = 1234,
) -> dict:
    """Choose steps by expected token target, expected epoch cap, or explicit steps.

    These are exposure estimates for sampling with replacement, not a prediction
    of the iteration count that maximizes model quality.
    """
    _integer(batch_size, "global batch size", minimum=1)
    if sampler not in ("with_replacement", "source_epoch"):
        raise ValueError(f"Unknown sampler: {sampler}")
    _integer(seed, "seed")
    if sum(x is not None for x in (target_tokens, max_epochs, train_iters)) != 1:
        raise ValueError("Choose exactly one of target_tokens, max_epochs, train_iters")
    if token_basis not in ("input", "supervised"):
        raise ValueError("token_basis must be input or supervised")
    if data_parallel_size is not None:
        _integer(data_parallel_size, "data_parallel_size", minimum=1)
        if batch_size % data_parallel_size:
            raise ValueError(
                "Global batch size must be divisible by data parallel size"
            )
    # Reuse the runtime sampler's normalization, rather than implementing another blend.
    probabilities = BlendIndex(sources, seed=0).probabilities
    if any(not math.isfinite(p) or p <= 0 for p in probabilities):
        raise ValueError("Weights/token counts exceed the sampler's numerical range")
    input_per_step = batch_size * sum(
        p * s["model_tokens"] / s["packs"] for p, s in zip(probabilities, sources)
    )
    has_supervised = all(s["supervised_tokens"] is not None for s in sources)
    supervised_per_step = (
        batch_size
        * sum(
            p * s["supervised_tokens"] / s["packs"]
            for p, s in zip(probabilities, sources)
        )
        if has_supervised
        else None
    )
    tokens_per_step = input_per_step if token_basis == "input" else supervised_per_step
    if token_basis == "supervised" and (
        tokens_per_step is None or tokens_per_step <= 0
    ):
        raise ValueError(
            "Supervised budget needs supervised_tokens for every source and a positive total"
        )
    epoch_rates = [batch_size * p / s["packs"] for p, s in zip(probabilities, sources)]
    if target_tokens is not None:
        target_tokens = positive_number(str(target_tokens))
        iterations = math.ceil(_step_boundary(target_tokens / tokens_per_step))
        criterion = "minimum_steps_to_reach_expected_token_target"
    elif max_epochs is not None:
        max_epochs = positive_number(str(max_epochs))
        iterations = math.floor(_step_boundary(max_epochs / max(epoch_rates)))
        if iterations < 1:
            raise ValueError(
                "One global batch already exceeds the expected epoch cap; reduce batch size or raise max_epochs"
            )
        criterion = "maximum_steps_within_every_source_expected_epoch_cap"
    else:
        iterations = _integer(train_iters, "train_iters", minimum=1)
        criterion = "evaluate_requested_iterations"
    draws = iterations * batch_size
    scheduled_counts = None
    if sampler == "source_epoch":
        # Same global source schedule as EpochBlendIndex; no pack permutations
        # needed to count coverage. O(draws) CPU, O(number of sources) memory.
        scheduled_counts = [0] * len(sources)
        index = BlendIndex(sources, seed)
        for i in range(draws):
            source_id, _ = index.locate(i)
            scheduled_counts[source_id] += 1
    results = []
    warnings = []
    for source_id, (source, probability, epoch_rate) in enumerate(
        zip(sources, probabilities, epoch_rates)
    ):
        packs = source["packs"]
        expected_draws = draws * probability
        # P(a particular pack is seen) = 1 - (1 - p_source/N_source)^draws.
        per_pack = probability / packs
        coverage = 1.0 if per_pack == 1 else -math.expm1(draws * math.log1p(-per_pack))
        unique = packs * coverage
        epochs = iterations * epoch_rate
        if epochs > 1:
            warnings.append(
                f"{source['name']}: {epochs:.3f} expected equivalent epochs ({sampler})"
            )
        results.append(
            dict(
                **source,
                pack_probability=probability,
                input_token_share=(probability * source["model_tokens"] / packs)
                / (input_per_step / batch_size),
                mean_input_tokens_per_pack=source["model_tokens"] / packs,
                expected_pack_draws=expected_draws,
                expected_input_tokens=epochs * source["model_tokens"],
                expected_supervised_tokens=(
                    epochs * source["supervised_tokens"]
                    if source["supervised_tokens"] is not None
                    else None
                ),
                equivalent_epochs=epochs,
                expected_unique_packs=unique if scheduled_counts is None else None,
                expected_pack_coverage_fraction=coverage
                if scheduled_counts is None
                else None,
                expected_repeat_draws=max(0.0, expected_draws - unique)
                if scheduled_counts is None
                else None,
                scheduled_pack_draws=scheduled_counts[source_id]
                if scheduled_counts is not None
                else None,
                scheduled_equivalent_epochs=scheduled_counts[source_id] / packs
                if scheduled_counts is not None
                else None,
                scheduled_unique_packs=min(scheduled_counts[source_id], packs)
                if scheduled_counts is not None
                else None,
                scheduled_pack_coverage_fraction=min(
                    scheduled_counts[source_id] / packs, 1.0
                )
                if scheduled_counts is not None
                else None,
            )
        )
    limiting = [
        s["name"] for s, rate in zip(sources, epoch_rates) if rate == max(epoch_rates)
    ]
    return dict(
        format="midtraining-budget-v1",
        sampler=sampler,
        seed=seed,
        criterion=criterion,
        train_iters=iterations,
        global_batch_size=batch_size,
        data_parallel_size=data_parallel_size,
        gradient_accumulation_steps=(
            batch_size // data_parallel_size if data_parallel_size else None
        ),
        micro_batch_size=1,
        target_tokens=target_tokens,
        token_basis=token_basis,
        max_epochs=max_epochs,
        first_sources_to_reach_epoch_cap=limiting,
        expected_input_tokens_per_iteration=input_per_step,
        expected_supervised_tokens_per_iteration=supervised_per_step,
        expected_input_tokens=iterations * input_per_step,
        expected_supervised_tokens=(
            iterations * supervised_per_step
            if supervised_per_step is not None
            else None
        ),
        expected_token_target_overshoot=(
            max(0.0, iterations * tokens_per_step - target_tokens)
            if target_tokens is not None
            else None
        ),
        training_token_slots=(
            draws * sequence_length if sequence_length is not None else None
        ),
        sources=results,
        warnings=warnings,
        assumptions=[
            "Token and equivalent_epochs estimates use input-token-weighted source probabilities; token totals are not exact seeded totals.",
            "source_epoch: scheduled_* fields count the exact seeded source schedule; coverage is min(source draws / packs, 1). Source order and seed must match training.",
            "with_replacement: coverage is an expectation; one equivalent epoch does not ensure full coverage.",
            "Input tokens exclude padding and follow packed model_tokens accounting. Supervised tokens follow loss_mask; MTP targets are not counted separately.",
            "Iterations count consumed global batches; skipped nonfinite updates still consume data. Successful optimizer updates can be fewer.",
            "This is budget sizing, not an estimate of the training duration that optimizes model quality.",
        ],
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
        help="Repeat for multiple JSON/JSONL manifests",
    )
    parser.add_argument(
        "--batch-size",
        "--global-batch-size",
        type=int,
        required=True,
        help="Global batch size in packs across all DP ranks",
    )
    parser.add_argument(
        "--weight",
        action="append",
        default=[],
        metavar="SOURCE=WEIGHT",
        help="Override training weight; omitted weights use manifest values or 1",
    )
    parser.add_argument(
        "--source",
        action="append",
        help="Select a train source; repeat to select several (default: all train sources)",
    )
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--target-tokens", help="Expected total token target, e.g. 31.5B")
    goal.add_argument(
        "--max-epochs",
        type=float,
        help="Upper bound on expected equivalent epochs for EVERY source",
    )
    goal.add_argument(
        "--train-iters",
        type=int,
        help="Report exposures for an existing iteration count",
    )
    parser.add_argument(
        "--token-basis", choices=["input", "supervised"], default="input"
    )
    parser.add_argument(
        "--sampler",
        choices=["with_replacement", "source_epoch"],
        default="with_replacement",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        help="Optional DP size, not total GPU count; checks batch divisibility",
    )
    parser.add_argument(
        "--report", type=Path, help="Save JSON report (refuses overwrite)"
    )
    args = parser.parse_args(argv)
    try:
        weights = {}
        for entry in args.weight:
            name, separator, value = entry.partition("=")
            if not separator or not name or name in weights:
                raise ValueError(f"Invalid or duplicate weight override: {entry}")
            weights[name] = positive_number(value)
        sources, length = read_sources(
            args.manifest, weights=weights, selected=args.source
        )
        report = plan_budget(
            sources,
            args.batch_size,
            target_tokens=(
                positive_number(args.target_tokens)
                if args.target_tokens is not None
                else None
            ),
            max_epochs=args.max_epochs,
            train_iters=args.train_iters,
            token_basis=args.token_basis,
            sequence_length=length,
            data_parallel_size=args.data_parallel_size,
            sampler=args.sampler,
            seed=args.seed,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"train_iters: {report['train_iters']:,}")
    print(
        f"Global batch: {args.batch_size} packs; expected input tokens/iter: {report['expected_input_tokens_per_iteration']:,.0f}"
    )
    print(f"Expected input tokens: {report['expected_input_tokens']:,.0f}")
    if report["expected_supervised_tokens"] is not None:
        print(
            f"Expected supervised tokens: {report['expected_supervised_tokens']:,.0f}"
        )
    print(
        f"{'Source':24} {'Weight':>9} {'Input tokens':>16} {'Eq. epochs':>12} {'Pack coverage':>15}"
    )
    for s in report["sources"]:
        epochs = (
            s["scheduled_equivalent_epochs"]
            if args.sampler == "source_epoch"
            else s["equivalent_epochs"]
        )
        coverage = (
            s["scheduled_pack_coverage_fraction"]
            if args.sampler == "source_epoch"
            else s["expected_pack_coverage_fraction"]
        )
        print(
            f"{s['name']:24} {s['weight']:9g} {s['expected_input_tokens']:16,.0f} {epochs:12.3f} {coverage:14.2%}"
        )
    for warning in report["warnings"]:
        print(f"Note: {warning}")
    if args.sampler == "source_epoch":
        print(
            "Epochs/coverage follow the exact seeded source schedule; tokens and iteration targets remain expectations. Each source is exhausted before repeating."
        )
    else:
        print(
            "Expected exposures with replacement; equivalent epochs do not guarantee complete coverage."
        )
    if args.report:
        print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
