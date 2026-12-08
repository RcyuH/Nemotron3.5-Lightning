"""Persistent per-source exposure accounting for deterministic mixed training.

Both samplers use the same weighted source choices. Within a source, rows are
either sampled with replacement or shuffled once per source epoch. This module
reports the exact number of global samples selected from each source and
estimates input tokens and "epochs" (tokens seen / unique source tokens) from
the immutable packed-source statistics in the catalog.

The accounting is reconstructed from the same stateless ``BlendIndex`` source
choices used by both dataset samplers. It does not observe worker processes, so
prefetching cannot corrupt the counters.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

try:  # Keep CPU-only planning/tests independent of the GPU Bridge install.
    from megatron.bridge.training.callbacks import Callback, CallbackContext
except ImportError:  # pragma: no cover - exercised in CPU-only environments
    class Callback:  # type: ignore[no-redef]
        pass

    CallbackContext = Any  # type: ignore[assignment,misc]

from .sampling import BlendIndex


def _rank_zero() -> bool:
    """Return whether this process is allowed to write progress files."""

    try:
        import torch.distributed as dist

        return not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        # Accounting must never make a CPU plan or a failed startup harder to
        # diagnose.  In a normal distributed run Bridge initializes dist first.
        return True


class SourceAccounting:
    """Deterministically count source selections up to a global sample cursor."""

    FORMAT = "midtraining-source-accounting-v1"

    def __init__(
        self,
        sources: list[dict[str, Any]],
        *,
        seed: int,
        output: Path,
        log_interval: int,
    ) -> None:
        self.sources = sources
        self.seed = seed
        self.output = output
        self.log_interval = max(1, int(log_interval))
        self.index = BlendIndex(sources, seed, "train")
        self.accounted_samples = 0
        self.counts = [0 for _ in sources]
        self.signature = self._signature()
        self.progress_path = output / "source-progress.json"
        self.history_path = output / "source-progress.jsonl"

    def _signature(self) -> str:
        identity = [
            {
                "name": source["name"],
                "packs": source["packs"],
                "model_tokens": source["model_tokens"],
                "weight": source["weight"],
            }
            for source in self.sources
        ]
        payload = json.dumps(
            {"seed": self.seed, "split": "train", "sources": identity},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def restore(self, target_samples: int) -> None:
        """Restore the latest compatible snapshot, then catch up to the cursor.

        A snapshot is accepted only when it is not ahead of the checkpoint's
        cursor.  If a run was interrupted between checkpoints, the report may
        legitimately be ahead and is ignored; deterministic replay then rebuilds
        the counters to the restored cursor.
        """

        self.accounted_samples = 0
        self.counts = [0 for _ in self.sources]
        if self.progress_path.is_file():
            try:
                report = json.loads(self.progress_path.read_text())
                counts = report.get("source_counts", [])
                if (
                    report.get("format") == self.FORMAT
                    and report.get("catalog_signature") == self.signature
                    and 0 <= report.get("consumed_train_samples", -1) <= target_samples
                    and len(counts) == len(self.sources)
                    and all(int(c) >= 0 for c in counts)
                ):
                    self.accounted_samples = int(report["consumed_train_samples"])
                    self.counts = [int(c) for c in counts]
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                # A truncated sidecar must not prevent resuming the model.  The
                # deterministic sampler remains the source of truth.
                pass
        self.advance_to(target_samples)

    def advance_to(self, target_samples: int) -> None:
        if target_samples < 0:
            raise ValueError("target_samples must be non-negative")
        if target_samples < self.accounted_samples:
            # This can happen when an async checkpoint sidecar is newer than the
            # checkpoint selected for resume.  Rebuild from the deterministic
            # index instead of reporting counters from a future cursor.
            self.accounted_samples = 0
            self.counts = [0 for _ in self.sources]
        for sample_index in range(self.accounted_samples, target_samples):
            source, _ = self.index.locate(sample_index)
            self.counts[source] += 1
        self.accounted_samples = target_samples

    def snapshot(self, *, step: int, skipped_train_samples: int, event: str) -> dict:
        token_estimates = [
            count * source["model_tokens"] / source["packs"]
            for count, source in zip(self.counts, self.sources)
        ]
        total_tokens = sum(token_estimates)
        rows = []
        for count, tokens, source, probability in zip(
            self.counts, token_estimates, self.sources, self.index.probabilities
        ):
            unique_tokens = source["model_tokens"]
            rows.append(
                {
                    "source": source["name"],
                    "samples_seen": count,
                    "unique_tokens": unique_tokens,
                    "estimated_tokens_seen": round(tokens),
                    "estimated_epochs": count / source["packs"],
                    "estimated_token_share": tokens / total_tokens
                    if total_tokens
                    else 0.0,
                    "sampling_probability_by_pack": probability,
                }
            )
        return {
            "format": self.FORMAT,
            "catalog_signature": self.signature,
            "seed": self.seed,
            "split": "train",
            "event": event,
            "step": int(step),
            "consumed_train_samples": self.accounted_samples,
            "skipped_train_samples": int(skipped_train_samples),
            "estimated_tokens_seen": round(total_tokens),
            "source_counts": list(self.counts),
            "sources": rows,
            "resume_semantics": {
                "sampler": "stateless_blake2b_global_sample_index",
                "normal_resume": "continues_after_consumed_train_samples",
                "crash_replay": "samples after the latest durable checkpoint may replay",
                "token_accounting": "estimated from source model_tokens / packs",
            },
        }

    def write(self, report: dict, *, append_history: bool) -> None:
        if not _rank_zero():
            return
        self.output.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
        # Atomic replacement keeps a killed rank from leaving an unreadable
        # latest report.  The history log is append-only and only written at
        # configured intervals/checkpoints, not for every microbatch.
        fd, temporary_name = tempfile.mkstemp(
            prefix=".source-progress.", suffix=".tmp", dir=self.output
        )
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.progress_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        if append_history:
            with self.history_path.open("a") as stream:
                stream.write(json.dumps(report, sort_keys=True) + "\n")
                stream.flush()


class SourceAccountingCallback(Callback):
    """Bridge callback that persists source exposure and resume information."""

    def __init__(
        self,
        sources: list[dict[str, Any]],
        *,
        seed: int,
        output: Path,
        log_interval: int,
    ) -> None:
        self.accounting = SourceAccounting(
            sources,
            seed=seed,
            output=output,
            log_interval=log_interval,
        )
        self._initialized = False

    def _initialize(self, context: CallbackContext) -> None:
        if self._initialized:
            return
        if not _rank_zero():
            # Only rank 0 needs to reconstruct the prefix.  All ranks observe
            # the same global cursor, but repeating the hash walk on every rank
            # would waste CPU on large multi-node jobs.
            self._initialized = True
            return
        state = context.state
        self.accounting.restore(state.train_state.consumed_train_samples)
        self._initialized = True

    def _record(self, context: CallbackContext, *, event: str, history: bool) -> None:
        if not _rank_zero():
            return
        self._initialize(context)
        state = context.state
        self.accounting.advance_to(state.train_state.consumed_train_samples)
        report = self.accounting.snapshot(
            step=state.train_state.step,
            skipped_train_samples=state.train_state.skipped_train_samples,
            event=event,
        )
        self.accounting.write(report, append_history=history)

    def on_train_start(self, context: CallbackContext) -> None:
        self._initialize(context)
        self._record(context, event="train_start", history=True)

    def on_train_step_end(self, context: CallbackContext) -> None:
        if not _rank_zero():
            return
        self._initialize(context)
        step = context.state.train_state.step
        self.accounting.advance_to(context.state.train_state.consumed_train_samples)
        if step % self.accounting.log_interval == 0:
            self._record(context, event="step", history=True)

    def on_checkpoint_save(self, context: CallbackContext) -> None:
        self._record(context, event="checkpoint", history=True)

    def on_train_end(self, context: CallbackContext) -> None:
        self._record(context, event="train_end", history=True)
