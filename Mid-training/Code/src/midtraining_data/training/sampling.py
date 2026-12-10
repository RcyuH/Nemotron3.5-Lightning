from __future__ import annotations

import bisect
import hashlib
import logging
import random
from array import array
from collections import OrderedDict
from itertools import accumulate

logger = logging.getLogger(__name__)

# Transformer Engine's THD context-parallel kernels (thd_get_partitioned_indices
# and the CP attention corrections) copy cu_seqlens into CUDA dynamic shared
# memory: 4 bytes per boundary against the default 48 KiB limit, i.e. at most
# 12288 boundaries. Bridge emits documents + 1 boundaries, plus one more for
# tail padding. A larger pack fails the kernel launch on every CP rank with
# "CUDA Error: invalid argument". Keep a small margin below 12286.
MAX_PACK_DOCUMENTS = 12000
MAX_REPLACEMENT_ATTEMPTS = 32


class BlendIndex:
    """Stateless sampling with replacement; global index is the entire RNG state.

    Probability of a pack = requested token weight / mean non-padding tokens.
    This matches input-token proportions in expectation, not exactly per step.
    """

    def __init__(self, sources: list[dict], seed: int, split: str = "train"):
        if not sources or any(
            s["packs"] <= 0 or s["model_tokens"] <= 0 for s in sources
        ):
            raise ValueError("Cannot sample an empty source")
        rates = [s["weight"] * s["packs"] / s["model_tokens"] for s in sources]
        self.probabilities = [r / sum(rates) for r in rates]
        self.cdf = list(accumulate(self.probabilities))
        self.cdf[-1] = 1.0
        self.sizes = [s["packs"] for s in sources]
        self.key = f"midtraining-blend-v1:{seed}:{split}:".encode()

    def locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            raise IndexError(index)
        digest = hashlib.blake2b(
            self.key + str(index).encode(), digest_size=16
        ).digest()
        # Use 53 bits so floating point cannot round a uniform sample to 1.0.
        uniform = (int.from_bytes(digest[:8], "big") >> 11) / (1 << 53)
        source = bisect.bisect_right(self.cdf, uniform)
        row = int.from_bytes(digest[8:], "big") % self.sizes[source]
        return source, row


class MixedPackedDataset:
    """Map-style blend compatible with Bridge's consumed-sample sampler."""

    def __init__(
        self,
        datasets,
        sources: list[dict],
        length: int,
        seed: int,
        split: str,
        sampler: str = "with_replacement",
        max_documents: int | None = MAX_PACK_DOCUMENTS,
    ):
        self.datasets = datasets
        self.max_documents = max_documents
        self.names = [str(s.get("name", i)) for i, s in enumerate(sources)]
        self.skipped = set()
        if sampler == "with_replacement":
            self.index = BlendIndex(sources, seed, split)
        elif sampler == "source_epoch":
            self.index = EpochBlendIndex(sources, seed, length, split)
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
        self.length = length
        if len(datasets) != len(sources) or any(
            len(ds) != source["packs"] for ds, source in zip(datasets, sources)
        ):
            raise ValueError("Dataset row count differs from prepared manifest")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        source, row = self.index.locate(index)
        item = self.datasets[source][row]
        attempt = 0
        while self.oversized(item):
            self.report_skip(source, row, item)
            attempt += 1
            if attempt > MAX_REPLACEMENT_ATTEMPTS:
                raise RuntimeError(
                    f"Source {self.names[source]!r}: no pack with at most "
                    f"{self.max_documents} documents after {MAX_REPLACEMENT_ATTEMPTS} "
                    "replacement draws; re-pack it with fewer documents per pack "
                    "or remove it from this blend"
                )
            row = self.replacement_row(source, index, attempt)
            item = self.datasets[source][row]
        return item

    def oversized(self, item) -> bool:
        """True when a pack has more documents than TE's CP kernels can take."""
        if self.max_documents is None or not isinstance(item, dict):
            return False
        boundaries = item.get("seq_boundaries")
        return boundaries is not None and len(boundaries) - 1 > self.max_documents

    def replacement_row(self, source: int, index: int, attempt: int) -> int:
        """Stateless substitute in the SAME source, so source exposure is unchanged.

        Depends only on (seed, split, global index, attempt): identical across
        dataloader workers, data-parallel ranks and resumed runs.
        """
        digest = hashlib.blake2b(
            self.index.key + f"oversized-pack-v1:{index}:{attempt}".encode(),
            digest_size=16,
        ).digest()
        return int.from_bytes(digest, "big") % self.index.sizes[source]

    def report_skip(self, source: int, row: int, item) -> None:
        if (source, row) in self.skipped:
            return
        self.skipped.add((source, row))
        logger.warning(
            "Skipping pack %d of source %r: %d documents exceed the limit of %d "
            "for Transformer Engine context parallelism; drawing another pack "
            "from the same source",
            row,
            self.names[source],
            len(item["seq_boundaries"]) - 1,
            self.max_documents,
        )

    def collate_fn(self, batch):
        if len(batch) != 1:
            raise ValueError("Packed mid-training requires micro_batch_size=1")
        return self.datasets[0].collate_fn(batch)


class EpochBlendIndex(BlendIndex):
    """Weighted source choices, shuffled packs without replacement per source.

    The schedule is global, before DP sharding, and independent of worker call
    order. Reconstructing it on resume gives the same source-local cursor.
    Costs 12 bytes per global sample plus up to two uint64 permutations per source.
    No token data or checkpoint-side sampler state is needed.
    """

    def __init__(self, sources, seed, length, split="train"):
        super().__init__(sources, seed, split)
        self.source_ids = array("I")
        self.ordinals = array("Q")
        self.counts = [0] * len(sources)
        self.permutations = OrderedDict()
        for index in range(length):
            source, _ = super().locate(index)
            self.source_ids.append(source)
            self.ordinals.append(self.counts[source])
            self.counts[source] += 1

    def locate(self, index):
        if not 0 <= index < len(self.source_ids):
            raise IndexError(index)
        source = self.source_ids[index]
        epoch, offset = divmod(self.ordinals[index], self.sizes[source])
        key = (source, epoch)
        if key not in self.permutations:
            seed = int.from_bytes(
                hashlib.blake2b(
                    self.key + f"source-epoch-v1:{source}:{epoch}".encode(),
                    digest_size=16,
                ).digest(),
                "big",
            )
            permutation = array("Q", range(self.sizes[source]))
            random.Random(seed).shuffle(permutation)
            cached = [k for k in self.permutations if k[0] == source]
            if len(cached) >= 2:
                del self.permutations[cached[0]]
            self.permutations[key] = permutation
        self.permutations.move_to_end(key)
        return source, self.permutations[key][offset]


def packed_dataset_options(source: dict, seq_length: int, seed: int) -> dict:
    """Explicit Bridge constructor contract; template fields are init-only for packs."""
    return dict(
        file_path=source["parquet"],
        max_seq_length=seq_length,
        max_num_samples=None,
        answer_only_loss=True,
        pad_to_max_length=True,
        return_cu_seqlen=True,
        pad_cu_seqlens=False,
        return_padding_mask=True,
        pad_seq_to_mult=source["alignment"],
        pad_seq_length_to_mult=1,
        ceil_to_power_2=False,
        pack_metadata_file_path=source["metadata"],
        seed=seed,
        label_key="answer",
        prompt_template="{answer}",
        truncation_field="answer",
    )
