from __future__ import annotations

import bisect
import hashlib
from itertools import accumulate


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
        self, datasets, sources: list[dict], length: int, seed: int, split: str
    ):
        self.datasets = datasets
        self.index = BlendIndex(sources, seed, split)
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
        return self.datasets[source][row]

    def collate_fn(self, batch):
        if len(batch) != 1:
            raise ValueError("Packed mid-training requires micro_batch_size=1")
        return self.datasets[0].collate_fn(batch)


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
