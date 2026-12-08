"""Bridge imports live here so planning and validation remain CPU-only."""

from dataclasses import dataclass, field

from megatron.bridge.data.base import DatasetBuildContext, DatasetProvider
from megatron.bridge.data.packing.config import PackedSequenceSpecs
from megatron.bridge.data.packing.parquet import GPTSFTPackedParquetDataset

from .sampling import MixedPackedDataset, packed_dataset_options


@dataclass
class MidtrainingDatasetProvider(DatasetProvider):
    seq_length: int = 8192
    sources: list[dict] = field(default_factory=list)
    seed: int = 1234
    sampler: str = "with_replacement"
    enable_offline_packing: bool = True
    offline_packing_specs: PackedSequenceSpecs | None = None
    dataset_kwargs: dict = field(
        default_factory=lambda: {
            "return_padding_mask": True,
            "pad_to_max_length": True,
        }
    )
    dataloader_type: str = "single"

    def build_datasets(self, context: DatasetBuildContext):
        if context.tokenizer is None:
            raise ValueError("Bridge must provide the frozen tokenizer")
        outputs = []
        for split, length in (
            ("train", context.train_samples),
            ("valid", context.valid_samples),
        ):
            sources = [s for s in self.sources if s["split"] == split]
            if not sources or length <= 0:
                outputs.append(None)
                continue
            datasets = [
                GPTSFTPackedParquetDataset(
                    tokenizer=context.tokenizer,
                    **packed_dataset_options(s, self.seq_length, self.seed),
                )
                for s in sources
            ]
            outputs.append(
                MixedPackedDataset(
                    datasets, sources, length, self.seed, split, self.sampler
                )
            )
        return outputs[0], outputs[1], None
