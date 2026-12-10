"""Samplers for distributed evaluation.

torch's DistributedSampler pads the dataset by repeating samples so every rank gets the same
number of items. That is fine for training but silently double counts examples in evaluation,
which skews metrics. UniqueDistributedSampler never pads: every index appears exactly once
across all ranks, and ranks may receive different numbers of items.
"""

from __future__ import annotations

from collections.abc import Iterator

from torch.utils.data import Sampler


class UniqueDistributedSampler(Sampler[int]):
    def __init__(self, dataset_len: int, rank: int = 0, world_size: int = 1) -> None:
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")
        self.indices = list(range(rank, dataset_len, world_size))

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)
