"""Torch dataset and collate function for encoded session windows."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset


class SessionDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Right-pad to the longest window in the batch. mask is True for real tokens."""
    longest = max(len(b["ev"]) for b in batch)

    def pad(key: str) -> torch.Tensor:
        out = torch.zeros(len(batch), longest, dtype=torch.long)
        for i, b in enumerate(batch):
            out[i, : len(b[key])] = torch.tensor(b[key], dtype=torch.long)
        return out

    ev = pad("ev")
    mask = torch.zeros(len(batch), longest, dtype=torch.bool)
    for i, b in enumerate(batch):
        mask[i, : len(b["ev"])] = True
    return {
        "ev": ev,
        "comm": pad("comm"),
        "dt": pad("dt"),
        "mask": mask,
        "y": torch.tensor([b["y"] for b in batch], dtype=torch.long),
        "sid": [b["sid"] for b in batch],
        "category": [b["category"] for b in batch],
        "group": [b["group"] for b in batch],
    }
