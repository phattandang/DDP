"""Distributed-safe evaluation.

Rules this module enforces (and why):
* Use UniqueDistributedSampler: torch's DistributedSampler pads by repeating samples and would
  double count some sessions.
* Run the unwrapped model, so ranks with different numbers of batches cannot deadlock on DDP's
  forward-pass collectives.
* Gather per-session predictions to rank 0 and compute metrics once. Averaging per-rank
  precision or recall is wrong whenever shards differ in size or class mix.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from ddplab import dist as D
from ddplab.agent_trace.dataset import SessionDataset, collate
from ddplab.agent_trace.report import summarize
from ddplab.samplers import UniqueDistributedSampler


def evaluate_classifier(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    indices: list[int],
    info: D.DistInfo,
    batch_size: int = 64,
    agg: str = "mean",
    threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Returns the report on rank 0 and None on other ranks. Every rank must call it."""
    base = D.unwrap(model)
    was_training = base.training
    base.eval()

    loader = DataLoader(
        Subset(SessionDataset(items), indices),
        batch_size=batch_size,
        sampler=UniqueDistributedSampler(len(indices), info.rank, info.world_size),
        collate_fn=collate,
    )
    rows: list[tuple] = []
    with torch.no_grad():
        for batch in loader:
            moved = D.move_to_device(batch, info.device)
            _, logits = base(moved)
            p_agent = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            rows.extend(
                zip(
                    batch["sid"],
                    batch["y"].tolist(),
                    p_agent,
                    batch["category"],
                    batch["group"],
                    strict=True,
                )
            )
    if was_training:
        base.train()

    gathered = D.all_gather_object(rows)
    if not info.is_main:
        return None
    flat = [r for part in gathered for r in part]
    if not flat:
        return None
    return summarize(flat, agg=agg, threshold=threshold, n_boot=n_boot, seed=seed)
