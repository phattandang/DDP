"""Thin helpers around torch.distributed so the rest of the code stays rank-agnostic.

Everything here behaves the same in a plain `python` process (world size 1) and under
`torchrun --nproc_per_node=N`.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistInfo:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup(
    backend: str | None = None,
    force_cpu: bool = False,
    rank: int | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
) -> DistInfo:
    """Initialise from torchrun env vars (RANK, WORLD_SIZE, LOCAL_RANK) or explicit overrides.

    Uses NCCL when CUDA is available and gloo otherwise, so the same script runs on a CPU-only
    laptop (gloo, for correctness tests) and on Kaggle GPUs (NCCL).
    """
    rank = int(os.environ.get("RANK", 0)) if rank is None else rank
    world_size = int(os.environ.get("WORLD_SIZE", 1)) if world_size is None else world_size
    local_rank = int(os.environ.get("LOCAL_RANK", 0)) if local_rank is None else local_rank

    use_cuda = torch.cuda.is_available() and not force_cpu
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=backend or ("nccl" if use_cuda else "gloo"),
            rank=rank,
            world_size=world_size,
        )
    return DistInfo(rank=rank, world_size=world_size, local_rank=local_rank, device=device)


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def all_gather_object(obj: Any) -> list[Any]:
    """Gather a picklable object from every rank. Returns [obj] when not distributed."""
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def reduce_mean(x: torch.Tensor) -> torch.Tensor:
    """Average a tensor across ranks (use for logging only, never for final metrics)."""
    if not (dist.is_available() and dist.is_initialized()):
        return x
    y = x.detach().clone()
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    return y / dist.get_world_size()


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module of a DistributedDataParallel wrapper."""
    return model.module if hasattr(model, "module") else model


def move_to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in dicts, lists and tuples; leave everything else alone."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(v, device) for v in batch)
    return batch
