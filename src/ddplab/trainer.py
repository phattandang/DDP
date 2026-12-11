"""A small, task-agnostic DDP trainer.

Design rules (also listed in CLAUDE.md):
* One code path for 1 process and N processes. Per-process batch size is `batch_size`; the
  global batch is batch_size * world_size, so scale lr yourself when you change world size.
* The sampler is re-seeded every epoch with set_epoch, so shuffling differs between epochs but
  is identical across runs with the same seed.
* Checkpoints are written atomically by rank 0 once per epoch and `resume=True` picks them up.
  They hold every rank's RNG state and the AMP scaler, so a resumed run with the same world
  size matches an uninterrupted one exactly, dropout included.
* Metrics logged here are for monitoring. Final evaluation metrics must be computed from
  gathered predictions (see evaluate.py), never by averaging per-rank numbers.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from ddplab import dist as D


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 32  # per process
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"  # "adamw" | "sgd"
    momentum: float = 0.0  # sgd only
    grad_clip: float = 0.0  # 0 disables
    amp: str = "none"  # "none" | "fp16" | "bf16" (T4 GPUs on Kaggle: use fp16)
    num_workers: int = 0
    seed: int = 0
    out_dir: str = "runs/default"
    ckpt_every_epochs: int = 1
    log_every: int = 20
    resume: bool = True
    ddp_find_unused: bool = False


StepFn = Callable[[torch.nn.Module, Any], torch.Tensor]
EpochHook = Callable[[int, torch.nn.Module], dict[str, Any] | None]


def rng_state() -> dict[str, Any]:
    """Every RNG training can draw from: dropout and DataLoader worker seeds use torch's, user
    code may use python's or numpy's. Without these a resumed run diverges from an uninterrupted
    one. Stored as tensors, tuples and numbers so torch.load(weights_only=True) accepts it.
    """
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, keys.cpu().numpy().astype(np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def build_optimizer(params, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_ds: Dataset,
        step_fn: StepFn,
        cfg: TrainConfig,
        info: D.DistInfo,
        collate_fn: Callable | None = None,
        on_epoch_end: EpochHook | None = None,
    ) -> None:
        self.model = model
        self.train_ds = train_ds
        self.step_fn = step_fn
        self.cfg = cfg
        self.info = info
        self.collate_fn = collate_fn
        self.on_epoch_end = on_epoch_end

    # ------------------------------------------------------------------ checkpoints
    def _ckpt_path(self, name: str = "last.pt") -> str:
        return os.path.join(self.cfg.out_dir, name)

    def _save(self, name: str, payload: dict[str, Any]) -> None:
        tmp = self._ckpt_path(name) + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self._ckpt_path(name))

    # ------------------------------------------------------------------ main loop
    def fit(self) -> list[dict[str, Any]]:
        cfg, info = self.cfg, self.info
        os.makedirs(cfg.out_dir, exist_ok=True)

        model = self.model.to(info.device)
        if info.is_distributed:
            model = DDP(
                model,
                device_ids=[info.local_rank] if info.device.type == "cuda" else None,
                find_unused_parameters=cfg.ddp_find_unused,
            )
        base = D.unwrap(model)
        opt = build_optimizer(model.parameters(), cfg)

        use_cuda = info.device.type == "cuda"
        amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.amp)
        amp_on = use_cuda and amp_dtype is not None
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on and cfg.amp == "fp16")

        start_epoch, global_step = 0, 0
        if cfg.resume and os.path.exists(self._ckpt_path()):
            state = torch.load(self._ckpt_path(), map_location=info.device)
            base.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            start_epoch, global_step = state["epoch"], state["global_step"]
            if scaler.is_enabled() and state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            rngs = state.get("rng")
            exact = bool(rngs) and len(rngs) == info.world_size
            if exact:
                set_rng_state(rngs[info.rank])  # last RNG-touching step before the loop
            if info.is_main:
                note = "" if exact else " (RNG state not restored: missing or world size changed)"
                print(f"[trainer] resumed from epoch {start_epoch}{note}", flush=True)

        sampler = DistributedSampler(
            self.train_ds,
            num_replicas=info.world_size,
            rank=info.rank,
            shuffle=True,
            seed=cfg.seed,
            drop_last=True,
        )
        loader = DataLoader(
            self.train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            collate_fn=self.collate_fn,
            drop_last=True,
            pin_memory=use_cuda,
            persistent_workers=cfg.num_workers > 0,
        )
        if len(loader) == 0:
            raise ValueError(
                f"no batches: {len(self.train_ds)} items, world_size {info.world_size}, "
                f"batch_size {cfg.batch_size} (drop_last is on)"
            )

        history: list[dict[str, Any]] = []
        for epoch in range(start_epoch, cfg.epochs):
            sampler.set_epoch(epoch)
            model.train()
            loss_sum = torch.zeros((), device=info.device)
            steps, wait_s, compute_s = 0, 0.0, 0.0
            epoch_start = t_mark = time.perf_counter()

            for batch in loader:
                t_fetched = time.perf_counter()
                wait_s += t_fetched - t_mark
                batch = D.move_to_device(batch, info.device)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=info.device.type, dtype=amp_dtype, enabled=amp_on):
                    loss = self.step_fn(model, batch)
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()

                if use_cuda:
                    torch.cuda.synchronize()  # so compute time below is real, not queued
                t_mark = time.perf_counter()
                compute_s += t_mark - t_fetched

                loss_sum += loss.detach().float()
                steps += 1
                global_step += 1
                if cfg.log_every and steps % cfg.log_every == 0:
                    running = D.reduce_mean(loss_sum / steps).item()
                    if info.is_main:
                        print(
                            f"[epoch {epoch + 1}/{cfg.epochs}] step {steps}/{len(loader)} "
                            f"loss {running:.4f}",
                            flush=True,
                        )

            elapsed = time.perf_counter() - epoch_start
            record: dict[str, Any] = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": D.reduce_mean(loss_sum / max(steps, 1)).item(),
                "samples_per_sec": steps * cfg.batch_size * info.world_size / max(elapsed, 1e-9),
                "data_wait_frac": wait_s / max(wait_s + compute_s, 1e-9),
                "world_size": info.world_size,
                "batch_per_process": cfg.batch_size,
            }
            if self.on_epoch_end is not None:
                record.update(self.on_epoch_end(epoch + 1, model) or {})  # runs on every rank
            history.append(record)

            if info.is_main:
                print(f"[trainer] {json.dumps(record, default=str)}", flush=True)
                with open(os.path.join(cfg.out_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")
            if (epoch + 1) % cfg.ckpt_every_epochs == 0:
                rngs = D.all_gather_object(rng_state())  # collective: every rank must call it
                if info.is_main:
                    self._save(
                        "last.pt",
                        {
                            "model": base.state_dict(),
                            "opt": opt.state_dict(),
                            "scaler": scaler.state_dict(),
                            "rng": rngs,  # indexed by rank
                            "epoch": epoch + 1,
                            "global_step": global_step,
                        },
                    )
            D.barrier()

        if info.is_main:
            self._save("final.pt", {"model": base.state_dict(), "config": asdict(cfg)})
            with open(os.path.join(cfg.out_dir, "train_config.json"), "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, indent=2)
        D.barrier()
        return history
