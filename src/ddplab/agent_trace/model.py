"""A small causal transformer over kernel-event sequences with two heads.

* lm_head: predict the next event token (self-supervised, needs no labels; this is the
  "world model" direction: learn how a machine's activity unfolds).
* cls_head: classify the whole window as agent or not (needs labels).

Both heads are always in the compute graph, so DDP never sees unused parameters. A head that is
switched off in a given mode simply gets weight 0.0 in the loss.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddplab.agent_trace.tokenization import N_DT_BUCKETS


class TraceModel(nn.Module):
    def __init__(
        self,
        n_ev: int,
        n_comm: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        max_len: int = 512,
        n_classes: int = 2,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.ev = nn.Embedding(n_ev, d_model, padding_idx=0)
        self.comm = nn.Embedding(n_comm, d_model, padding_idx=0)
        self.dt = nn.Embedding(N_DT_BUCKETS, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, n_ev)
        self.cls_head = nn.Linear(d_model, n_classes)

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        ev, mask = batch["ev"], batch["mask"]
        t = ev.size(1)
        pos = torch.arange(t, device=ev.device)
        x = self.ev(ev) + self.comm(batch["comm"]) + self.dt(batch["dt"]) + self.pos(pos)[None]
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=ev.device), diagonal=1)
        h = self.norm(self.encoder(x, mask=causal, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.lm_head(h), self.cls_head(pooled)


VOCAB_WEIGHTS = ("ev.weight", "comm.weight", "lm_head.weight", "lm_head.bias")


def load_pretrained(model: TraceModel, state: dict[str, torch.Tensor]) -> None:
    """Load weights pretrained on a vocabulary that this model's vocabulary starts with.

    Rows of tokens the pretrained model never had keep their fresh initial values. Anything else
    that does not fit (another d_model, a smaller vocabulary) is an error, not a partial load.
    """
    own = model.state_dict()
    merged = dict(state)
    for name in VOCAB_WEIGHTS:
        old, new = state[name], own[name].clone()
        if old.shape[0] < new.shape[0] and old.shape[1:] == new.shape[1:]:
            new[: old.shape[0]] = old
            merged[name] = new
    model.load_state_dict(merged)


def lm_loss(lm_logits: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
    """Next-event cross entropy, ignoring padding."""
    ev, mask = batch["ev"], batch["mask"]
    target = ev[:, 1:].masked_fill(~mask[:, 1:], -100)
    return F.cross_entropy(
        lm_logits[:, :-1].reshape(-1, lm_logits.size(-1)), target.reshape(-1), ignore_index=-100
    )


def make_step_fn(mode: str = "classify", lm_weight: float = 0.1, class_weights=None):
    """Return step(model, batch) -> loss for the Trainer.

    mode "pretrain": next-event loss only (cls head gets weight 0).
    mode "classify": classification loss plus lm_weight * next-event loss.
    """
    if mode not in ("pretrain", "classify"):
        raise ValueError(f"unknown mode {mode!r}")

    def step(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        lm_logits, cls_logits = model(batch)
        weight = None if class_weights is None else class_weights.to(cls_logits.device)
        cls = F.cross_entropy(cls_logits, batch["y"], weight=weight)
        lm = lm_loss(lm_logits, batch)
        if mode == "pretrain":
            return lm + 0.0 * cls
        return cls + lm_weight * lm

    return step
