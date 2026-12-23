"""Train and evaluate entry points (called by the CLI, under torchrun or plain python)."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from torch.utils.data import Subset

from ddplab import dist as D
from ddplab.agent_trace.dataset import SessionDataset, collate
from ddplab.agent_trace.evaluate import evaluate_classifier, next_event_loss
from ddplab.agent_trace.model import TraceModel, load_pretrained, make_step_fn
from ddplab.agent_trace.prepare import load_processed
from ddplab.config import config_hash
from ddplab.trainer import TrainConfig, Trainer


def build_model(cfg: dict[str, Any], data: dict[str, Any]) -> TraceModel:
    return TraceModel(
        n_ev=len(data["vocab_ev"]),
        n_comm=len(data["vocab_comm"]),
        max_len=data["manifest"]["max_len"],
        **cfg.get("model", {}),
    )


def train(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    info = D.setup()
    tcfg = TrainConfig(**cfg.get("train", {}))
    D.seed_everything(tcfg.seed)

    data = load_processed(cfg["data"]["processed_dir"])
    items, splits = data["items"], data["splits"]
    if not splits["train"]:
        raise ValueError("train split is empty")

    task = cfg.get("task", {})
    mode = task.get("mode", "classify")
    model = build_model(cfg, data)
    if task.get("init_from"):
        load_pretrained(model, torch.load(task["init_from"], map_location="cpu")["model"])

    class_weights = None
    if mode == "classify" and task.get("balance_classes", True):
        ys = [items[i]["y"] for i in splits["train"]]
        n1, n0 = sum(ys), len(ys) - sum(ys)
        if n1 and n0:
            class_weights = torch.tensor([len(ys) / (2 * n0), len(ys) / (2 * n1)])

    eval_bs = cfg.get("eval", {}).get("batch_size", 64)
    agg = cfg.get("eval", {}).get("agg", "mean")

    def on_epoch_end(epoch: int, model: torch.nn.Module) -> dict[str, Any] | None:
        if not splits["val"]:
            return None
        if mode == "pretrain":
            loss = next_event_loss(model, items, splits["val"], info, eval_bs)
            return None if loss is None else {f"val_loss_{k}": v for k, v in loss.items()}
        rep = evaluate_classifier(model, items, splits["val"], info, eval_bs, agg, n_boot=0)
        if rep is None:
            return None
        m = rep["at_threshold"]
        return {"val_recall": m["recall"], "val_fpr": m["fpr"], "val_pr_auc": rep["pr_auc"]}

    trainer = Trainer(
        model,
        Subset(SessionDataset(items), splits["train"]),
        make_step_fn(mode, task.get("lm_weight", 0.1), class_weights),
        tcfg,
        info,
        collate_fn=collate,
        on_epoch_end=on_epoch_end,
    )
    history = trainer.fit()

    if info.is_main:
        run_info = {
            "config_hash": config_hash(cfg),
            "dataset_version": data["manifest"]["dataset_version"],
            "world_size": info.world_size,
            "seed": tcfg.seed,
            "torch": torch.__version__,
            "device": str(info.device),
            "config": cfg,
        }
        with open(os.path.join(tcfg.out_dir, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2, default=str)
    D.cleanup()
    return history


def evaluate(cfg: dict[str, Any], ckpt: str, split: str = "test") -> dict[str, Any] | None:
    """Final evaluation on a split. Touch the test split sparingly: it is for the last check."""
    info = D.setup()
    data = load_processed(cfg["data"]["processed_dir"])
    model = build_model(cfg, data)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(info.device)

    ev = cfg.get("eval", {})
    rep = evaluate_classifier(
        model,
        data["items"],
        data["splits"][split],
        info,
        batch_size=ev.get("batch_size", 64),
        agg=ev.get("agg", "mean"),
        threshold=ev.get("threshold", 0.5),
        n_boot=ev.get("n_boot", 1000),
    )
    if rep is not None:
        out_dir = cfg.get("train", {}).get("out_dir", "runs/default")
        os.makedirs(out_dir, exist_ok=True)
        rep["dataset_version"] = data["manifest"]["dataset_version"]
        rep["config_hash"] = config_hash(cfg)
        with open(os.path.join(out_dir, f"eval_{split}.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print(json.dumps(rep, indent=2))
    D.cleanup()
    return rep
