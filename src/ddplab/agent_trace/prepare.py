"""Raw runs -> processed dataset (vocab, encoded windows, leakage-safe splits). No torch.

Output directory:
  dataset.json.gz  encoded windows (one item per window; several windows can share a session)
  manifest.json    counts, split sizes, dataset_version hash, vocab sizes
  splits.json      which sessions and groups went to which split, for audit
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections import Counter

from ddplab.agent_trace.schema import LABELS, Session
from ddplab.agent_trace.sessions import find_runs, load_run, windows
from ddplab.agent_trace.splits import check_no_leakage, group_split
from ddplab.agent_trace.tokenization import Vocab, session_streams

MIN_EVENTS = 5


def build_dataset(
    raw_dir: str,
    out_dir: str,
    max_len: int = 512,
    stride: int = 256,
    min_freq: int = 2,
    split_by: str = "workload",  # "workload" | "host" | "session" (session leaks: smoke tests only)
    seed: int = 0,
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict:
    sessions: list[Session] = []
    for run in find_runs(raw_dir):
        s = load_run(run)
        if len(s.events) < MIN_EVENTS:
            print(f"[prepare] skipping {s.session_id}: only {len(s.events)} events")
            continue
        sessions.append(s)
    if not sessions:
        raise ValueError(f"no usable runs under {raw_dir}")

    key = {"workload": lambda s: s.workload, "host": lambda s: s.host,
           "session": lambda s: s.session_id}[split_by]  # fmt: skip
    groups = [key(s) for s in sessions]
    labels = [s.y for s in sessions]
    # a host spans many categories, so category is only a group property for the other keys
    strata = None if split_by == "host" else [s.category for s in sessions]
    split = group_split(groups, labels, fracs=fracs, seed=seed, strata=strata)
    check_no_leakage(split, groups)
    if split_by == "session":
        print("[prepare] WARNING: splitting by session leaks workloads across splits")
    if not split["train"]:
        raise ValueError("train split is empty; collect more workloads or use another split_by")

    streams = [session_streams(s.events) for s in sessions]
    train_set = set(split["train"])
    vocab_ev = Vocab.build((streams[i][0] for i in train_set), min_freq=min_freq)
    vocab_comm = Vocab.build((streams[i][1] for i in train_set), min_freq=min_freq)

    items: list[dict] = []
    item_split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    session_split = {i: name for name, idxs in split.items() for i in idxs}
    for i, s in enumerate(sessions):
        toks, comms, dts = streams[i]
        ev_ids, comm_ids = vocab_ev.encode(toks), vocab_comm.encode(comms)
        for a, b in windows(len(ev_ids), max_len, stride):
            item_split[session_split[i]].append(len(items))
            items.append(
                {
                    "sid": s.session_id,
                    "y": s.y,
                    "category": s.category,
                    "group": groups[i],
                    "ev": ev_ids[a:b],
                    "comm": comm_ids[a:b],
                    "dt": dts[a:b],
                }
            )

    assignment = sorted((sessions[i].session_id, name) for name, idxs in split.items() for i in idxs)
    version = hashlib.sha256(  # includes the split: same sessions, different split = new version
        json.dumps([assignment, vocab_ev.itos, vocab_comm.itos, max_len, stride]).encode()
    ).hexdigest()[:12]
    manifest = {
        "dataset_version": version,
        "n_sessions": len(sessions),
        "n_windows": len(items),
        "max_len": max_len,
        "stride": stride,
        "split_by": split_by,
        "seed": seed,
        "vocab_ev": len(vocab_ev),
        "vocab_comm": len(vocab_comm),
        "labels": LABELS,
        "sessions_per_split": {k: len(v) for k, v in split.items()},
        "windows_per_split": {k: len(v) for k, v in item_split.items()},
        "positives_per_split": {k: sum(sessions[i].y for i in v) for k, v in split.items()},
        "categories_per_split": {
            k: dict(sorted(Counter(sessions[i].category for i in v).items()))
            for k, v in split.items()
        },
    }

    os.makedirs(out_dir, exist_ok=True)
    with gzip.open(os.path.join(out_dir, "dataset.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(
            {
                "items": items,
                "splits": item_split,
                "vocab_ev": vocab_ev.itos,
                "vocab_comm": vocab_comm.itos,
                "manifest": manifest,
            },
            f,
        )
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                name: sorted({(sessions[i].session_id, groups[i]) for i in idxs})
                for name, idxs in split.items()
            },
            f,
            indent=2,
        )
    return manifest


def load_processed(processed_dir: str) -> dict:
    with gzip.open(os.path.join(processed_dir, "dataset.json.gz"), "rt", encoding="utf-8") as f:
        return json.load(f)
