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
import random
from collections import Counter
from collections.abc import Sequence

from ddplab.agent_trace.schema import LABELS, Session
from ddplab.agent_trace.sessions import find_runs, load_run, windows
from ddplab.agent_trace.splits import check_no_leakage, fold_split, group_kfold, group_split
from ddplab.agent_trace.tokenization import Vocab, session_streams

MIN_EVENTS = 5


def load_sessions(raw_dir: str | Sequence[str]) -> list[Session]:
    """Every run under raw_dir (one collection or several) with enough events to be a session, in
    a stable order. Reports identify a session by its id, so one id may not appear twice."""
    sessions: list[Session] = []
    for d in [raw_dir] if isinstance(raw_dir, str) else raw_dir:
        before = len(sessions)
        for run in find_runs(d):
            s = load_run(run)
            if len(s.events) < MIN_EVENTS:
                print(f"[prepare] skipping {s.session_id}: only {len(s.events)} events")
                continue
            sessions.append(s)
        if len(sessions) == before:
            raise ValueError(f"no usable runs under {d}")
    twice = [i for i, n in Counter(s.session_id for s in sessions).items() if n > 1]
    if twice:
        raise ValueError(f"session ids in more than one run: {twice[:5]}")
    return sessions


def split_keys(sessions: list[Session], split_by: str) -> tuple[list[str], list[str] | None]:
    """Group of every session, and the strata to balance splits by."""
    key = {"workload": lambda s: s.workload, "host": lambda s: s.host,
           "session": lambda s: s.session_id}[split_by]  # fmt: skip
    # a host spans many categories, so category is only a group property for the other keys
    strata = None if split_by == "host" else [s.category for s in sessions]
    return [key(s) for s in sessions], strata


def permuted_labels(groups: list[str], labels: list[int], seed: int) -> list[int]:
    """Shuffle labels between groups (every session of a group keeps one label).

    A control: a model trained on these should score at chance. If it does better, something
    other than the label's meaning (the split, windows of one session in two splits) leaks.
    """
    group_label: dict[str, int] = {}
    for g, y in zip(groups, labels, strict=True):
        group_label.setdefault(g, y)
    names = sorted(group_label)
    shuffled = [group_label[g] for g in names]
    random.Random(seed).shuffle(shuffled)
    new = dict(zip(names, shuffled, strict=True))
    return [new[g] for g in groups]


def build_dataset(
    raw_dir: str | Sequence[str],
    out_dir: str,
    max_len: int = 512,
    stride: int = 256,
    min_freq: int = 2,
    split_by: str = "workload",  # "workload" | "host" | "session" (session leaks: smoke tests only)
    seed: int = 0,
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    mask: str = "none",
    n_folds: int = 0,
    fold: int = 0,
    permute_seed: int | None = None,
    vocab_from: str | None = None,
    group_map: dict[str, str] | None = None,
) -> dict:
    """Build one dataset. With n_folds > 0, the split is fold `fold` of a group k-fold (test on
    it, validate on the next fold, train on the rest) instead of a single group_split. The split
    depends only on the sessions, split_by and seed, never on the mask, so datasets that differ
    only in mask hold the same sessions in the same splits and can be compared pairwise.

    vocab_from is a pretraining dataset (pretrain.build_pretrain): the vocabulary starts with its
    tokens under the same ids, as fine-tuning from a model pretrained on it (task.init_from)
    requires, followed by the tokens only this dataset's train split has.

    group_map renames workloads by prefix, as in build_heldout. With several agents in raw_dir it
    is what keeps a task out of training: "agent_codex_" and "agent_claude_" both renamed to
    "agent_" make the two agents' runs of one task one group, which lands in one split.
    """
    given = load_vocab(vocab_from, mask, max_len) if vocab_from else None
    sessions = load_sessions(raw_dir)
    groups, strata = split_keys(sessions, split_by)
    groups = [map_group(g, group_map) for g in groups]
    labels = [s.y for s in sessions]
    if n_folds:
        fold_ids = group_kfold(groups, labels, n_folds=n_folds, seed=seed, strata=strata)
        split = fold_split(fold_ids, fold, n_folds)
    else:
        split = group_split(groups, labels, fracs=fracs, seed=seed, strata=strata)
    check_no_leakage(split, groups)
    if split_by == "session":
        print("[prepare] WARNING: splitting by session leaks workloads across splits")
    if not split["train"]:
        raise ValueError("train split is empty; collect more workloads or use another split_by")
    if permute_seed is not None:
        labels = permuted_labels(groups, labels, permute_seed)
        print("[prepare] WARNING: labels shuffled between workloads (control run)")

    streams = [session_streams(s.events, mask) for s in sessions]
    train_set = set(split["train"])
    vocab_ev = Vocab.build((streams[i][0] for i in train_set), min_freq=min_freq)
    vocab_comm = Vocab.build((streams[i][1] for i in train_set), min_freq=min_freq)
    if given:
        vocab_ev, vocab_comm = given[0].extended(vocab_ev), given[1].extended(vocab_comm)

    unk: dict[str, Counter] = {}
    items: list[dict] = []
    item_split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    session_split = {i: name for name, idxs in split.items() for i in idxs}
    for i, s in enumerate(sessions):
        toks, comms, dts = streams[i]
        ev_ids, comm_ids = vocab_ev.encode(toks), vocab_comm.encode(comms)
        _count_unk(unk, s.category, ev_ids, comm_ids)
        for a, b in windows(len(ev_ids), max_len, stride):
            item_split[session_split[i]].append(len(items))
            items.append(
                {
                    "sid": s.session_id,
                    "y": labels[i],
                    "category": s.category,
                    "group": groups[i],
                    "ev": ev_ids[a:b],
                    "comm": comm_ids[a:b],
                    "dt": dts[a:b],
                }
            )

    assignment = sorted((sessions[i].session_id, name) for name, idxs in split.items() for i in idxs)
    version = hashlib.sha256(  # includes the split: same sessions, different split = new version
        json.dumps(
            [assignment, vocab_ev.itos, vocab_comm.itos, max_len, stride, mask, permute_seed]
        ).encode()
    ).hexdigest()[:12]
    manifest = {
        "dataset_version": version,
        "n_sessions": len(sessions),
        "n_windows": len(items),
        "max_len": max_len,
        "stride": stride,
        "split_by": split_by,
        "group_map": group_map or {},
        "mask": mask,
        "n_folds": n_folds,
        "fold": fold if n_folds else None,
        "permute_seed": permute_seed,
        "seed": seed,
        "vocab_ev": len(vocab_ev),
        "vocab_comm": len(vocab_comm),
        "vocab_from": vocab_from,
        "vocab_pretrained": [len(v) for v in given] if given else None,
        "unk_rate": _unk_rate(unk),
        "labels": LABELS,
        "sessions_per_split": {k: len(v) for k, v in split.items()},
        "windows_per_split": {k: len(v) for k, v in item_split.items()},
        "positives_per_split": {k: sum(labels[i] for i in v) for k, v in split.items()},
        "categories_per_split": {
            k: dict(sorted(Counter(sessions[i].category for i in v).items()))
            for k, v in split.items()
        },
    }

    pairs = {
        name: sorted({(sessions[i].session_id, groups[i]) for i in idxs})
        for name, idxs in split.items()
    }
    _write_dataset(out_dir, items, item_split, vocab_ev, vocab_comm, manifest, pairs)
    return manifest


def load_vocab(processed_dir: str, mask: str, max_len: int) -> tuple[Vocab, Vocab]:
    """(event, process) vocabularies of a pretraining dataset, checked to fit this one."""
    with open(os.path.join(processed_dir, "vocab.json"), encoding="utf-8") as f:
        v = json.load(f)
    if (v["mask"], v["max_len"]) != (mask, max_len):
        raise ValueError(f"{processed_dir} has mask {v['mask']!r} and max_len {v['max_len']}, "
                         f"this dataset {mask!r} and {max_len}: they must match")  # fmt: skip
    return Vocab(v["vocab_ev"]), Vocab(v["vocab_comm"])


def _count_unk(unk: dict[str, Counter], category: str, ev_ids: list[int], comm_ids: list[int]):
    c = unk.setdefault(category, Counter())
    c["n"] += len(ev_ids)
    c["ev"] += ev_ids.count(Vocab.UNK)
    c["comm"] += comm_ids.count(Vocab.UNK)


def _unk_rate(unk: dict[str, Counter]) -> dict[str, dict[str, float]]:
    """Share of out-of-vocabulary tokens by category: a rate that differs by label is a shortcut."""
    return {
        cat: {k: round(c[k] / max(c["n"], 1), 4) for k in ("ev", "comm")}
        for cat, c in sorted(unk.items())
    }


def map_group(group: str, group_map: dict[str, str] | None) -> str:
    """Rename a group by the first prefix of group_map it starts with (old prefix -> new)."""
    for old, new in (group_map or {}).items():
        if group.startswith(old):
            return new + group[len(old) :]
    return group


def build_heldout(
    raw_dir: str, out_dir: str, source_dir: str, group_map: dict[str, str] | None = None
) -> dict:
    """Encode new runs for the model trained on source_dir's dataset: its vocabulary, mask,
    window length and stride; nothing is rebuilt from the new runs.

    Only sessions whose workload the source held out (its test split) are kept, all as test.
    group_map renames workloads by prefix first, so that a new agent's task counts as held out
    where the same task of the trained agent was ("agent_codex_" -> "agent_claude_"). Every kept
    session is then scored by a model that trained on neither its workload nor its task, as in
    the cross-validation, and the reports of one model's folds pool into a single report with
    every new session once. A workload the source never saw cannot be placed: an error.
    """
    src = load_processed(source_dir)
    sm = src["manifest"]
    if sm.get("permute_seed") is not None:
        raise ValueError("the source was trained on shuffled labels (a control): nothing to test")
    with open(os.path.join(source_dir, "splits.json"), encoding="utf-8") as f:
        src_pairs = json.load(f)
    held_out = {g for _, g in src_pairs["test"]}
    known = {g for pairs in src_pairs.values() for _, g in pairs}

    sessions = load_sessions(raw_dir)
    groups, _ = split_keys(sessions, sm["split_by"])
    mapped = [map_group(g, group_map) for g in groups]
    unknown = sorted(set(mapped) - known)
    if unknown:
        raise ValueError(f"workloads the source dataset never saw: {unknown}")
    keep = [i for i, g in enumerate(mapped) if g in held_out]

    vocab_ev, vocab_comm = Vocab(src["vocab_ev"]), Vocab(src["vocab_comm"])
    items: list[dict] = []
    unk: dict[str, Counter] = {}
    for i in keep:
        s = sessions[i]
        toks, comms, dts = session_streams(s.events, sm["mask"])
        ev_ids, comm_ids = vocab_ev.encode(toks), vocab_comm.encode(comms)
        _count_unk(unk, s.category, ev_ids, comm_ids)
        for a, b in windows(len(ev_ids), sm["max_len"], sm["stride"]):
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
    item_split = {"train": [], "val": [], "test": list(range(len(items)))}
    kept = sorted((sessions[i].session_id, groups[i]) for i in keep)
    version = hashlib.sha256(
        json.dumps([kept, sm["dataset_version"], group_map or {}]).encode()
    ).hexdigest()[:12]
    manifest = {
        "dataset_version": version,
        "source_dir": source_dir,
        "source_version": sm["dataset_version"],
        "group_map": group_map or {},
        "n_sessions": len(keep),
        "n_skipped_trained_on": len(sessions) - len(keep),
        "n_windows": len(items),
        "max_len": sm["max_len"],
        "stride": sm["stride"],
        "split_by": sm["split_by"],
        "mask": sm["mask"],
        "seed": sm["seed"],
        "vocab_ev": len(vocab_ev),
        "vocab_comm": len(vocab_comm),
        "unk_rate": _unk_rate(unk),
        "labels": LABELS,
        "sessions_per_split": {"train": 0, "val": 0, "test": len(keep)},
        "windows_per_split": {k: len(v) for k, v in item_split.items()},
        "positives_per_split": {"train": 0, "val": 0, "test": sum(sessions[i].y for i in keep)},
        "categories_per_split": {
            "test": dict(sorted(Counter(sessions[i].category for i in keep).items()))
        },
    }
    pairs = {"train": [], "val": [], "test": kept}
    _write_dataset(out_dir, items, item_split, vocab_ev, vocab_comm, manifest, pairs)
    return manifest


def _write_dataset(
    out_dir: str,
    items: list[dict],
    item_split: dict[str, list[int]],
    vocab_ev: Vocab,
    vocab_comm: Vocab,
    manifest: dict,
    pairs: dict[str, list],
) -> None:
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
        json.dump(pairs, f, indent=2)


def load_processed(processed_dir: str) -> dict:
    with gzip.open(os.path.join(processed_dir, "dataset.json.gz"), "rt", encoding="utf-8") as f:
        return json.load(f)
