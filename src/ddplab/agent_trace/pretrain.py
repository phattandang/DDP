"""Unlabelled sessions (harvester, public traces) -> a dataset for next-event pretraining (no torch).

Same output format as prepare.build_dataset, so `train` with task.mode pretrain reads it. What
differs is what raw system activity needs before a model should see it:

* Repetition. Machines repeat themselves: in the DARPA traces hundreds of sessions are the same
  ssh login by the same script. Left in, the model spends its capacity on that login. Windows are
  grouped by what happens in them, the set of (process, event) token pairs, and at most
  `max_similar` windows of a group are kept, never two identical ones.
* Size. One desktop session has over a million events. A session keeps at most `max_windows`
  windows, spread evenly over its length.
* Splits. Validation holds out whole groups: a repository, or a program of a public host. The
  THEIA files are recordings of one setup, so a program is one group across all of them. A group
  with more than `max_val_share` of its source's bytes always trains, or validation could take
  most of a source. Validation windows identical to a training window are dropped.

There is no test split: pretraining is judged by what fine-tuning from it gains on the labelled
data. The manifest holds the validation loss of a bigram model per source (each event predicted
from the one before it), which a sequence model has to beat to have learned anything more.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from ddplab.agent_trace.prepare import _write_dataset
from ddplab.agent_trace.schema import LABELS
from ddplab.agent_trace.sessions import find_runs, load_run, windows
from ddplab.agent_trace.tokenization import Vocab, session_streams

MIN_WINDOW = 32  # events; shorter leftovers teach little about sequences
_RE_TC = re.compile(r"^tc_([a-z]+)[^_]*_(.+)$")

Window = tuple[list[str], list[str], list[int]]  # event tokens, process tokens, time gaps


def source_and_group(workload: str) -> tuple[str, str]:
    """tc_theia6r_sshd -> (theia, tc_theia_sshd); harvest_owner__repo -> (harvest, itself)."""
    m = _RE_TC.match(workload)
    if m:
        return m[1], f"tc_{m[1]}_{m[2]}"
    return workload.split("_", 1)[0], workload


def similarity_key(toks: list[str], comms: list[str]) -> str:
    """The same for two windows in which the same processes do the same kinds of things."""
    pairs = sorted({f"{c}\t{t}" for c, t in zip(comms, toks, strict=True)})
    return hashlib.md5("\n".join(pairs).encode()).hexdigest()


def exact_key(toks: list[str], comms: list[str]) -> str:
    return hashlib.md5("\n".join([*toks, "", *comms]).encode()).hexdigest()


class Deduper:
    """Admits a window unless it is identical to one before it or its kind is already full."""

    def __init__(self, max_similar: int, seen: set[str] | None = None) -> None:
        self.max_similar = max_similar
        self.exact: set[str] = set(seen or ())
        self.similar: Counter[str] = Counter()
        self.dropped: Counter[str] = Counter()

    def admit(self, exact: str, similar: str) -> bool:
        if exact in self.exact:
            self.dropped["identical"] += 1
            return False
        if self.similar[similar] >= self.max_similar:
            self.dropped["similar"] += 1
            return False
        self.exact.add(exact)
        self.similar[similar] += 1
        return True


def spread(items: list, n: int) -> list:
    """At most n of items, evenly spaced and in order."""
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def session_windows(
    run_dir: str, mask: str, max_len: int, max_similar: int, max_windows: int
) -> tuple[int, dict[str, int], list[tuple[str, str, Window]]]:
    """(windows before any drop, drops, [(exact key, similarity key, window)]) of one session."""
    toks, comms, dts = session_streams(load_run(run_dir).events, mask)
    spans = [(a, b) for a, b in windows(len(toks), max_len, max_len) if b - a >= MIN_WINDOW]
    dedup = Deduper(max_similar)
    kept = []
    for a, b in spans:
        t, c = toks[a:b], comms[a:b]
        keys = exact_key(t, c), similarity_key(t, c)
        if dedup.admit(*keys):
            kept.append((*keys, (t, c, dts[a:b])))
    out = spread(kept, max_windows)
    return len(spans), {**dedup.dropped, "over_cap": len(kept) - len(out)}, out


def _job(args: tuple) -> tuple[int, dict[str, int], list[tuple[str, str, Window]]]:
    return session_windows(*args)


def holdout_groups(
    sizes: dict[str, int], source_of: dict[str, str], val_frac: float, max_val_share: float,
    seed: int,
) -> set[str]:  # fmt: skip
    """Groups to validate on: val_frac of each source's groups, never a dominant one."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for g in sorted(sizes):
        by_source[source_of[g]].append(g)
    rng = random.Random(seed)
    held: set[str] = set()
    for source in sorted(by_source):
        gs = by_source[source]
        total = sum(sizes[g] for g in gs)
        eligible = [g for g in gs if sizes[g] <= max_val_share * total]
        if len(gs) >= 3 and eligible:
            n = min(len(eligible), max(1, round(val_frac * len(gs))))
            held.update(rng.sample(eligible, n))
    return held


def bigram_loss(
    train: list[list[int]], val: dict[str, list[list[int]]], n_vocab: int, k: float = 1.0
) -> dict[str, dict[str, float]]:
    """Next-event cross entropy (nats) of unigram and bigram models fitted on train, by source.

    The bigram backs off to the unigram with weight k, and the unigram adds one to every count.
    Scored like the model's loss: every event of a window but its first.
    """
    uni: Counter[int] = Counter()
    pairs: Counter[tuple[int, int]] = Counter()
    before: Counter[int] = Counter()
    for seq in train:
        uni.update(seq)
        pairs.update(zip(seq, seq[1:], strict=False))
        before.update(seq[:-1])
    total = sum(uni.values()) + n_vocab
    out = {}
    for source, seqs in sorted(val.items()):
        n, loss_uni, loss_bi = 0, 0.0, 0.0
        for seq in seqs:
            for a, b in zip(seq, seq[1:], strict=False):
                p = (uni[b] + 1) / total
                loss_uni -= math.log(p)
                loss_bi -= math.log((pairs[a, b] + k * p) / (before[a] + k))
                n += 1
        if n:
            out[source] = {"events": n, "unigram": round(loss_uni / n, 4),
                           "bigram": round(loss_bi / n, 4)}  # fmt: skip
    return out


def build_pretrain(
    raw_dirs: list[str],
    out_dir: str,
    mask: str = "none",
    max_len: int = 512,
    min_freq: int = 5,
    max_similar: int = 4,
    max_windows: int = 64,
    val_frac: float = 0.1,
    max_val_share: float = 0.2,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Build the pretraining dataset from several raw directories; return its manifest."""
    runs: list[tuple[str, dict, str, str]] = []  # directory, meta, source, group
    sizes: Counter[str] = Counter()
    source_of: dict[str, str] = {}
    for raw in raw_dirs:
        for run in find_runs(raw):
            with open(os.path.join(run, "meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
            if meta["label"] != "benign" or not meta["workload"].startswith(("tc_", "harvest_")):
                raise ValueError(f"{run}: not a harvest or public session; labelled data and real "
                                 "work must stay out of pretraining")  # fmt: skip
            source, group = source_and_group(meta["workload"])
            source_of[group] = source
            sizes[group] += os.path.getsize(os.path.join(run, "trace.tsv"))
            runs.append((run, meta, source, group))
    if not runs:
        raise ValueError(f"no runs under {raw_dirs}")
    held = holdout_groups(sizes, source_of, val_frac, max_val_share, seed)
    # Training sessions first: their windows decide which validation windows are repeats. Within
    # a split the order is shuffled, so a kind's few places do not all go to one source's first.
    random.Random(seed).shuffle(runs)
    runs.sort(key=lambda r: r[3] in held)

    jobs = [(r[0], mask, max_len, max_similar, max_windows) for r in runs]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            return _assemble(pool.map(_job, jobs, chunksize=4), runs, held, out_dir, mask, max_len,
                             min_freq, max_similar, max_windows, seed, raw_dirs)  # fmt: skip
    return _assemble(map(_job, jobs), runs, held, out_dir, mask, max_len, min_freq, max_similar,
                     max_windows, seed, raw_dirs)  # fmt: skip


def _assemble(results, runs, held, out_dir, mask, max_len, min_freq, max_similar, max_windows,
              seed, raw_dirs) -> dict:  # fmt: skip
    interned: dict[str, str] = {}  # one string object per token: millions of tokens, few distinct
    dedup = {"train": Deduper(max_similar)}
    stats: dict[str, Counter] = defaultdict(Counter)
    kept: list[tuple[str, dict, str, str, Window]] = []
    for (_, meta, source, group), (n_all, drops, wins) in zip(runs, results, strict=True):
        split = "val" if group in held else "train"
        if split not in dedup:
            dedup[split] = Deduper(max_similar, seen=dedup["train"].exact)
        st = stats[source]
        st["sessions"] += 1
        st["windows_raw"] += n_all
        st.update({f"dropped_{k}": v for k, v in drops.items()})
        before = Counter(dedup[split].dropped)
        n_kept = 0
        for exact, similar, (t, c, d) in wins:
            if dedup[split].admit(exact, similar):
                t = [interned.setdefault(x, x) for x in t]
                c = [interned.setdefault(x, x) for x in c]
                kept.append((split, meta, source, group, (t, c, d)))
                n_kept += 1
        st.update({f"dropped_{k}": v for k, v in (dedup[split].dropped - before).items()})
        st[f"windows_{split}"] += n_kept
        st[f"sessions_kept_{split}"] += n_kept > 0

    train = [w for s, _, _, _, w in kept if s == "train"]
    if not train:
        raise ValueError("train split is empty")
    vocab_ev = Vocab.build((w[0] for w in train), min_freq=min_freq)
    vocab_comm = Vocab.build((w[1] for w in train), min_freq=min_freq)

    items: list[dict] = []
    item_split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    pairs: dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for split, meta, source, group, (t, c, d) in kept:
        item_split[split].append(len(items))
        pairs[split].add((meta["run_id"], group))
        items.append({"sid": meta["run_id"], "y": LABELS["benign"], "category": source,
                      "group": group, "ev": vocab_ev.encode(t), "comm": vocab_comm.encode(c),
                      "dt": d})  # fmt: skip
    val_seqs: dict[str, list[list[int]]] = defaultdict(list)
    for i in item_split["val"]:
        val_seqs[items[i]["category"]].append(items[i]["ev"])
    baseline = bigram_loss([items[i]["ev"] for i in item_split["train"]], val_seqs, len(vocab_ev))

    params = [mask, max_len, min_freq, max_similar, max_windows, seed]
    split_list = [[k, sorted(v)] for k, v in pairs.items()]
    version = hashlib.sha256(
        json.dumps([split_list, vocab_ev.itos, vocab_comm.itos, len(items), params]).encode()
    ).hexdigest()[:12]
    manifest = {
        "dataset_version": version,
        "purpose": "pretraining only: unlabelled sessions, never a benign test set",
        "raw_dirs": raw_dirs,
        "n_sessions": len(runs),
        "n_windows": len(items),
        "n_events": sum(len(it["ev"]) for it in items),
        "max_len": max_len,
        "stride": max_len,
        "split_by": "group",
        "mask": mask,
        "min_freq": min_freq,
        "max_similar": max_similar,
        "max_windows": max_windows,
        "seed": seed,
        "vocab_ev": len(vocab_ev),
        "vocab_comm": len(vocab_comm),
        "labels": LABELS,
        "windows_per_split": {k: len(v) for k, v in item_split.items()},
        "groups_per_split": {k: len({g for _, g in v}) for k, v in pairs.items()},
        "sources": {k: dict(sorted(v.items())) for k, v in sorted(stats.items())},
        "val_loss_baselines": baseline,
    }
    _write_dataset(out_dir, items, item_split, vocab_ev, vocab_comm, manifest,
                   {k: sorted(v) for k, v in pairs.items()})  # fmt: skip
    # Small, so that fine-tuning datasets can be encoded without reading the windows.
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_version": version, "mask": mask, "max_len": max_len,
                   "vocab_ev": vocab_ev.itos, "vocab_comm": vocab_comm.itos}, f)  # fmt: skip
    return manifest
