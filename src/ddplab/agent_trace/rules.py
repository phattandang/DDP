"""One-feature rules: the simple baselines a sequence model has to beat (no torch).

Each rule puts a threshold on one session feature. It is fitted on the train folds of the same
group k-fold the model datasets use (same sessions, groups, strata and seed) and scored on the
test fold, so its out-of-fold predictions pair up with the model's. A model that does no better
than a rule like "the session lasted over 10 seconds" has learned nothing a one-liner does not
already know.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ddplab.agent_trace.network import connect_detail, host_class
from ddplab.agent_trace.prepare import load_sessions, map_group, split_keys
from ddplab.agent_trace.report import summarize
from ddplab.agent_trace.schema import Session
from ddplab.agent_trace.splits import fold_split, group_kfold


def _duration(s: Session) -> float:
    return (s.events[-1].ts - s.events[0].ts) / 1e9 if s.events else 0.0


def _processes(s: Session) -> float:
    return float(len({e.pid for e in s.events}))


def _events(s: Session) -> float:
    return float(len(s.events))


def _llm(s: Session) -> float:
    """1 if the session looks up or connects to an LLM vendor host (network.py's llm class)."""
    for e in s.events:
        if e.kind == "dns" and host_class(e.a1) == "llm":
            return 1.0
        if e.kind == "connect" and connect_detail(e.a1, e.a2).endswith(":llm"):
            return 1.0
    return 0.0


FEATURES: dict[str, Callable[[Session], float]] = {
    "duration": _duration,
    "processes": _processes,
    "events": _events,
    "llm": _llm,
}


def fit_rule(x: Sequence[float], y: Sequence[int]) -> tuple[float, int]:
    """Threshold t and direction d with the best balanced accuracy on (x, y).

    d = +1 predicts agent when x >= t, d = -1 when x <= t. Balanced accuracy, because agents
    are a sixth of the sessions and plain accuracy would favour "never an agent".
    """
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("fitting a rule needs both classes")
    best = (-1.0, 0.0, 1)
    for t in sorted(set(x)):
        for d in (1, -1):
            tp = tn = 0
            for xi, yi in zip(x, y, strict=True):
                hit = xi >= t if d == 1 else xi <= t
                tp += hit and yi == 1
                tn += (not hit) and yi == 0
            bal = 0.5 * (tp / pos + tn / neg)
            if bal > best[0]:
                best = (bal, t, d)
    return best[1], best[2]


def apply_rule(x: float, t: float, d: int) -> int:
    return int(x >= t if d == 1 else x <= t)


def rule_reports(
    raw_dir: str | Sequence[str],
    n_folds: int = 5,
    seed: int = 0,
    n_boot: int = 1000,
    test_raw: str | None = None,
    group_map: dict[str, str] | None = None,
    train_map: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Out-of-fold report of every rule, with the threshold each fold chose.

    With test_raw, each fold's rule scores the new runs whose workload (renamed by group_map,
    as in prepare.build_heldout) that fold held out, instead of raw_dir's own test fold. The
    reports then pair up with the model's held-out reports session by session. raw_dir may be
    several collections, as in prepare.build_dataset; train_map then renames their workloads, as
    group_map does there.
    """
    sessions = load_sessions(raw_dir)
    groups, strata = split_keys(sessions, "workload")
    groups = [map_group(g, train_map) for g in groups]
    labels = [s.y for s in sessions]
    fold_ids = group_kfold(groups, labels, n_folds=n_folds, seed=seed, strata=strata)
    tests, test_groups, test_folds = sessions, groups, fold_ids
    if test_raw is not None:
        fold_of = dict(zip(groups, fold_ids, strict=True))
        tests = load_sessions(test_raw)
        test_groups, _ = split_keys(tests, "workload")
        mapped = [map_group(g, group_map) for g in test_groups]
        unknown = sorted(set(mapped) - set(fold_of))
        if unknown:
            raise ValueError(f"workloads {raw_dir} never saw: {unknown}")
        test_folds = [fold_of[g] for g in mapped]
    out: dict[str, dict[str, Any]] = {}
    for name, feature in FEATURES.items():
        x = [feature(s) for s in sessions]
        x_test = x if test_raw is None else [feature(s) for s in tests]
        rows: list[tuple] = []
        fitted = []
        for k in range(n_folds):
            split = fold_split(fold_ids, k, n_folds)
            t, d = fit_rule([x[i] for i in split["train"]], [labels[i] for i in split["train"]])
            fitted.append({"fold": k, "threshold": t, "direction": d})
            for i, s in enumerate(tests):
                if test_folds[i] == k:
                    score = float(apply_rule(x_test[i], t, d))
                    rows.append((s.session_id, s.y, score, s.category, test_groups[i]))
        rep = summarize(rows, threshold=0.5, n_boot=n_boot, seed=seed)
        rep["rule"] = {"feature": name, "folds": fitted}
        rep["note"] = "scores are 0/1 rule outputs, so pr_auc is not a ranking metric here"
        out[name] = rep
    return out
