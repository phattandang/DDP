"""Turn gathered (session id, label, score, category, group) rows into an evaluation report.

Torch-free so it can be tested anywhere. Reports include what a number-trusting reader needs:
confidence intervals clustered by group, per-category slices (hard negatives!), recall at fixed
false positive rates, and precision re-computed at realistic prevalence.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from ddplab import metrics as M


def aggregate_sessions(rows: list[tuple], agg: str = "mean") -> list[dict[str, Any]]:
    """Collapse window-level rows to one row per session (windows overlap, sessions are the unit)."""
    by_sid: dict[str, list[tuple]] = defaultdict(list)
    for r in rows:
        by_sid[r[0]].append(r)
    out = []
    for sid, rs in by_sid.items():
        scores = [r[2] for r in rs]
        score = max(scores) if agg == "max" else float(np.mean(scores))
        out.append({"sid": sid, "y": rs[0][1], "score": score, "category": rs[0][3], "group": rs[0][4]})
    return out


def _clean(obj: Any) -> Any:
    """NaN/inf are not valid JSON; turn them into None."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def summarize(
    rows: list[tuple],
    agg: str = "mean",
    threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    sess = aggregate_sessions(rows, agg)
    y = np.array([s["y"] for s in sess])
    score = np.array([s["score"] for s in sess])
    groups = np.array([s["group"] for s in sess])
    cats = np.array([s["category"] for s in sess])
    pred = score >= threshold

    m = M.binary_metrics(y, pred)
    out: dict[str, Any] = {
        "n_sessions": int(len(y)),
        "n_positive": int(y.sum()),
        "test_prevalence": float(y.mean()) if len(y) else None,
        "agg": agg,
        "threshold": threshold,
        "at_threshold": m,
        "pr_auc": M.average_precision(y, score),
        "recall_at_fpr": {},
        "precision_at_prevalence": {},
        "slices": {},
    }
    for max_fpr in (0.01, 0.001):
        r, thr = M.recall_at_fpr(y, score, max_fpr)
        out["recall_at_fpr"][str(max_fpr)] = {"recall": r, "threshold": thr}
    for prev in (0.1, 0.01, 0.001):
        out["precision_at_prevalence"][str(prev)] = M.precision_at_prevalence(
            m["recall"], m["fpr"], prev
        )

    if n_boot > 0 and len(y) > 1:
        out["recall_ci"] = M.bootstrap_ci(
            lambda t, p: M.binary_metrics(t, p)["recall"], y, pred, n_boot=n_boot, seed=seed, groups=groups
        )
        out["fpr_ci"] = M.bootstrap_ci(
            lambda t, p: M.binary_metrics(t, p)["fpr"], y, pred, n_boot=n_boot, seed=seed, groups=groups
        )

    for cat in sorted(set(cats.tolist())):
        idx = cats == cat
        k, n = int(pred[idx].sum()), int(idx.sum())
        lo, hi = M.wilson_interval(k, n)
        is_agent = bool(y[idx].all())
        out["slices"][cat] = {
            "n": n,
            "positive_class": is_agent,
            "metric": "recall" if is_agent else "false_positive_rate",
            "value": k / n if n else float("nan"),
            "wilson_95": [lo, hi],
        }
    return _clean(out)
