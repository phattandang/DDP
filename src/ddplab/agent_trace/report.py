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
    # sorted, so a report (bootstrap CIs included) does not depend on the order in which ranks
    # gathered their rows, i.e. on the number of processes
    return sorted(out, key=lambda s: s["sid"])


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
    out["sessions"] = sess  # per-session scores, for pooling folds and paired comparisons
    return _clean(out)


def pool_reports(reports: list[dict[str, Any]], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """One report from the test reports of every fold of a group k-fold (out-of-fold scores).

    Each session must be tested in exactly one fold. CIs are clustered by group over all folds.
    """
    thresholds = {r["threshold"] for r in reports}
    if len(thresholds) != 1:
        raise ValueError(f"reports use different thresholds: {sorted(thresholds)}")
    rows, seen = [], set()
    for r in reports:
        for s in r["sessions"]:
            if s["sid"] in seen:
                raise ValueError(f"session {s['sid']} is in more than one report")
            seen.add(s["sid"])
            rows.append((s["sid"], s["y"], s["score"], s["category"], s["group"]))
    out = summarize(rows, agg="mean", threshold=thresholds.pop(), n_boot=n_boot, seed=seed)
    out["n_reports"] = len(reports)
    out["versions"] = sorted({r.get("dataset_version", "?") for r in reports})
    return out


def compare_reports(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Paired test of two reports on the same sessions: overall and per category."""
    a = {s["sid"]: s for s in old["sessions"]}
    b = {s["sid"]: s for s in new["sessions"]}
    if set(a) != set(b):
        raise ValueError("the reports cover different sessions; compare models on the same split")
    sids = sorted(a)
    if any(a[s]["y"] != b[s]["y"] for s in sids):
        raise ValueError("the reports disagree on labels")
    y = np.array([a[s]["y"] for s in sids])
    p_old = np.array([a[s]["score"] >= old["threshold"] for s in sids])
    p_new = np.array([b[s]["score"] >= new["threshold"] for s in sids])
    cats = np.array([a[s]["category"] for s in sids])
    out: dict[str, Any] = {"overall": M.paired_comparison(y, p_old, p_new), "slices": {}}
    for cat in sorted(set(cats.tolist())):
        idx = cats == cat
        out["slices"][cat] = M.paired_comparison(y[idx], p_old[idx], p_new[idx])
    return _clean(out)


def _sign_flip_p(effects: np.ndarray, rng: np.random.Generator, n_draws: int = 20000) -> float:
    """Two-sided p-value of sum(effects) if each group's effect were equally likely to have the
    opposite sign. Exact up to 14 groups."""
    k = len(effects)
    if k <= 14:
        signs = 1 - 2 * ((np.arange(2**k)[:, None] >> np.arange(k)) & 1)
        extra = 0
    else:
        signs = rng.choice([-1, 1], size=(n_draws, k))
        extra = 1  # count the observed assignment too, so p is never 0
    hits = np.sum(np.abs(signs @ effects) >= abs(effects.sum()) - 1e-12)
    return float((hits + extra) / (len(signs) + extra))


def compare_seeds(
    old: list[dict[str, Any]], new: list[dict[str, Any]], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Compare two training recipes, each given as one pooled report per training seed.

    Recall and FPR are averaged over seeds. Runs of a workload stand or fall together, so the
    workload is what counts as independent: the CIs resample workloads (the same ones for both
    recipes) and, within a recipe, seeds; the p-values flip the sign of whole workloads'
    differences. PR-AUC gets a CI only.
    """
    base = sorted((s["sid"], s["y"], s["group"]) for s in old[0]["sessions"])
    for r in [*old, *new]:
        if sorted((s["sid"], s["y"], s["group"]) for s in r["sessions"]) != base:
            raise ValueError("the reports cover different sessions")
    if len({r["threshold"] for r in [*old, *new]}) != 1:
        raise ValueError("the reports use different thresholds")
    thr = old[0]["threshold"]
    y = np.array([b[1] for b in base])

    def scores(reports: list[dict[str, Any]]) -> np.ndarray:  # seeds x sessions
        return np.array(
            [[s["score"] for s in sorted(r["sessions"], key=lambda s: s["sid"])] for r in reports]
        )

    a, b = scores(old), scores(new)
    rng = np.random.default_rng(seed)
    members: dict[int, list[np.ndarray]] = {}
    for label in (1, 0):
        names = sorted({g for _, lab, g in base if lab == label})
        members[label] = [
            np.array([i for i, x in enumerate(base) if x[2] == g and x[1] == label]) for g in names
        ]

    def pr_auc(m: np.ndarray, idx: np.ndarray) -> float:
        return float(np.mean([M.average_precision(y[idx], row[idx]) for row in m]))

    boot: dict[str, list[float]] = {"recall": [], "fpr": [], "pr_auc": []}
    for _ in range(n_boot):
        sa, sb = (m[rng.integers(len(m), size=len(m))] for m in (a, b))
        pick = {
            lab: np.concatenate([gs[i] for i in rng.integers(len(gs), size=len(gs))])
            for lab, gs in members.items()
        }
        for name, lab in (("recall", 1), ("fpr", 0)):
            i = pick[lab]
            boot[name].append(float((sb[:, i] >= thr).mean() - (sa[:, i] >= thr).mean()))
        i = np.concatenate([pick[1], pick[0]])
        boot["pr_auc"].append(pr_auc(sb, i) - pr_auc(sa, i))

    out: dict[str, Any] = {"n_sessions": len(base), "n_seeds": len(old), "threshold": thr}
    everyone = np.arange(len(base))
    for name, lab in (("recall", 1), ("fpr", 0), ("pr_auc", None)):
        if lab is None:
            va, vb, p = pr_auc(a, everyone), pr_auc(b, everyone), None
            per_seed = [[pr_auc(m[[j]], everyone) for j in range(len(m))] for m in (a, b)]
        else:
            on = y == lab
            va, vb = float((a[:, on] >= thr).mean()), float((b[:, on] >= thr).mean())
            per_seed = [(m[:, on] >= thr).mean(1).tolist() for m in (a, b)]
            diff = (b >= thr).mean(0) - (a >= thr).mean(0)
            p = _sign_flip_p(np.array([diff[i].sum() for i in members[lab]]), rng)
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        out[name] = {"old": va, "new": vb, "diff": vb - va, "ci": [float(lo), float(hi)],
                     "p_value": p, "old_seeds": per_seed[0], "new_seeds": per_seed[1]}  # fmt: skip
    return _clean(out)


def compare_contrasts(
    arms: dict[str, list[dict[str, Any]]],
    contrasts: dict[str, dict[str, float]],
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Weighted sums of recall over several recipes, e.g. how much a gap between two shrinks.

    arms holds one pooled report per seed for each recipe; a contrast maps recipes to weights.
    Same units as compare_seeds: CIs resample workloads and each recipe's seeds, p-values flip
    whole workloads.
    """
    hit: dict[str, np.ndarray] = {}
    models, sids, groups = {}, None, None
    for name, reports in arms.items():
        rows = []
        for r in reports:
            pos = sorted((s for s in r["sessions"] if s["y"]), key=lambda s: s["sid"])
            if sids is None:
                sids, groups = [s["sid"] for s in pos], [s["group"] for s in pos]
            if [s["sid"] for s in pos] != sids:
                raise ValueError("the reports cover different sessions")
            rows.append([s["score"] >= r["threshold"] for s in pos])
        hit[name] = np.array(rows, dtype=float)  # seeds x positive sessions
        models[name] = {
            "recall": float(hit[name].mean()),
            "recall_seeds": hit[name].mean(1).tolist(),
            "fpr": float(np.mean([r["at_threshold"]["fpr"] for r in reports])),
        }
    members = [np.array([i for i, g in enumerate(groups) if g == n]) for n in sorted(set(groups))]
    rng = np.random.default_rng(seed)
    boot: dict[str, list[float]] = {c: [] for c in contrasts}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        means = {a: m[rng.integers(len(m), size=len(m))][:, idx].mean() for a, m in hit.items()}
        for c, weights in contrasts.items():
            boot[c].append(sum(w * means[a] for a, w in weights.items()))
    out: dict[str, Any] = {"models": models, "contrasts": {}}
    for c, weights in contrasts.items():
        per = sum(w * hit[a].mean(0) for a, w in weights.items())
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        out["contrasts"][c] = {
            "value": float(per.mean()),
            "ci": [float(lo), float(hi)],
            "p_value": _sign_flip_p(np.array([per[i].sum() for i in members]), rng),
        }
    return _clean(out)
