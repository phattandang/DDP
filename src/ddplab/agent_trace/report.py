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

METRICS = ("recall", "fpr", "youden", "pr_auc")  # of compare_rotations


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


def compare_rotations(
    old: dict[str, list[list[dict[str, Any]]]],
    new: dict[str, list[list[dict[str, Any]]]],
    group_map: dict[str, str] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two ways of training a detector over several held-out agents.

    old and new map each held-out agent to one or more recipes (averaged: e.g. the models of two
    different single agents), each a list of pooled reports, one per training seed.

    All agents get the same tasks and all collections the same benign workloads, so a workload is
    one unit across agents, not one per agent: a draw of the bootstrap picks workloads (renamed by
    group_map) and seeds once and uses them everywhere, and p-values flip whole workloads.
    youden is recall minus FPR, a single number to compare detectors that trade the two.
    """
    from ddplab.agent_trace.prepare import map_group

    if set(old) != set(new):
        raise ValueError("old and new hold out different agents")
    names = sorted(old)
    data: dict[str, dict[str, Any]] = {}
    units: dict[int, list[str]] = {}
    for agent in names:
        base = None
        arrays: dict[str, list[np.ndarray]] = {}
        for arm, recipes in (("old", old[agent]), ("new", new[agent])):
            arrays[arm] = []
            for reports in recipes:
                rows = []
                for r in reports:
                    ses = sorted(r["sessions"], key=lambda s: s["sid"])
                    keys = [(s["sid"], s["y"], map_group(s["group"], group_map)) for s in ses]
                    base = base or keys
                    if keys != base:
                        raise ValueError(f"the reports on {agent} cover different sessions")
                    # shift by the threshold so that one cut, 0, serves every report
                    rows.append([s["score"] - r["threshold"] for s in ses])
                arrays[arm].append(np.array(rows))
        y = np.array([k[1] for k in base])
        members = {}
        for lab in (1, 0):
            gs = sorted({g for _, label, g in base if label == lab})
            if units.setdefault(lab, gs) != gs:
                raise ValueError(f"{agent} was tested on other workloads than {names[0]}")
            members[lab] = [
                np.array([i for i, k in enumerate(base) if k[1] == lab and k[2] == g]) for g in gs
            ]
        data[agent] = {"y": y, "members": members, **arrays}

    def measure(d: dict, arm: str, idx: dict[int, np.ndarray], seeds: np.ndarray | None) -> dict:
        both = np.concatenate([idx[1], idx[0]])
        got = []
        for m in d[arm]:
            m = m if seeds is None else m[seeds % len(m)]
            recall, fpr = (float((m[:, idx[lab]] >= 0).mean()) for lab in (1, 0))
            ap = float(np.mean([M.average_precision(d["y"][both], row[both]) for row in m]))
            got.append([recall, fpr, recall - fpr, ap])
        return dict(zip(METRICS, np.mean(got, axis=0).tolist(), strict=True))

    def diffs(pick: dict[int, np.ndarray] | None, seeds: dict[str, np.ndarray | None]) -> dict:
        out = {}
        for agent, d in data.items():
            idx = {
                lab: np.concatenate([gs[i] for i in (range(len(gs)) if pick is None else pick[lab])])
                for lab, gs in d["members"].items()
            }
            out[agent] = {arm: measure(d, arm, idx, seeds[arm]) for arm in ("old", "new")}
        out["mean"] = {
            arm: {m: float(np.mean([out[a][arm][m] for a in names])) for m in METRICS}
            for arm in ("old", "new")
        }
        return out

    rng = np.random.default_rng(seed)
    n_seeds = {arm: max(len(m) for d in data.values() for m in d[arm]) for arm in ("old", "new")}
    point = diffs(None, {"old": None, "new": None})
    boot: dict[tuple[str, str, str], list[float]] = {}
    for _ in range(n_boot):
        pick = {lab: rng.integers(len(gs), size=len(gs)) for lab, gs in units.items()}
        seeds = {arm: rng.integers(n, size=n) for arm, n in n_seeds.items()}
        for agent, arms in diffs(pick, seeds).items():
            for m in METRICS:
                for kind, v in (("old", arms["old"][m]), ("new", arms["new"][m]),
                                ("diff", arms["new"][m] - arms["old"][m])):  # fmt: skip
                    boot.setdefault((agent, m, kind), []).append(v)

    def ci(*key: str) -> list[float]:
        return [float(v) for v in np.percentile(boot[key], [2.5, 97.5])]

    out: dict[str, Any] = {"n_seeds": n_seeds, "n_boot": n_boot, "agents": {}}
    for agent, arms in point.items():
        out["agents"][agent] = {
            m: {"old": arms["old"][m], "old_ci": ci(agent, m, "old"),
                "new": arms["new"][m], "new_ci": ci(agent, m, "new"),
                "diff": arms["new"][m] - arms["old"][m], "ci": ci(agent, m, "diff")}
            for m in METRICS
        }  # fmt: skip
    # p-values: one effect per workload, summed over its runs and averaged over the agents
    effect: dict[str, dict[int, np.ndarray]] = {}
    for agent, d in data.items():
        hit = {arm: np.mean([(m >= 0).mean(0) for m in d[arm]], axis=0) for arm in ("old", "new")}
        change = hit["new"] - hit["old"]
        effect[agent] = {
            lab: np.array([change[i].mean() for i in gs]) for lab, gs in d["members"].items()
        }
    effect["mean"] = {lab: np.mean([effect[a][lab] for a in names], axis=0) for lab in (1, 0)}
    for agent, e in effect.items():
        for m, lab in (("recall", 1), ("fpr", 0)):
            out["agents"][agent][m]["p_value"] = _sign_flip_p(e[lab], rng)
    return _clean(out)
