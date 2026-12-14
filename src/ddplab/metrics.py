"""Evaluation metrics (numpy only, no torch) with uncertainty estimates.

Conventions: positive class = the thing we detect (for agent_trace, "agent").
Precision depends on how common positives are; recall and false positive rate do not.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

NAN = float("nan")


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else NAN


def confusion(y_true, y_pred) -> tuple[int, int, int, int]:
    """Return (tp, fp, fn, tn)."""
    t = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    return tp, fp, fn, tn


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    tp, fp, fn, tn = confusion(y_true, y_pred)
    return {
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
        "fpr": _div(fp, fp + tn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": tp + fp + fn + tn,
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n. Safe for small n, unlike the normal interval."""
    if n == 0:
        return NAN, NAN
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Precision you would see if positives made up `prevalence` of the data.

    Uses recall and fpr measured on a test set, which do not depend on prevalence.
    """
    tp = recall * prevalence
    fp = fpr * (1.0 - prevalence)
    return _div(tp, tp + fp)


def fpr_from_precision(precision: float, recall: float, prevalence: float) -> float:
    """Invert precision_at_prevalence: the fpr implied by a precision measured at `prevalence`."""
    return _div(recall * prevalence * (1.0 - precision), precision * (1.0 - prevalence))


def recall_at_fpr(y_true, scores, max_fpr: float) -> tuple[float, float]:
    """Best recall subject to FPR <= max_fpr. Returns (recall, threshold); predict score > threshold."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=float)
    neg, pos = s[~y], s[y]
    if len(neg) == 0 or len(pos) == 0:
        return NAN, NAN
    neg_desc = np.sort(neg)[::-1]
    allowed_fp = int(math.floor(max_fpr * len(neg)))
    thr = -math.inf if allowed_fp >= len(neg) else float(neg_desc[allowed_fp])
    return float(np.mean(pos > thr)), thr


def average_precision(y_true, scores) -> float:
    """Area under the precision-recall curve (step-wise average precision).

    Tied scores are one threshold: the curve steps once per distinct score, with the precision
    of all rows at or above it. Ranking rows within a tie (by input order, say) would credit a
    0/1 rule with a perfect score whenever its positives happen to come first.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return NAN
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last row of each tie
    tp = np.cumsum(y)[last]
    precision = tp / (last + 1)
    recall_step = np.diff(np.r_[0, tp]) / y.sum()
    return float(np.sum(recall_step * precision))


def bootstrap_ci(
    metric_fn: Callable[..., float],
    *arrays,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    groups: Sequence | None = None,
) -> tuple[float, float, float]:
    """Percentile bootstrap. Returns (point_estimate, low, high).

    Pass `groups` (for example machine or workload ids) to resample whole groups instead of rows.
    Rows from the same machine or session are correlated, so a row-level bootstrap gives
    intervals that are too narrow.
    """
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    rng = np.random.default_rng(seed)
    point = float(metric_fn(*arrs))

    if groups is None:

        def draw() -> np.ndarray:
            return rng.integers(0, n, n)

    else:
        uniq, inverse = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inverse == i) for i in range(len(uniq))]

        def draw() -> np.ndarray:
            pick = rng.integers(0, len(uniq), len(uniq))
            return np.concatenate([members[i] for i in pick])

    vals = []
    for _ in range(n_boot):
        idx = draw()
        v = float(metric_fn(*[a[idx] for a in arrs]))
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return point, NAN, NAN
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts.

    b = items only model A got right, c = items only model B got right. Items both models got
    right or both got wrong carry no information about which model is better.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def paired_comparison(y_true, pred_old, pred_new) -> dict[str, float]:
    """Compare two models on the same items by their correctness."""
    t = np.asarray(y_true).astype(bool)
    old_ok = np.asarray(pred_old).astype(bool) == t
    new_ok = np.asarray(pred_new).astype(bool) == t
    old_only = int(np.sum(old_ok & ~new_ok))
    new_only = int(np.sum(~old_ok & new_ok))
    return {
        "both_right": int(np.sum(old_ok & new_ok)),
        "both_wrong": int(np.sum(~old_ok & ~new_ok)),
        "old_only_right": old_only,
        "new_only_right": new_only,
        "p_value": mcnemar_exact(old_only, new_only),
    }
