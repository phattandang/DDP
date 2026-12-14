import math

import numpy as np

from ddplab import metrics as M


def test_binary_metrics_known_values():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    pred = [1, 1, 0, 1, 0, 0, 0, 0]
    m = M.binary_metrics(y, pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert math.isclose(m["precision"], 2 / 3)
    assert math.isclose(m["recall"], 2 / 3)
    assert math.isclose(m["fpr"], 1 / 5)
    assert math.isclose(m["f1"], 2 / 3)


def test_metrics_nan_when_undefined():
    m = M.binary_metrics([0, 0], [0, 0])
    assert math.isnan(m["precision"]) and math.isnan(m["recall"])


def test_precision_collapses_at_low_prevalence():
    # Test set is one third positives: precision 0.7 at recall 0.9.
    fpr = M.fpr_from_precision(precision=0.7, recall=0.9, prevalence=1 / 3)
    assert math.isclose(fpr, 0.19286, abs_tol=1e-4)
    # Same detector at one agent in a hundred sessions.
    p = M.precision_at_prevalence(recall=0.9, fpr=fpr, prevalence=0.01)
    assert math.isclose(p, 0.045, abs_tol=0.002)
    # Round trip.
    assert math.isclose(M.precision_at_prevalence(0.9, fpr, 1 / 3), 0.7, abs_tol=1e-9)


def test_recall_at_fpr():
    neg = [i / 10 for i in range(10)]  # 0.0 .. 0.9
    pos = [0.95, 0.85, 0.5, 0.2]
    y = [0] * len(neg) + [1] * len(pos)
    s = neg + pos
    r, thr = M.recall_at_fpr(y, s, max_fpr=0.1)  # one false positive allowed
    assert math.isclose(thr, 0.8) and math.isclose(r, 0.5)
    r0, thr0 = M.recall_at_fpr(y, s, max_fpr=0.0)
    assert math.isclose(thr0, 0.9) and math.isclose(r0, 0.25)


def test_average_precision_perfect_and_reversed():
    y = [1, 1, 0, 0]
    assert math.isclose(M.average_precision(y, [0.9, 0.8, 0.2, 0.1]), 1.0)
    assert M.average_precision(y, [0.1, 0.2, 0.8, 0.9]) < 0.6


def test_average_precision_does_not_depend_on_order_within_ties():
    # a 0/1 rule: both positives and one negative score 1, one negative scores 0
    s = [1, 1, 1, 0]
    first = M.average_precision([1, 1, 0, 0], s)
    last = M.average_precision([0, 1, 1, 0], s)
    assert math.isclose(first, 2 / 3) and math.isclose(last, 2 / 3)
    # without ties it is the usual mean precision at each positive
    assert math.isclose(M.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), (1 + 2 / 3) / 2)


def test_wilson_interval():
    lo, hi = M.wilson_interval(8, 200)
    assert math.isclose(lo, 0.0204, abs_tol=0.002)
    assert math.isclose(hi, 0.0769, abs_tol=0.002)
    assert all(math.isnan(v) for v in M.wilson_interval(0, 0))


def test_mcnemar_exact():
    assert math.isclose(M.mcnemar_exact(8, 2), 0.109375)
    assert M.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(M.mcnemar_exact(10, 0), 2 / 1024)


def test_paired_comparison_counts():
    y = [1, 1, 0, 0, 1, 0]
    old = [1, 0, 1, 0, 0, 0]
    new = [1, 1, 0, 0, 0, 0]
    r = M.paired_comparison(y, old, new)
    assert r["new_only_right"] == 2  # items 1 and 2
    assert r["old_only_right"] == 0
    assert r["both_right"] == 3 and r["both_wrong"] == 1


def test_bootstrap_ci_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    pred = np.where(rng.random(200) < 0.8, y, 1 - y)
    f = lambda t, p: M.binary_metrics(t, p)["recall"]  # noqa: E731
    a = M.bootstrap_ci(f, y, pred, n_boot=200, seed=1)
    b = M.bootstrap_ci(f, y, pred, n_boot=200, seed=1)
    assert a == b
    point, lo, hi = a
    assert lo <= point <= hi


def test_group_bootstrap_resamples_whole_groups():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    pred = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    f = lambda t, p: M.binary_metrics(t, p)["recall"]  # noqa: E731
    point, lo, hi = M.bootstrap_ci(f, y, pred, n_boot=300, seed=0, groups=groups)
    assert math.isclose(point, 0.5)
    assert lo <= point <= hi
