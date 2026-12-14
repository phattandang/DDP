import json
import math

import pytest

from ddplab.agent_trace.report import aggregate_sessions, compare_reports, pool_reports, summarize


def _rows():
    rows = []
    for i in range(20):  # agents, mostly detected
        rows.append((f"a{i}", 1, 0.9 if i < 17 else 0.3, "agent", f"agent_w{i % 5}"))
    for i in range(20):  # ci jobs, two false alarms
        rows.append((f"c{i}", 0, 0.8 if i < 2 else 0.1, "ci", f"ci_w{i % 5}"))
    for i in range(20):  # cron jobs, no false alarms
        rows.append((f"r{i}", 0, 0.05, "cron", f"cron_w{i % 5}"))
    return rows


def test_summary_slices_and_json_safe():
    rep = summarize(_rows(), n_boot=100, seed=0)
    json.dumps(rep)  # must be valid JSON: no NaN
    assert rep["n_sessions"] == 60 and rep["n_positive"] == 20
    assert math.isclose(rep["slices"]["ci"]["value"], 2 / 20)
    assert rep["slices"]["ci"]["metric"] == "false_positive_rate"
    assert rep["slices"]["agent"]["metric"] == "recall"
    assert math.isclose(rep["slices"]["agent"]["value"], 17 / 20)
    assert rep["precision_at_prevalence"]["0.01"] < rep["at_threshold"]["precision"]
    lo, hi = rep["slices"]["ci"]["wilson_95"]
    assert lo < 0.1 < hi


def test_aggregate_windows_mean_vs_max():
    rows = [("s", 0, 0.9, "ci", "g"), ("s", 0, 0.1, "ci", "g")]
    assert math.isclose(aggregate_sessions(rows, "mean")[0]["score"], 0.5)
    assert math.isclose(aggregate_sessions(rows, "max")[0]["score"], 0.9)


def test_pool_reports_covers_every_fold_once():
    rows = _rows()
    folds = [summarize(rows[i::3], n_boot=0) for i in range(3)]
    pooled = pool_reports(folds, n_boot=50)
    assert pooled["n_sessions"] == 60 and pooled["n_reports"] == 3
    assert math.isclose(pooled["slices"]["ci"]["value"], 2 / 20)
    with pytest.raises(ValueError, match="more than one report"):
        pool_reports([folds[0], folds[0]])


def test_compare_reports_counts_flips_per_category():
    rows = _rows()
    old = summarize(rows, n_boot=0)
    # the new model also catches the 3 missed agents and stops both ci false alarms
    better = [(s, y, 0.9 if y else 0.1, c, g) for s, y, _, c, g in rows]
    cmp = compare_reports(old, summarize(better, n_boot=0))
    assert cmp["overall"]["new_only_right"] == 5 and cmp["overall"]["old_only_right"] == 0
    assert cmp["slices"]["agent"]["new_only_right"] == 3
    assert cmp["slices"]["ci"]["new_only_right"] == 2
    assert cmp["slices"]["cron"]["both_right"] == 20
    with pytest.raises(ValueError, match="different sessions"):
        compare_reports(old, summarize(rows[:30], n_boot=0))


def test_report_does_not_depend_on_row_order():
    rows = _rows()
    a = summarize(rows, n_boot=100, seed=0)
    b = summarize(rows[::-1], n_boot=100, seed=0)
    assert a == b
