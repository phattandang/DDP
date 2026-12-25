import json
import math

import pytest

from ddplab.agent_trace.report import (
    aggregate_sessions,
    compare_contrasts,
    compare_reports,
    compare_rotations,
    compare_seeds,
    pool_reports,
    summarize,
)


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


def _seeded(caught_tasks, flagged_jobs):
    """One pooled report: 8 agent tasks and 20 benign jobs, 3 runs each, decided per workload."""
    rows = []
    for w, label, cat, hit in (
        *((f"task{i}", 1, "agent", i < caught_tasks) for i in range(8)),
        *((f"job{i}", 0, "ci", i < flagged_jobs) for i in range(20)),
    ):
        rows += [(f"{w}_{r}", label, 0.9 if hit else 0.1, cat, w) for r in range(3)]
    return summarize(rows, n_boot=0)


def test_compare_seeds_counts_workloads_not_runs():
    old, new = [_seeded(1, 2)] * 3, [_seeded(8, 2)] * 3
    r = compare_seeds(old, new, n_boot=200)
    json.dumps(r)
    assert math.isclose(r["recall"]["diff"], 7 / 8) and r["recall"]["ci"][0] > 0
    # 7 changed tasks, all better: 2 of the 2^7 sign patterns are as extreme, not 2 of 2^21
    assert math.isclose(r["recall"]["p_value"], 2 / 2**7)
    assert r["fpr"]["diff"] == 0 and r["fpr"]["p_value"] == 1.0
    assert r["pr_auc"]["diff"] > 0


def test_compare_seeds_averages_seeds():
    same = compare_seeds([_seeded(4, 2)], [_seeded(4, 2)], n_boot=50)
    assert same["recall"]["diff"] == 0 and same["recall"]["ci"] == [0, 0]
    r = compare_seeds([_seeded(4, 2)] * 2, [_seeded(3, 2), _seeded(5, 2)], n_boot=200)
    assert math.isclose(r["recall"]["diff"], 0, abs_tol=1e-12)
    assert r["recall"]["new_seeds"] == [3 / 8, 5 / 8]
    assert r["recall"]["ci"][0] < 0 < r["recall"]["ci"][1]  # seeds disagree: that is uncertainty


def test_compare_seeds_refuses_different_sessions():
    other = summarize([("x", 1, 0.9, "agent", "t"), ("z", 0, 0.1, "ci", "j")], n_boot=0)
    with pytest.raises(ValueError, match="different sessions"):
        compare_seeds([_seeded(1, 1)], [other], n_boot=10)


def test_compare_contrasts_measures_how_much_a_gap_closes():
    arms = {"a": [_seeded(6, 2)] * 2, "b": [_seeded(0, 2)] * 2, "b_fixed": [_seeded(4, 3)] * 2}
    r = compare_contrasts(
        arms, {"gap": {"a": 1, "b": -1}, "closed": {"b_fixed": 1, "b": -1}}, n_boot=300
    )
    json.dumps(r)
    assert math.isclose(r["contrasts"]["gap"]["value"], 6 / 8)
    assert math.isclose(r["contrasts"]["closed"]["value"], 4 / 8)
    assert math.isclose(r["contrasts"]["closed"]["p_value"], 2 / 2**4)
    assert math.isclose(r["models"]["b_fixed"]["fpr"], 3 / 20)
    lo, hi = r["contrasts"]["closed"]["ci"]
    assert 0 < lo < 4 / 8 < hi < 1


def _on(agent, caught_tasks, flagged_jobs):
    """_seeded as a report on one agent's collection: its own session ids and task names."""
    r = _seeded(caught_tasks, flagged_jobs)
    for s in r["sessions"]:
        s["sid"] = f"{agent}_{s['sid']}"
        s["group"] = s["group"].replace("task", f"agent_{agent}_")
    return r


def test_compare_rotations_counts_a_task_once_over_all_agents():
    names = ("x", "y", "z")
    group_map = {f"agent_{a}_": "agent_" for a in names}
    # x and y: 4 more tasks caught by the new recipe; z: no change. Old averages two recipes.
    old = {a: [[_on(a, 2, 3)] * 2, [_on(a, 4, 5)] * 2] for a in names}
    new = {a: [[_on(a, 3 if a == "z" else 7, 4)] * 2] for a in names}
    r = compare_rotations(old, new, group_map, n_boot=200)
    json.dumps(r)
    assert math.isclose(r["agents"]["x"]["recall"]["old"], 3 / 8)
    assert math.isclose(r["agents"]["x"]["recall"]["diff"], 4 / 8)
    mean = r["agents"]["mean"]
    assert math.isclose(mean["recall"]["diff"], 8 / 24)
    assert math.isclose(mean["fpr"]["diff"], 0, abs_tol=1e-12)
    assert math.isclose(mean["youden"]["diff"], 8 / 24)
    # tasks 2 to 6 change, all for the better: 5 units, although they are 10 agent-task pairs
    assert math.isclose(mean["recall"]["p_value"], 2 / 2**5)
    lo, hi = mean["recall"]["ci"]
    assert 0 < lo < 8 / 24 < hi


def test_compare_rotations_needs_the_same_workloads_everywhere():
    old = {a: [[_on(a, 2, 3)]] for a in ("x", "y")}
    with pytest.raises(ValueError, match="other workloads"):  # tasks not joined over agents
        compare_rotations(old, old, None, n_boot=5)
    with pytest.raises(ValueError, match="different sessions"):
        compare_rotations(old, {"x": old["y"], "y": old["y"]}, None, n_boot=5)
