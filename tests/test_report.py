import json
import math

from ddplab.agent_trace.report import aggregate_sessions, summarize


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
