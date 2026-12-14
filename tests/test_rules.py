import pytest

from ddplab.agent_trace.rules import apply_rule, fit_rule, rule_reports
from ddplab.agent_trace.synth import generate


def test_fit_rule_finds_threshold_and_direction():
    x = [1.0, 2.0, 3.0, 10.0, 12.0]
    y = [0, 0, 0, 1, 1]
    t, d = fit_rule(x, y)
    assert d == 1 and 3.0 < t <= 10.0
    assert [apply_rule(v, t, d) for v in x] == y
    t, d = fit_rule(x, [1, 1, 0, 0, 0])
    assert d == -1 and [apply_rule(v, t, d) for v in x] == [1, 1, 0, 0, 0]


def test_fit_rule_needs_both_classes():
    with pytest.raises(ValueError):
        fit_rule([1.0, 2.0], [0, 0])


def test_rule_reports_score_every_session_once(tmp_path):
    generate(str(tmp_path), n_workloads=3, runs_per_workload=2, seed=0)
    reps = rule_reports(str(tmp_path), n_folds=3, seed=0, n_boot=0)
    assert set(reps) == {"duration", "processes", "events", "llm"}
    for rep in reps.values():
        sids = [s["sid"] for s in rep["sessions"]]
        assert len(sids) == len(set(sids)) == rep["n_sessions"] == 30
        assert len(rep["rule"]["folds"]) == 3


def test_rule_reports_on_new_runs_score_each_once(tmp_path):
    raw, new = tmp_path / "raw", tmp_path / "new"
    generate(str(raw), n_workloads=3, runs_per_workload=2, seed=0)
    generate(str(new), n_workloads=3, runs_per_workload=1, seed=5)
    reps = rule_reports(str(raw), n_folds=3, seed=0, n_boot=0, test_raw=str(new))
    for rep in reps.values():
        sids = [s["sid"] for s in rep["sessions"]]
        assert len(sids) == len(set(sids)) == 15
        assert all(sid.endswith(s["group"]) for sid, s in zip(sids, rep["sessions"], strict=True))
    with pytest.raises(ValueError, match="never saw"):
        rule_reports(str(raw), n_folds=3, test_raw=str(new), group_map={"synth_": "x_"})
