import json

from ddplab.agent_trace.harvest import extract_marked
from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.sessions import find_runs, load_run, root_marker

S = 10**9
BOOT = "0123abcd-1111-2222-3333-444455556666"


def _ev(t, kind, pid, comm, a1="", a2=""):
    return format_event(Event(int(t * S), kind, pid, pid, comm, a1, a2))


def _session(t, root, run_id, child, child_exe):
    """The harvester's child: marker open, setpriv, env, bash; bash runs one program."""
    return [
        _ev(t, "fork", 50, "python3", str(root), "python3"),
        _ev(t + 0.01, "open", root, "python3", root_marker(run_id)),
        _ev(t + 0.02, "exec", root, "setpriv", "/usr/bin/setpriv"),
        _ev(t + 0.03, "exec", root, "env", "/usr/bin/env"),
        _ev(t + 0.04, "exec", root, "bash", "/usr/bin/bash"),
        _ev(t + 0.05, "fork", root, "bash", str(child), "bash"),
        _ev(t + 0.06, "exec", child, child_exe.rsplit("/", 1)[-1], child_exe),
        _ev(t + 0.07, "open", child, "x", "/home/ddpharvest/work/repo/setup.py"),
        _ev(t + 0.08, "exit", child, "x"),
        _ev(t + 0.09, "exit", root, "bash"),
    ]


def _record(run_id, t0, t1, task, repo="octo/widgets"):
    return {"run_id": run_id, "root_marker": root_marker(run_id), "t_start_ns": int(t0 * S),
            "t_end_ns": int(t1 * S), "boot_id": BOOT, "repo": repo, "lang": "python",
            "task": task, "commit": "abc", "exit_code": 0, "timed_out": False}  # fmt: skip


def test_extract_marked_cuts_each_session_by_marker_and_window(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    lines = _session(10, 60, "r_setup", 61, "/usr/bin/pip")
    lines += [_ev(10.05, "open", 70, "cron", "/etc/crontab")]  # unrelated, inside the window
    lines += _session(20, 80, "r_test", 81, "/usr/bin/python3")
    header = f"#ddp-organic v1\tboot_id={BOOT}\twall_ns={1_800_000_000 * S}\tmono_ns=0\n"
    (traces / "20270115T100000_0123abcd.tsv").write_text(header + "".join(reversed(lines)))
    runs = tmp_path / "runs.jsonl"
    recs = [_record("r_setup", 9.99, 11, "setup"), _record("r_test", 19.99, 21, "test"),
            _record("r_lost", 30, 31, "lint")]  # fmt: skip
    runs.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = tmp_path / "harvest"

    counts = extract_marked(str(traces), str(runs), str(out))
    assert counts == {"written": 2, "no_marker": 1}
    sessions = {s.session_id: s for s in map(load_run, find_runs(str(out)))}
    setup = sessions["r_setup"]
    assert [e.kind for e in setup.events][:3] == ["exec", "fork", "exec"]  # from bash's exec on
    assert setup.events[0].a1 == "/usr/bin/bash"
    assert {e.pid for e in setup.events} == {60, 61}  # not the harvester, not cron
    assert all("ddp-lab-root-marker" not in e.a1 for e in setup.events)
    assert setup.label == "benign" and setup.category == "install"
    assert setup.workload == "harvest_octo__widgets"
    assert sessions["r_test"].category == "ci"
    assert extract_marked(str(traces), str(runs), str(out))["existing"] == 2
