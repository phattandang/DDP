import gzip
import json

from ddplab.agent_trace.organic import _open_text, extract
from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.sessions import find_runs, load_run

S = 10**9
BOOT = "0123abcd-1111-2222-3333-444455556666"
HOME = "/home/u"


def _who(t, pid, uid, tty="pts0"):
    return f"{int(t * S)}\twho\t{pid}\t{pid}\tx\t{uid}\t{tty}\n"


def _ev(t, kind, pid, comm, a1="", a2=""):
    return format_event(Event(int(t * S), kind, pid, pid, comm, a1, a2))


def _spawn(t, parent, pcomm, pid, exe, uid, tty="pts0"):
    """fork + exec + who, as the recorder prints them."""
    comm = exe.rsplit("/", 1)[-1]
    return [_ev(t, "fork", parent, pcomm, str(pid), pcomm), _ev(t + 0.001, "exec", pid, comm, exe),
            _who(t + 0.0011, pid, uid, tty)]  # fmt: skip


def _first_hour():
    lines = []
    # the owner's terminal: an interactive bash reads its history file at startup
    lines += _spawn(1, 1, "systemd", 100, "/usr/bin/bash", 1000)
    lines += [_ev(1.01, "open", 100, "bash", f"{HOME}/.bash_history")]
    lines += _spawn(2, 100, "bash", 101, "/usr/bin/ls", 1000)
    lines += [_ev(2.01, "open", 101, "ls", f"{HOME}/code/proj/a.py"), _ev(2.5, "exit", 101, "ls")]
    # Claude Code started from that terminal, running git
    lines += _spawn(3, 100, "bash", 102, f"{HOME}/.local/bin/claude", 1000)
    lines += [_ev(3.01, "open", 102, "claude", f"{HOME}/code/proj/.claude/settings.json")]
    lines += _spawn(3.1, 102, "claude", 103, "/usr/bin/git", 1000)
    lines += [_ev(3.11, "open", 103, "git", f"{HOME}/code/proj/x.py")]
    # a scripted run started by hand from the terminal: the agent runs as ddpwork (uid 1001)
    lines += _spawn(4, 100, "bash", 105, "/usr/bin/sudo", 1000)
    lines += _spawn(4.1, 105, "sudo", 106, "/home/ddpwork/.local/bin/claude", 1001)
    lines += [_ev(4.11, "open", 106, "claude", "/home/ddpwork/work/repo/y.py")]
    # left out: a command sent from Windows (owner, a terminal, but no history read) ...
    lines += _spawn(5, 1, "systemd", 200, "/usr/bin/bash", 1000, "pts1")
    lines += _spawn(5.1, 200, "bash", 201, "/usr/bin/python3", 1000, "pts1")
    lines += [_ev(5.2, "open", 201, "python3", "/mnt/d/DDP/DDP/src/z.py")]
    # ... ddpwork's scripted agent run launched by the collector, and a root process
    lines += _spawn(6, 1, "systemd", 300, "/home/ddpwork/.local/bin/claude", 1001, "")
    lines += [_ev(6.1, "open", 300, "claude", "/home/ddpwork/work/repo/w.py")]
    lines += _spawn(7, 1, "systemd", 400, "/usr/sbin/cron", 0, "")
    return lines


def _second_hour():
    lines = []
    # after a long idle gap, the same terminal again: a second segment
    lines += _spawn(100, 100, "bash", 104, "/usr/bin/cat", 1000)
    lines += [_ev(100.1, "open", 104, "cat", f"{HOME}/code/proj/b.txt")]
    # pid 101 reused by an unrelated process: must not join the terminal's session
    lines += _spawn(200, 1, "systemd", 101, "/usr/bin/sleep", 1000, "")
    lines += [_ev(200.1, "open", 101, "sleep", "/etc/ld.so.cache")]
    return lines


def _write_traces(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    header = f"#ddp-organic v1\tboot_id={BOOT}\twall_ns={1_800_000_000 * S}\tmono_ns=0\n"
    with gzip.open(traces / "20270115T100000_0123abcd.tsv.gz", "wt") as f:
        f.write(header + "#ddp-lab-trace v2\n" + "".join(reversed(_first_hour())))  # unsorted
    (traces / "20270115T110000_0123abcd.tsv").write_text(header + "".join(_second_hour()))
    return traces


def test_extract_labels_sessions_by_process_tree(tmp_path):
    traces, out = _write_traces(tmp_path), tmp_path / "organic"
    counts = extract(str(traces), str(out), 1000, HOME, gap_s=60, min_events=2, current_boot="x")
    assert counts["agent"] == 2 and counts["shell"] == 2
    sessions = {}
    for run in find_runs(str(out)):
        s = load_run(run)
        sessions.setdefault(s.label, []).append(s)
    agents = sorted(sessions["agent"], key=lambda s: s.events[0].ts)
    assert {e.pid for e in agents[0].events} == {102, 103}
    assert {e.pid for e in agents[1].events} == {106}  # ddpwork, but started from the terminal
    shells = sorted(sessions["benign"], key=lambda s: s.events[0].ts)
    assert {e.pid for e in shells[0].events} == {100, 101, 105}
    assert {e.pid for e in shells[1].events} == {100, 104}  # not the reused 101
    for s in shells + agents:
        assert all(".bash_history" not in e.a1 for e in s.events)
        assert s.category in ("agent", "shell")
    meta = json.loads(next(p for p in out.glob("*/meta.json") if "_102_" in p.parent.name).read_text())
    assert meta["workload"] == "organic_claude_proj"
    assert meta["extra"]["repo"] == "code/proj" and meta["preselected"] is True
    assert meta["t_start_wall_ns"] == 1_800_000_000 * S + int(3.001 * S)  # claude's exec


def test_extract_is_rerunnable_and_waits_for_open_segments(tmp_path):
    traces, out = _write_traces(tmp_path), tmp_path / "organic"
    first = extract(str(traces), str(out), 1000, HOME, gap_s=60, min_events=2, current_boot="x")
    again = extract(str(traces), str(out), 1000, HOME, gap_s=60, min_events=2, current_boot="x")
    assert again["existing"] == first["agent"] + first["shell"] and "agent" not in again
    # on the running boot, a segment that may still grow (last event < gap before the end) waits
    out2 = tmp_path / "organic2"
    counts = extract(str(traces), str(out2), 1000, HOME, gap_s=150, min_events=2, current_boot=BOOT)
    assert counts["still_open"] == 1  # the terminal's segment at t=100; data ends at t=200
    assert counts.get("shell", 0) == 0 and counts["agent"] == 2


def test_min_events_drops_tiny_segments(tmp_path):
    traces, out = _write_traces(tmp_path), tmp_path / "organic"
    counts = extract(str(traces), str(out), 1000, HOME, gap_s=60, min_events=4, current_boot="x")
    assert counts["agent"] == 1 and counts["shell"] == 1 and counts["dropped_small"] == 2


def test_open_text_follows_a_file_compressed_after_listing(tmp_path):
    with gzip.open(tmp_path / "t.tsv.gz", "wt", encoding="utf-8") as f:
        f.write("row\n")
    with _open_text(tmp_path / "t.tsv") as f:
        assert f.read() == "row\n"
