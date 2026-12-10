import json

from ddplab.agent_trace.parse import parse_trace
from ddplab.agent_trace.sessions import extract_descendants, load_run, windows

TRACE = (
    "#ddp-lab-trace v1\n"
    "Attaching 5 probes...\n"
    "100\tfork\t900\t900\tpython3\t1000\tbash\n"
    "110\texec\t1000\t1000\tbash\t/usr/bin/bash\t\n"
    "120\tfork\t1000\t1000\tbash\t1001\tgit\n"
    "125\texec\t1001\t1001\tgit\t/usr/bin/git\t\n"
    "130\topen\t1001\t1001\tgit\t/etc/gitconfig\t\n"
    "135\topen\t777\t777\tsystemd\t/proc/1/stat\t\n"
    "140\texit\t1001\t1001\tgit\t\t\n"
    "141\texit\t1001\t1002\tgit\t\t\n"
    "150\texit\t1000\t1000\tbash\t\t\n"
)


def test_parse_skips_banners_and_thread_exits(tmp_path):
    p = tmp_path / "trace.tsv"
    p.write_text(TRACE)
    events = parse_trace(str(p))
    assert len(events) == 8  # banner, warning and the thread exit are dropped
    assert [e.ts for e in events] == sorted(e.ts for e in events)


def test_extract_descendants_follows_forks_and_drops_noise(tmp_path):
    p = tmp_path / "trace.tsv"
    p.write_text(TRACE)
    events = parse_trace(str(p))
    kept = extract_descendants(events, root_pid=1000, t_start=105, t_end=200)
    assert {e.pid for e in kept} == {1000, 1001}
    assert len(kept) == 6


def test_load_run_end_to_end(tmp_path):
    (tmp_path / "trace.tsv").write_text(TRACE)
    meta = {
        "run_id": "r1", "label": "agent", "category": "agent", "workload": "w", "host": "h",
        "root_pid": 1000, "t_start_ns": 105, "t_end_ns": 200,
    }  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    s = load_run(str(tmp_path))
    assert s.label == "agent" and s.y == 1 and len(s.events) == 6


def test_load_run_finds_root_through_marker_in_pid_namespace(tmp_path):
    # WSL2/containers: the collector saw pid 42, the kernel trace calls the same process 1000
    marker = "/ddp-lab-root-marker/r1"
    trace = TRACE.replace("110\texec", f"108\topen\t1000\t1000\tpython3\t{marker}\t\n110\texec")
    (tmp_path / "trace.tsv").write_text(trace)
    meta = {
        "run_id": "r1", "label": "agent", "category": "agent", "workload": "w", "host": "h",
        "root_pid": 42, "root_marker": marker, "t_start_ns": 105, "t_end_ns": 200,
    }  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    s = load_run(str(tmp_path))
    assert {e.pid for e in s.events} == {1000, 1001}
    assert len(s.events) == 6  # the marker open itself is dropped


def test_windows():
    assert windows(3, 4, 2) == [(0, 3)]
    assert windows(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
