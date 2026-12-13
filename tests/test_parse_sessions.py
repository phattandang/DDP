import json

import pytest

from ddplab.agent_trace.parse import parse_trace
from ddplab.agent_trace.sessions import extract_descendants, load_run, root_marker, windows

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


# shape seen on WSL2: sudo -> sudo (pty relay) -> env, which execs bash in place
SUDO_TRACE = (
    "#ddp-lab-trace v1\n"
    "100\topen\t1197\t1197\tpython3\t/ddp-lab-root-marker/r2\t\n"
    "101\texec\t1197\t1197\tsudo\t/usr/bin/sudo\t\n"
    "102\topen\t1197\t1197\tsudo\t/etc/sudoers\t\n"
    "103\tconnect\t1197\t1197\tsudo\t4\t\n"
    "104\tfork\t1197\t1197\tsudo\t1198\tsudo\n"
    "105\tfork\t1198\t1198\tsudo\t1199\tsudo\n"
    "106\texec\t1199\t1199\tenv\t/usr/bin/env\t\n"
    "107\topen\t1199\t1199\tenv\t/etc/ld.so.cache\t\n"
    "108\texec\t1199\t1199\tbash\t/usr/bin/bash\t\n"
    "109\topen\t1199\t1199\tbash\t/etc/ld.so.cache\t\n"
    "110\tfork\t1199\t1199\tbash\t1200\tbash\n"
    "111\texec\t1200\t1200\tcat\t/usr/bin/cat\t\n"
    "112\topen\t1200\t1200\tcat\t/etc/hostname\t\n"
    "113\texit\t1200\t1200\tcat\t\t\n"
    "114\texit\t1199\t1199\tbash\t\t\n"
    "115\topen\t1197\t1197\tsudo\t/etc/pam.d/sudo\t\n"
    "116\texit\t1198\t1198\tsudo\t\t\n"
    "117\texit\t1197\t1197\tsudo\t\t\n"
)
SUDO_META = {
    "run_id": "r2", "label": "benign", "category": "ci", "workload": "w", "host": "h",
    "root_pid": 42, "root_marker": "/ddp-lab-root-marker/r2", "t_start_ns": 99, "t_end_ns": 200,
    "launcher": "sudo-env",
}  # fmt: skip


def test_load_run_strips_sudo_env_launcher(tmp_path):
    (tmp_path / "trace.tsv").write_text(SUDO_TRACE)
    (tmp_path / "meta.json").write_text(json.dumps(SUDO_META))
    s = load_run(str(tmp_path))
    assert {e.comm for e in s.events} == {"bash", "cat"}
    assert [e.ts for e in s.events] == [108, 109, 110, 111, 112, 113, 114]
    assert s.events[0].kind == "exec" and s.events[0].a1 == "/usr/bin/bash"


def test_launcher_kept_when_meta_has_no_launcher(tmp_path):
    (tmp_path / "trace.tsv").write_text(SUDO_TRACE)
    (tmp_path / "meta.json").write_text(json.dumps({**SUDO_META, "launcher": None}))
    assert "sudo" in {e.comm for e in load_run(str(tmp_path)).events}


def test_missing_launcher_execs_drop_the_run(tmp_path):
    trace = "".join(line + "\n" for line in SUDO_TRACE.splitlines() if "\texec\t1199" not in line)
    (tmp_path / "trace.tsv").write_text(trace)
    (tmp_path / "meta.json").write_text(json.dumps(SUDO_META))
    with pytest.warns(UserWarning, match="launcher"):
        assert load_run(str(tmp_path)).events == []


def test_root_marker_is_short_and_stable():
    a = root_marker("20261213T233002_agent_claude_fix_tests_pyutils")
    assert a == root_marker("20261213T233002_agent_claude_fix_tests_pyutils")
    assert a != root_marker("20261213T233002_other")
    assert len(a) < 40  # far below bpftrace's string limit, so it is never cut


def test_cut_off_marker_still_finds_root(tmp_path):
    # the first real agent run: bpftrace cut the old long marker to 63 chars + ".."
    marker = "/ddp-lab-root-marker/20261213T233002_agent_claude_fix_tests_pyutils"
    cut = marker[:63] + ".."
    trace = TRACE.replace("110\texec", f"108\topen\t1000\t1000\tpython3\t{cut}\t\n110\texec")
    (tmp_path / "trace.tsv").write_text(trace)
    meta = {
        "run_id": "r1", "label": "agent", "category": "agent", "workload": "w", "host": "h",
        "root_pid": 42, "root_marker": marker, "t_start_ns": 105, "t_end_ns": 200,
    }  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    s = load_run(str(tmp_path))
    assert {e.pid for e in s.events} == {1000, 1001} and len(s.events) == 6


def test_windows():
    assert windows(3, 4, 2) == [(0, 3)]
    assert windows(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
