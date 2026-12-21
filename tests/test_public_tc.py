import json

from ddplab.agent_trace.public_tc import convert
from ddplab.agent_trace.sessions import find_runs, load_run

S = 10**9
NS = "com.bbn.tc.schema.avro.cdm18."
ZERO = "00000000-0000-0000-0000-000000000000"


def _rec(kind, body):
    return json.dumps({"datum": {NS + kind: body}}) + "\n"


def _subject(uuid, pid, parent, path):
    return _rec("Subject", {"uuid": uuid, "type": "SUBJECT_PROCESS", "cid": pid,
                            "parentSubject": {NS + "UUID": parent} if parent else None,
                            "properties": {"map": {"tgid": str(pid), "path": path}}})  # fmt: skip


def _event(kind, subject, obj, t, props=None):
    return _rec("Event", {"type": kind, "subject": {NS + "UUID": subject},
                          "predicateObject": {NS + "UUID": obj or ZERO}, "threadId": {"int": 7},
                          "timestampNanos": int(t * S),
                          "properties": {"map": props or {}}})  # fmt: skip


def test_convert_maps_cdm_to_our_events_and_cuts_trees(tmp_path):
    lines = [
        _subject("init", 1, None, "/sbin/init"),
        _subject("sshd", 900, "init", "/usr/sbin/sshd"),
        _subject("bash", 1000, "sshd", "/bin/bash"),
        _subject("ls", 1001, "bash", "/bin/ls"),  # path after its exec
        _rec("FileObject", {"uuid": "f_ls", "baseObject": {"properties": {"map": {"filename": "/bin/ls"}}}}),
        _rec("FileObject", {"uuid": "f_rc", "baseObject": {"properties": {"map": {"filename": "/etc/passwd"}}}}),
        _rec("NetFlowObject", {"uuid": "n1", "remoteAddress": "10.0.0.5", "remotePort": 443}),
        _event("EVENT_OPEN", "bash", "f_rc", 1.0),
        _event("EVENT_CLONE", "bash", "ls", 2.0),
        _event("EVENT_OPEN", "ls", "f_rc", 2.5),  # before its exec: still named bash
        _event("EVENT_EXECUTE", "ls", "f_ls", 3.0),
        _event("EVENT_READ", "ls", "f_rc", 3.1),  # no counterpart in our trace
        _event("EVENT_OPEN", "ls", "f_rc", 3.2),
        _event("EVENT_CONNECT", "ls", "n1", 3.3),
        _event("EVENT_OPEN", "bash", "f_rc", 2000.0),  # after a 10-minute gap: a new session
        _event("EVENT_OPEN", "sshd", "f_rc", 4.0),  # sshd's own tree, separate from bash's
        _event("EVENT_OPEN", "ghost", "f_rc", 5.0),  # never declared
    ]
    src = tmp_path / "x.json"
    src.write_text("".join(lines))
    counts = convert(str(src), str(tmp_path / "out"), "t", min_events=1)
    assert counts == {"events": 8, "written": 3, "too_small": 0, "unknown_subject": 1}

    sessions = [load_run(r) for r in find_runs(str(tmp_path / "out"))]
    by_first = {s.events[0].ts: s for s in sessions}
    tree = by_first[1 * S]
    got = [(e.kind, e.pid, e.comm, e.a1, e.a2) for e in tree.events]
    assert got == [
        ("open", 1000, "bash", "/etc/passwd", ""),
        ("fork", 1000, "bash", "1001", "bash"),
        ("open", 1001, "bash", "/etc/passwd", ""),
        ("exec", 1001, "ls", "/bin/ls", ""),
        ("open", 1001, "ls", "/etc/passwd", ""),
        ("connect", 1001, "ls", "inet:10.0.0.5:443", ""),
    ]
    assert tree.workload == "tc_t_bash" and tree.label == "benign"
    assert by_first[4 * S].workload == "tc_t_sshd"
    assert len(by_first[2000 * S].events) == 1
