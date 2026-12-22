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


def _trace_subject(uuid, pid, parent, name, kind="SUBJECT_PROCESS", cmd=None):
    return _rec("Subject", {"uuid": uuid, "type": kind, "cid": pid,
                            "parentSubject": {NS + "UUID": parent} if parent else None,
                            "cmdLine": {"string": cmd} if cmd else None,
                            "properties": {"map": {"name": name}}})  # fmt: skip


def _with_path(line, path):
    rec = json.loads(line)
    rec["datum"][NS + "Event"]["predicateObjectPath"] = {"string": path}
    return json.dumps(rec) + "\n"


def test_convert_follows_traces_units_and_new_subject_per_exec(tmp_path):
    lines = [
        _trace_subject("init", 1, None, "init"),
        _trace_subject("cron", 50, "init", "cron"),
        _trace_subject("job", 60, "cron", "cron"),
        _trace_subject("sh", 60, "cron", "00-header", cmd="/bin/sh /etc/00-header"),
        _trace_subject("unit", 60, "sh", "00-header", kind="SUBJECT_UNIT"),
        _trace_subject("kid", 61, "sh", "00-header"),
        _trace_subject("uname", 61, "sh", "uname", cmd="uname -r"),
        _with_path(_event("EVENT_OPEN", "job", "x", 1.0), "/etc/crontab"),
        _with_path(_event("EVENT_LOADLIBRARY", "sh", "x", 2.0), "/lib64/ld-linux-x86-64.so.2"),
        _with_path(_event("EVENT_LOADLIBRARY", "sh", "x", 2.0), "/bin/sh"),
        _event("EVENT_EXECUTE", "job", "sh", 2.0),
        _event("EVENT_FORK", "unit", "kid", 3.0),
        _with_path(_event("EVENT_LOADLIBRARY", "uname", "x", 4.0), "/lib64/ld-linux-x86-64.so.2"),
        _with_path(_event("EVENT_LOADLIBRARY", "uname", "x", 4.0), "/bin/uname"),
        _event("EVENT_EXECUTE", "kid", "uname", 4.0),
        _with_path(_event("EVENT_CREATE_OBJECT", "uname", "x", 4.5), "/tmp/new"),
        _with_path(_event("EVENT_CONNECT", "unit", "x", 5.0), "/dev/log"),
        _event("EVENT_EXIT", "uname", "uname", 6.0),
    ]
    src = tmp_path / "x.json"
    src.write_text("".join(lines))
    counts = convert(str(src), str(tmp_path / "out"), "t", min_events=1)
    assert counts == {"events": 7, "written": 1, "too_small": 0, "unknown_subject": 0}
    s = load_run(find_runs(str(tmp_path / "out"))[0])
    assert [(e.kind, e.pid, e.comm, e.a1) for e in s.events] == [
        ("open", 60, "cron", "/etc/crontab"),
        ("exec", 60, "00-header", "/bin/sh"),
        ("fork", 60, "00-header", "61"),
        ("exec", 61, "uname", "/bin/uname"),
        ("open", 61, "uname", "/tmp/new"),
        ("connect", 60, "00-header", "unix:/dev/log"),
        ("exit", 61, "uname", ""),
    ]
    assert s.workload == "tc_t_cron"
