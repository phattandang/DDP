"""Convert DARPA Transparent Computing (CDM 18 JSON) Linux traces into our sessions (no torch).

A second source of unlabelled pretraining data (docs/public-data.md): other machines, other
users, other years than the harvester. DARPA released the TC Engagement 3 data in the public
domain; THEIA and TRACE are its Linux performers. Their records are CDM: Subjects (processes),
FileObjects, NetFlowObjects, and Events between them. Only what our tracer also records is
kept, in our tracer's conventions (scripts/ebpf/trace.bt):

  EVENT_CLONE, EVENT_FORK -> fork  a1 child pid, a2 parent comm
  EVENT_EXECUTE  -> exec     a1 executed path; comm becomes its basename from here on
  EVENT_OPEN     -> open     a1 path
  EVENT_CREATE_OBJECT -> open  TRACE's opens that create the file
  EVENT_CONNECT  -> connect  a1 inet:ADDR:PORT, inet6:[ADDR]:PORT or unix:PATH
  EVENT_EXIT     -> exit     TRACE only

Reads, writes, mmaps and message events have no counterpart and are dropped. Neither performer
records name lookups and THEIA records no exits: source differences a model can notice,
documented and left in.

TRACE differs from THEIA in two more ways. It splits processes into units (loop iterations),
whose events belong to the process above them. And an exec makes a new Subject with the same
pid: the event goes from the old Subject to the new one, and the executed files come just
before it as EVENT_LOADLIBRARY of the new one.

Sessions follow the organic recorder's rules: a process tree (cut below init and the login and
scheduling daemons), split at idle gaps and capped in length. Streaming, two passes: objects
first (they can be declared after the events that use them), then events.
"""

from __future__ import annotations

import json
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event

SPLIT_BELOW = {"init", "systemd", "kthreadd", "sshd", "cron", "crond", "atd", "login", "xinetd",
               "inetd", "lightdm", "gdm", "gdm3", "screen", "tmux"}  # fmt: skip
UUID = "com.bbn.tc.schema.avro.cdm18.UUID"
KINDS = {"EVENT_CLONE": "fork", "EVENT_FORK": "fork", "EVENT_EXECUTE": "exec",
         "EVENT_OPEN": "open", "EVENT_CREATE_OBJECT": "open", "EVENT_CONNECT": "connect",
         "EVENT_EXIT": "exit", "EVENT_LOADLIBRARY": "load"}  # fmt: skip
# Most records are reads and writes: lines without one of these are skipped before parsing.
EVENT_LINE = re.compile("|".join(KINDS).encode())
OBJECT_LINE = re.compile(rb"Subject\"|FileObject|NetFlowObject")
MAX_STR = 200  # BPFTRACE_MAX_STRLEN: longer strings come out cut, ending in ".."


def _cut(s: str) -> str:
    return s if len(s) < MAX_STR else s[: MAX_STR - 3] + ".."


def _comm(path: str) -> str:
    return path.rsplit("/", 1)[-1][:15]


def _ref(v) -> str | None:
    if isinstance(v, dict):
        v = v.get(UUID)
    return v if isinstance(v, str) and v != "00000000-0000-0000-0000-000000000000" else None


def _str(v) -> str | None:
    if isinstance(v, dict):
        v = v.get("string")
    return v if isinstance(v, str) else None


def records(path: str, wanted: re.Pattern) -> Iterator[tuple[str, dict]]:
    """(record type, body) for the CDM records whose line matches, of a .json.tar.gz or .json."""

    def lines():
        if path.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(path, "r:*") as tar:
                for m in tar:
                    if m.isfile() and ".json" in m.name:
                        yield from tar.extractfile(m)
        else:
            with open(path, "rb") as f:
                yield from f

    for line in lines():
        if not wanted.search(line):
            continue
        datum = json.loads(line).get("datum", {})
        for k, v in datum.items():
            yield k.rsplit(".", 1)[-1], v


class _Proc:
    __slots__ = ("pid", "parent", "path", "name", "comm", "root")

    def __init__(self, pid: int, parent: str | None, path: str, name: str | None = None):
        self.pid, self.parent, self.path = pid, parent, path
        self.name = self.comm = (name or _comm(path))[:15]  # as declared; comm changes later
        self.root: str | None = None


def _executed(loads: list[str], proc: _Proc) -> str:
    """The program among the files an exec loaded (its interpreter and ld.so are there too)."""
    named = [x for x in loads if _comm(x) == proc.name]
    other = [x for x in loads if not _comm(x).startswith("ld-")]
    return (named or other or [proc.path or proc.name])[-1]


def _objects(path: str) -> tuple[dict[str, _Proc], dict[str, str], dict[str, str], dict[str, str]]:
    procs: dict[str, _Proc] = {}
    files: dict[str, str] = {}
    flows: dict[str, str] = {}
    units: dict[str, str] = {}
    for t, v in records(path, OBJECT_LINE):
        if t == "Subject" and v.get("type") == "SUBJECT_UNIT":
            units[v["uuid"]] = _ref(v.get("parentSubject")) or ""
        elif t == "Subject" and v.get("type") == "SUBJECT_PROCESS":
            props = (v.get("properties") or {}).get("map") or {}
            pid = int(props.get("tgid") or v.get("cid") or 0)
            exe = props.get("path") or (_str(v.get("cmdLine")) or "").split(" ")[0]
            procs[v["uuid"]] = _Proc(pid, _ref(v.get("parentSubject")), exe, props.get("name"))
        elif t == "FileObject":
            name = (((v.get("baseObject") or {}).get("properties") or {}).get("map") or {}).get(
                "filename"
            )
            if name:
                files[v["uuid"]] = name
        elif t == "NetFlowObject":
            addr, port = v.get("remoteAddress"), v.get("remotePort")
            if addr and port is not None:
                flows[v["uuid"]] = f"inet6:[{addr}]:{port}" if ":" in addr else f"inet:{addr}:{port}"
    return procs, files, flows, units


def _root(uid: str, procs: dict[str, _Proc]) -> str:
    """The highest ancestor still below init or a login/scheduling daemon."""
    chain = []
    cur = uid
    while True:
        p = procs[cur]
        if p.root is not None:
            root = p.root
            break
        chain.append(cur)
        parent = procs.get(p.parent) if p.parent else None
        if parent is None or parent.pid <= 1 or parent.comm in SPLIT_BELOW or len(chain) > 500:
            root = cur
            break
        cur = p.parent
    for c in chain:
        procs[c].root = root
    return root


class _Segment:
    __slots__ = ("events", "start", "last")

    def __init__(self, ts: int):
        self.events: list[Event] = []
        self.start = self.last = ts


def convert(path: str, out_dir: str, source: str, gap_s: float = 600, max_s: float = 3600,
            min_events: int = 50) -> dict:  # fmt: skip
    """Write one run directory per session of a CDM file; return counts."""
    procs, files, flows, units = _objects(path)

    def owner(v) -> str:  # a unit's events belong to its process
        uid = _ref(v) or ""
        while uid in units:
            uid = units[uid]
        return uid

    out = Path(out_dir)
    gap, cap = int(gap_s * 1e9), int(max_s * 1e9)
    open_: dict[str, _Segment] = {}
    counts = {"events": 0, "written": 0, "too_small": 0, "unknown_subject": 0}
    n_seg = 0

    def flush(root: str, seg: _Segment) -> None:
        nonlocal n_seg
        if len(seg.events) < min_events:
            counts["too_small"] += 1
            return
        n_seg += 1
        evs = sorted(seg.events, key=lambda e: e.ts)
        rp = procs[root]
        # its program as declared: comm drifts with clones
        name = re.sub(r"[^\w.+-]", "_", rp.name) or "proc"
        run_id = f"tc_{source}_{n_seg:06d}_{name}"
        run = out / run_id
        run.mkdir(parents=True, exist_ok=True)
        (run / "trace.tsv").write_text("".join(format_event(e) for e in evs), encoding="utf-8")
        meta = {"run_id": run_id, "label": "benign", "category": "other",
                "workload": f"tc_{source}_{name}", "host": f"tc_{source}",
                "preselected": True, "t_start_ns": evs[0].ts, "t_end_ns": evs[-1].ts,
                "extra": {"source": "darpa_tc_e3", "file": Path(path).name, "root_exe": rp.path,
                          "processes": len({e.pid for e in evs})}}  # fmt: skip
        (run / "meta.json").write_text(json.dumps(meta, indent=2))
        counts["written"] += 1

    last_sweep = 0
    loads: dict[str, list[str]] = {}  # files loaded by a TRACE Subject before its exec event
    for t, v in records(path, EVENT_LINE):
        kind = KINDS.get(v.get("type")) if t == "Event" else None
        if kind is None:
            continue
        uid = owner(v.get("subject"))
        p = procs.get(uid)
        if p is None:
            counts["unknown_subject"] += 1
            continue
        ts = int(v["timestampNanos"])
        tid = (v.get("threadId") or {}).get("int", p.pid)
        obj = _ref(v.get("predicateObject")) or ""
        given = _str(v.get("predicateObjectPath"))
        ev = None
        if kind == "load":
            if given:
                loads.setdefault(uid, []).append(given)
        elif kind == "fork":
            child = procs.get(obj)
            if child is not None:
                child.comm = p.comm  # until it execs, a child carries its parent's name
                ev = Event(ts, "fork", p.pid, tid, p.comm, str(child.pid), p.comm)
        elif kind == "exec" and obj in procs:  # TRACE: the process goes on as a new Subject
            new = procs[obj]
            new.root = _root(uid, procs)
            exe = _executed(loads.pop(obj, []), new)
            new.comm = new.name
            ev = Event(ts, "exec", new.pid, tid, new.comm, _cut(exe))
        elif kind == "exec":
            exe = files.get(obj) or given
            if exe is None:
                cmd = ((v.get("properties") or {}).get("map") or {}).get("cmdLine", "")
                exe = cmd.split(" ")[0]
            if exe:
                p.comm = _comm(exe)
                ev = Event(ts, "exec", p.pid, tid, p.comm, _cut(exe))
        elif kind == "open":
            fp = files.get(obj) or given
            if fp:
                ev = Event(ts, "open", p.pid, tid, p.comm, _cut(fp))
        elif kind == "exit":
            ev = Event(ts, "exit", p.pid, p.pid, p.comm)  # the process itself, not a thread
        else:
            dest = flows.get(obj) or (f"unix:{_cut(given)}" if given else None)
            if dest:
                ev = Event(ts, "connect", p.pid, tid, p.comm, dest)
        if ev is None:
            continue
        counts["events"] += 1
        root = _root(uid, procs)
        seg = open_.get(root)
        if seg is not None and (ts - seg.last > gap or ts - seg.start > cap):
            flush(root, open_.pop(root))
            seg = None
        if seg is None:
            seg = open_[root] = _Segment(ts)
        seg.events.append(ev)
        seg.last = max(seg.last, ts)
        if ts - last_sweep > gap:  # close idle trees so memory stays bounded on big files
            last_sweep = ts
            for r in [r for r, s in open_.items() if ts - s.last > gap]:
                flush(r, open_.pop(r))
    for r, s in open_.items():
        flush(r, s)
    return counts
