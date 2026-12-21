"""Convert DARPA Transparent Computing (CDM 18 JSON) Linux traces into our sessions (no torch).

A second source of unlabelled pretraining data (docs/public-data.md): other machines, other
users, other years than the harvester. DARPA released the TC Engagement 3 data in the public
domain; THEIA and TRACE are its Linux performers. Their records are CDM: Subjects (processes),
FileObjects, NetFlowObjects, and Events between them. Only what our tracer also records is
kept, in our tracer's conventions (scripts/ebpf/trace.bt):

  EVENT_CLONE    -> fork     a1 child pid, a2 parent comm
  EVENT_EXECUTE  -> exec     a1 executed path; comm becomes its basename from here on
  EVENT_OPEN     -> open     a1 path
  EVENT_CONNECT  -> connect  a1 inet:ADDR:PORT or inet6:[ADDR]:PORT

Reads, writes, mmaps and message events have no counterpart and are dropped. CDM has no
process exit and no name lookups, so converted sessions have neither: a source difference a
model can notice, documented and left in.

Sessions follow the organic recorder's rules: a process tree (cut below init and the login and
scheduling daemons), split at idle gaps and capped in length. Streaming, two passes: objects
first (they can be declared after the events that use them), then events.
"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Iterator
from pathlib import Path

from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event

SPLIT_BELOW = {"init", "systemd", "kthreadd", "sshd", "cron", "crond", "atd", "login", "xinetd",
               "inetd", "lightdm", "gdm", "gdm3", "screen", "tmux"}  # fmt: skip
UUID = "com.bbn.tc.schema.avro.cdm18.UUID"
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


def records(path: str) -> Iterator[tuple[str, dict]]:
    """(record type, body) for every CDM record of a .json.tar.gz, or of a plain .json file."""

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
        datum = json.loads(line).get("datum", {})
        for k, v in datum.items():
            yield k.rsplit(".", 1)[-1], v


class _Proc:
    __slots__ = ("pid", "parent", "path", "comm", "root")

    def __init__(self, pid: int, parent: str | None, path: str):
        self.pid, self.parent, self.path = pid, parent, path
        self.comm = _comm(path)
        self.root: str | None = None


def _objects(path: str) -> tuple[dict[str, _Proc], dict[str, str], dict[str, str]]:
    procs: dict[str, _Proc] = {}
    files: dict[str, str] = {}
    flows: dict[str, str] = {}
    for t, v in records(path):
        if t == "Subject" and v.get("type") == "SUBJECT_PROCESS":
            props = (v.get("properties") or {}).get("map") or {}
            pid = int(props.get("tgid") or v.get("cid") or 0)
            exe = props.get("path") or (_str(v.get("cmdLine")) or "").split(" ")[0]
            procs[v["uuid"]] = _Proc(pid, _ref(v.get("parentSubject")), exe)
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
    return procs, files, flows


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
    procs, files, flows = _objects(path)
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
        name = _comm(rp.path) or "proc"  # its program as declared: comm drifts with clones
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
    for t, v in records(path):
        if t != "Event":
            continue
        kind = v.get("type")
        if kind not in ("EVENT_CLONE", "EVENT_EXECUTE", "EVENT_OPEN", "EVENT_CONNECT"):
            continue
        p = procs.get(_ref(v.get("subject")) or "")
        if p is None:
            counts["unknown_subject"] += 1
            continue
        ts = int(v["timestampNanos"])
        tid = (v.get("threadId") or {}).get("int", p.pid)
        obj = _ref(v.get("predicateObject"))
        ev = None
        if kind == "EVENT_CLONE":
            child = procs.get(obj or "")
            if child is not None:
                child.comm = p.comm  # until it execs, a child carries its parent's name
                ev = Event(ts, "fork", p.pid, tid, p.comm, str(child.pid), p.comm)
        elif kind == "EVENT_EXECUTE":
            exe = files.get(obj or "") or _str(v.get("predicateObjectPath"))
            if exe is None:
                cmd = ((v.get("properties") or {}).get("map") or {}).get("cmdLine", "")
                exe = cmd.split(" ")[0]
            if exe:
                p.comm = _comm(exe)
                ev = Event(ts, "exec", p.pid, tid, p.comm, _cut(exe))
        elif kind == "EVENT_OPEN":
            fp = files.get(obj or "") or _str(v.get("predicateObjectPath"))
            if fp:
                ev = Event(ts, "open", p.pid, tid, p.comm, _cut(fp))
        else:
            dest = flows.get(obj or "")
            if dest:
                ev = Event(ts, "connect", p.pid, tid, p.comm, dest)
        if ev is None:
            continue
        counts["events"] += 1
        root = _root(_ref(v.get("subject")), procs)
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
