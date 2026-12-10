"""Parse the tab separated output of scripts/ebpf/trace.bt (no torch)."""

from __future__ import annotations

from ddplab.agent_trace.schema import KINDS, Event


def parse_line(line: str) -> Event | None:
    """Return an Event, or None for banner lines, bpftrace warnings and malformed rows."""
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 5:
        return None
    try:
        ts, pid, tid = int(parts[0]), int(parts[2]), int(parts[3])
    except ValueError:
        return None
    kind = parts[1]
    if kind not in KINDS:
        return None
    if kind == "exit" and pid != tid:
        return None  # thread exit, not process exit
    a1 = parts[5] if len(parts) > 5 else ""
    a2 = parts[6] if len(parts) > 6 else ""
    return Event(ts=ts, kind=kind, pid=pid, tid=tid, comm=parts[4], a1=a1, a2=a2)


def parse_trace(path: str) -> list[Event]:
    events: list[Event] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            ev = parse_line(line)
            if ev is not None:
                events.append(ev)
    events.sort(key=lambda e: e.ts)
    return events


def format_event(e: Event) -> str:
    """Inverse of parse_line, used by the synthetic generator and tests."""
    return f"{e.ts}\t{e.kind}\t{e.pid}\t{e.tid}\t{e.comm}\t{e.a1}\t{e.a2}\n"
