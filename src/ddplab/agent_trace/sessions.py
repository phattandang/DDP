"""Turn a raw trace plus run metadata into a Session (no torch).

A run is launched by `agent-trace collect`, which records the root pid and a monotonic time
window. The session is every event from that pid and its descendants inside the window. Tracking
uses fork events, so unrelated system activity captured by the global trace is dropped.
"""

from __future__ import annotations

import json
import os
import warnings

from ddplab.agent_trace.parse import parse_trace
from ddplab.agent_trace.schema import Event, Session

MARKER_DIR = "/ddp-lab-root-marker"  # never exists; the open attempt is only there to be traced


def root_marker(run_id: str) -> str:
    """Path the workload's root process tries to open right before exec (see collect.py)."""
    return f"{MARKER_DIR}/{run_id}"


def resolve_root_pid(events: list[Event], meta: dict) -> int:
    """The workload's root pid as the kernel trace reports it.

    The collector's view of pids can differ from the trace's: in WSL2 and in containers the
    collector runs in a nested pid namespace, while bpftrace reports pids from the initial
    namespace, and there is no way to translate from inside. So the collector's child opens a
    unique marker path just before exec, and the pid on that traced open is the root.
    Runs without a marker (older or synthetic runs) use meta["root_pid"].
    """
    marker = meta.get("root_marker")
    if not marker:
        return meta["root_pid"]
    for e in events:
        if e.kind == "open" and e.a1 == marker and meta["t_start_ns"] <= e.ts <= meta["t_end_ns"]:
            return e.pid
    warnings.warn(
        f"{meta.get('run_id', '?')}: root marker not in trace (lost events?); "
        "falling back to meta root_pid, which is wrong inside a pid namespace",
        stacklevel=2,
    )
    return meta["root_pid"]


def extract_descendants(
    events: list[Event], root_pid: int, t_start: int, t_end: int
) -> list[Event]:
    tracked = {root_pid}
    out: list[Event] = []
    for e in sorted(events, key=lambda x: x.ts):
        if e.ts < t_start:
            continue
        if e.ts > t_end:
            break
        if e.pid in tracked:
            out.append(e)
            if e.kind == "fork":
                try:
                    tracked.add(int(e.a1))
                except ValueError:
                    pass
    return out


def load_run(run_dir: str) -> Session:
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    events = parse_trace(os.path.join(run_dir, "trace.tsv"))
    root = resolve_root_pid(events, meta)
    kept = extract_descendants(events, root, meta["t_start_ns"], meta["t_end_ns"])
    marker = meta.get("root_marker")
    kept = [e for e in kept if not (e.kind == "open" and e.a1 == marker)]  # collector artifact
    return Session(
        session_id=meta.get("run_id", os.path.basename(run_dir.rstrip("/"))),
        label=meta["label"],
        category=meta["category"],
        workload=meta["workload"],
        host=meta.get("host", "unknown"),
        events=kept,
    )


def find_runs(raw_dir: str) -> list[str]:
    runs = []
    for name in sorted(os.listdir(raw_dir)):
        path = os.path.join(raw_dir, name)
        if os.path.isfile(os.path.join(path, "meta.json")) and os.path.isfile(
            os.path.join(path, "trace.tsv")
        ):
            runs.append(path)
    return runs


def windows(n_tokens: int, max_len: int, stride: int) -> list[tuple[int, int]]:
    """Start/end offsets covering a sequence of n_tokens with overlapping windows."""
    if n_tokens <= max_len:
        return [(0, n_tokens)]
    spans = []
    start = 0
    while True:
        end = min(start + max_len, n_tokens)
        spans.append((start, end))
        if end == n_tokens:
            break
        start += stride
    return spans
