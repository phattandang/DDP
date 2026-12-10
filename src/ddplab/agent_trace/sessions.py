"""Turn a raw trace plus run metadata into a Session (no torch).

A run is launched by `agent-trace collect`, which records the root pid and a monotonic time
window. The session is every event from that pid and its descendants inside the window. Tracking
uses fork events, so unrelated system activity captured by the global trace is dropped.
"""

from __future__ import annotations

import json
import os

from ddplab.agent_trace.parse import parse_trace
from ddplab.agent_trace.schema import Event, Session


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
    kept = extract_descendants(events, meta["root_pid"], meta["t_start_ns"], meta["t_end_ns"])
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
