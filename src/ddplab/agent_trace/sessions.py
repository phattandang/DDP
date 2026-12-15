"""Turn a raw trace plus run metadata into a Session (no torch).

A run is launched by `agent-trace collect`, which records the root pid and a monotonic time
window. The session is every event from that pid and its descendants inside the window. Tracking
uses fork events, so unrelated system activity captured by the global trace is dropped.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings

from ddplab.agent_trace.network import annotate_network
from ddplab.agent_trace.parse import parse_trace
from ddplab.agent_trace.schema import Event, Session

MARKER_DIR = "/ddp-lab-root-marker"  # never exists; the open attempt is only there to be traced


def root_marker(run_id: str) -> str:
    """Path the workload's root process tries to open right before exec (see collect.py).

    A short hash of the run id rather than the id itself: bpftrace cuts long strings, and a cut
    marker no longer matches (the first real agent run was lost that way).
    """
    return f"{MARKER_DIR}/{hashlib.sha1(run_id.encode()).hexdigest()[:12]}"


def _marker_matches(path: str, marker: str) -> bool:
    """Exact match, or a marker that bpftrace cut off ("<first chars>..") but still long enough
    to be unambiguous: runs are collected one at a time and matched inside their time window."""
    if path == marker:
        return True
    stem = path[:-2]
    return path.endswith("..") and len(stem) >= len(MARKER_DIR) + 9 and marker.startswith(stem)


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
        in_window = meta["t_start_ns"] <= e.ts <= meta["t_end_ns"]
        if e.kind == "open" and in_window and _marker_matches(e.a1, marker):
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


LAUNCHER_SUDO_ENV = "sudo-env"  # meta["launcher"] written by `collect --as-user`


def strip_launcher(events: list[Event], run_id: str = "?") -> list[Event]:
    """Drop the `sudo -u USER env -C DIR CMD` launcher that `collect --as-user` adds.

    The launcher is sudo (about 200 opens and 10 unix-socket connects for its config, PAM and the
    user database), a sudo child that relays the terminal, then env, which changes directory and
    execs CMD in its own process. All of it is identical in every session, agent or benign, and
    it would dominate short sessions. The workload proper starts at the exec that replaces env:
    keep that process from that exec on, plus its descendants. If the expected execs are missing
    (lost events), return nothing so the run is skipped instead of kept with the launcher in it.
    """
    env_i = next(
        (i for i, e in enumerate(events) if e.kind == "exec" and e.a1.endswith("/env")), None
    )
    target = None
    if env_i is not None:
        env_pid = events[env_i].pid
        target = next(
            (e for e in events[env_i + 1 :] if e.kind == "exec" and e.pid == env_pid), None
        )
    if target is None:
        warnings.warn(f"{run_id}: launcher execs not found in trace; dropping run", stacklevel=2)
        return []
    return extract_descendants(events, target.pid, target.ts, events[-1].ts)


def load_run(run_dir: str) -> Session:
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    events = parse_trace(os.path.join(run_dir, "trace.tsv"))
    if meta.get("preselected"):  # organic.py already cut out exactly this session's events
        kept = events
    else:
        root = resolve_root_pid(events, meta)
        kept = extract_descendants(events, root, meta["t_start_ns"], meta["t_end_ns"])
    marker = meta.get("root_marker")
    if marker:  # drop the collector's marker open, an artifact of collection
        kept = [e for e in kept if not (e.kind == "open" and _marker_matches(e.a1, marker))]
    if meta.get("launcher") == LAUNCHER_SUDO_ENV:
        kept = strip_launcher(kept, meta.get("run_id", "?"))
    kept = annotate_network(kept)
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
