"""Cut the harvester's sessions out of the organic recorder's traces (no torch).

The harvester (scripts/harvest/harvester.py, docs/harvest.md) runs open-source builds and tests
in a sandbox and logs one record per session in runs.jsonl: the root marker its child opened
right before exec, the monotonic time window and the boot id. The recorder traced everything,
so a session is found as in sessions.load_run: the pid that opened the marker inside the window,
its descendants through fork events, minus the launcher (setpriv and env, as strip_launcher
drops `sudo -u ... env`). Streaming, so a day of trace needs little memory.

Sessions are unlabelled pretraining data, written as benign runs: label "benign", category by
task (setup is install, test/build/lint is ci, explore is batch), and workload = repository, so
group splits keep every session of one repository on the same side.
"""

from __future__ import annotations

import bisect
import json
from collections import Counter
from pathlib import Path

from ddplab.agent_trace.organic import _rows, trace_files
from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.sessions import _marker_matches, strip_launcher

CATEGORY = {"setup": "install", "test": "ci", "build": "ci", "lint": "ci", "explore": "batch"}


class _Open:
    """A session being cut out of the stream: its root once the marker shows, its process tree."""

    def __init__(self, rec: dict):
        self.rec = rec
        self.root: int | None = None
        self.tracked: set[int] = set()
        self.events: list[Event] = []
        self.offset = 0

    def feed(self, ev: Event, offset: int) -> None:
        if self.root is None:
            if ev.kind == "open" and _marker_matches(ev.a1, self.rec["root_marker"]):
                self.root, self.offset = ev.pid, offset
                self.tracked.add(ev.pid)
            return  # the marker open itself is an artifact of launching: not kept
        if ev.pid in self.tracked:
            self.events.append(ev)
            if ev.kind == "fork" and ev.a1.isdigit():
                self.tracked.add(int(ev.a1))


def _write(op: _Open, out: Path, counts: Counter) -> None:
    rec = op.rec
    if op.root is None:
        counts["no_marker"] += 1  # not traced: recorder paused or restarting, or events lost
        return
    events = strip_launcher(op.events, rec["run_id"])
    if not events:
        counts["no_launcher"] += 1
        return
    run = out / rec["run_id"]
    meta = {
        "run_id": rec["run_id"],
        "label": "benign",
        "category": CATEGORY.get(rec["task"], "batch"),
        "workload": "harvest_" + rec["repo"].replace("/", "__"),
        "host": "harvest",
        "preselected": True,  # trace.tsv holds exactly this session's events
        "t_start_ns": events[0].ts,
        "t_end_ns": events[-1].ts,
        "t_start_wall_ns": events[0].ts + op.offset,
        "boot_id": rec["boot_id"],
        "extra": {k: rec.get(k) for k in ("repo", "commit", "lang", "task", "exit_code",
                                          "timed_out", "note", "version")} | {"source": "harvest"},
    }  # fmt: skip
    run.mkdir(parents=True, exist_ok=True)
    (run / "trace.tsv").write_text("".join(format_event(e) for e in events), encoding="utf-8")
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    counts["written"] += 1


def extract_marked(traces_dir: str, runs_path: str, out_dir: str) -> dict:
    """Write one run directory per harvester record not yet extracted; return counts."""
    out = Path(out_dir)
    counts: Counter = Counter()
    recs = [json.loads(line) for line in Path(runs_path).read_text().splitlines() if line.strip()]
    files = trace_files(traces_dir)
    by_boot: dict[str, list[dict]] = {}
    for r in recs:
        if (out / r["run_id"] / "meta.json").exists():
            counts["existing"] += 1
        else:
            by_boot.setdefault(r["boot_id"], []).append(r)
    for boot, rs in by_boot.items():
        if boot not in files:
            counts["no_trace"] += len(rs)
            continue
        rs.sort(key=lambda r: r["t_start_ns"])
        starts = [r["t_start_ns"] for r in rs]
        active: dict[int, _Open] = {}
        done = 0  # records before this index have been written
        for ts, _line, ev, _who, off in _rows(files[boot]):
            if ev is None:
                continue
            while done < len(rs) and rs[done]["t_end_ns"] < ts:  # windows are sequential
                if done in active:
                    _write(active.pop(done), out, counts)
                else:
                    counts["no_marker"] += 1
                done += 1
            i = bisect.bisect_right(starts, ts) - 1
            if i >= done and ts <= rs[i]["t_end_ns"]:
                active.setdefault(i, _Open(rs[i])).feed(ev, off)
        for i in range(done, len(rs)):
            if i in active:
                _write(active.pop(i), out, counts)
            else:
                counts["no_marker"] += 1
    return dict(counts)
