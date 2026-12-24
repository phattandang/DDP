"""Cut the organic recorder's traces into labelled runs (no torch).

The recorder (scripts/organic/recorder.py, docs/organic.md) runs trace.bt all the time, plus a
"who" line at every exec with the user id and terminal (scripts/organic/who.bt), into hourly
files. This module turns them into run directories that load_sessions reads like collected runs.

Labels come from the process tree, never from what a model reads:
- agent: a process of the owner that is an agent CLI (AGENT_PROGRAMS, by exec name or by the
  name it gives itself), with everything it starts. An agent inside another agent belongs to
  the outer one; an agent started from a terminal is its own session, cut out of the terminal's.
- benign, category "shell": an interactive shell of the owner, with everything it starts except
  agent subtrees. Interactive means it read a shell history file, which a terminal's shell does
  at startup and a script or a command sent in from Windows (`wsl -- ...`) does not. (Commands
  sent from Windows do get a terminal, so the terminal cannot tell them apart.)
Everything else is left out: other users (ddpwork's scripted runs), root and system services,
the owner's non-interactive processes, and processes whose start the recorder did not see
(started before it attached, or while it was paused).

Each root's events are cut into segments at idle gaps of at least gap_s and at most max_s long.
Segments with fewer than min_events events are dropped, and a segment of the running boot is
written only once it is closed (gap_s of quiet after it, by the trace's latest event). History
file opens are dropped from every session: they are how human sessions are found, so they must
not be in what a model reads.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ddplab.agent_trace.parse import parse_line
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.tokenization import _exec_name

EXTRACTOR_VERSION = 1
AGENT_PROGRAMS = frozenset({"claude", "codex", "opencode"})
SHELLS = frozenset({"bash", "zsh", "fish"})
HISTORY_FILES = (".bash_history", ".zsh_history", ".local/share/fish/fish_history")
HEADER = "#ddp-organic"
_FILE_RE = re.compile(r"^\d{8}T\d{6}_[0-9a-f]{8}(_\d+)?\.tsv(\.gz)?$")


@dataclass
class TraceFile:
    path: Path
    boot_id: str
    wall_minus_mono: int  # add to a trace (monotonic) time to get wall-clock ns


@dataclass
class Proc:
    index: int  # creation order; the same in both passes over a boot
    pid: int
    start: int
    parent: Proc | None = None
    seen_start: bool = True  # False: already running when first seen
    uid: int | None = None
    tty: str = ""
    program: str = ""
    agent: bool = False
    interactive: bool = False


@dataclass
class _Segment:
    root: Proc
    label: str
    offset: int
    first: int
    last: int
    lines: list[str] = field(default_factory=list)
    pids: set[int] = field(default_factory=set)
    dirs: Counter = field(default_factory=Counter)


def _open_text(path: Path):
    if path.suffix != ".gz":
        try:
            return open(path, encoding="utf-8", errors="replace")
        except FileNotFoundError:  # the recorder rotated and compressed it since it was listed
            path = path.with_name(path.name + ".gz")
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")


def _read_header(path: Path) -> TraceFile | None:
    try:
        with _open_text(path) as f:
            first = f.readline()
    except (OSError, EOFError):
        return None
    if not first.startswith(HEADER):
        return None
    kv = dict(x.split("=", 1) for x in first.rstrip("\n").split("\t")[1:] if "=" in x)
    return TraceFile(path, kv["boot_id"], int(kv["wall_ns"]) - int(kv["mono_ns"]))


def trace_files(traces_dir: str) -> dict[str, list[TraceFile]]:
    """The recorder's files by boot id, in time order (names start with the UTC open time)."""
    by_boot: dict[str, list[TraceFile]] = {}
    for p in sorted(Path(traces_dir).iterdir(), key=lambda p: p.name):
        if _FILE_RE.match(p.name) and (tf := _read_header(p)) is not None:
            by_boot.setdefault(tf.boot_id, []).append(tf)
    return by_boot


def parse_who(line: str) -> tuple[int, int, int, str] | None:
    """(ts, pid, uid, tty) of a who line, else None."""
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 6 or parts[1] != "who":
        return None
    try:
        return int(parts[0]), int(parts[2]), int(parts[5]), parts[6] if len(parts) > 6 else ""
    except ValueError:
        return None


def _rows(files: list[TraceFile]) -> Iterator[tuple[int, str, Event | None, tuple | None, int]]:
    """(ts, line, event, who, wall offset) for every line of a boot, time-ordered per file.

    Per-CPU buffers deliver lines slightly out of order; sorting one file at a time keeps memory
    to an hour of trace, and only lines within a fraction of a second of a file boundary can stay
    out of order.
    """
    for tf in files:
        rows = []
        with _open_text(tf.path) as f:
            for line in f:
                ev = parse_line(line)
                if ev is not None:
                    rows.append((ev.ts, line, ev, None))
                elif (who := parse_who(line)) is not None:
                    rows.append((who[0], line, None, who[1:]))
        rows.sort(key=lambda r: r[0])
        for ts, line, ev, who in rows:
            yield ts, line, ev, who, tf.wall_minus_mono


class _Tree:
    """The processes of one boot, followed through fork events (pid numbers get reused)."""

    def __init__(self, history: frozenset[str]):
        self.current: dict[int, Proc] = {}
        self.created: list[Proc] = []
        self.history = history

    def _new(self, pid: int, ts: int, **kw) -> Proc:
        p = Proc(len(self.created), pid, ts, **kw)
        self.current[pid] = p
        self.created.append(p)
        return p

    def get(self, pid: int, ts: int) -> Proc:
        p = self.current.get(pid)
        return p if p is not None else self._new(pid, ts, seen_start=False)

    def observe(self, ts: int, ev: Event | None, who: tuple | None) -> Proc:
        if who is not None:
            pid, uid, tty = who
            p = self.get(pid, ts)
            p.uid, p.tty = uid, tty
            return p
        p = self.get(ev.pid, ts)
        if ev.kind == "fork" and ev.a1.isdigit():
            # threads come through here too; their tid never acts as a pid, so they stay inert
            self._new(int(ev.a1), ts, parent=p, uid=p.uid, tty=p.tty, program=p.program)
        elif ev.kind == "exec":
            p.program = _exec_name(ev.a1)
            p.agent = p.agent or p.program in AGENT_PROGRAMS
        elif ev.kind == "open" and ev.a1 in self.history:
            p.interactive = True
        if ev.comm in AGENT_PROGRAMS:  # an npm-installed CLI renames its node process
            p.agent = True
        return p


def assign_roots(created: list[Proc], owner_uid: int) -> list[tuple[Proc | None, str]]:
    """For every process (by index): its session root and label ("agent", "shell" or "").

    Parents are created before their children, so one pass in creation order sees every
    parent's root first. The outermost agent wins; failing that, the outermost interactive shell.
    An agent started from the owner's terminal is an agent session whoever it runs as (a
    scripted run started by hand runs the agent as ddpwork).
    """
    roots: list[tuple[Proc | None, str]] = []
    for p in created:
        up = roots[p.parent.index] if p.parent is not None else (None, "")
        owned = p.uid == owner_uid and p.seen_start
        if up[1] == "agent":
            roots.append(up)
        elif p.agent and p.seen_start and (owned or up[1] == "shell"):
            roots.append((p, "agent"))
        elif up[1] == "shell":
            roots.append(up)
        elif owned and p.interactive and p.program in SHELLS:
            roots.append((p, "shell"))
        else:
            roots.append((None, ""))
    return roots


def _work_dir(path: str, home: str) -> str | None:
    """Two path components that name a project: ~/code/<repo> -> code/<repo>, /mnt/d/a/b."""
    if path.startswith(home + "/"):
        parts = path[len(home) + 1 :].split("/")
        if len(parts) >= 3 and not parts[0].startswith("."):
            return "/".join(parts[:2])
    elif path.startswith("/mnt/") and path.count("/") >= 5:
        return "/".join(path.split("/")[1:5])
    return None


def _write_segment(seg: _Segment, out_dir: Path, boot_id: str, rules: dict) -> str | None:
    start_wall = seg.first + seg.offset
    stamp = datetime.fromtimestamp(start_wall / 1e9, timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_id = f"organic_{boot_id[:8]}_{stamp}_{seg.root.pid}_{seg.label}"
    run = out_dir / run_id
    if (run / "meta.json").exists():
        return None
    repo = seg.dirs.most_common(1)[0][0] if seg.dirs else "unknown"
    program = seg.root.program if seg.label == "agent" else "shell"
    meta = {
        "run_id": run_id,
        "label": "agent" if seg.label == "agent" else "benign",
        "category": "agent" if seg.label == "agent" else "shell",
        "workload": f"organic_{program}_{repo.rsplit('/', 1)[-1]}",
        "host": "organic",
        "preselected": True,  # trace.tsv holds exactly this session's events (sessions.load_run)
        "t_start_ns": seg.first,
        "t_end_ns": seg.last,
        "t_start_wall_ns": start_wall,
        "t_end_wall_ns": seg.last + seg.offset,
        "boot_id": boot_id,
        "extra": {
            "source": "organic",
            "root_program": seg.root.program,
            "root_tty": seg.root.tty,
            "repo": repo,
            "processes": len(seg.pids),
            "events": len(seg.lines),
            "rules": rules,
        },
    }
    run.mkdir(parents=True, exist_ok=True)
    (run / "trace.tsv").write_text("".join(seg.lines), encoding="utf-8")
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    return run_id


def extract(
    traces_dir: str,
    out_dir: str,
    owner_uid: int,
    home: str,
    gap_s: float = 600,
    max_s: float = 3600,
    min_events: int = 50,
    current_boot: str | None = None,
) -> dict:
    """Write every closed session segment of the owner to out_dir; return counts.

    Runs that already exist are kept as they are, so it can be rerun as more traces arrive.
    current_boot (default: this kernel's boot id) is the boot whose last segments may still grow.
    """
    if current_boot is None:
        try:
            current_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        except OSError:
            current_boot = ""
    history = frozenset(f"{home}/{h}" for h in HISTORY_FILES)
    gap, cap = int(gap_s * 1e9), int(max_s * 1e9)
    rules = {"version": EXTRACTOR_VERSION, "gap_s": gap_s, "max_s": max_s, "min_events": min_events}
    out = Path(out_dir)
    counts = Counter()
    for boot_id, files in trace_files(traces_dir).items():
        tree = _Tree(history)
        for ts, _line, ev, who, _off in _rows(files):
            tree.observe(ts, ev, who)
        roots = assign_roots(tree.created, owner_uid)

        replay, active, end = _Tree(history), {}, 0

        def close(seg: _Segment, boot_id: str = boot_id) -> None:
            if len(seg.lines) < min_events:
                counts["dropped_small"] += 1
            elif _write_segment(seg, out, boot_id, rules) is None:
                counts["existing"] += 1
            else:
                counts[seg.label] += 1

        for ts, line, ev, who, off in _rows(files):
            p = replay.observe(ts, ev, who)
            end = max(end, ts)
            if ev is None:
                continue
            counts["events"] += 1
            root, label = roots[p.index]
            if root is None or (ev.kind == "open" and ev.a1 in history):
                continue
            counts["kept_events"] += 1
            seg = active.get(root.index)
            if seg is not None and (ts - seg.last >= gap or ts - seg.first >= cap):
                close(seg)
                seg = None
            if seg is None:
                seg = active[root.index] = _Segment(root, label, off, ts, ts)
            seg.lines.append(line)
            seg.last = ts
            seg.pids.add(ev.pid)
            if ev.kind == "open" and (d := _work_dir(ev.a1, home)) is not None:
                seg.dirs[d] += 1
        for seg in active.values():
            if boot_id != current_boot or end - seg.last >= gap:
                close(seg)
            else:
                counts["still_open"] += 1
    return dict(counts)
