"""Turn events into three aligned id streams: event type, acting process name, time gap (no torch).

Granularity is the main design decision here. Raw paths and arguments are far too high
cardinality, so paths are collapsed into coarse classes. Too coarse loses signal, too fine blows
up the vocabulary. Revisit path_class and event_detail when the first real traces arrive and
version the change (see docs/experiment-log.md).

Masks hide what a classifier should not be allowed to use, to test what it learns without it:
  none      tokens as traced.
  identity  the agent's own names (its program, its runtime's threads, its config files) are
            renamed to what a Node.js program calls the same thing. A placeholder such as
            "<agent>" would itself occur only in agent sessions and be just as good a shortcut;
            the Node.js names occur in benign sessions too, so the rename carries no label.
  launch    identity, and the steps of how commands are started are dropped from every session:
            login shell startup (profile files, the locale helpers profile.d runs) and env.
  neutral   launch, plus everything else that names an agent's vendor or program, in agent and
            benign sessions alike, so that a model trained on one agent can be tested on another:
            - Codex CLI's names are renamed to Node.js names too (CODEX_NAMES);
            - connects keep port and address class, not the host's class (llm, telemetry, pkg..);
            - name lookups are dropped: the trace sees only glibc's getaddrinfo, so whether a
              program's lookups show at all depends on how it was linked (Codex is static musl);
            - every home path outside the work tree is one class, home_other (config and state
              directories: .claude, .codex, .local, .cache, .gitconfig, the home itself);
            - absolute paths outside the known roots join sysfiles (Bun's certificate search
              under /System and /var/ssl, Claude Code's managed settings under /mnt/c);
            - programs that only report the platform (getconf, lsb_release, uname) are dropped
              with every process they start (Codex probes the OS at startup).
            Chosen after the Codex held-out test (docs/experiment-log.md, 2026-12-14) from the
            tokens that identified each agent, so Codex is not a clean test of this view.
            OpenCode is: only its program name was added (OPENCODE_NAMES), before it was traced.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable

from ddplab.agent_trace.network import connect_detail, host_class
from ddplab.agent_trace.schema import Event

N_DT_BUCKETS = 24
_RE_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_RE_HEX = re.compile(r"^[0-9a-f]{8,}$")
_RE_VERSION_SUFFIX = re.compile(r"\d+(\.\d+)*$")
_RE_INDEX_SUFFIX = re.compile(r"([.\s_-])\d.*$")
_WORK_EXTS = {
    "py", "js", "ts", "tsx", "jsx", "json", "md", "txt", "yaml", "yml", "toml",
    "lock", "sh", "c", "h", "rs", "go", "log", "pyc", "cfg", "ini", "html", "css",
}  # fmt: skip

MASKS = ("none", "identity", "launch", "neutral")

# Claude Code's names, after normalization, mapped to the Node.js name for the same role. Found in
# data/raw/v1 (docs/experiment-log.md, 2026-12-14): "exe" is the claude binary re-executing
# itself through /proc/self/exe; the rest are Bun's thread pool, DNS, I/O queue, HTTP client and
# garbage collector threads (the kernel keeps 15 characters of "...Collector Thread").
IDENTITY_NAMES = {
    "claude": "node",
    "claude.exe": "node",
    "exe": "node",
    "bun pool #": "libuv-worker",
    "bun dns #": "libuv-worker",
    "ioq-#": "libuv-worker",
    "http client": "node-mainthread",
    "ollector thread": "node-v8worker",
}
# Its config files in the home directory, as path_class names them (before the 20-char cut).
IDENTITY_HOME_DOTS = {".claude": ".config", ".claude.json": ".config", ".claude.json.tmp.#": ".config"}

# Codex CLI's names (data/raw/v1_codex, docs/experiment-log.md 2026-12-14), renamed only by the
# neutral mask so that identity and launch keep the tokens the logged held-out test used. Its npm
# launcher already runs under Node.js names; the native binary, its main and tokio runtime
# threads, and its code-mode helper process get the Node.js name for the same role.
CODEX_NAMES = {
    "codex": "node",
    "codex-main": "node-mainthread",
    "tokio-rt-worker": "libuv-worker",
    "codex-code-mode": "node",  # comm of codex-code-mode-host, cut to 15 characters
    "codex-code-mode-host": "node",
}

# OpenCode's own names, renamed only by the neutral mask. Fixed before any of its traces was
# looked at, from its package alone: one binary (opencode.exe, linked as opencode) built with Bun,
# whose threads IDENTITY_NAMES already covers.
OPENCODE_NAMES = {"opencode": "node", "opencode.exe": "node"}

# How commands are started: helpers run by a login shell's profile scripts, and env.
LAUNCH_PROGRAMS = frozenset({"locale-check", "locale", "env"})
LOGIN_HOME_FILES = frozenset({".bash_profile", ".bash_login", ".profile"})
# Programs that only report the platform; neutral drops them and what they start.
PLATFORM_PROBES = frozenset({"getconf", "lsb_release", "uname"})


def norm_component(name: str) -> str:
    """Replace random-looking names (uuids, long hex, temp suffixes) with a placeholder."""
    low = name.lower()
    if _RE_UUID.match(low) or _RE_HEX.match(low):
        return "*"
    if low.startswith("tmp") and len(low) > 6:
        return "tmp*"
    return low


def norm_index(name: str) -> str:
    """Replace a number after a separator, and whatever follows it, with '#'.

    Real traces have temp files named after a pid plus a random part (.claude.json.tmp.884.5a7)
    and numbered worker threads (bun pool 7, ioq-3): one token per pid or index, most of them
    seen in a single session. Digits without a separator (md5sum, base64, python3) are part of
    the name and stay.
    """
    return _RE_INDEX_SUFFIX.sub(r"\1#", name)


def _ext_class(filename: str) -> str:
    if "." not in filename:
        return "noext"
    ext = filename.rsplit(".", 1)[1].lower()
    return ext if ext in _WORK_EXTS else "otherext"


def _check_mask(mask: str) -> None:
    if mask not in MASKS:
        raise ValueError(f"unknown mask {mask!r}; expected one of {MASKS}")


def mask_name(name: str, mask: str = "none") -> str:
    """A normalized program or thread name, with the agent's own names renamed unless mask is none."""
    if mask == "none":
        return name
    if mask == "neutral":
        name = CODEX_NAMES.get(name, OPENCODE_NAMES.get(name, name))
    return IDENTITY_NAMES.get(name, name)


def _home_rest(path: str) -> list[str] | None:
    """Path components below the home directory, or None if the path is not under one."""
    if path.startswith("/home/"):
        return [p for p in path.split("/")[3:] if p]
    if path.startswith("/root"):
        return [p for p in path.split("/")[2:] if p]
    return None


def path_class(path: str, mask: str = "none") -> str:
    if not path:
        return "empty"
    if path.startswith("/proc"):
        return "proc"
    if path.startswith("/sys"):
        return "sys"
    if path.startswith("/dev"):
        return "dev"
    if path.startswith("/etc"):
        return "etc"
    if path.startswith(("/usr", "/lib", "/lib64", "/bin", "/sbin", "/opt")):
        return "sysfiles"
    if path.startswith(("/tmp", "/var/tmp", "/run")):
        return "tmp"
    rest = _home_rest(path)
    if rest is not None:
        if mask == "neutral" and (not rest or rest[0].startswith(".")):
            return "home_other"
        if not rest:
            return "home"
        if rest[0].startswith("."):
            name = norm_index(norm_component(rest[0]))
            if mask != "none":
                name = IDENTITY_HOME_DOTS.get(name, name)
            return "home_dot:" + name[:20]
        return "home_work:" + _ext_class(rest[-1])
    if not path.startswith("/"):
        return "rel:" + _ext_class(path)
    return "sysfiles" if mask == "neutral" else "other"


def _exec_name(filename: str) -> str:
    base = filename.rsplit("/", 1)[-1]
    base = _RE_VERSION_SUFFIX.sub("", norm_component(base)).rstrip("-_.")
    return base or "?"


def event_detail(e: Event, mask: str = "none") -> str:
    if e.kind == "exec":
        return mask_name(_exec_name(e.a1), mask)
    if e.kind == "open":
        return path_class(e.a1, mask)
    if e.kind == "fork":
        # The detail is the child's name, which is always the forking thread's own name (all
        # 9,784 forks in v1), so it repeats the comm stream. Under a mask, renaming it is not
        # enough: Node.js forks only from its main thread, Bun from pool threads, so the renamed
        # pair is new and agent-only. The comm stream still says who forked.
        if mask != "none" or not e.a2:
            return ""
        return norm_index(norm_component(e.a2))
    if e.kind == "connect":
        return connect_detail(e.a1, "" if mask == "neutral" else e.a2)
    if e.kind == "dns":
        return host_class(e.a1)
    return ""


def event_token(e: Event, mask: str = "none") -> str:
    return f"{e.kind}:{event_detail(e, mask)}"


def comm_token(e: Event, mask: str = "none") -> str:
    return mask_name(norm_index(norm_component(e.comm)), mask)


def _is_login_file(path: str) -> bool:
    """Files only a login shell reads: /etc/profile, /etc/profile.d/*, ~/.bash_profile and kin."""
    if path == "/etc/profile" or path.startswith("/etc/profile.d/"):
        return True
    rest = _home_rest(path)
    return rest is not None and len(rest) == 1 and rest[0] in LOGIN_HOME_FILES


def drop_launch(events: list[Event]) -> list[Event]:
    """Drop login shell startup and launch helpers, in agent and benign sessions alike.

    A process is dropped from its exec of a launch helper until it exits or execs something
    else (env execs the command it wraps, which is kept). The parent's fork stays: shells fork
    all the time, and its presence alone says nothing about how the child was launched.
    """
    program: dict[int, str] = {}
    out = []
    for e in events:
        if e.kind == "exec":
            program[e.pid] = _exec_name(e.a1)
        if program.get(e.pid) in LAUNCH_PROGRAMS:
            continue
        if e.kind == "open" and _is_login_file(e.a1):
            continue
        out.append(e)
    return out


def drop_probes(events: list[Event]) -> list[Event]:
    """Drop platform probes (getconf, lsb_release, uname) and every process they start.

    Unlike env, a probe does real work of its own: lsb_release is a shell script that runs
    getopt, tr, cut and sed, so the probe's descendants go too (followed through fork events).
    The parent's fork stays, as in drop_launch.
    """
    dropped: set[int] = set()
    out = []
    for e in events:
        if e.kind == "exec" and _exec_name(e.a1) in PLATFORM_PROBES:
            dropped.add(e.pid)
        if e.pid in dropped:
            if e.kind == "fork" and e.a1.isdigit():
                dropped.add(int(e.a1))
            elif e.kind == "exit":
                dropped.discard(e.pid)
            continue
        out.append(e)
    return out


def dt_bucket(delta_ns: int) -> int:
    """Log2 buckets of the gap since the previous event: 0 for <=1us, then 1us..~8s upward."""
    if delta_ns <= 1000:
        return 0
    return min(N_DT_BUCKETS - 1, int(math.log2(delta_ns / 1000.0)) + 1)


def session_streams(
    events: list[Event], mask: str = "none"
) -> tuple[list[str], list[str], list[int]]:
    """Return (event tokens, comm tokens, dt buckets), one entry per kept event."""
    _check_mask(mask)
    if mask in ("launch", "neutral"):
        events = drop_launch(events)
    if mask == "neutral":
        events = [e for e in drop_probes(events) if e.kind != "dns"]
    toks, comms, dts = [], [], []
    prev = None
    for e in events:
        toks.append(event_token(e, mask))
        comms.append(comm_token(e, mask))
        dts.append(0 if prev is None else dt_bucket(e.ts - prev))
        prev = e.ts
    return toks, comms, dts


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, itos: list[str]) -> None:
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @classmethod
    def build(
        cls, sequences: Iterable[Iterable[str]], min_freq: int = 2, max_size: int = 4096
    ) -> Vocab:
        counts: Counter[str] = Counter()
        for seq in sequences:
            counts.update(seq)
        kept = [t for t, c in counts.most_common() if c >= min_freq]
        return cls(["<pad>", "<unk>"] + kept[: max_size - 2])

    def extended(self, other: Vocab) -> Vocab:
        """This vocabulary with the tokens only `other` has appended: existing ids do not move."""
        return Vocab(self.itos + [t for t in other.itos if t not in self.stoi])

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.stoi.get(t, self.UNK) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)

    def to_json(self) -> str:
        return json.dumps(self.itos)

    @classmethod
    def from_json(cls, s: str) -> Vocab:
        return cls(json.loads(s))
