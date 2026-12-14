"""Turn events into three aligned id streams: event type, acting process name, time gap (no torch).

Granularity is the main design decision here. Raw paths and arguments are far too high
cardinality, so paths are collapsed into coarse classes. Too coarse loses signal, too fine blows
up the vocabulary. Revisit path_class and event_detail when the first real traces arrive and
version the change (see docs/experiment-log.md).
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


def path_class(path: str) -> str:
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
    if path.startswith("/home/") or path.startswith("/root"):
        parts = path.split("/")
        rest = parts[3:] if path.startswith("/home/") else parts[2:]
        rest = [p for p in rest if p]
        if not rest:
            return "home"
        if rest[0].startswith("."):
            return "home_dot:" + norm_index(norm_component(rest[0]))[:20]
        return "home_work:" + _ext_class(rest[-1])
    if not path.startswith("/"):
        return "rel:" + _ext_class(path)
    return "other"


def _exec_name(filename: str) -> str:
    base = filename.rsplit("/", 1)[-1]
    base = _RE_VERSION_SUFFIX.sub("", norm_component(base)).rstrip("-_.")
    return base or "?"


def event_detail(e: Event) -> str:
    if e.kind == "exec":
        return _exec_name(e.a1)
    if e.kind == "open":
        return path_class(e.a1)
    if e.kind == "fork":
        return norm_index(norm_component(e.a2)) if e.a2 else ""
    if e.kind == "connect":
        return connect_detail(e.a1, e.a2)
    if e.kind == "dns":
        return host_class(e.a1)
    return ""


def event_token(e: Event) -> str:
    return f"{e.kind}:{event_detail(e)}"


def comm_token(e: Event) -> str:
    return norm_index(norm_component(e.comm))


def dt_bucket(delta_ns: int) -> int:
    """Log2 buckets of the gap since the previous event: 0 for <=1us, then 1us..~8s upward."""
    if delta_ns <= 1000:
        return 0
    return min(N_DT_BUCKETS - 1, int(math.log2(delta_ns / 1000.0)) + 1)


def session_streams(events: list[Event]) -> tuple[list[str], list[str], list[int]]:
    """Return (event tokens, comm tokens, dt buckets), one entry per event."""
    toks, comms, dts = [], [], []
    prev = None
    for e in events:
        toks.append(event_token(e))
        comms.append(comm_token(e))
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

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.stoi.get(t, self.UNK) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)

    def to_json(self) -> str:
        return json.dumps(self.itos)

    @classmethod
    def from_json(cls, s: str) -> Vocab:
        return cls(json.loads(s))
