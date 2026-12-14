"""Event and run metadata types shared by the whole agent_trace pipeline (no torch)."""

from __future__ import annotations

from dataclasses import dataclass

KINDS = ("exec", "fork", "exit", "open", "connect", "dns", "dnsret", "dnsaddr")
LABELS = {"benign": 0, "agent": 1}
# shell: real human sessions; shellsim: a simulated person (agent_trace.matrix.SHELL_SIM)
CATEGORIES = ("agent", "ci", "batch", "cron", "install", "build", "shell", "shellsim", "other")


@dataclass(frozen=True)
class Event:
    ts: int  # nanoseconds, CLOCK_MONOTONIC
    kind: str  # one of KINDS
    pid: int  # tgid of the acting process
    tid: int
    comm: str
    a1: str = ""
    a2: str = ""


@dataclass
class Session:
    """All events of one controlled run, restricted to the launched process tree."""

    session_id: str
    label: str  # "agent" or "benign"
    category: str  # one of CATEGORIES
    workload: str  # stable task name, used for group splits
    host: str
    events: list[Event]

    @property
    def y(self) -> int:
        return LABELS[self.label]

    @property
    def group(self) -> str:
        return self.workload
