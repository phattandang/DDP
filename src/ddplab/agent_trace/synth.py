"""Synthetic traces in the exact on-disk format of real collections (no torch).

PURPOSE: exercise the whole pipeline (parse, session extraction, tokenisation, splits, DDP
training, evaluation) on a laptop before any real eBPF data exists. The classes are crude and
trivially separable, so scores on synthetic data say NOTHING about real agent detection.
"""

from __future__ import annotations

import json
import os
import random

from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.schema import Event

_EXTS = ["py", "js", "ts", "md", "json", "yaml", "toml", "txt"]
_AGENT_TOOLS = ["rg", "git", "python3", "node", "sed", "cat", "pytest", "ls"]
_CI_TOOLS = ["make", "gcc", "cc1", "ld", "pytest", "npm", "tsc"]
_CATEGORIES = {
    "agent": "agent",
    "ci": "benign",
    "cron": "benign",
    "shell": "benign",
    "batch": "benign",  # fast repetitive file-heavy script: the classic hard negative
}


class _Builder:
    def __init__(self, rng: random.Random, root_pid: int, t0: int) -> None:
        self.rng, self.t, self.events = rng, t0, []
        self.root, self.next_pid = root_pid, root_pid + 1

    def gap(self, lo_s: float, hi_s: float) -> None:
        self.t += int(self.rng.uniform(lo_s, hi_s) * 1e9)

    def add(self, pid: int, kind: str, comm: str, a1: str = "", a2: str = "") -> None:
        self.t += self.rng.randint(1_000, 50_000)
        self.events.append(Event(self.t, kind, pid, pid, comm, a1, a2))

    def spawn(self, parent: int, comm: str, exe: str) -> int:
        child = self.next_pid
        self.next_pid += 1
        self.add(parent, "fork", "bash", str(child), comm)
        self.add(child, "exec", comm, f"/usr/bin/{exe}")
        return child

    def opens(self, pid: int, comm: str, n: int, base: str) -> None:
        for _ in range(n):
            ext = self.rng.choice(_EXTS)
            self.add(pid, "open", comm, f"{base}/file{self.rng.randint(0, 99)}.{ext}")

    def fetch(self, pid: int, comm: str, host: str, ip: str) -> None:
        """A trace v2 lookup (with glibc's own nameserver connect inside it), then the connect."""
        self.add(pid, "dns", comm, host)
        self.add(pid, "connect", comm, "inet:10.255.255.254:53")
        self.add(pid, "dnsret", comm, "0")
        self.add(pid, "dnsaddr", comm, ip)
        self.add(pid, "connect", comm, f"inet:{ip}:443")


def _gen_agent(b: _Builder) -> None:
    for _ in range(b.rng.randint(8, 25)):
        b.gap(0.4, 6.0)  # waiting on the model
        tool = b.rng.choice(_AGENT_TOOLS)
        child = b.spawn(b.root, tool, tool)
        b.opens(child, tool, b.rng.randint(2, 30), "/home/user/proj/src")
        if b.rng.random() < 0.3:
            b.fetch(b.root, "node", "api.example.com", "203.0.113.10")
        b.add(child, "exit", tool)


def _gen_ci(b: _Builder) -> None:
    for _ in range(b.rng.randint(30, 80)):
        b.gap(0.0005, 0.02)
        tool = b.rng.choice(_CI_TOOLS)
        child = b.spawn(b.root, tool, tool)
        b.opens(child, tool, b.rng.randint(5, 40), "/usr/lib/x86_64-linux-gnu")
        if tool == "npm" and b.rng.random() < 0.5:
            b.fetch(child, tool, "registry.npmjs.org", "198.51.100.7")
        b.add(child, "exit", tool)


def _gen_cron(b: _Builder) -> None:
    for _ in range(b.rng.randint(10, 25)):
        b.gap(0.8, 1.2)
        child = b.spawn(b.root, "rsync", "rsync")
        b.opens(child, "rsync", 12, "/home/user/backup")
        b.add(child, "exit", "rsync")


def _gen_shell(b: _Builder) -> None:
    for _ in range(b.rng.randint(6, 15)):
        b.gap(2.0, 15.0)
        tool = b.rng.choice(["ls", "cat", "vim", "git"])
        child = b.spawn(b.root, tool, tool)
        b.opens(child, tool, b.rng.randint(1, 4), "/home/user/proj")
        b.add(child, "exit", tool)


def _gen_batch(b: _Builder) -> None:
    child = b.spawn(b.root, "python3", "python3")
    for _ in range(b.rng.randint(150, 400)):
        b.gap(0.0001, 0.003)
        b.opens(child, "python3", 1, "/home/user/data")


_GENERATORS = {
    "agent": _gen_agent,
    "ci": _gen_ci,
    "cron": _gen_cron,
    "shell": _gen_shell,
    "batch": _gen_batch,
}


def generate(
    out_dir: str, n_workloads: int = 6, runs_per_workload: int = 3, seed: int = 0
) -> list[str]:
    """Write run directories (trace.tsv + meta.json) and return their paths."""
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    hosts = ["host-a", "host-b", "host-c"]
    run_dirs, base_t, run_no = [], 1_000_000_000_000, 0
    for category, label in _CATEGORIES.items():
        for w in range(n_workloads):
            workload = f"synth_{category}_{w}"
            for _ in range(runs_per_workload):
                run_no += 1
                root_pid = 10_000 + run_no * 1000
                b = _Builder(rng, root_pid, base_t + run_no * 10**11)
                t_start = b.t
                b.add(900, "fork", "python3", str(root_pid), "bash")  # collector forks the root
                b.add(root_pid, "exec", "bash", "/usr/bin/bash")
                _GENERATORS[category](b)
                t_end = b.t + 1_000
                noise = [  # unrelated system activity that must be filtered out
                    Event(t_start + rng.randint(0, max(1, t_end - t_start)), "open", 777, 777,
                          "systemd", "/proc/1/stat")
                    for _ in range(20)
                ]  # fmt: skip
                events = sorted(b.events + noise, key=lambda e: e.ts)
                run_id = f"run{run_no:05d}_{workload}"
                path = os.path.join(out_dir, run_id)
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "trace.tsv"), "w", encoding="utf-8") as f:
                    f.write("#ddp-lab-trace v1\n")
                    f.writelines(format_event(e) for e in events)
                meta = {
                    "run_id": run_id,
                    "label": label,
                    "category": category,
                    "workload": workload,
                    "host": rng.choice(hosts),
                    "synthetic": True,
                    "root_pid": root_pid,
                    "t_start_ns": t_start,
                    "t_end_ns": t_end,
                }
                with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                run_dirs.append(path)
    return run_dirs
