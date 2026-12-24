"""Workload matrix: which labelled runs to collect, and a runner that collects them (no torch).

scripts/workloads/matrix.yaml lists the workloads. Labels come from construction: an agent
workload launches an agent with a prompt, a benign one runs a script, so the label is known
without anyone judging a trace. Every workload has one of:

- script: bash run inline as `bash -c <script>`. Never a script file under ddpwork's home: a
  file only benign runs open would give every benign session a token no agent session has.
- shell: commands typed into one interactive bash by a simulated person (think and typing
  pauses, see SHELL_SIM). Category shellsim, kept apart from real human sessions (shell).
- prompt: for an agent from the matrix's `agents` table (command template and version command).

The runner (in WSL, as pdang after `sudo -v`) resets ddpwork's environment before every run and
calls `agent-trace collect`. Agent workloads run only with --include-agents, because they use
the agent's paid plan. A run counts toward its workload only if meta.json carries the same
definition hash, so editing a workload never mixes old and new runs. Runs are ordered round by
round (every workload once per round, shuffled within the round), so a drift over time (network,
caches, updates) spreads over all categories instead of confounding one. An agent run that exits
non-zero without timing out (login, plan limit, outage) is moved to <out>/rejected/ and stops the
runner; the same command resumes once the cause is fixed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ddplab.agent_trace.schema import CATEGORIES

MIN_WORKLOADS_PER_CATEGORY = 8  # docs/workloads.md: fewer and a held-out split means little
DEFAULT_MATRIX = Path(__file__).resolve().parents[3] / "scripts" / "workloads" / "matrix.yaml"
DDPWORK_SH = Path(__file__).resolve().parents[3] / "scripts" / "workloads" / "ddpwork.sh"
_NAME = re.compile(r"^[a-z0-9_]+$")
REJECTED = "rejected"  # subdirectory of --out for runs kept for debugging, never for training

# A person at a terminal: think, type, run, read the output, repeat. One interactive bash for the
# whole session (it reads ~/.bashrc like a terminal would). Pauses: think time lognormal with a
# median of about 3 s and a cap of 30 s, typing at 4-12 characters per second, reading time
# growing with the output. Seeded per run, so runs of one workload differ but are reproducible.
SHELL_SIM = r"""
import json, os, random, subprocess, sys, time
cmds, rng = json.loads(sys.argv[1]), random.Random(int(sys.argv[2]))
scale = float(os.environ.get("DDP_SHELL_SIM_TIME_SCALE", "1"))  # tests set 0
sh = subprocess.Popen(["bash", "-i"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True,
                      env={**os.environ, "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb"})
# bash -i echoes typed lines (readline), so the typed command must not contain the marker whole
done = "__ddp_shell_sim_done__"
for c in cmds:
    think = min(30.0, rng.lognormvariate(1.1, 0.8)) + len(c) / rng.uniform(4, 12)
    time.sleep(scale * think)
    sh.stdin.write(c + "\nprintf '%s_%s\\n' __ddp_shell_sim done__\n")
    sh.stdin.flush()
    n = 0
    for line in sh.stdout:
        if line.rstrip().endswith(done):
            break
        sys.stdout.write(line)
        n += 1
    time.sleep(scale * min(10.0, n * rng.uniform(0.02, 0.08)))
sh.stdin.write("exit\n")
sh.stdin.flush()
sys.stdout.write(sh.stdout.read())
sys.exit(sh.wait())
"""


@dataclass(frozen=True)
class Workload:
    name: str
    category: str
    repo: str | None = None
    script: str | None = None
    shell: tuple[str, ...] | None = None
    prompt: str | None = None
    agent: str | None = None
    post_check: str | None = None
    timeout: float = 600.0
    runs: int = 3
    sha: str = field(default="", compare=False)

    @property
    def label(self) -> str:
        return "agent" if self.category == "agent" else "benign"

    def command(self, run_index: int, agents: dict) -> list[str]:
        if self.script is not None:
            return ["bash", "-c", self.script]
        if self.shell is not None:
            return ["python3", "-c", SHELL_SIM, json.dumps(list(self.shell)), str(run_index)]
        assert self.prompt is not None and self.agent is not None
        return [a.replace("{prompt}", self.prompt) for a in agents[self.agent]["cmd"]]


def _definition_sha(entry: dict, agents: dict) -> str:
    """Hash of everything that changes what a run does (agent command included)."""
    payload = dict(entry)
    if "agent" in entry:
        payload["_agent_cmd"] = agents.get(entry["agent"], {}).get("cmd")
    payload.pop("runs", None)  # collecting more runs does not change the workload
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def load_matrix(
    path: str | os.PathLike, repos: set[str] | None = None
) -> tuple[list[Workload], dict]:
    """Read and validate a matrix file. Returns (workloads, agents). Raises ValueError."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    defaults = doc.get("defaults", {})
    agents = doc.get("agents", {}) or {}
    for name, a in agents.items():
        if "{prompt}" not in a.get("cmd", []):
            raise ValueError(f"agent {name}: cmd needs a '{{prompt}}' argument")
    workloads, errors, seen = [], [], set()
    for i, entry in enumerate(doc.get("workloads", [])):
        name = entry.get("name", f"#{i}")
        kinds = [k for k in ("script", "shell", "prompt") if k in entry]
        cat = entry.get("category")
        problems = []
        if not _NAME.match(name):
            problems.append("name must match [a-z0-9_]+")
        if name in seen:
            problems.append("duplicate name (the name is the split group)")
        if cat not in CATEGORIES:
            problems.append(f"category must be one of {CATEGORIES}")
        if len(kinds) != 1:
            problems.append("needs exactly one of script, shell, prompt")
        if (cat == "agent") != (kinds == ["prompt"]):
            problems.append("agent workloads (and only they) have a prompt")
        if "prompt" in entry and entry.get("agent") not in agents:
            problems.append(f"agent must be one of {sorted(agents)}")
        if (cat == "shellsim") != ("shell" in entry):
            problems.append("shell workloads (and only they) are category shellsim")
        if repos is not None and entry.get("repo") not in (None, *repos):
            problems.append(f"repo must be one of {sorted(repos)}")
        unknown = set(entry) - {f for f in Workload.__dataclass_fields__ if f != "sha"}
        if unknown:
            problems.append(f"unknown keys {sorted(unknown)}")
        if problems:
            errors.append(f"{name}: " + "; ".join(problems))
            continue
        seen.add(name)
        kw = {**{k: v for k, v in defaults.items() if k in ("timeout", "runs")}, **entry}
        if "shell" in kw:
            kw["shell"] = tuple(kw["shell"])
        workloads.append(Workload(**kw, sha=_definition_sha(entry, agents)))
    if errors:
        raise ValueError("invalid workload matrix:\n  " + "\n  ".join(errors))
    return workloads, agents


def category_counts(workloads: list[Workload]) -> Counter:
    return Counter(w.category for w in workloads)


def collected_runs(out_dir: str | os.PathLike) -> Counter:
    """Runs already in out_dir, by (workload name, definition hash)."""
    done: Counter = Counter()
    if not os.path.isdir(out_dir):
        return done
    for name in os.listdir(out_dir):
        meta = os.path.join(out_dir, name, "meta.json")
        if not os.path.isfile(meta):
            continue
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        done[(m.get("workload"), (m.get("extra") or {}).get("workload_sha"))] += 1
    return done


def failed_agent_run(run_dir: str | os.PathLike, finished: str | None = None) -> str | None:
    """Why a collected agent run must stay out of the dataset, or None if it may go in.

    An agent that exits non-zero without timing out did not work at all (expired login, plan
    limit, API outage): its session is agent start-up and an error, not agent activity. A failed
    post-check is fine (the agent worked, its fix was wrong), and so is a timeout (it worked
    too long). Benign scripts may exit non-zero by design (tests that fail).

    finished: a regex the agent's log must contain (the agent's `finished` in the matrix), for an
    agent on a free service. A request limit there can look like a long run or a clean exit, so
    without the mark a run is out even if it timed out or exited with 0.
    """
    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("label") != "agent":
        return None
    if finished is not None:
        log = Path(run_dir) / "workload.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        if not re.search(finished, text):
            return "agent never finished its last turn (request limit, outage or timeout)"
    if m.get("timed_out") or m.get("exit_code") == 0:
        return None
    return f"agent exited with code {m.get('exit_code')}"


def reject_run(run_dir: str | os.PathLike) -> Path:
    """Move a run into <out>/rejected/, where neither resume nor build-dataset looks."""
    src = Path(run_dir)
    dest = src.parent / REJECTED / src.name
    dest.parent.mkdir(exist_ok=True)
    shutil.move(str(src), str(dest))
    return dest


def plan_runs(
    workloads: list[Workload], done: Counter, seed: int = 0, include_agents: bool = False
) -> list[tuple[Workload, int]]:
    """(workload, run index) pairs still to collect, round by round, shuffled within a round."""
    rng = random.Random(seed)
    chosen = [w for w in workloads if include_agents or w.label != "agent"]
    plan: list[tuple[Workload, int]] = []
    for k in range(max((w.runs for w in chosen), default=0)):
        batch = [(w, k) for w in chosen if done[(w.name, w.sha)] <= k < w.runs]
        rng.shuffle(batch)
        plan += batch
    return plan


def collect_argv(
    w: Workload, run_index: int, out: str, home: str, agents: dict, agent_versions: dict
) -> list[str]:
    workdir = f"{home}/work/{w.repo or 'scratch'}"
    meta = [f"workload_sha={w.sha}", f"run_index={run_index}"]
    if w.shell is not None:
        meta.append("simulated=shell")
    if w.agent is not None:
        meta += [f"agent={w.agent}", f"agent_version={agent_versions.get(w.agent, '?')}"]
        meta.append(f"prompt={w.prompt}")
    argv = ["--out", out, "--as-user", "ddpwork", "--workdir", workdir, "--label", w.label]
    argv += ["--category", w.category, "--workload", w.name, "--timeout", str(w.timeout)]
    for m in meta:
        argv += ["--meta", m]
    if w.post_check:
        argv += ["--post-check", w.post_check]
    return argv + ["--", *w.command(run_index, agents)]


def _agent_versions(workloads: list[tuple[Workload, int]], agents: dict) -> dict:
    versions = {}
    for name in {w.agent for w, _ in workloads if w.agent}:
        r = subprocess.run(agents[name]["version_cmd"], capture_output=True, text=True)
        versions[name] = r.stdout.strip() or "?"
    return versions


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="agent-trace run-matrix",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--matrix", default=str(DEFAULT_MATRIX))
    ap.add_argument("--out", required=True, help="raw run directory, e.g. data/raw/v1")
    ap.add_argument("--only", default=None, help="regex on workload names")
    ap.add_argument("--category", action="append", default=[], help="only these categories")
    ap.add_argument("--runs", type=int, default=None, help="override every workload's run count")
    ap.add_argument("--seed", type=int, default=0, help="shuffle seed for the run order")
    ap.add_argument(
        "--include-agents",
        action="store_true",
        help="also run agent workloads (uses the agent's plan or API credits)",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument(
        "--max-failures",
        type=int,
        default=3,
        help="stop after this many collector failures in a row",
    )
    args = ap.parse_args(argv)

    repos = {p.name for p in (DDPWORK_SH.parent / "repos").iterdir() if p.is_dir()}
    workloads, agents = load_matrix(args.matrix, repos)
    counts = category_counts(workloads)
    print(
        "[matrix] workloads per category: "
        + ", ".join(f"{c} {n}" for c, n in sorted(counts.items()))
    )
    thin = sorted(c for c, n in counts.items() if n < MIN_WORKLOADS_PER_CATEGORY)
    if thin:
        print(f"[matrix] note: fewer than {MIN_WORKLOADS_PER_CATEGORY} workloads in {thin}")
    if args.only:
        workloads = [w for w in workloads if re.search(args.only, w.name)]
    if args.category:
        workloads = [w for w in workloads if w.category in args.category]
    if args.runs is not None:
        workloads = [Workload(**{**w.__dict__, "runs": args.runs}) for w in workloads]

    plan = plan_runs(workloads, collected_runs(args.out), args.seed, args.include_agents)
    skipped = sorted({w.name for w in workloads if w.label == "agent"} - {w.name for w, _ in plan})
    n_agent = sum(w.label == "agent" for w, _ in plan)
    print(f"[matrix] {len(plan)} runs to collect into {args.out} ({n_agent} agent runs)")
    if skipped and not args.include_agents:
        print(f"[matrix] agent workloads skipped without --include-agents: {len(skipped)}")
    if args.dry_run:
        for i, (w, k) in enumerate(plan):
            print(f"  {i + 1:4d}  {w.category:9s} {w.name}  (run {k + 1}/{w.runs}, {w.sha})")
        return 0
    if not plan:
        return 0
    if sys.platform != "linux" or shutil.which("bpftrace") is None:
        sys.exit("run-matrix collects traces: run it in WSL/Linux with bpftrace installed")
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        sys.exit("sudo needs a password: run `sudo -v` first")
    import pwd

    home = pwd.getpwnam("ddpwork").pw_dir
    versions = _agent_versions(plan, agents)
    failures = 0
    t0 = time.monotonic()
    for i, (w, k) in enumerate(plan):
        elapsed = (time.monotonic() - t0) / 60
        print(
            f"[matrix] {i + 1}/{len(plan)} {w.name} run {k + 1}/{w.runs} ({elapsed:.0f} min)",
            flush=True,
        )
        reset = subprocess.run(["bash", str(DDPWORK_SH), "reset", *([w.repo] if w.repo else [])])
        ok = reset.returncode == 0
        if ok:
            before = set(os.listdir(args.out)) if os.path.isdir(args.out) else set()
            cmd = [sys.executable, "-m", "ddplab.agent_trace.cli", "collect"]
            cmd += collect_argv(w, k, args.out, home, agents, versions)
            ok = subprocess.run(cmd).returncode == 0
            after = set(os.listdir(args.out)) if os.path.isdir(args.out) else set()
            for name in sorted(after - before - {REJECTED}):
                finished = agents[w.agent].get("finished") if w.agent else None
                why = failed_agent_run(os.path.join(args.out, name), finished)
                if why is None:
                    continue
                dest = reject_run(os.path.join(args.out, name))
                print(f"[matrix] {name}: {why}; moved to {dest}", file=sys.stderr)
                log = dest / "workload.log"
                if log.is_file():
                    for line in log.read_text(errors="replace").splitlines()[-3:]:
                        print(f"[matrix]   {line[:300]}", file=sys.stderr)
                # every later agent run would fail the same way, and agent runs collected after
                # the benign ones would tie the label to the collection time
                print(
                    "[matrix] stopping: fix the cause, then run the same command to resume",
                    file=sys.stderr,
                )
                return 1
        failures = 0 if ok else failures + 1
        if failures >= args.max_failures:
            print(f"[matrix] {failures} failures in a row; stopping", file=sys.stderr)
            return 1
    print(f"[matrix] done: {len(plan)} runs in {(time.monotonic() - t0) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
