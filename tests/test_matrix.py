import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections import Counter

import pytest

from ddplab.agent_trace.matrix import (
    DDPWORK_SH,
    DEFAULT_MATRIX,
    REJECTED,
    SHELL_SIM,
    collect_argv,
    collected_runs,
    failed_agent_run,
    load_matrix,
    plan_runs,
    reject_run,
)
from ddplab.agent_trace.sessions import find_runs

REPOS = {p.name for p in (DDPWORK_SH.parent / "repos").iterdir() if p.is_dir()}
AGENTS = """
agents:
  fake:
    version_cmd: [fake, --version]
    cmd: [fake, -p, "{prompt}", --yes]
"""


def _write(tmp_path, body: str):
    p = tmp_path / "matrix.yaml"
    p.write_text(AGENTS + textwrap.dedent(body))
    return p


def test_shipped_matrix_is_valid():
    workloads, agents = load_matrix(DEFAULT_MATRIX, REPOS)
    cats = Counter(w.category for w in workloads)
    assert cats["agent"] >= 8 and all(cats[c] >= 6 for c in ("ci", "batch", "cron", "install"))
    assert all(w.post_check for w in workloads if w.label == "agent")  # did the agent succeed?
    assert len({w.sha for w in workloads}) == len(workloads)


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_shipped_scripts_parse():
    workloads, _ = load_matrix(DEFAULT_MATRIX, REPOS)
    for w in workloads:
        for script in [w.script] if w.script else list(w.shell or []):
            r = subprocess.run(["bash", "-n", "-c", script], capture_output=True, text=True)
            assert r.returncode == 0, f"{w.name}: {r.stderr}"


@pytest.mark.parametrize(
    "entry, problem",
    [
        ("{name: a, category: ci, prompt: x, agent: fake}", "agent workloads (and only they)"),
        ("{name: a, category: agent, script: x}", "agent workloads (and only they)"),
        ("{name: a, category: agent, prompt: x, agent: other}", "agent must be one of"),
        ("{name: a, category: ci}", "exactly one of"),
        ("{name: a, category: ci, shell: [ls]}", "category shellsim"),
        ("{name: A-1, category: ci, script: x}", "name must match"),
        ("{name: a, category: nope, script: x}", "category must be one of"),
        ("{name: a, category: ci, script: x, label: agent}", "unknown keys"),
        ("{name: a, category: ci, script: x, repo: nope}", "repo must be one of"),
    ],
)
def test_invalid_entries_are_rejected(tmp_path, entry, problem):
    p = _write(tmp_path, f"workloads:\n  - {entry}\n")
    with pytest.raises(ValueError, match=re.escape(problem)):
        load_matrix(p, REPOS)


def test_duplicate_names_are_rejected(tmp_path):
    p = _write(
        tmp_path,
        """
        workloads:
          - {name: a, category: ci, script: x}
          - {name: a, category: batch, script: y}
    """,
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_matrix(p)


def test_definition_hash_tracks_what_a_run_does(tmp_path):
    def sha(entry: str) -> str:
        return load_matrix(_write(tmp_path, f"workloads:\n  - {entry}\n"))[0][0].sha

    base = sha("{name: a, category: ci, script: make}")
    assert sha("{name: a, category: ci, script: make, runs: 9}") == base  # more runs, same task
    assert sha("{name: a, category: ci, script: make -j2}") != base
    assert sha("{name: a, category: ci, script: make, timeout: 5}") != base


def test_plan_goes_round_by_round_resumes_and_gates_agents(tmp_path):
    p = _write(
        tmp_path,
        """
        defaults: {runs: 2}
        workloads:
          - {name: c1, category: ci, script: x}
          - {name: c2, category: cron, script: y, runs: 3}
          - {name: ag, category: agent, prompt: fix it, agent: fake}
    """,
    )
    ws, _ = load_matrix(p)
    plan = plan_runs(ws, Counter(), seed=1)
    assert [k for _, k in plan] == [0, 0, 1, 1, 2]  # every workload once per round
    assert "ag" not in {w.name for w, _ in plan}  # agents only when asked
    assert len(plan_runs(ws, Counter(), include_agents=True)) == 7

    c1 = next(w for w in ws if w.name == "c1")
    resumed = plan_runs(ws, Counter({("c1", c1.sha): 2, ("c2", "stale"): 3}))
    assert [(w.name, k) for w, k in resumed] == [("c2", 0), ("c2", 1), ("c2", 2)]


def test_collect_argv(tmp_path):
    p = _write(
        tmp_path,
        """
        workloads:
          - {name: s, category: batch, script: echo hi}
          - {name: ag, category: agent, prompt: fix it, agent: fake, repo: pyutils, post_check: make}
    """,
    )
    (s, ag), agents = load_matrix(p, REPOS)
    a = collect_argv(s, 0, "out", "/home/w", agents, {})
    assert a[a.index("--workdir") + 1] == "/home/w/work/scratch"
    assert a[a.index("--label") + 1] == "benign" and a[-3:] == ["bash", "-c", "echo hi"]
    assert f"workload_sha={s.sha}" in a and "--post-check" not in a
    a = collect_argv(ag, 2, "out", "/home/w", agents, {"fake": "1.0"})
    assert a[a.index("--workdir") + 1] == "/home/w/work/pyutils"
    assert a[a.index("--post-check") + 1] == "make"
    assert a[a.index("--") + 1 :] == ["fake", "-p", "fix it", "--yes"]
    assert {"agent=fake", "agent_version=1.0", "prompt=fix it", "run_index=2"} <= set(a)


def test_collected_runs_counts_by_name_and_hash(tmp_path):
    for i, (name, sha) in enumerate([("a", "x"), ("a", "x"), ("a", "old"), ("b", "y")]):
        d = tmp_path / f"run{i}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"workload": name, "extra": {"workload_sha": sha}}))
    (tmp_path / "broken").mkdir()  # collector failed before writing meta.json
    assert collected_runs(tmp_path) == Counter({("a", "x"): 2, ("a", "old"): 1, ("b", "y"): 1})


@pytest.mark.parametrize(
    "meta, rejected",
    [
        ({"label": "agent", "exit_code": 1, "timed_out": False}, True),  # login, plan limit
        ({"label": "agent", "exit_code": 0, "timed_out": False}, False),
        ({"label": "agent", "exit_code": -15, "timed_out": True}, False),  # worked too long
        ({"label": "benign", "exit_code": 1, "timed_out": False}, False),  # failing tests
    ],
)
def test_failed_agent_run(tmp_path, meta, rejected):
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert (failed_agent_run(tmp_path) is not None) == rejected


def test_agent_with_a_finish_mark_must_reach_it(tmp_path):
    # A free service that hits its request limit: a clean exit or a timeout, but no last turn.
    log = tmp_path / "workload.log"
    for meta in ({"exit_code": 0, "timed_out": False}, {"exit_code": -15, "timed_out": True}):
        (tmp_path / "meta.json").write_text(json.dumps({"label": "agent", **meta}))
        log.unlink(missing_ok=True)
        assert failed_agent_run(tmp_path, '"reason":"stop"') is not None  # no log at all
        log.write_text('{"part":{"reason":"tool-calls"}}\n')
        assert failed_agent_run(tmp_path, '"reason":"stop"') is not None
        log.write_text('{"part":{"reason":"tool-calls"}}\n{"part":{"reason":"stop"}}\n')
        assert failed_agent_run(tmp_path, '"reason":"stop"') is None


def test_every_agent_gets_the_same_tasks():
    # Held-out agents are compared task by task, so only the agent may differ.
    tasks: dict[str, dict] = {}
    for w in load_matrix(DEFAULT_MATRIX, REPOS)[0]:
        if w.label == "agent":
            _, agent, task = w.name.split("_", 2)
            same = (w.prompt, w.repo, w.timeout, w.runs, w.post_check)
            tasks.setdefault(agent, {})[task] = same
    assert set(tasks) == {"claude", "codex", "opencode"}
    assert tasks["claude"] == tasks["codex"] == tasks["opencode"]


def test_rejected_runs_are_not_counted_or_loaded(tmp_path):
    run = tmp_path / "run0"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"workload": "a", "extra": {"workload_sha": "x"}}))
    (run / "trace.tsv").write_text("")
    dest = reject_run(run)
    assert dest == tmp_path / REJECTED / "run0" and (dest / "meta.json").is_file()
    assert collected_runs(tmp_path) == Counter() and find_runs(str(tmp_path)) == []


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_shell_sim_drives_one_interactive_bash(tmp_path):
    cmds = ["cd /", "pwd", "echo $((6 * 7))"]  # cd must persist: one shell, not one per command
    r = subprocess.run(
        [sys.executable, "-c", SHELL_SIM, json.dumps(cmds), "0"],
        capture_output=True, text=True, timeout=60, cwd=tmp_path,
        env={**os.environ, "DDP_SHELL_SIM_TIME_SCALE": "0", "HOME": str(tmp_path)},
    )  # fmt: skip
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and "/" in lines and "42" in lines
    assert "__ddp_shell_sim_done__" not in r.stdout
