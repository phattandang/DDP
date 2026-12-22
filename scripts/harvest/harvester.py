#!/usr/bin/env python3
"""ddp-lab harvester: run open-source builds and tests in a sandbox while the recorder traces.

Unlabelled pretraining data (docs/harvest.md). For each repository of repos.txt: a setup session
(clone, install dependencies), then a few task sessions on the same checkout (test, build, lint,
explore), each one launched like `agent-trace collect` launches a run: the child opens a unique
marker path right before exec, so the organic recorder's always-on trace (/var/lib/ddp-organic)
holds the session, and `agent-trace harvest-sessions` cuts it out by marker and time window.

Runs as root under systemd (ddp-harvest.service), installed root-owned into
/usr/local/lib/ddp-harvest by scripts/harvest/install.sh; standard library only. Workloads run
as the unprivileged user ddpharvest (no sudo, no /mnt, no agent logins: strangers' install scripts
and tests run there). The service's cgroup caps CPU and memory and runs at the lowest priority.

Under /var/lib/ddp-harvest (root:<owner> 0750):
  runs.jsonl  one record per session: marker, monotonic window, boot id, repo, commit, task
  state.json  position in the plan; status.json  what it is doing now
  control/    owned by the owner: `paused` stops it after the current session
It also waits while the recorder is not recording: an untraced session is wasted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import random
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

VERSION = 1
MARKER_DIR = "/ddp-lab-root-marker"  # as agent_trace/sessions.py: never exists, only traced
ORGANIC_STATUS = Path("/var/lib/ddp-organic/status.json")
ORGANIC_PAUSED = Path("/var/lib/ddp-organic/control/paused")
SESSION_TIMEOUT_S = 600
CACHE_CAP_BYTES = 8 * 2**30

QUIET = ">/dev/null 2>&1"
SETUP = {
    "python": "python3 -m venv .venv && . .venv/bin/activate && pip install -q -U pip "
    "&& { pip install -q -e '.[test]' || pip install -q -e . || pip install -q -r requirements.txt; "
    "pip install -q pytest; }",
    "js": "npm install --no-audit --no-fund --loglevel=error",
    "go": "go mod download",
    "rust": "cargo fetch -q",
    "c": "{ [ -x configure ] && ./configure -q || [ -x autogen.sh ] && ./autogen.sh && ./configure -q || true; }",
}
TASKS = {
    "python": {
        "test": ". .venv/bin/activate && python -m pytest -x -q -p no:cacheprovider",
        "lint": ". .venv/bin/activate && pip install -q ruff && ruff check -q --exit-zero . "
        "&& python -m compileall -q . " + QUIET,
        "build": ". .venv/bin/activate && pip install -q build && python -m build -q " + QUIET,
    },
    "js": {
        "test": "npm test --silent",
        "build": "npm run build --if-present --silent",
        "lint": "npx --yes eslint . " + QUIET + " || npx --yes prettier --check . " + QUIET,
    },
    "go": {"test": "go test ./...", "build": "go build ./...", "lint": "go vet ./..."},
    "rust": {"test": "cargo test -q", "build": "cargo build -q", "lint": "cargo check -q"},
    "c": {"test": "make -j2 test || make check", "build": "make -j2", "lint": "make -n " + QUIET},
}
EXPLORE = (
    "git log --oneline -n 200 | wc -l; git shortlog -sn | head; find . -type f -not -path './.git/*' "
    "| wc -l; grep -rIl 'TODO' --exclude-dir=.git . | head -20; ls -la; head -50 README* 2>/dev/null; "
    "du -sh . ; for f in $(git ls-files | shuf -n 15 --random-source=.git/HEAD); do wc -l \"$f\"; done"
)


def log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def marker_for(run_id: str) -> str:
    return f"{MARKER_DIR}/{hashlib.sha1(run_id.encode()).hexdigest()[:12]}"


def load_repos(path: str) -> list[tuple[str, str]]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in SETUP:
            out.append((parts[0], parts[1]))
    return out


def plan(repos: list[tuple[str, str]], round_: int) -> list[tuple[str, str, list[str]]]:
    """Repositories in a seeded order, each with setup, explore or not, and two of its tasks."""
    rng = random.Random(f"harvest-{round_}")
    order = repos[:]
    rng.shuffle(order)
    out = []
    for lang, repo in order:
        tasks = rng.sample(sorted(TASKS[lang]), 2)
        if rng.random() < 0.5:
            tasks.insert(rng.randrange(len(tasks) + 1), "explore")
        out.append((lang, repo, ["setup", *tasks]))
    return out


class Harvester:
    def __init__(self, base: str, repos: str, user: str, owner: str):
        self.base = Path(base)
        self.control = self.base / "control"
        self.repos = load_repos(repos)
        pw = pwd.getpwnam(user)
        self.user, self.uid, self.gid, self.home = user, pw.pw_uid, pw.pw_gid, Path(pw.pw_dir)
        self.owner_gid = pwd.getpwnam(owner).pw_gid
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.stop = False
        self.current: subprocess.Popen | None = None
        self.status: dict = {"state": "starting"}

    # files ---------------------------------------------------------------------------------
    def _write(self, name: str, text: str, append: bool = False) -> None:
        path = self.base / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_APPEND if append else os.O_TRUNC)
        fd = os.open(path, flags, 0o640)
        os.fchown(fd, 0, self.owner_gid)
        with os.fdopen(fd, "a" if append else "w") as f:
            f.write(text)

    def _set_status(self, **kw) -> None:
        self.status = {**kw, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self._write("status.json", json.dumps(self.status, indent=1))

    def _state(self) -> dict:
        try:
            return json.loads((self.base / "state.json").read_text())
        except (OSError, ValueError):
            return {"round": 0, "index": 0, "sessions": 0}

    # conditions ----------------------------------------------------------------------------
    def _blocked(self) -> str:
        if os.path.lexists(self.control / "paused"):
            return "paused (ddp-harvest resume)"
        if os.path.lexists(ORGANIC_PAUSED):
            return "recorder paused"
        try:
            state = json.loads(ORGANIC_STATUS.read_text()).get("state")
        except (OSError, ValueError):
            state = None
        return "" if state == "recording" else f"recorder not recording ({state})"

    def _wait_until_clear(self) -> bool:
        while not self.stop:
            why = self._blocked()
            if not why:
                return True
            self._set_status(state="waiting", reason=why)
            time.sleep(10)
        return False

    # sandbox -------------------------------------------------------------------------------
    def _as_user(self, script: str, cwd: Path) -> list[str]:
        env = ["env", "-C", str(cwd), f"HOME={self.home}", f"USER={self.user}",
               f"PATH={self.home}/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "LANG=C.UTF-8",
               "CI=1", "GOTOOLCHAIN=auto"]  # fmt: skip
        return ["setpriv", f"--reuid={self.uid}", f"--regid={self.gid}", "--init-groups",
                "--reset-env", *env, "bash", "-c", script]  # fmt: skip

    def _kill_leftovers(self) -> None:
        subprocess.run(["pkill", "-KILL", "-u", self.user], check=False)

    def _untraced(self, script: str, cwd: Path, timeout: int = 300) -> subprocess.CompletedProcess:
        return subprocess.run(self._as_user(script, cwd), capture_output=True, text=True,
                              timeout=timeout, check=False)  # fmt: skip

    def _session(self, run_id: str, script: str, cwd: Path) -> dict:
        marker = marker_for(run_id)

        def touch() -> None:  # in the child, after fork, before exec: the traced marker open
            os.setsid()
            try:
                os.close(os.open(marker, os.O_RDONLY))
            except OSError:
                pass

        t0, w0 = time.monotonic_ns(), time.time_ns()
        p = subprocess.Popen(self._as_user(script, cwd), stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             preexec_fn=touch)  # fmt: skip
        self.current = p
        timed_out = False
        try:
            rc = p.wait(timeout=SESSION_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._end(p)
            rc = p.wait()
        self.current = None
        self._kill_leftovers()  # daemons a test suite left behind would leak into the next session
        time.sleep(1)  # let the last exits reach the trace inside the window
        return {"root_marker": marker, "t_start_ns": t0, "t_end_ns": time.monotonic_ns(),
                "t_start_wall_ns": w0, "t_end_wall_ns": time.time_ns(), "exit_code": rc,
                "timed_out": timed_out}  # fmt: skip

    @staticmethod
    def _end(p: subprocess.Popen) -> None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(3)
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _on_signal(self, *_) -> None:
        """Stop now: a session cut short is not recorded (no record, no session)."""
        self.stop = True
        if self.current is not None:
            self._end(self.current)

    def _reset_work(self) -> Path:
        work = self.home / "work"
        self._kill_leftovers()
        shutil.rmtree(work, ignore_errors=True)
        self._untraced("mkdir -p work", self.home)
        caches = (".cache", ".npm", "go", ".cargo/registry")
        # measured as the sandbox user: root never walks a tree its workloads could fill with links
        try:
            r = self._untraced(f"du -sbc {' '.join(caches)} 2>/dev/null | tail -1", self.home, 600)
            size = int(r.stdout.split()[0]) if r.stdout.strip() else 0
        except subprocess.TimeoutExpired:
            size = CACHE_CAP_BYTES + 1  # too many files to even count: start over
        if size > CACHE_CAP_BYTES:
            log(f"package caches at {size >> 20} MiB: clearing")
            self._untraced(f"chmod -R u+w {caches[2]} 2>/dev/null; rm -rf {' '.join(caches)}",
                           self.home, 3600)  # fmt: skip
        return work

    # main loop -----------------------------------------------------------------------------
    def run(self) -> int:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self._on_signal)
        st = self._state()
        log(f"harvester v{VERSION}: {len(self.repos)} repos, round {st['round']} at {st['index']}")
        while not self.stop:
            items = plan(self.repos, st["round"])
            if st["index"] >= len(items):
                st = {**st, "round": st["round"] + 1, "index": 0}
                continue
            lang, repo, tasks = items[st["index"]]
            work = self._reset_work()
            commit = None
            for task in tasks:
                if not self._wait_until_clear():
                    break
                # unique per attempt: after a stop the repository starts over with new ids
                run_id = (f"harvest_{self.boot_id[:8]}_{time.time_ns() // 10**6}_{task}_"
                          f"{repo.replace('/', '__')}")  # fmt: skip
                url = f"https://github.com/{repo}.git"
                if task == "setup":
                    script = f"git clone -q --depth 1 {url} repo && cd repo && {SETUP[lang]}"
                elif task == "explore":
                    script = f"cd repo && {{ {EXPLORE}; }} {QUIET}"
                else:
                    script = f"cd repo && {TASKS[lang][task]}"
                self._set_status(state="running", repo=repo, task=task, run_id=run_id)
                rec = self._session(run_id, script, work)
                if self.stop:
                    break
                if task == "setup":
                    r = self._untraced("git -C repo rev-parse HEAD", work, 30)
                    commit = r.stdout.strip() or None
                    if commit is None:
                        rec["note"] = "clone failed"
                rec |= {"run_id": run_id, "repo": repo, "lang": lang, "task": task,
                        "commit": commit, "boot_id": self.boot_id, "version": VERSION}  # fmt: skip
                self._write("runs.jsonl", json.dumps(rec) + "\n", append=True)
                st["sessions"] = st.get("sessions", 0) + 1
                log(f"{run_id}: exit {rec['exit_code']}{' (timeout)' if rec['timed_out'] else ''} "
                    f"in {(rec['t_end_ns'] - rec['t_start_ns']) / 1e9:.0f} s")
                if commit is None:
                    break  # nothing to run tasks on; move on to the next repository
            if not self.stop:
                st["index"] += 1
            self._write("state.json", json.dumps(st))
        self._kill_leftovers()
        self._set_status(state="stopped")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--owner", required=True, help="user whose group may read the records")
    ap.add_argument("--user", default="ddpharvest", help="sandbox user the workloads run as")
    ap.add_argument("--base", default="/var/lib/ddp-harvest")
    ap.add_argument("--repos", default="/usr/local/lib/ddp-harvest/repos.txt")
    a = ap.parse_args()
    if os.geteuid() != 0:
        raise SystemExit("run as root")
    return Harvester(a.base, a.repos, a.user, a.owner).run()


if __name__ == "__main__":
    raise SystemExit(main())
