"""Record one labelled run: start bpftrace, run a command, stop bpftrace, write metadata.

Linux only. Run as your normal user after `sudo -v` (the script calls `sudo -n bpftrace`), so the
workload itself does not run as root. Use --as-user to run the workload as a separate
unprivileged account (ddpwork in docs/ebpf.md): an autonomous agent running as you could reuse
your cached sudo and reach your files.

    agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/repoA \
        --label agent --category agent --workload agent_fix_failing_tests_repoA \
        -- claude -p "fix the failing tests"

Output: data/raw/<run_id>/{trace.tsv, meta.json, bpftrace.err}. Traces contain file paths and
command names, so treat data/ as private (it is git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ddplab.agent_trace.sessions import LAUNCHER_SUDO_ENV, root_marker

DEFAULT_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ebpf" / "trace.bt"
BTF_PATH = "/sys/kernel/btf/vmlinux"


def _touch_marker(path: str):
    """preexec_fn for the workload: runs in the child after fork, before exec.

    The open fails (the path never exists) but bpftrace still records the attempt with the
    child's pid as the kernel sees it, which is how sessions.py finds the root process.
    """

    def touch() -> None:
        try:
            os.close(os.open(path, os.O_RDONLY))
        except OSError:
            pass

    return touch


def bpftrace_command(
    script: str,
    release: str | None = None,
    modules_root: str = "/lib/modules",
    btf_path: str = BTF_PATH,
) -> list[str]:
    """Build the sudo + bpftrace command line.

    bpftrace 0.20 compiles tracepoint argument structs against kernel headers whenever
    /lib/modules/<release>/build exists, and fails ("kconfig.h not found") if that tree is
    incomplete instead of falling back to BTF. WSL2 ships exactly such a partial tree. When the
    headers are unusable but the kernel exposes BTF, an empty BPFTRACE_KERNEL_SOURCE makes
    bpftrace skip headers and use BTF. sudo resets the environment, so the variables are set
    through `env` after sudo rather than in our own process.
    """
    release = release or platform.release()
    kconfig = os.path.join(modules_root, release, "build", "include", "linux", "kconfig.h")
    cmd = ["sudo", "-n"]
    if not os.path.exists(kconfig) and os.path.exists(btf_path):
        cmd += ["env", "BPFTRACE_KERNEL_SOURCE=", "BPFTRACE_KERNEL_BUILD="]
    return cmd + ["bpftrace", script]


def workload_command(cmd: list[str], as_user: str | None, workdir: str) -> list[str]:
    """The command that launches the workload, optionally as another user.

    The collector's own cwd (usually the repo under /mnt/d) is not readable by the workload user,
    so the workload is started from / and moves to `workdir` with `env -C` (env then execs the
    command in place). The extra sudo and env execs open every session the same way, agent or
    benign, so they cannot separate the classes.
    """
    if as_user is None:
        return list(cmd)
    return ["sudo", "-n", "-H", "-u", as_user, "env", "-C", workdir, *cmd]


def _stop_workload(work: subprocess.Popen, as_user: str | None) -> None:
    """Stop a workload that hit --timeout.

    Through sudo, SIGKILL would only kill sudo and orphan the workload (an agent would keep
    running and spending quota). sudo does relay SIGTERM, so send that first, then kill whatever
    the workload user still runs. The workload user is reserved for workloads, so this is safe.
    """
    work.terminate()
    try:
        work.wait(timeout=10)
    except subprocess.TimeoutExpired:
        work.kill()
        work.wait()
    if as_user is not None:
        subprocess.run(["sudo", "-n", "-u", as_user, "pkill", "-KILL", "-u", as_user], check=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agent-trace collect", description=__doc__)
    ap.add_argument("--label", required=True, choices=["agent", "benign"])
    ap.add_argument("--category", required=True, help="agent | ci | cron | build | shell | install | batch | other")
    ap.add_argument("--workload", required=True, help="stable task name; used for group splits")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--host", default=socket.gethostname())
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--warmup", type=float, default=3.0, help="seconds to let bpftrace attach")
    ap.add_argument("--cooldown", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=None, help="kill the workload after N seconds")
    ap.add_argument("--as-user", default=None, help="run the workload as this user (via sudo -u)")
    ap.add_argument("--workdir", default=None, help="workload cwd (default: --as-user's home, or .)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <command to run>")
    args = ap.parse_args(argv)

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("give the workload command after --")
    if platform.system() != "Linux":
        sys.exit("collect only works on Linux (use the Ubuntu VM)")
    import pwd  # Unix only, so imported after the platform check

    if args.as_user is not None:
        workdir = args.workdir or pwd.getpwnam(args.as_user).pw_dir
        launch_cwd = "/"  # see workload_command
    else:
        workdir = os.path.abspath(args.workdir or ".")
        launch_cwd = workdir

    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{args.workload}"
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=False)

    trace_f = open(out / "trace.tsv", "wb")
    err_f = open(out / "bpftrace.err", "wb")
    tracer = subprocess.Popen(bpftrace_command(args.script), stdout=trace_f, stderr=err_f)
    time.sleep(args.warmup)
    if tracer.poll() is not None:
        err = (out / "bpftrace.err").read_text(errors="replace")[-500:]
        sys.exit(
            "bpftrace exited early (sudo credentials not cached with `sudo -v`, "
            f"or the probe script failed to compile):\n{err}"
        )

    marker = root_marker(run_id)
    t_start = time.monotonic_ns()
    work = subprocess.Popen(
        workload_command(cmd, args.as_user, workdir),
        cwd=launch_cwd,
        preexec_fn=_touch_marker(marker),
    )
    root_pid = work.pid  # pid in our namespace; sessions.resolve_root_pid finds the traced one
    timed_out = False
    try:
        exit_code = work.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _stop_workload(work, args.as_user)
        exit_code = work.returncode
    t_end = time.monotonic_ns()

    time.sleep(args.cooldown)
    tracer.send_signal(signal.SIGINT)  # sudo relays it; bpftrace flushes on SIGINT
    try:
        tracer.wait(timeout=10)
    except subprocess.TimeoutExpired:
        subprocess.run(["sudo", "-n", "pkill", "-INT", "-f", "trace.bt"], check=False)
        tracer.wait(timeout=10)
    trace_f.close()
    err_f.close()

    meta = {
        "run_id": run_id,
        "label": args.label,
        "category": args.category,
        "workload": args.workload,
        "host": args.host,
        "cmd": cmd,
        "root_pid": root_pid,
        "root_marker": marker,
        "t_start_ns": t_start,
        "t_end_ns": t_end,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "kernel": platform.release(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "user": os.environ.get("USER", ""),
        "run_as": args.as_user or os.environ.get("USER", ""),
        "workdir": workdir,
        "launcher": LAUNCHER_SUDO_ENV if args.as_user is not None else None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(out / "trace.tsv", "rb") as f:
        n_lines = sum(1 for _ in f)
    note = " (timed out)" if timed_out else ""
    print(f"[collect] {run_id}: {n_lines} trace lines, workload exit code {exit_code}{note}")
    if args.as_user is not None:
        left = subprocess.run(["pgrep", "-u", args.as_user], capture_output=True, text=True)
        if left.stdout.strip():
            print(
                f"[collect] WARNING: {args.as_user} still runs pids {left.stdout.split()}; "
                "background processes left by the workload can slow the next run"
            )
    lost = (out / "bpftrace.err").read_text(errors="replace")
    if "Lost" in lost:
        print("[collect] WARNING: bpftrace reported lost events; see bpftrace.err")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
