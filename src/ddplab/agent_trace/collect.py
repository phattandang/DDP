"""Record one labelled run: start bpftrace, run a command, stop bpftrace, write metadata.

Linux only. Run as your normal user after `sudo -v` (the script calls `sudo -n bpftrace`), so the
workload itself does not run as root.

    agent-trace collect --label agent --category agent --workload fix_failing_tests \
        -- claude -p "fix the failing tests in ./repo"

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

from ddplab.agent_trace.sessions import root_marker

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
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <command to run>")
    args = ap.parse_args(argv)

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("give the workload command after --")
    if platform.system() != "Linux":
        sys.exit("collect only works on Linux (use the Ubuntu VM)")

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
    work = subprocess.Popen(cmd, preexec_fn=_touch_marker(marker))
    root_pid = work.pid  # pid in our namespace; sessions.resolve_root_pid finds the traced one
    try:
        exit_code = work.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        work.kill()
        exit_code = -9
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
        "kernel": platform.release(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "user": os.environ.get("USER", ""),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(out / "trace.tsv", "rb") as f:
        n_lines = sum(1 for _ in f)
    print(f"[collect] {run_id}: {n_lines} trace lines, workload exit code {exit_code}")
    lost = (out / "bpftrace.err").read_text(errors="replace")
    if "Lost" in lost:
        print("[collect] WARNING: bpftrace reported lost events; see bpftrace.err")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
