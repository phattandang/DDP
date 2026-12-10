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

DEFAULT_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ebpf" / "trace.bt"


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
    tracer = subprocess.Popen(
        ["sudo", "-n", "bpftrace", args.script], stdout=trace_f, stderr=err_f
    )
    time.sleep(args.warmup)
    if tracer.poll() is not None:
        err = (out / "bpftrace.err").read_text(errors="replace")[-500:]
        sys.exit(f"bpftrace exited early (did you run `sudo -v` first?):\n{err}")

    t_start = time.monotonic_ns()
    work = subprocess.Popen(cmd)
    root_pid = work.pid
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
