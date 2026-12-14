"""Record one labelled run: start bpftrace, run a command, stop bpftrace, write metadata.

Linux only. Run as your normal user after `sudo -v` (the script calls `sudo -n bpftrace`), so the
workload itself does not run as root. Use --as-user to run the workload as a separate
unprivileged account (ddpwork in docs/ebpf.md): an autonomous agent running as you could reuse
your cached sudo and reach your files.

    agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/repoA \
        --label agent --category agent --workload agent_fix_failing_tests_repoA \
        -- claude -p "fix the failing tests"

Output: data/raw/<run_id>/{trace.tsv, meta.json, bpftrace.err, workload.log}. Traces contain
file paths, command names and the hosts a run talked to, so treat data/ as private (it is
git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from ddplab.agent_trace.schema import CATEGORIES
from ddplab.agent_trace.sessions import LAUNCHER_SUDO_ENV, load_run, root_marker

DEFAULT_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ebpf" / "trace.bt"
BTF_PATH = "/sys/kernel/btf/vmlinux"
# bpftrace cuts strings at 64 bytes by default (63 chars + ".."), which cut a quarter of the file
# paths in the first real traces and with them the extension that tokenization relies on.
# 200 is the largest value bpftrace 0.20 accepts.
MAX_STRLEN = 200
TRACE_HEADER = b"#ddp-lab-trace"  # printed by the probe script's BEGIN block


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
    through `env` after sudo rather than in our own process. See MAX_STRLEN for the other one.
    """
    release = release or platform.release()
    kconfig = os.path.join(modules_root, release, "build", "include", "linux", "kconfig.h")
    cmd = ["sudo", "-n", "env", f"BPFTRACE_MAX_STRLEN={MAX_STRLEN}"]
    if not os.path.exists(kconfig) and os.path.exists(btf_path):
        cmd += ["BPFTRACE_KERNEL_SOURCE=", "BPFTRACE_KERNEL_BUILD="]
    return cmd + ["bpftrace", script]


def wait_for_trace_header(
    trace_path: Path, tracer: subprocess.Popen, timeout: float
) -> float | None:
    """Seconds until the probe script's BEGIN line reached the trace, or None (exit or timeout).

    bpftrace runs BEGIN only after every probe is attached, so the header line is the signal that
    the workload can start. A fixed sleep is not enough: the libc uprobes of trace v2 took 8.7 s
    to attach on WSL2, and a workload started after a 3 s sleep lost its first 6 seconds,
    including the root marker, so its session came out empty.
    """
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with open(trace_path, "rb") as f:
                if TRACE_HEADER in f.read(4096):
                    return time.monotonic() - t0
        except OSError:
            pass  # WSL's /mnt drives can fail a read while bpftrace writes (ENODATA): retry
        if tracer.poll() is not None:
            return None
        time.sleep(0.1)
    return None


def count_truncated(trace_path: str, max_strlen: int = MAX_STRLEN) -> int:
    """Path fields bpftrace cut off: it keeps max_strlen - 1 characters and appends "..".

    Cut paths lose their file extension, which tokenization turns into the path class, so the
    collector reports how many there are instead of letting them pass silently.
    """
    n = 0
    with open(trace_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            for field in line.rstrip("\n").split("\t")[5:]:
                if len(field) == max_strlen + 1 and field.endswith(".."):
                    n += 1
    return n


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


def parse_meta_pairs(pairs: list[str]) -> dict[str, str]:
    """--meta KEY=VALUE arguments (e.g. agent=claude-code, agent_version=2.1.341) as a dict."""
    out: dict[str, str] = {}
    for p in pairs:
        key, sep, value = p.partition("=")
        if not sep or not key:
            raise ValueError(f"--meta needs KEY=VALUE, got {p!r}")
        out[key] = value
    return out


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


def _save_trace(tmp: Path, out: Path, *files) -> None:
    for f in files:
        f.close()
    for name in ("trace.tsv", "bpftrace.err"):
        if (tmp / name).exists():
            shutil.move(str(tmp / name), str(out / name))
    shutil.rmtree(tmp, ignore_errors=True)


def session_completeness(run_dir: str) -> dict:
    """Did the trace keep the whole session? Every process of a finished workload must exit.

    A process that never exits in the session means the trace lost events (or the workload left a
    background process behind, which the collector also warns about).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        events = load_run(run_dir).events
    procs = {e.pid for e in events}
    exited = {e.pid for e in events if e.kind == "exit"}
    return {
        "session_events": len(events),
        "processes": len(procs),
        "processes_never_exit": len(procs - exited),
        "warnings": [str(w.message) for w in caught],
    }


def _stop_tracer(tracer: subprocess.Popen) -> None:
    if tracer.poll() is not None:
        return
    tracer.send_signal(signal.SIGINT)  # sudo relays it; bpftrace flushes on SIGINT
    try:
        tracer.wait(timeout=10)
    except subprocess.TimeoutExpired:
        subprocess.run(["sudo", "-n", "pkill", "-INT", "-f", "trace.bt"], check=False)
        tracer.wait(timeout=10)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agent-trace collect", description=__doc__)
    ap.add_argument("--label", required=True, choices=["agent", "benign"])
    ap.add_argument("--category", required=True, choices=CATEGORIES)
    ap.add_argument("--workload", required=True, help="stable task name; used for group splits")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--host", default=socket.gethostname())
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument(
        "--attach-timeout",
        type=float,
        default=90.0,
        help="give up if bpftrace has not attached all probes after this many seconds",
    )
    ap.add_argument(
        "--warmup", type=float, default=0.5, help="extra seconds after bpftrace reports ready"
    )
    ap.add_argument("--cooldown", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=None, help="kill the workload after N seconds")
    ap.add_argument("--as-user", default=None, help="run the workload as this user (via sudo -u)")
    ap.add_argument(
        "--workdir", default=None, help="workload cwd (default: --as-user's home, or .)"
    )
    ap.add_argument(
        "--meta", action="append", default=[], help="KEY=VALUE stored in meta.json extra"
    )
    ap.add_argument(
        "--post-check",
        default=None,
        help="shell command run in the workdir after tracing stops (e.g. the test suite); "
        "its exit code says whether the run achieved its task",
    )
    ap.add_argument(
        "--interactive",
        action="store_true",
        help="attach the workload to this terminal, for real human sessions (category shell); "
        "no workload.log",
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <command to run>")
    args = ap.parse_args(argv)

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("give the workload command after --")
    try:
        extra = parse_meta_pairs(args.meta)
    except ValueError as e:
        ap.error(str(e))
    if platform.system() != "Linux":
        sys.exit("collect only works on Linux (use the Ubuntu VM)")
    if args.interactive and not sys.stdin.isatty():
        ap.error("--interactive needs a terminal")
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

    # The trace is written to a local Linux directory and moved into --out after tracing stops.
    # On WSL, bpftrace writing straight into /mnt/<drive> silently lost up to 70% of the lines
    # (4 of 4 test runs cut, 7 of 38 sessions of the first matrix round), with no "Lost events".
    tmp = Path(tempfile.mkdtemp(prefix=f"ddp-{run_id}-"))
    trace_f = open(tmp / "trace.tsv", "wb")
    err_f = open(tmp / "bpftrace.err", "wb")
    # In an interactive session the person's Ctrl-C goes to the terminal's foreground process
    # group; a new session keeps it from reaching the tracer.
    tracer = subprocess.Popen(
        bpftrace_command(args.script),
        stdout=trace_f,
        stderr=err_f,
        start_new_session=args.interactive,
    )
    work = None
    try:  # never leave a tracer (or a workload) running if the collector itself fails
        ready_s = wait_for_trace_header(tmp / "trace.tsv", tracer, args.attach_timeout)
        if ready_s is None:
            _stop_tracer(tracer)
            err = (tmp / "bpftrace.err").read_text(errors="replace")[-500:]
            sys.exit(
                f"bpftrace was not ready after {args.attach_timeout:.0f} s (sudo credentials not "
                "cached with `sudo -v`, the probe script failed to compile, or it prints no "
                f"{TRACE_HEADER.decode()} line in BEGIN); {out} is incomplete:\n{err}"
            )
        time.sleep(args.warmup)

        marker = root_marker(run_id)
        # stdin from /dev/null: a workload must never wait for keyboard input (an agent that
        # asks a question would hang until --timeout). Output goes to a file, so every run sees
        # the same non-terminal stdout however the collector itself was started. --interactive
        # is the one exception: a person types into the workload through this terminal.
        log_f = None
        if args.interactive:
            stdio: dict = {}
            print(f"[collect] tracing {run_id}: work in this shell, then type exit", flush=True)
        else:
            log_f = open(out / "workload.log", "wb")
            stdio = {"stdin": subprocess.DEVNULL, "stdout": log_f, "stderr": subprocess.STDOUT}
        t_start, t_start_wall = time.monotonic_ns(), time.time_ns()
        work = subprocess.Popen(
            workload_command(cmd, args.as_user, workdir),
            cwd=launch_cwd,
            preexec_fn=_touch_marker(marker),
            **stdio,
        )
        root_pid = work.pid  # our namespace's pid; resolve_root_pid finds the traced one
        if args.interactive:  # after Popen, so the workload keeps its SIGINT
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        timed_out = False
        try:
            exit_code = work.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop_workload(work, args.as_user)
            exit_code = work.returncode
        t_end, t_end_wall = time.monotonic_ns(), time.time_ns()
        if log_f is not None:
            log_f.close()
    except BaseException:
        if work is not None and work.poll() is None:
            _stop_workload(work, args.as_user)
        _stop_tracer(tracer)
        _save_trace(tmp, out, trace_f, err_f)  # keep what there is, for debugging
        raise

    time.sleep(args.cooldown)
    _stop_tracer(tracer)
    _save_trace(tmp, out, trace_f, err_f)

    check = None
    if args.post_check is not None:  # after tracing stopped, so it is not part of the session
        r = subprocess.run(
            workload_command(["bash", "-c", args.post_check], args.as_user, workdir),
            cwd=launch_cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        check = {"cmd": args.post_check, "exit_code": r.returncode, "tail": tail}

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
        # wall clock at the same instants, to line up timestamped agent logs with the trace
        "t_start_wall_ns": t_start_wall,
        "t_end_wall_ns": t_end_wall,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "post_check": check,
        "extra": extra,
        "tracer_ready_s": round(ready_s, 2),
        "max_strlen": MAX_STRLEN,
        "truncated_fields": count_truncated(str(out / "trace.tsv")),
        "kernel": platform.release(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "user": os.environ.get("USER", ""),
        "run_as": args.as_user or os.environ.get("USER", ""),
        "workdir": workdir,
        "launcher": LAUNCHER_SUDO_ENV if args.as_user is not None else None,
        "interactive": args.interactive,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    meta["completeness"] = session_completeness(str(out))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(out / "trace.tsv", "rb") as f:
        n_lines = sum(1 for _ in f)
    note = " (timed out)" if timed_out else ""
    if check is not None:
        note += f", post-check exit code {check['exit_code']}"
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
    if meta["truncated_fields"]:
        print(
            f"[collect] WARNING: {meta['truncated_fields']} path fields longer than "
            f"{MAX_STRLEN - 1} chars were cut off by bpftrace"
        )
    c = meta["completeness"]
    if c["session_events"] == 0 or c["processes_never_exit"]:
        print(
            f"[collect] WARNING: incomplete session ({c['session_events']} events, "
            f"{c['processes_never_exit']} of {c['processes']} processes never exit): the trace "
            "lost events or the workload left a process running; do not use this run"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
