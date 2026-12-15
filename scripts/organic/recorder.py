#!/usr/bin/env python3
"""ddp-lab organic recorder: run the experiment tracer all the time, into hourly files.

Runs as root under systemd (ddp-organic.service). scripts/organic/install.sh copies it into
/usr/local/lib/ddp-organic, root-owned, because root must never run code from the repository:
the owner's agents can edit the repository. Standard library only (the system python3).

Under BASE (/var/lib/ddp-organic, root:<owner> 0750):
  traces/<UTC YYYYmmddTHHMMSS>_<boot8>.tsv   the file being written; .tsv.gz once closed
  status.json   state, current file, counts; rewritten every few seconds
  control/      owned by the owner, so the owner needs no sudo:
                  paused  while it exists, nothing is traced
                  forget  holds N: delete every file with data from the last N minutes
Files rotate at each UTC hour. Each starts with a "#ddp-organic" line giving the boot id and a
wall/monotonic clock pair: event times are monotonic, and files of different boots never mix.
Messages (and bpftrace's stderr, e.g. "Lost N events") go to the journal: journalctl -u ddp-organic.

The recorder only reads the control files (no symlinks, at most 16 bytes) and never runs
anything from them. Trace files are created with O_EXCL | O_NOFOLLOW in a root-owned directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import pwd
import queue
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_STRLEN = 200  # as agent_trace/collect.py: bpftrace 0.20's maximum, see docs/ebpf.md
BTF_PATH = "/sys/kernel/btf/vmlinux"
FORGET_MAX_MIN = 7 * 24 * 60
HEADER = "#ddp-organic v1"


def log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def bpftrace_command(script: str) -> tuple[list[str], dict[str, str]]:
    """bpftrace with the collector's environment (agent_trace/collect.bpftrace_command)."""
    env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "BPFTRACE_MAX_STRLEN": str(MAX_STRLEN)}
    kconfig = f"/lib/modules/{platform.release()}/build/include/linux/kconfig.h"
    if not os.path.exists(kconfig) and os.path.exists(BTF_PATH):
        env |= {"BPFTRACE_KERNEL_SOURCE": "", "BPFTRACE_KERNEL_BUILD": ""}
    return ["bpftrace", script], env


def read_control(path: Path) -> bytes | None:
    """Contents of a control file (at most 16 bytes), b"" if it is not a regular file, None if
    it does not exist. Never follows a symlink."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        return b""  # a symlink (ELOOP) or a fifo: treat as present but empty
    try:
        return os.read(fd, 16) if stat.S_ISREG(os.fstat(fd).st_mode) else b""
    finally:
        os.close(fd)


class Recorder:
    def __init__(self, base: str, script: str, owner: str, cap_gb: float, min_free_gb: float):
        self.base = Path(base)
        self.traces = self.base / "traces"
        self.control = self.base / "control"
        self.script = script
        self.gid = pwd.getpwnam(owner).pw_gid
        self.cap = int(cap_gb * 2**30)
        self.min_free = int(min_free_gb * 2**30)
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.lock = threading.Lock()  # current file
        self.files_lock = threading.Lock()  # compression and deletion of closed files
        self.compress_q: queue.Queue[Path | None] = queue.Queue()
        self.stop = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.reader: threading.Thread | None = None
        self.f = None
        self.fpath: Path | None = None
        self.fhour: tuple | None = None
        self.lines = self.bytes = self.lost = 0
        self.state, self.reason = "starting", ""
        self.used = 0
        self.retry_at = 0.0
        self.backoff = 5.0

    # files ---------------------------------------------------------------------------------
    def _open(self) -> None:
        t = time.time()
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(t))
        for n in range(100):
            name = f"{stamp}_{self.boot_id[:8]}" + (f"_{n}" if n else "") + ".tsv"
            try:
                fd = os.open(self.traces / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o640)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("no free trace file name")
        os.fchown(fd, 0, self.gid)
        self.f = os.fdopen(fd, "wb", buffering=1 << 20)
        self.fpath, self.fhour = self.traces / name, time.gmtime(t)[:4]
        self.f.write(
            f"{HEADER}\tboot_id={self.boot_id}\twall_ns={time.time_ns()}\tmono_ns={time.monotonic_ns()}\n".encode()
        )

    def _close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.compress_q.put(self.fpath)
            self.f = self.fpath = self.fhour = None

    def _rotate_if_due(self) -> None:
        if self.f is not None and time.gmtime()[:4] != self.fhour:
            self._close()
            self._open()

    def _compressor(self) -> None:
        while (path := self.compress_q.get()) is not None:
            with self.files_lock:
                try:
                    self._compress(path)
                except OSError as e:
                    log(f"compress {path.name}: {e}")

    def _compress(self, path: Path) -> None:
        if not path.exists():
            return  # forgotten meanwhile
        st = path.stat()
        gz, tmp = path.with_name(path.name + ".gz"), path.with_name(path.name + ".gz.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o640)
        os.fchown(fd, 0, self.gid)
        with open(path, "rb") as src, os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as out:
                shutil.copyfileobj(src, out, 1 << 20)
        os.replace(tmp, gz)
        os.utime(gz, ns=(st.st_atime_ns, st.st_mtime_ns))  # forget goes by when data was written
        path.unlink()

    # tracer --------------------------------------------------------------------------------
    def _start(self) -> None:
        cmd, env = bpftrace_command(self.script)
        with self.lock:
            self._open()
        self.proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.reader = threading.Thread(target=self._read, args=(self.proc,), daemon=True)
        self.reader.start()
        threading.Thread(target=self._errors, args=(self.proc,), daemon=True).start()
        self.state, self.reason = "attaching", ""
        log(f"bpftrace started (pid {self.proc.pid}) into {self.fpath.name}")

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            if line.startswith(b"Lost "):  # some bpftrace versions report losses on stdout
                m = re.match(rb"Lost (\d+) events", line)
                self.lost += int(m.group(1)) if m else 0
            with self.lock:
                if self.f is None:
                    continue
                self._rotate_if_due()
                self.f.write(line)
                self.lines += 1
                self.bytes += len(line)
            if self.state == "attaching" and line.startswith(b"#ddp-lab-trace"):
                self.state = "recording"
                self.backoff = 5.0

    def _errors(self, proc: subprocess.Popen) -> None:
        for raw in proc.stderr:
            line = raw.decode(errors="replace").rstrip()
            m = re.search(r"Lost (\d+) events", line)
            if m:
                self.lost += int(m.group(1))
            log(f"bpftrace: {line}")

    def _stop_tracer(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGINT)  # bpftrace flushes on SIGINT
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            if self.reader is not None:
                self.reader.join(timeout=20)
            log(f"bpftrace stopped (exit {self.proc.returncode})")
            self.proc = self.reader = None
        with self.lock:
            self._close()

    # control -------------------------------------------------------------------------------
    def _forget(self) -> None:
        req = self.control / "forget"
        data = read_control(req)
        if data is None:
            return
        try:
            req.unlink()
        except OSError:
            pass
        try:
            minutes = max(1, min(int(data.strip()), FORGET_MAX_MIN))
        except ValueError:
            log(f"forget: ignored {data!r}")
            return
        cutoff = time.time() - 60 * minutes
        removed = []
        with self.lock:  # the current file always holds recent data: replace it
            if self.f is not None:
                self.f.close()
                self.fpath.unlink()
                removed.append(self.fpath.name)
                self.f = None
                self._open()
        with self.files_lock:
            for p in self.traces.iterdir():
                if p.name.endswith((".tsv", ".tsv.gz", ".gz.tmp")) and p != self.fpath:
                    if p.lstat().st_mtime >= cutoff:
                        p.unlink()
                        removed.append(p.name)
        log(f"forget {minutes} min: deleted {len(removed)} files")

    def _usage(self) -> int:
        return sum(e.stat().st_size for e in os.scandir(self.traces) if e.is_file())

    def _write_status(self) -> None:
        s = {
            "state": self.state,
            "reason": self.reason,
            "file": self.fpath.name if self.fpath else None,
            "lines": self.lines,
            "bytes": self.bytes,
            "lost_events": self.lost,
            "traces_bytes": self.used,
            "bpftrace_pid": self.proc.pid if self.proc else None,
            "boot_id": self.boot_id,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        tmp = self.base / "status.json.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o640)
        os.fchown(fd, 0, self.gid)
        with os.fdopen(fd, "w") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, self.base / "status.json")

    # main loop -----------------------------------------------------------------------------
    def run(self) -> int:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: self.stop.set())
        compressor = threading.Thread(target=self._compressor, daemon=True)
        compressor.start()
        for p in sorted(self.traces.glob("*.tsv")):  # left open by a crash or power loss
            self.compress_q.put(p)
        next_usage = next_status = 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            if now >= next_usage:
                self.used, next_usage = self._usage(), now + 60
                free = shutil.disk_usage(self.traces).free
            paused = read_control(self.control / "paused") is not None
            full = self.used > self.cap or free < self.min_free
            if self.proc is not None and self.proc.poll() is not None:
                log(f"bpftrace exited unexpectedly ({self.proc.returncode}); retry in {self.backoff:.0f} s")
                self._stop_tracer()
                self.retry_at, self.backoff = now + self.backoff, min(self.backoff * 2, 600)
                self.state = "restarting"
            if paused or full:
                if self.proc is not None:
                    self._stop_tracer()
                self.state = "paused" if paused else "stopped"
                self.reason = "" if paused else f"disk: traces {self.used >> 20} MiB, free {free >> 20} MiB"
            elif self.proc is None and now >= self.retry_at:
                self._start()
            self._forget()
            if now >= next_status:
                with self.lock:
                    self._rotate_if_due()
                    if self.f is not None:
                        self.f.flush()
                self._write_status()
                next_status = now + 5
            self.stop.wait(1)
        self._stop_tracer()
        self.state = "stopped"
        self._write_status()
        self.compress_q.put(None)
        compressor.join(timeout=300)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--owner", required=True, help="user whose group may read the traces")
    ap.add_argument("--base", default="/var/lib/ddp-organic")
    ap.add_argument("--script", default="/usr/local/lib/ddp-organic/organic.bt")
    ap.add_argument("--cap-gb", type=float, default=20.0, help="stop tracing above this much data")
    ap.add_argument("--min-free-gb", type=float, default=5.0, help="stop tracing below this free space")
    a = ap.parse_args()
    if os.geteuid() != 0:
        raise SystemExit("run as root (bpftrace needs it)")
    log(f"recorder starting: base {a.base}, script {a.script}, owner {a.owner}")
    return Recorder(a.base, a.script, a.owner, a.cap_gb, a.min_free_gb).run()


if __name__ == "__main__":
    raise SystemExit(main())
