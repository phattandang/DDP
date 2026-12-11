# Collecting eBPF traces

eBPF needs Linux. Two working options:

- **WSL2 with Ubuntu 24.04 (what the owner uses).** Verified on 2026-12-10: WSL kernel 6.18.58.1, bpftrace 0.20.2. Install with `wsl --install -d Ubuntu-24.04 --location D:\WSL\Ubuntu-24.04` to keep the virtual disk off a small C: drive.
- **A full VM** (VirtualBox, VMware, Multipass, or a cloud VM) with Ubuntu 22.04 or 24.04 and 4 to 6 GB of RAM. Windows 11 Home has no Hyper-V, so use VirtualBox or VMware there. A second machine type is useful later for host-generalization splits.

## Setup (WSL2 or VM)

```bash
sudo apt update
sudo apt install -y bpftrace python3-venv python3-pip git
# full VM only, and only if /sys/kernel/btf/vmlinux is missing: sudo apt install -y linux-headers-$(uname -r)
python3 -m venv ~/.venvs/ddp && source ~/.venvs/ddp/bin/activate
cd /mnt/d/DDP/DDP           # WSL: use the Windows checkout directly; on a VM, git clone instead
pip install --no-deps -e . && pip install numpy pyyaml pytest ruff   # collection needs no torch
```

Keep workload repos inside the Linux filesystem (`~/work/...`), never under `/mnt/c` or `/mnt/d`: those paths pollute the path tokens and go through a slow file bridge.

**WSL only: make it behave like a plain Linux host.** By default WSL puts the Windows PATH into Linux and lets Linux launch Windows `.exe` files, so an agent could call Windows tools and traces would contain WSL-only behaviour no Linux server has. `/etc/wsl.conf` on the collection distro:

```ini
[boot]
systemd=true
command="echo 0 > /proc/sys/fs/binfmt_misc/WSLInterop"

[user]
default=pdang

[interop]
enabled=false
appendWindowsPath=false
```

Apply with `wsl --terminate Ubuntu-24.04` from Windows, then reopen. `[interop] enabled=false` alone is not enough: WSL still registers the `.exe` handler, so launching a Windows binary hangs instead of failing; the boot command disables the handler. Check: `echo $PATH` has no `/mnt/` entries, and `cat /proc/sys/fs/binfmt_misc/WSLInterop` prints `disabled`. Cost: `cursor .` or `explorer.exe .` no longer work from the Ubuntu terminal.

## Sanity check

```bash
sudo bpftrace -e 'tracepoint:syscalls:sys_enter_openat { @[comm] = count(); } interval:s:3 { exit(); }'
sudo -v
agent-trace collect --label benign --category other --workload sanity_check --out /tmp/ddp_raw -- \
  bash -c 'for i in 1 2 3; do cat /etc/hostname; ls /tmp; done'
python -c "from ddplab.agent_trace.sessions import load_run; import glob; \
  s = load_run(glob.glob('/tmp/ddp_raw/*/')[0]); print(len(s.events), sorted({e.comm for e in s.events}))"
```

The session should contain only `bash`, `cat` and `ls` events. If a probe fails to compile or attach, fix `scripts/ebpf/trace.bt` (kernel versions differ in tracepoint fields) and record the change below.

## Kernel and platform fixes (record every change here)

| date | problem | fix |
| --- | --- | --- |
| 2026-12-10 | WSL2 ships `/lib/modules/<release>/build` pointing at an incomplete header tree. bpftrace 0.20 then fails on any `args->...` with `kconfig.h file not found` instead of using BTF. | `collect.bpftrace_command` sets an empty `BPFTRACE_KERNEL_SOURCE`/`BPFTRACE_KERNEL_BUILD` (via `sudo env`) when `kconfig.h` is missing but `/sys/kernel/btf/vmlinux` exists. For manual runs: `sudo BPFTRACE_KERNEL_SOURCE= BPFTRACE_KERNEL_BUILD= bpftrace scripts/ebpf/trace.bt`. |
| 2026-12-10 | On kernel 6.18, `sched_process_fork` exposes `child_comm` as a `__data_loc` string, which bpftrace 0.20 reads as an integer (`%s specifier expects a value of type string`). | `trace.bt` prints `comm` for the fork's a2. The child's comm equals the parent's at fork time, so the output is unchanged on every kernel. |
| 2026-12-10 | WSL2 distros (and containers) run in a nested pid namespace. The collector's `Popen.pid` differs from the global pid bpftrace reports, so sessions came out empty. | The collector's child opens a nonexistent marker path (`/ddp-lab-root-marker/<run_id>`) just before exec. `sessions.resolve_root_pid` takes the pid from that traced open; `meta.json` stores it as `root_marker`. The marker event is dropped from the session. |

## Collect a run

```bash
sudo -v                                   # cache sudo credentials; the collector uses sudo -n
agent-trace collect --label benign --category ci --workload pytest_loop -- bash -c 'for i in 1 2 3; do pytest -q; done'
agent-trace collect --label agent --category agent --workload fix_failing_tests -- claude -p "fix the failing tests in ./repo"
```

Each run lands in `data/raw/<run_id>/` with `trace.tsv`, `meta.json` and `bpftrace.err`. The workload runs as your user, only the probe uses sudo. Sessions are extracted later as the launched process and all its descendants.

## Known limits (v1)

- **Lost events.** bpftrace drops events under heavy load and prints "Lost N events" into `bpftrace.err`. The collector warns. If it happens often, narrow the probes or batch the workload.
- **No network destination.** `connect` records only the file descriptor. Adding the destination address (agents talk to LLM APIs) is the most valuable next probe change.
- **Descendants only.** Events from daemons started outside the workload's process tree are not part of the session.
- **Clock.** `nsecs` in bpftrace and `time.monotonic_ns()` in Python both use CLOCK_MONOTONIC, which is how the time window in `meta.json` lines up with the trace.
