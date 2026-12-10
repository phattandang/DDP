# Collecting eBPF traces

eBPF needs Linux. Use an Ubuntu 22.04 or 24.04 VM (VirtualBox, Hyper-V, Multipass, or a cloud VM). Give it 4 to 6 GB of RAM. WSL2's stock kernel may not support the tracepoints used here, so a full VM is the safer route.

## Setup in the VM

```bash
sudo apt update
sudo apt install -y bpftrace linux-headers-$(uname -r) python3-venv git
git clone <your repo url> && cd ddp-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # collection needs no torch
```

## Sanity check first (the probe script has not been run on a real kernel yet)

```bash
sudo bpftrace -e 'tracepoint:syscalls:sys_enter_openat { @[comm] = count(); } interval:s:3 { exit(); }'
sudo bpftrace scripts/ebpf/trace.bt | head -20     # Ctrl-C after a few lines
```

You should see tab separated lines like `123456789\topen\t4242\t4242\tbash\t/etc/passwd\t`. If a probe fails to attach, fix `scripts/ebpf/trace.bt` (kernel versions differ in tracepoint field names) and record the change here.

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
