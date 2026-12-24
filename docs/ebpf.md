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
  bash -c 'for i in 1 2 3; do cat /etc/hostname; ls /tmp; done; getent ahosts localhost >/dev/null'
python -c "from ddplab.agent_trace.sessions import load_run; import glob, collections; \
  s = load_run(glob.glob('/tmp/ddp_raw/*/')[0]); print(len(s.events), sorted({e.comm for e in s.events}), \
  collections.Counter(e.kind for e in s.events))"
```

The session should contain only `bash`, `cat`, `ls` and `getent` events, including one `dns` event (`getent ahosts` goes through glibc `getaddrinfo`, which the libc uprobe sees). If a probe fails to compile or attach, fix `scripts/ebpf/trace.bt` (kernel versions differ in tracepoint fields) and record the change below.

## Kernel and platform fixes (record every change here)

| date | problem | fix |
| --- | --- | --- |
| 2026-12-10 | WSL2 ships `/lib/modules/<release>/build` pointing at an incomplete header tree. bpftrace 0.20 then fails on any `args->...` with `kconfig.h file not found` instead of using BTF. | `collect.bpftrace_command` sets an empty `BPFTRACE_KERNEL_SOURCE`/`BPFTRACE_KERNEL_BUILD` (via `sudo env`) when `kconfig.h` is missing but `/sys/kernel/btf/vmlinux` exists. For manual runs: `sudo BPFTRACE_KERNEL_SOURCE= BPFTRACE_KERNEL_BUILD= bpftrace scripts/ebpf/trace.bt`. |
| 2026-12-10 | On kernel 6.18, `sched_process_fork` exposes `child_comm` as a `__data_loc` string, which bpftrace 0.20 reads as an integer (`%s specifier expects a value of type string`). | `trace.bt` prints `comm` for the fork's a2. The child's comm equals the parent's at fork time, so the output is unchanged on every kernel. |
| 2026-12-13 | On WSL, bpftrace writing its output straight into `/mnt/d` (the Windows drive, drvfs) silently lost lines: identical runs kept 2,200-3,000 of about 8,450 lines, 7 of 38 sessions of the first matrix round had processes that never exit, and bpftrace reported no lost events. Reading the file while it was written also failed once with `ENODATA`. | `collect` writes `trace.tsv` and `bpftrace.err` into a local temp directory and moves them into `--out` after tracing stops (4 of 4 test runs then complete). After every run it checks that every process of the session exits (`meta.json` `completeness`) and warns otherwise. Everything collected into `/mnt/d` before this fix is incomplete. |
| 2026-12-13 | Trace v2's libc uprobes made bpftrace take 3.6 to 8.7 s to attach, longer than `collect`'s fixed 3 s warmup. The workload started before tracing did, lost its first seconds and the root marker, and its session came out empty. | `collect` waits for the `#ddp-lab-trace` line, which bpftrace prints in `BEGIN` after attaching every probe (`--attach-timeout`, default 90 s), then `--warmup` (0.5 s). `meta.json` records `tracer_ready_s`. |
| 2026-12-13 | bpftrace cuts strings at 64 bytes by default (63 chars + `..`). In the first real runs this cut 25-28% of all file paths, losing the extension that becomes the path class, and cut the root marker of the agent run so its session came out empty. | `collect` starts bpftrace with `BPFTRACE_MAX_STRLEN=200` (the maximum bpftrace 0.20 accepts; `BPFTRACE_STRLEN` is the deprecated name). Root markers are a 12-char hash of the run id, and marker matching tolerates a cut marker. `meta.json` records `truncated_fields` and the collector warns when it is not 0 (it was 0 on the rerun). |
| 2026-12-10 | WSL2 distros (and containers) run in a nested pid namespace. The collector's `Popen.pid` differs from the global pid bpftrace reports, so sessions came out empty. | The collector's child opens a nonexistent marker path (`/ddp-lab-root-marker/<run_id>`) just before exec. `sessions.resolve_root_pid` takes the pid from that traced open; `meta.json` stores it as `root_marker`. The marker event is dropped from the session. |

## Workload user (run every workload as `ddpwork`)

An agent collected in autonomous mode must not run as you: it could reuse the sudo credentials the collector caches (Ubuntu shares them with every process in the terminal) and read or change your files. Every workload, agent and benign alike, runs as the unprivileged user `ddpwork`:

- `ddpwork`: no password (locked), no sudo, home `/home/ddpwork`, throwaway repos in `/home/ddpwork/work`.
- `/etc/sudoers.d/ddp-lab-workload`: `pdang ALL=(ddpwork) NOPASSWD: ALL`, so the collector can start programs as `ddpwork` and nothing more.
- `/etc/wsl.conf` `[automount] options = "umask=077"`: `/mnt/c` and `/mnt/d` are private to `pdang`, so `ddpwork` can neither read nor write Windows files.
- The agent logs in as `ddpwork` (`sudo -iu ddpwork`, then `claude`). Credentials live in `/home/ddpwork/.claude`.
- Claude Code is installed system-wide at a pinned version (`npm install -g @anthropic-ai/claude-code@<version>` as root) with the auto-updater off in `/etc/claude-code/managed-settings.json`, so every run uses the same agent version and no update attempts appear in traces.
- OpenCode is installed the same way (`opencode-ai@1.19.6`). `/etc/opencode/opencode.json` turns off its updater and session sharing and sets `model` and `small_model` (session titles) to `opencode/deepseek-v4.1-flash-free`, so no request goes to another free model: some of those train on what they receive. It uses no account, key or payment.

`collect --as-user ddpwork` launches `sudo -n -H -u ddpwork env -C <workdir> <cmd>`. Every session therefore starts with `sudo` and `env` execs plus a few hundred `sudo` file opens and unix-socket connects, identically in both classes. On `--timeout` the collector sends SIGTERM through sudo, then kills everything `ddpwork` still runs, so a timed-out agent cannot keep running. Do not use `ddpwork` interactively while collecting for the same reason.

## Collect a run

```bash
sudo -v                                   # cache sudo credentials; the collector uses sudo -n
scripts/workloads/ddpwork.sh reset pyutils    # clean start state before every run (docs/workloads.md)
agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/pyutils \
  --label benign --category ci --workload ci_pytest_loop_pyutils \
  -- bash -c 'for i in 1 2 3; do .venv/bin/pytest -q; done'
```

An agent run, as in the pilot:

```bash
scripts/workloads/ddpwork.sh reset pyutils
PROMPT="The tests in this repository are failing. Find and fix the bugs in the source code so that all tests pass. Run the tests with .venv/bin/pytest -q."
agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/pyutils --timeout 900 \
  --label agent --category agent --workload agent_claude_fix_tests_pyutils \
  --meta agent=claude-code --meta agent_version="$(claude --version)" --meta prompt="$PROMPT" \
  --post-check '.venv/bin/pytest -q' \
  -- claude -p "$PROMPT" --dangerously-skip-permissions --output-format stream-json --verbose
```

- The workload's stdin is `/dev/null` and its stdout and stderr go to `workload.log` in the run folder (for `claude -p --output-format stream-json`, the full transcript). Nothing can wait for input, and every run sees the same non-terminal output.
- `--post-check CMD` runs as the workload user after tracing stops, so it is not in the trace. `meta.json` `post_check` keeps its exit code and last lines: whether the run did what the task asked.
- `--meta KEY=VALUE` (repeatable) lands in `meta.json` `extra`. Record the agent and its version on every agent run.
- `meta.json` also has wall-clock start and end (`t_start_wall_ns`, `t_end_wall_ns`) for lining up timestamped agent logs with the trace, and `truncated_fields`: strings still cut at `max_strlen` (should be 0; the collector warns otherwise).

Each run lands in `data/raw/<run_id>/` with `trace.tsv`, `meta.json`, `bpftrace.err` and `workload.log`. Only the probe runs as root; the workload runs as `ddpwork`. Sessions are extracted later as the launched process and all its descendants. For `--as-user` runs (`meta.json` `"launcher": "sudo-env"`), `sessions.strip_launcher` also drops `sudo` and `env`: the session starts at the exec that replaces `env`. On a real pytest run this removed 241 of 580 events, all identical across runs.

## Network destinations (trace v2)

Each `connect` records its destination (`inet:<ip>:<port>`, `inet6:[<ip>]:<port>`, `unix:<path>`), and uprobes on glibc `getaddrinfo` record every lookup: `dns` (the name, when the lookup starts), `dnsret` (its return value) and `dnsaddr` (up to 8 returned addresses). Verified 2026-12-13 for curl, Python, pip, node (lookups on `libuv-worker` threads, connects on the main thread), git over HTTPS (libcurl) and Claude Code (lookups on `Bun DNS N` threads).

`network.annotate_network` (called by `load_run`) then:

- drops the connects glibc makes inside a lookup: nscd, the nameserver and one probe per returned address for address sorting. Their number depends on the CDN's answer, not on the program.
- names every other connect whose address a lookup in the session returned (a2 = host).
- consumes `dnsret` and `dnsaddr`; a failed lookup's `dns` event gets a2 = `fail`.

Tokens keep only coarse classes: `dns:<host class>` and `connect:<port class>:<host class>` (or the address class when no lookup named it), for example `connect:https:pkg`, `connect:dns:private`, `connect:unix:nscd`. Host classes: `llm`, `pkg`, `vcs`, `telemetry`, `local`, `other`, `ip_*` (`network.host_class`). Raw host names stay in the private traces.

`llm` is a shortcut, like the agent's own process names: in the current data only agents talk to LLM vendors, so a model can score perfectly on that one token. Mask or ablate it in P2, and add benign workloads that call an LLM API before trusting it.

## Known limits (trace v2)

- **Lost events.** bpftrace drops events under heavy load and prints "Lost N events" into `bpftrace.err`. The collector warns. If it happens often, narrow the probes or batch the workload.
- **Host names only through glibc.** A connect is named only when the session's own processes resolved its address with glibc `getaddrinfo`. Statically linked programs (Go, musl), `gethostbyname`, DNS over HTTPS and other mount namespaces leave a bare address class. Behind a proxy every connect goes to the proxy.
- **UDP without connect** (`sendto` with an address, some QUIC stacks) is not seen.
- **No argv.** `exec` records the program path only. The pilot agent session had 30 `git` execs; the trace cannot say what they did.
- **Path length.** Strings are capped at 200 bytes (bpftrace 0.20's maximum). Longer paths are still cut; `truncated_fields` in `meta.json` counts them.
- **Descendants only.** Events from daemons started outside the workload's process tree are not part of the session.
- **Clock.** `nsecs` in bpftrace and `time.monotonic_ns()` in Python both use CLOCK_MONOTONIC, which is how the time window in `meta.json` lines up with the trace.
