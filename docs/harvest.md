# Harvester: unlabelled sessions for pretraining

The labelled datasets (v1, v1_codex) are 372 sessions from 62 workloads, all written for this
project on one laptop. That is enough to fine-tune a classifier, but too narrow to pretrain the
next-event model on: it would learn this machine's habits. The harvester adds variety. It clones
open-source repositories and runs their own install, test, build and lint steps, plus some
browsing of the checkout. The organic recorder (`docs/organic.md`) traces all of it.

Harvester sessions are **unlabelled pretraining data**. They are written as benign runs so the
existing tooling can read them, but they are not a benign test set. None of them involves an
agent, and none was checked by hand.

## Pieces

| Piece | Where | Runs as |
|---|---|---|
| `scripts/harvest/harvester.py` | installed to `/usr/local/lib/ddp-harvest` | root (systemd `ddp-harvest`) |
| workloads (clone, install, test, ...) | `/home/ddpharvest/work` | `ddpharvest` |
| records | `/var/lib/ddp-harvest/runs.jsonl` | root, readable by the owner |
| trace | `/var/lib/ddp-organic/traces` | the organic recorder |
| `scripts/harvest/repos.txt` | 360 repos from `make_repos.sh` | |
| `agent-trace harvest-sessions` | `src/ddplab/agent_trace/harvest.py` | the owner |

Each repository gets one plan entry:

1. A **setup** session: `git clone --depth 1` plus dependency installs (venv and pip, npm,
   `go mod download`, `cargo fetch`, configure).
2. Two of the language's **tasks** (test, build, lint), in random order.
3. Half the time, an **explore** session: git log, find, grep, wc, head over the checkout.

Sessions time out after 10 minutes. A failed clone skips the repository. The checkout is wiped
before the next repository starts. Package caches are cleared every 50 repositories and persist in between, so later installs look
like a warm developer machine, not a fresh CI box. The order is seeded per round. After all 360
repositories, a new round starts with a new order and new task picks.

Like `agent-trace collect`, each session's child opens a marker path just before exec
(`sessions.root_marker`). `harvest-sessions` finds the pid that opened the marker inside the
session's time window, follows its forks, and drops the launcher (`setpriv`, `env`).

## Sandbox

Strangers' install scripts and tests run as `ddpharvest`. That user:
- has no sudo, a locked password and no agent logins;
- cannot read `/mnt` (wsl.conf `umask=077`), other homes (the installer sets `o-rwx` on every
  `/home/*`), or the trace and record directories;
- cannot start Windows programs (WSL interop is off).

It does have network access, because installs need it. Each session ends with
`pkill -u ddpharvest`, so a server a test suite left running does not leak into the next
session. The service is capped at 2 CPUs (`CPUQuota=200%`) and 3 GiB of memory, with `Nice=19`
and idle I/O priority.

## Running during the day

WSL stops Ubuntu soon after the last window closes, and the laptop is off at night. A Windows
task, `ddp-wsl-keepalive`, starts at logon and runs `scripts/harvest/wsl-keepalive.vbs`. That
script holds one hidden `wsl.exe ... sleep infinity` client, so Ubuntu, the recorder and the
harvester stay up while you are logged in.

```powershell
Get-ScheduledTask ddp-wsl-keepalive                              # state
Unregister-ScheduledTask -TaskName ddp-wsl-keepalive -Confirm:$false   # remove
```

The harvester waits while the recorder is paused or not recording, because an untraced session
is wasted. A session cut short by a stop or shutdown is not recorded. The next start begins
that repository again.

## Control (no sudo)

```bash
ddp-harvest status
ddp-harvest pause      # e.g. on battery, or before scripted collection; stops after the current session
ddp-harvest resume
```

Scripted collection (`run-matrix`) should pause both the recorder and the harvester. A harvest
build running beside a collected run would land in that run's time window. It would not join
the run's process tree, but it would compete for CPU and skew timing.

## Extracting

```bash
agent-trace harvest-sessions --out data/raw/harvest
```

This is incremental: records already extracted are skipped. Each run directory holds the
session's events and a `meta.json` with these fields:
- `label` benign;
- `category`: install for setup, ci for test, build and lint, batch for explore;
- `workload` `harvest_<owner>__<repo>`, so group splits keep a repository on one side;
- `extra`: repo, commit, language, task, exit code and timeout.

Counts to watch:
- `no_marker`: the marker never showed up in the trace, because the recorder was restarting or
  events were lost.
- `no_trace`: the boot's trace files are gone, because of `forget` or the disk cap.

## Install / remove

```bash
wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/harvest/install.sh OWNER
wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/harvest/install.sh --uninstall
```

Installing needs the organic recorder. It adds the user `ddpharvest` and the apt package
`golang-go`, and installs current stable Rust with rustup into `ddpharvest`'s home. Ubuntu's
cargo 1.75 cannot read edition-2024 crates. Go downloads the toolchain each repository asks
for (`GOTOOLCHAIN=auto`). Regenerate the repository list with `scripts/harvest/make_repos.sh`
(uses `gh`), then reinstall.
