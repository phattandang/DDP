# Organic recorder

Records the owner's real work in WSL2 Ubuntu (Claude Code sessions and hand-typed terminal work)
with the same probes as collected runs, for testing and later training on real use. Only work
done inside Ubuntu is visible: programs on Windows go through the Windows kernel.

## What it records and where

- `ddp-organic.service` (systemd, root) runs `scripts/ebpf/trace.bt` plus `scripts/organic/who.bt`
  (user id and terminal at each exec) for as long as Ubuntu runs, into hourly files under
  `/var/lib/ddp-organic/traces/` (gzipped once the hour ends). The directory is `root:<owner>`
  0750: the owner can read it, `ddpwork` cannot.
- Everything on the machine is traced; the labelling step below keeps only the owner's sessions.
  Raw files therefore also hold system services and any scripted runs that happen meanwhile.
- It stops by itself above 20 GiB of traces or below 5 GiB free disk (`recorder.py --cap-gb`,
  `--min-free-gb`).

## Controls (no sudo)

```bash
ddp-organic status          # state, current file, MiB so far, lost events
ddp-organic pause           # stop tracing (e.g. before anything private); stays off until resume
ddp-organic resume
ddp-organic forget 60       # delete every file with data from the last 60 minutes (whole files)
journalctl -u ddp-organic   # recorder and bpftrace messages
```

Pause it during scripted collection (`agent-trace run-matrix`): a second tracer adds load, and
collected runs should be recorded under the same conditions as v1.

## Install, update, remove

From Windows (root inside WSL needs no password there):

```powershell
wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/organic/install.sh <owner>
wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/organic/install.sh --uninstall
```

`install.sh` copies the recorder and the probes into root-owned `/usr/local/lib/ddp-organic`:
root never runs code from the repository, which the owner's agents can edit. Rerun it after
changing `recorder.py`, `who.bt` or `trace.bt`. Uninstalling keeps the data.

## Sessions and labels

```bash
agent-trace organic-sessions --out data/raw/organic   # as the owner; rerun any time
```

`agent_trace/organic.py` cuts the traces into run directories that `load_sessions` reads like
collected runs (`meta.json` `"preselected": true`). Labels come from the process tree, never
from what a model reads:

| label | root process | session |
|---|---|---|
| agent (category `agent`) | an agent CLI (`claude`, `codex`) of the owner, or started from the owner's terminal | it and everything it starts |
| benign (category `shell`) | an interactive shell of the owner: one that reads a history file (`~/.bash_history`) at startup | it and everything it starts, except agent subtrees |

Left out: other users (ddpwork's scripted runs), root and system services, the owner's
non-interactive processes (commands sent from Windows with `wsl -- ...` get a terminal too, but
never read the history file), and processes already running when the recorder attached or
resumed. Each root's events are cut at idle gaps of 10 minutes or more and at 60 minutes, and
segments under 50 events are dropped (`--gap-min`, `--max-min`, `--min-events`). The history
file opens are dropped from every session, since they define the label.

## Privacy

Organic traces hold real file paths, commands and the classes of hosts contacted, for every
project worked on in Ubuntu, including other people's repositories. They stay on this machine:
`/var/lib/ddp-organic` and `data/raw/organic` (git-ignored) only. This repository is public:
never commit organic data or anything derived from it at session level (workload names in
`meta.json` contain repository names), and report organic results in aggregate only.

## Caveats

- A process is labelled only if the recorder saw it start. bpftrace takes up to about 10 s to
  attach, and opening the first Ubuntu terminal is what boots WSL, so that first terminal is
  usually missed (an agent started from it is still caught). Open a second tab, or run
  `exec bash` once, before working. After `forget`, terminals and agents that were already open
  are no longer labelled either (their start was deleted); `pause`/`resume` keeps them.
- Work under `/mnt/c` or `/mnt/d` gets path class `other` (`sysfiles` under the neutral mask),
  not `home_work`: collected runs worked in `~/work`. Keep projects in `~/code` for comparable data.
- Interactive Claude Code sessions last hours with long idle waits; the gap and cap rules decide
  what one session is. They are plumbing choices, to settle on the pilot before any scoring.
