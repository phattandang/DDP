# Workload matrix

Labels come from construction: we launch known workloads, so we know the answer. The hard part is variety. A model trained on three tasks learns those tasks.

## Categories

| category | label | examples |
| --- | --- | --- |
| agent | agent | a coding agent in non-interactive mode on different tasks, repos and prompts; different agent tools if available |
| ci | benign | `pytest` loops, `npm test`, `make` builds, linters in a loop |
| batch | benign | fast file-heavy Python or shell scripts (the classic hard negative) |
| cron | benign | `rsync` or backup jobs on a timer, log rotation, periodic scripts |
| shell | benign | human interactive sessions (record real ones; scripted typing is a poor imitation) |
| install | benign | `pip install`, `npm install`, `apt` runs |

## Workload environment

Workloads run as the unprivileged user `ddpwork` (see "Workload user" in [ebpf.md](ebpf.md)) on throwaway repos built from templates in `scripts/workloads/repos/`. The templates are versioned, so a workload name always means the same starting code.

| repo | language | starting state |
| --- | --- | --- |
| `pyutils` | Python, tests and lint from the repo's own `.venv` | 5 of 11 tests fail (3 bugs), 1 ruff error |
| `jsutils` | JavaScript, `node --test`, no dependencies | 3 of 7 tests fail (2 bugs) |

`scripts/workloads/ddpwork.sh` manages the environment. Run it as `pdang`:

```bash
scripts/workloads/ddpwork.sh setup                   # build ~ddpwork/work/<repo> from templates, commit + tag "baseline"
scripts/workloads/ddpwork.sh snapshot                # save the agent's current state as the clean start state (after login)
scripts/workloads/ddpwork.sh reset pyutils jsutils   # before EVERY run
scripts/workloads/ddpwork.sh status
```

`reset` puts back everything a previous run could have changed, so runs are independent and late runs look like early ones:

- **Agent state:** `~/.claude` and `~/.claude.json` from the snapshot (history, per-project state and memory gone). The live `~/.claude/.credentials.json` is kept, because Claude rotates its tokens and an old copy would break the login.
- **Home:** entries created since the snapshot (e.g. `~/.gitconfig`, `~/.config`) are removed. Shell dotfiles and `~/.local` are restored. Download caches (`~/.cache`, `~/.npm`) stay.
- **Repos:** checked out at `baseline` on `main`, other branches, tags and stashes deleted, untracked files removed. `.venv` is rebuilt only if a run changed its packages.

`reset` refuses to run while `claude` is running as `ddpwork`. Re-run `snapshot` only on purpose (for example after a deliberate agent upgrade), and record it in the experiment log, because it changes every later run's starting state.

Per-run routine:

```bash
sudo -v
scripts/workloads/ddpwork.sh reset pyutils
agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/pyutils --timeout 900 \
  --label benign --category ci --workload ci_pytest_pyutils -- .venv/bin/pytest -q
```

## Rules

- **Workload name = the group for splits.** Reusing one name for two different tasks, or two names for the same task, breaks the leakage guarantee. Keep names stable and specific, for example `agent_fix_failing_tests_repoA`.
- **Several runs per workload, many workloads per category.** Aim for at least 8 workloads per category before trusting a held-out split. `group_split` leaves val and test empty for a label with fewer than 3 workloads.
- **Vary the host** where you can (VM snapshots, different distributions) so host generalization can be measured separately.
- **Include hard negatives on purpose:** fast, repetitive, file-heavy benign runs, and slow, pause-heavy benign runs. Also add agent runs that look boring (few tool calls).
- **Keep a list of what you did not cover.** Other agent frameworks, containers, macOS and Windows are all out of distribution.
- **Sensitive paths:** trace paths and command lines can reveal private information. Run against throwaway repos and accounts.
