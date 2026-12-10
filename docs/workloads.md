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

## Rules

- **Workload name = the group for splits.** Reusing one name for two different tasks, or two names for the same task, breaks the leakage guarantee. Keep names stable and specific, for example `agent_fix_failing_tests_repoA`.
- **Several runs per workload, many workloads per category.** Aim for at least 8 workloads per category before trusting a held-out split. `group_split` leaves val and test empty for a label with fewer than 3 workloads.
- **Vary the host** where you can (VM snapshots, different distributions) so host generalization can be measured separately.
- **Include hard negatives on purpose:** fast, repetitive, file-heavy benign runs, and slow, pause-heavy benign runs. Also add agent runs that look boring (few tool calls).
- **Keep a list of what you did not cover.** Other agent frameworks, containers, macOS and Windows are all out of distribution.
- **Sensitive paths:** trace paths and command lines can reveal private information. Run against throwaway repos and accounts.
