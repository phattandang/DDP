# Workload matrix

Labels come from construction: we launch known workloads, so we know the answer. The hard part is variety. A model trained on three tasks learns those tasks.

Scripted benign workloads are not weak supervision. Weak supervision guesses labels for data nobody controlled (with heuristics or another model), and the guesses are noisy. Here every label is exact, because we chose what ran. What scripting cannot guarantee is realism: every scripted workload comes from one author's idea of what a cron job or a CI step looks like, so a model can learn "written by this matrix" instead of "not an agent". Counter that with variety (different tools, languages, durations, pause patterns), with agent-like negatives on purpose, and by judging the model on slices it was not tuned on. Real data you did not script (your own terminal sessions, real CI logs) is worth more per run than another scripted workload.

## Categories

| category | label | examples |
| --- | --- | --- |
| agent | agent | a coding agent in non-interactive mode on different tasks, repos and prompts; different agent tools if available |
| ci | benign | `pytest` loops, `npm test`, `make` builds, linters in a loop |
| batch | benign | fast file-heavy Python or shell scripts (the classic hard negative) |
| cron | benign | `rsync` or backup jobs on a timer, log rotation, periodic scripts |
| shell | benign | real human terminal sessions, recorded with `collect --interactive` (see below) |
| shellsim | benign | a simulated person typing into one interactive bash: think and typing pauses, commands from a list. Kept apart from `shell` so results on real and simulated people are never mixed |
| install | benign | `pip install`, `npm install` (no `apt`: `ddpwork` has no sudo) |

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

- **Agent state:** `~/.claude` and `~/.claude.json` from the snapshot (history, per-project state and memory gone). The live `~/.claude/.credentials.json` is kept, because Claude rotates its tokens and an old copy would break the login. `~/.codex` the same way: emptied except the login (`auth.json`), then its `config.toml` from the snapshot.
- **Home:** entries created since the snapshot (e.g. `~/.gitconfig`, `~/.config`) are removed. Shell dotfiles and `~/.local` are restored. Download caches (`~/.cache`, `~/.npm`) stay.
- **Repos:** checked out at `baseline` on `main`, other branches, tags and stashes deleted, untracked files removed. `.venv` is rebuilt only if a run changed its packages.

`reset` refuses to run while `claude`, `codex` or `opencode` is running as `ddpwork`. Re-run `snapshot` only on purpose (for example after a deliberate agent upgrade), and record it in the experiment log, because it changes every later run's starting state.

Per-run routine:

```bash
sudo -v
scripts/workloads/ddpwork.sh reset pyutils
agent-trace collect --as-user ddpwork --workdir /home/ddpwork/work/pyutils --timeout 900 \
  --label benign --category ci --workload ci_pytest_pyutils -- .venv/bin/pytest -q
```

## The matrix

`scripts/workloads/matrix.yaml` lists every workload, and `agent-trace run-matrix` collects them (resetting before each run). In WSL, as `pdang`:

```bash
sudo -v
agent-trace run-matrix --out data/raw/v1 --dry-run          # what would run
agent-trace run-matrix --out data/raw/v1                    # all benign workloads, `runs` times each
agent-trace run-matrix --out data/raw/v1 --include-agents   # also agent workloads (uses the agent's paid plan)
agent-trace run-matrix --out data/raw/v1 --only '^cron_' --runs 1
```

- **Benign workloads run inline** (`bash -c <script>`), never from a script file in `ddpwork`'s home. A file only benign runs open would give every benign session a token that no agent session has.
- **Agent workloads need `--include-agents`**, so a benign collection never spends the plan by accident. Each has a `post_check` (tests, lint, a file that must exist) recorded in `meta.json`, so a failed agent run is visible.
- **An agent that exits non-zero stops the runner.** Without a timeout, a non-zero exit means the agent never worked (expired login, plan usage limit, API outage). The run moves to `<out>/rejected/`, which resume and `build-dataset` ignore, and the runner stops. Continuing would leave the agent runs to a later day while the benign ones finish now. Fix the cause and rerun the same command. A failed post-check or a timeout is kept: the agent worked.
- **Resumable and change-safe.** A run counts toward its workload only if `meta.json` carries the same definition hash (`extra.workload_sha`). Editing a workload starts its count from zero. Collect into a new `--out` after editing, so old and new definitions never share a dataset.
- **Order.** Round by round, every workload once per round, shuffled within the round. A drift over time (network, caches, updates) then spreads over all categories instead of confounding one.
- **A held-out agent.** The `agent_codex_*` workloads give the Claude Code tasks, word for word, to the Codex CLI (installed system-wide and pinned, like Claude Code; it runs on the owner's ChatGPT plan). They are a test set only: models train on Claude Code, and these show whether they catch an agent they never saw. Collect them into their own directory with `--only '^agent_codex_'`, never into a training set.
- **A third agent.** The `agent_opencode_*` workloads give the same tasks to OpenCode on a free model, also as a test set only: `--out data/raw/v1_opencode --include-agents --only '^(?!agent_(claude|codex)_)'` collects them with fresh benign runs. The free service publishes no request limit, so the agent has a `finished` mark in the matrix: a run whose log lacks it is rejected and stops the runner, even after a clean exit or a timeout. Rerun the same command later to resume.
- **Agent-like hard negatives on purpose:** `ci_precommit_pyutils` (scripted edit, test, commit), `batch_codemod_pyutils` (regex refactor then tests), `cron_test_watch_pyutils` (tests on a timer) and `shellsim_debug_pyutils` (a person editing a file and rerunning its tests).
- **Shortcut breakers** (the last section of the matrix): benign programs that do what, in v1, only agent sessions did, so these tokens stop giving the label away. They call LLM vendors and telemetry intakes (unauthenticated: 401/403, nothing spent), run commands in login shells (which open `.bash_profile` and `.profile` and run `locale-check`), use `timeout`, `xargs`, `env` and `npm test`, run doctests (which open `~/.pdbrc`) and tests that start subprocesses, write to `~/.local`, list `$HOME`, and ask the agent's binary for its version. What is left only in agent sessions is the agent's own identity (`claude`, Bun threads, `~/.claude*`): mask it in tokenization rather than imitate it.

## Real shell sessions

Record your own terminal sessions as `ddpwork`; they are the only real human data in the set:

```bash
sudo -v
scripts/workloads/ddpwork.sh reset pyutils
agent-trace collect --interactive --as-user ddpwork --workdir /home/ddpwork/work/pyutils \
  --label benign --category shell --workload shell_<what_you_do> -- bash -i
# work normally, then type exit
```

Give each kind of session its own workload name (for example `shell_debug_pyutils`, `shell_explore_jsutils`), so the split keeps similar sessions together. Nothing typed is recorded, only the kernel events; but file paths you open are, so stay inside `~/work`.

## Rules

- **Workload name = the group for splits.** Reusing one name for two different tasks, or two names for the same task, breaks the leakage guarantee. Keep names stable and specific, for example `agent_fix_failing_tests_repoA`.
- **Several runs per workload, many workloads per category.** Aim for at least 8 workloads per category before trusting a held-out split. `group_split` leaves val and test empty for a label with fewer than 3 workloads.
- **Vary the host** where you can (VM snapshots, different distributions) so host generalization can be measured separately.
- **Include hard negatives on purpose:** fast, repetitive, file-heavy benign runs, and slow, pause-heavy benign runs. Also add agent runs that look boring (few tool calls).
- **Keep a list of what you did not cover.** Other agent frameworks, containers, macOS and Windows are all out of distribution.
- **Sensitive paths:** trace paths and command lines can reveal private information. Run against throwaway repos and accounts.
