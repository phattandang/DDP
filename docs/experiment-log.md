# Experiment log

Newest first. One entry per run you intend to learn from. Copy the template.

## Template

```
### YYYY-MM-DD short title
- Question:
- Dataset version (from manifest.json / run_info.json):
- Config hash and key overrides:
- Seeds / world size / hardware:
- Result (with 95% CI, and per-category slices):
- Comparison to previous best (paired test, p-value):
- What surprised me / what I distrust about this number:
- Next step:
```

## Entries

### 2026-12-14 v1 shortcut breakers (no model trained)
- Question: can benign workloads take away the tokens that only agent sessions had in v1 (entry below), leaving only the agent's identity to mask?
- Data: 13 new benign workloads (the "shortcut breakers" section of `scripts/workloads/matrix.yaml`), 3 runs each, added to `data/raw/v1` with `agent-trace run-matrix --out data/raw/v1` (no agent runs). Collected 2026-12-14, 18 min. v1 is now 186 runs = 62 workloads x 3: agent 30, batch 33, ci 36, cron 36, install 27, shellsim 24.
- Result:
  - 39 of 39 new sessions complete, 0 load warnings. A one-run smoke round into a throwaway dir checked every workload first.
  - Event tokens seen only in agent sessions: 29 to 9. Left: `exec:claude.exe`, `exec:exe` and `fork:exe` (Claude Code re-executing itself through `/proc/self/exe`), `fork:claude`, `fork:claude.exe`, `fork:bun pool #`, `open:home_dot:.claude`, `.claude.json`, `.claude.json.tmp.#`. All agent identity, to be masked.
  - Benign sessions that reach an LLM vendor: 12 of 156 (batch, ci, cron, shellsim); a telemetry intake: 3. `claude --version` (in `cron_tool_inventory`) makes no network connection.
  - Vocabulary on all of v1: 182 event tokens (1 seen in a single session), 95 comm tokens (0).
- What surprised me / what I distrust:
  - The new runs were collected a day after the rest of v1, so for these 13 workloads collection time and label line up (all benign, all later). Check their slice separately; if they behave oddly, collect a fresh round of everything together.
  - The comm stream has its own identity names (`claude`, `Bun Pool #`, `Bun DNS #`, `HTTP Client`); masking must cover comm tokens too, not only event tokens.
  - Duration, process count and network presence still differ by category; the model can learn them without any single token.
- Next step: identity masking in tokenization (event and comm streams), then the three-way baseline (raw, identity masked, identity and launch style masked) with per-category slices.

### 2026-12-13 v1 collection (no model trained)
- Question: collect the first labelled dataset, with every agent run doing real work and every session complete; before any model, what separates agent from benign sessions?
- Data: `data/raw/v1`, 147 runs = 49 workloads x 3 (agent 30, batch 27, ci 24, cron 24, install 24, shellsim 18), trace v2, matrix as of commit `c3861f8`, `agent-trace run-matrix --out data/raw/v1 --include-agents`. Agent: Claude Code 2.1.341 (`claude -p ... --dangerously-skip-permissions`, model Opus 5.5) as `ddpwork`, on the owner's plan. Collected 2026-12-13 between 19:00 and 21:54 PST: 14 runs, a stop at the plan limit, then 133 runs in 61 min.
- Result:
  - 147 of 147 sessions complete (no process left without an exit), 0 load warnings, 0 lost events. 1,469 windows at 512/256.
  - Agent runs: 30 of 30 exit 0 and pass their post-check; 3-9 turns, 11-45 s, 2,951-8,247 events, about 66 processes each.
  - Median events (range) and seconds: agent 3,630 (2,951-8,247) 25 s; batch 696 (135-9,057) 1 s; ci 766 (136-1,825) 0 s; cron 1,488 (120-6,194) 46 s; install 4,159 (1,461-8,570) 8 s; shellsim 924 (571-1,419) 67 s.
  - Sessions with network: agent 30/30, install 24/24, cron 6/24, shellsim 3/18, batch and ci 0.
- What surprised me / what I distrust:
  - The plan's 5-hour limit refused the 4th agent run (the window was shared with the owner's interactive use). Claude Code exits 1 then; `run-matrix` now moves such a run to `rejected/` and stops, so no empty agent session entered the set.
  - That refused run passed its post-check: the docstrings task's check passed on the untouched repo. Fixed (the task asks for doctest examples, the check requires them); all 10 agent post-checks now fail on the baseline, checked before resuming.
  - pid- and index-numbered names (`.claude.json.tmp.<pid>.<random>`, `Bun Pool 7`, `ioq-3`) made one token per pid. `norm_index` in tokenization: event tokens 213 to 177 (seen in one session only: 33 to 3), comm tokens 107 to 91 (5 to 1).
  - The classes are trivially separable. 29 event tokens occur only in agent sessions: agent identity (`exec:claude`, `fork:bun pool #`, `open:home_dot:.claude*`, `dns:llm`, `connect:https:llm`, telemetry) and how Claude Code launches commands (login shell: `.bash_profile`, `.profile`; `timeout`, `env`, `locale`, `xargs`). Duration and network presence separate most benign categories too. A model on raw tokens will score near 100%, and that number says nothing.
  - One agent, one model, 10 small tasks in two toy repos, all solved in under a minute. Real agent sessions are longer and messier.
- Next step: build the dataset with a group split and train the baseline three ways: raw tokens, agent identity masked, identity and launch style masked; compare per category with paired tests. Add benign workloads that break the remaining shortcuts (scripts that call LLM APIs, login shells, `timeout`/`xargs` pipelines) and real interactive sessions.

### 2026-12-13 benign matrix smoke round (no model trained)
- Question: does every benign workload in `scripts/workloads/matrix.yaml` run, and does each run yield a complete session with the right network classes?
- Data: `data/raw/matrix_smoke`, one run of each of the 39 benign workloads (ci 8, batch 9, cron 8, install 8, shellsim 6), trace v2, `agent-trace run-matrix --runs 1`. Validation only, not a dataset.
- Result: round 2 (after the fixes below): 39 of 39 runs collected in 16 min, 0 empty and 0 incomplete sessions (every process exits). Sessions range from 120 events (`cron_metrics_py`, 44 s) to 9,057 (`batch_archive`). Pauses over 1 s: 4-10 per cron and shellsim session, 0-1 for batch, ci and install apart from `ci_node_retry_jsutils` (5, its retry sleeps). Network classes as intended: `cron_healthcheck_http` 10x `dns:pkg` and `connect:https:pkg`, `cron_git_lsremote` 4x `vcs`, every install workload reaches `pkg` hosts.
- What surprised me / what I distrust:
  - Round 1 found that bpftrace writing straight into `/mnt/d` silently loses lines (no "Lost events"): 7 of 38 sessions had processes that never exit, and in a controlled test identical runs kept 2,200-3,000 of about 8,450 lines. `collect` now writes locally and moves the files, and records `completeness` in `meta.json` (fixes table in ebpf.md). Every earlier trace on `/mnt/d`, the pilot included, is incomplete.
  - Reading the trace while bpftrace wrote it on `/mnt/d` once failed with `ENODATA` and crashed the collector, which left the tracer running for minutes. The collector now stops its tracer and workload on any error.
  - git resolves the machine's own host name for its committer identity (`dns:local`), so git-heavy sessions have lookups even without network work.
  - Every benign session comes from the same author's scripts: watch for the model learning "written by this matrix". Real `shell` sessions (`collect --interactive`) and agent runs are still missing.
- Next step: agent workloads (needs the owner's go-ahead for the plan), then 3 runs of everything into `data/raw/v1`, then the identity and `llm`-class masking for P2.

### 2026-12-13 pilot collection (no model trained)
- Question: does real collection produce usable sessions, and what does an agent session look like next to a benign one?
- Data: `data/raw/pilot_v0`: `ci_pytest_pyutils` (x2, before and after the string-length fix) and `agent_claude_fix_tests_pyutils` (x1, Claude Code 2.1.341, `-p`, `--dangerously-skip-permissions`), each from `ddpwork.sh reset`. WSL2 kernel 6.18, bpftrace 0.20.2.
- Result: the agent fixed all 3 bugs (post-check pytest passed) in 4 turns, 3 tool calls, 10.9 s. Its session: 3307 events over 16.5 s, 57 processes, 42 connects, 12 windows of 512. Benign pytest: 339 events, 1 process, 0.5 s, 1 window.
- What surprised me / what I distrust:
  - bpftrace's 64-byte string default had cut 25-28% of paths and lost the agent run's root marker. Fixed before any dataset was built (see the fixes table in ebpf.md).
  - Agent identity is all over the trace: `comm:claude`, `exec:claude`, `open:home_dot:.claude*`, Bun thread names (`Bun Pool 0`). A classifier would learn these first. They must be masked in tokenization before P2; the raw traces keep everything, so nothing needs recollecting.
  - Few long pauses (2 gaps over 1 s, none over 5 s, longest 1.0 s), although 9.4 s of the agent's 10.9 s was API time: the `claude` process keeps opening files while it waits on the model, so "waiting for the LLM" does not show up as silence.
  - `git` ran 30 times: 29 launched directly by the `claude` process, 1 by the agent's own `git ls-files` tool call. The trace records exec paths but not argv, so what those 29 calls did is unknown.
  - The task was too easy (11 s). Real workloads need harder, longer tasks.
  - Agent sessions span many windows, so session-level (multiple-instance) training is worth building for P2.
  - The pilot's first benign run and the agent run were collected with the 64-byte limit; do not use them in a dataset.
  - Later found (see the matrix smoke entry above): every pilot trace was written straight into `/mnt/d`, which silently loses lines, so all pilot sessions are incomplete and the event counts above are lower bounds. Recollect before using any of them.
- Next step: workload matrix (more repos, harder tasks, the other benign categories), a batch runner, and the network-destination probe.
