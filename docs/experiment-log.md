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
