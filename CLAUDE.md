# CLAUDE.md

Instructions for AI coding agents working in this repo. Read this first.

## What this repo is

`ddp-lab` trains models with PyTorch DDP. Active project: `agent_trace`, which detects AI agent activity from eBPF kernel traces. Later project: `climate` (weather and climate models). Shared code lives in `src/ddplab/`; project code lives in subpackages.

## Environment facts

- The owner develops on a Windows laptop with no CUDA GPU (Intel UHD 620, 16 GB RAM, 4 cores). Never assume a GPU locally. Code must run on CPU with the `gloo` backend.
- eBPF tracing needs Linux. The owner collects in WSL2 (Ubuntu 24.04, distro `Ubuntu-24.04`, disk on D:), with the repo at `/mnt/d/DDP/DDP` and a torch-free venv at `~/.venvs/ddp`. WSL2 runs in a nested pid namespace; see the fixes table in `docs/ebpf.md`. Workloads run as the unprivileged user `ddpwork` (`collect --as-user ddpwork`), never as the owner: see "Workload user" in `docs/ebpf.md`. Never give `ddpwork` sudo or access to `/mnt`.
- Real training runs on Kaggle (2x T4, about 30 GPU-hours per week, 12-hour sessions). T4 has no bf16, so use `amp: fp16` there.
- Ask before launching anything heavy (long training, big downloads, paid compute).

## Commands

```bash
pip install -e ".[dev]"
pytest                          # fast suite
pytest -m ddp                   # spawns CPU processes, slower
ruff check .
agent-trace synth --out data/raw/synth
agent-trace build-dataset --raw data/raw/synth --out data/processed/synth_v1
agent-trace build-pretrain --raw data/raw/harvest data/raw/public/* --mask neutral --out data/processed/pretrain_neutral   # docs/pretraining.md
agent-trace train --config configs/agent_trace/baseline.yaml
torchrun --nproc_per_node=2 -m ddplab.agent_trace.cli train --config configs/agent_trace/baseline.yaml
scripts/workloads/ddpwork.sh reset pyutils jsutils   # in WSL, before every collected run
agent-trace run-matrix --out data/raw/v1 --dry-run     # in WSL; --include-agents spends the agent's plan: ask first
```

## Status (read before trusting anything)

The scaffold was generated in a sandbox without PyTorch. Verified there: the torch-free modules (metrics, splits, tokenization, parsing, session extraction, synthetic data, dataset building, reports). Verified on 2026-12-10 in WSL2 (torch 2.15.0+cpu, gloo): `scripts/ebpf/trace.bt`, `collect.py`, parsing and session extraction on a real kernel (6.18, bpftrace 0.20.2); the full `pytest` suite (50 tests, including DDP 1-vs-2-process equivalence and resume); the synthetic pipeline through `torchrun --nproc_per_node=2`. Verified on 2026-12-13 in WSL2: trace v2 (connect destinations and glibc `getaddrinfo` lookups, see "Network destinations" in `docs/ebpf.md`) for curl, Python, pip, node, git and Claude Code; `agent-trace run-matrix` on the benign workloads of `scripts/workloads/matrix.yaml`. Verified on 2026-12-14 in WSL2: the group k-fold baseline on v1 (`scripts/agent_trace/cv.sh`, `agent-trace pool`, `compare`, `rules`; results in `docs/experiment-log.md`); `run-matrix` with Codex CLI as `ddpwork`. Verified on 2026-12-22 on Kaggle (2x T4, torch 2.11.0+cu130): NCCL, `amp: fp16` and two-process DDP, through `scripts/kaggle/push_kernel.py` (GPU smoke test and the first pretraining run). NOT verified: GitHub CI. First task in a fresh clone: run `pytest` and fix whatever fails, then run the bpftrace sanity check in `docs/ebpf.md` on any new collection machine.

## Non-negotiable conventions

Evaluation honesty is the point of this repo.

1. **The unit is the session**, never the event. Events are windowed only to fit model length; window scores are aggregated back to sessions before any metric.
2. **No random event splits.** Split by group (workload, host) or by time with a gap. `check_no_leakage` must pass. A split by session is for smoke tests only.
3. **Never tune on the test split.** Use `val` while developing. Run `test` once per candidate you intend to report.
4. **Report uncertainty.** Every headline metric needs a confidence interval (group-clustered bootstrap, or Wilson for small slices). Compare two models with a paired test (`paired_comparison`), not two separate numbers.
5. **Report slices.** Always show per-category results, especially hard negatives (ci, batch, cron). A single overall number is not acceptable.
6. **Precision depends on prevalence.** Report recall and false positive rate, and re-state precision at realistic prevalence (`precision_at_prevalence`).
7. **Synthetic data proves plumbing only.** Never quote a synthetic score as a result.
8. **Vocabulary is built from the train split only.**

## DDP rules

- Per-process `batch_size`; global batch is `batch_size * world_size`. Scale the learning rate deliberately when world size changes and log it.
- `sampler.set_epoch(epoch)` every epoch (the Trainer does this).
- Evaluation uses `UniqueDistributedSampler`, the unwrapped module (`ddplab.dist.unwrap`), and `all_gather_object`. Never average per-rank metrics; never use `DistributedSampler` for eval (it pads with duplicates).
- Rank 0 writes checkpoints and logs. Everything else must be safe on every rank.
- Both model heads stay in the graph (weight 0.0 instead of skipping) so DDP has no unused parameters.
- A 1-process and a 2-process run with the same global batch must match within float tolerance (`tests/test_ddp.py`). Keep it green.
- Log seed, world size, config hash and dataset version with every run (`run_info.json` does this).

## Data and privacy

- `data/` and `runs/` are git-ignored. Never commit traces, checkpoints, tokens or `kaggle.json`.
- Traces contain file paths, commands and hostnames. Scrub before sharing outside private storage.
- The organic recorder (`docs/organic.md`) traces the owner's real work in Ubuntu into `/var/lib/ddp-organic`. The repo is public: report organic results in aggregate only, never session-level names. Pause it (`ddp-organic pause`) during scripted collection.
- The harvester (`docs/harvest.md`) runs strangers' open-source builds and tests as the sandbox user `ddpharvest` for unlabelled pretraining data. Never give `ddpharvest` sudo, credentials, or read access to other homes or `/mnt`. Harvest sessions are never a benign test set. Pause it (`ddp-harvest pause`) during scripted collection.

## Style

- Python 3.10+, type hints, `ruff` clean, small functions, docstrings that explain why.
- Torch-free modules stay torch-free (metrics, splits, tokenization, network, parse, sessions, report, synth, prepare) so they are testable anywhere.
- Add or update a test with every behavior change. Prefer small deterministic tests.
- Record every experiment in `docs/experiment-log.md`: question, dataset version, config hash, seeds, result with CI, what you would do next.
