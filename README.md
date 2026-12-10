# ddp-lab

A training lab built around PyTorch DistributedDataParallel (DDP). Two projects share one core library:

1. **agent_trace** (active): detect AI agent activity on a Linux machine from eBPF kernel traces. The unit of prediction is a session. Includes a self-supervised next-event objective, so the model can learn from unlabeled traces.
2. **climate** (later): weather and climate models, reusing the same trainer, metrics and Kaggle workflow.

The goal is not only a model. It is a setup where every reported number can be trusted: leakage-safe splits, confidence intervals, hard-negative slices, reproducible runs, and a DDP run that provably matches a single-GPU run.

## Where things run

| Work | Where |
| --- | --- |
| Editing, tests, DDP correctness checks (2 CPU processes, gloo) | Your laptop (no CUDA needed) |
| Collecting eBPF traces | An Ubuntu VM on your laptop (or any Linux box) |
| Real training and scaling runs | Kaggle notebooks (2x T4) |

## Quickstart on the laptop (CPU)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest                      # run this first; see "Status" in CLAUDE.md
```

Smoke-test the whole pipeline on synthetic traces (plumbing only; the scores mean nothing):

```bash
agent-trace synth --out data/raw/synth
agent-trace build-dataset --raw data/raw/synth --out data/processed/synth_v1
agent-trace train --config configs/agent_trace/baseline.yaml
agent-trace eval --config configs/agent_trace/baseline.yaml --ckpt runs/baseline/final.pt --split test

# the same training under DDP with 2 CPU processes:
torchrun --nproc_per_node=2 -m ddplab.agent_trace.cli train \
  --config configs/agent_trace/baseline.yaml --override train.out_dir=runs/baseline_ddp
```

If `torchrun` misbehaves on Windows, run the DDP commands in the Ubuntu VM or WSL.

## Real data

1. Set up the VM and collect labeled runs: [docs/ebpf.md](docs/ebpf.md) and [docs/workloads.md](docs/workloads.md).
2. Build a dataset: `agent-trace build-dataset --raw data/raw --out data/processed/v1`.
3. Upload it as a private Kaggle dataset and train on GPUs: [docs/kaggle.md](docs/kaggle.md).
4. Log every result in [docs/experiment-log.md](docs/experiment-log.md).

Traces contain file paths and command names. `data/` is git-ignored, so keep it that way and keep Kaggle datasets private.

## Layout

```
src/ddplab/
  dist.py trainer.py metrics.py samplers.py config.py   shared core (all projects)
  agent_trace/    eBPF pipeline: collect, parse, sessions, tokenization, splits, model, eval
  climate/        placeholder for the weather and climate project
scripts/ebpf/trace.bt     bpftrace probe script
scripts/kaggle/           dataset upload helper
notebooks/                Kaggle training notebook template
configs/                  YAML experiment configs
docs/                     roadmap, workloads, ebpf, kaggle, experiment log
tests/                    pytest suite (CPU only)
```

Working with an AI agent in your IDE? Read [CLAUDE.md](CLAUDE.md); it holds the conventions the agent follows.
