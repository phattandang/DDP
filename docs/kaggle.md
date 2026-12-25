# Training on Kaggle

Kaggle notebooks offer a free dual-T4 option with a weekly GPU quota and per-session limits (check your account page for current numbers). Develop and debug on your laptop first so the GPU hours go to real runs.

## One-time setup

1. Verify your Kaggle account (phone verification is required for GPU access).
2. Push this repo to GitHub. If it is private, create a fine-grained token with read access and store it as a Kaggle notebook secret named `GITHUB_TOKEN`.
3. Install the Kaggle CLI on your laptop (`pip install kaggle`) and put your API token where the CLI expects it. Never commit `kaggle.json`.

## Upload data as a private dataset

```bash
cp scripts/kaggle/dataset-metadata.template.json data/processed/v1/dataset-metadata.json   # edit id and title
bash scripts/kaggle/push_dataset.sh data/processed/v1 "dataset v1"
```

Upload the processed dataset (small) rather than raw traces. If you upload raw traces, scrub paths first. Keep the dataset private.

## GPU smoke test (no dataset needed)

Run this once before real data exists, and again after changing the trainer. Push the branch you want to test, set `BRANCH` in the first cell, leave `PROCESSED = None`, and run all cells. The notebook builds the synthetic dataset on Kaggle and trains it with `torchrun --nproc_per_node=2` and fp16. It passes when both ranks start (NCCL), the loss is finite every epoch, `final.pt` is written and `eval` prints metrics. This verifies the GPU path (NCCL, `amp: fp16`, GradScaler) that the laptop cannot. Record the outcome in CLAUDE.md's status section. The scores are meaningless (synthetic data); do not log them as results.

## Run

Open `notebooks/kaggle_train.ipynb` in Kaggle, set Accelerator to GPU T4 x2, attach your dataset, edit the repo URL in the first cell, and run. The notebook clones the repo, installs it without touching Kaggle's preinstalled torch, and launches `torchrun --nproc_per_node=2`.

## Run from the command line

`scripts/kaggle/push_kernel.py` starts the same training as a private script run on 2x T4, with no
notebook to keep open. Sign in once with `kaggle auth login` (CLI 2.x, opens a browser). The run
checks out the pushed HEAD, and stops at once if it does not get two GPUs or the expected
dataset version. `--timeout` bounds the quota it can spend. An account without phone verification
gets a CPU machine with no internet, and no error at push time. A run named like the dataset was
refused with "409 Conflict": give them different names.

```bash
python scripts/kaggle/push_kernel.py --owner NAME --name gpu-smoke \
  --config configs/agent_trace/baseline.yaml --override train.amp=fp16
python scripts/kaggle/push_kernel.py --owner NAME --name train-pretrain-neutral \
  --config configs/agent_trace/pretrain.yaml --dataset ddp-pretrain-neutral \
  --processed data/processed/pretrain_neutral
# a script of the repo in place of one training, with an earlier run's output attached
python scripts/kaggle/push_kernel.py --owner NAME --name finetune-cv --timeout 3000 \
  --script "scripts/agent_trace/pretrain_cv.py run --jobs 4" --dataset ddp-ft-neutral \
  --processed data/processed/ft_neutral --kernel ddp-train-pretrain-neutral
# train on two agents, test on the third: build and bundle on the laptop, upload, then
python scripts/kaggle/push_kernel.py --owner NAME --name rotation-cv --timeout 3600 \
  --script "scripts/agent_trace/rotation_cv.py run --jobs 4" --dataset ddp-rot-neutral \
  --processed data/processed/rot_neutral
kaggle kernels status NAME/ddp-gpu-smoke
kaggle kernels output NAME/ddp-gpu-smoke -p runs/kaggle/gpu-smoke
kaggle quota
```

## Practicalities

- An open interactive session counts against your quota even when idle. Stop it when done.
- Checkpoints and metrics go to `/kaggle/working`. Use "Save Version" so the outputs persist, then attach them to the next session to resume (the trainer resumes from `last.pt` when it finds one in `train.out_dir`).
- Use `train.amp=fp16` on T4. Scale the learning rate when you go from 1 to 2 GPUs.
- If NCCL hangs at startup, try setting `NCCL_P2P_DISABLE=1` as an environment variable for the `torchrun` command.
- Record every run in `docs/experiment-log.md` with the dataset version printed in `run_info.json`.
