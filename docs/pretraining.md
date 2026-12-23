# Pretraining dataset

Next-event pretraining (`task.mode: pretrain`) uses unlabelled sessions from two sources: the
harvester ([harvest.md](harvest.md)) and public traces ([public-data.md](public-data.md)). The
labelled sets (`v1`, `v1_codex`) and the organic recordings are never in it. The builder refuses
any run that is not from the harvester or a public source.

## Build

```bash
agent-trace harvest-sessions --out data/raw/harvest      # newest harvester sessions first
agent-trace build-pretrain --mask neutral --workers 3 \
  --raw data/raw/harvest data/raw/public/theia* data/raw/public/trace1 \
  --out data/processed/pretrain_neutral
```

The builder needs no torch, so on this laptop it can also run under Windows Python, which reads
`D:` faster: 5 minutes against 20 in WSL, for the same dataset. Expand the `theia*` by hand there.

`src/ddplab/agent_trace/pretrain.py` does three things `build-dataset` does not:

- **Drops repetition.** Machines repeat themselves: most of the DARPA sessions are the same few ssh
  logins and cron jobs. Windows are grouped by the set of (process, event) token pairs in them. At
  most 4 windows of a group are kept (`--max-similar`), and never two identical ones.
- **Caps long sessions.** At most 64 windows of 512 events per session (`--max-windows`), spread
  evenly over its length. Windows do not overlap.
- **Splits by group.** 10% of each source's groups are held out for validation. A group is a
  repository, or a program of a public host. The THEIA files are recordings of one setup, so a
  program is one group across all of them. A group with more than 20% of its source's bytes always
  trains. Validation windows identical to a training window are dropped.

There is no test split. Pretraining is judged by what fine-tuning from it gains on labelled data.

## Reading a pretraining run

Every epoch logs `val_loss_<source>` and `val_loss_all`: next-event cross entropy in nats,
averaged over events. The manifest's `val_loss_baselines` holds the same number for two models
fitted on the training split: a unigram, and a bigram that predicts each event from the one
before it. A model that does not beat the bigram has learned nothing about sequences.

## Fine-tuning from it

The pretrained weights belong to the pretraining vocabulary, so build the labelled dataset from
it. `--vocab-from` keeps its tokens under the same ids and appends the ones only the labelled
training split has. Those start untrained.

```bash
agent-trace build-dataset --raw data/raw/v1 --mask neutral --n-folds 5 --fold 0 \
  --vocab-from data/processed/pretrain_neutral --out data/processed/cv/v1_pre_f0
agent-trace train --config configs/agent_trace/baseline.yaml \
  --override data.processed_dir=data/processed/cv/v1_pre_f0 \
  --override task.init_from=runs/pretrain_neutral/final.pt --override train.out_dir=runs/cv/v1_pre_f0
```

Mask and window length must match, and the model section of the two configs must be equal.

**Check `unk_rate` in the manifest.** Tokens in neither training split become `<unk>`. If one
class has clearly more of them than the other, `<unk>` itself tells them apart: a shortcut, not
detection. (Without the appended tokens, 10-43% of the process names in `v1` were `<unk>`: the
harvester never runs `pytest`, `curl` or `seq` under those names.)

**The fair comparison** is with a model trained from scratch on the same dataset, vocabulary
included. Otherwise a difference could come from the vocabulary, not the pretraining.

## The comparison

Result on 2026-12-23 (`docs/experiment-log.md`): fine-tuning from `db378a834a67` hurt. Trained on
Claude Code, the pretrained model caught 5% of Codex sessions against 67% from scratch. Do not use
these weights for the detector. The cause is mostly unknown: hiding the home-directory reads it
relied on closed about a quarter of the gap, and training longer from scratch did not reproduce it.

Both directions of leave-one-agent-out, 5 folds each: 20 datasets, built as above for
`v1_pre_f0..4` (from `data/raw/v1`) and `v1codex_pre_f0..4` (from `data/raw/v1_codex`), and the
other agent's sessions encoded for each fold's model:

```bash
agent-trace heldout-dataset --raw data/raw/v1_codex --source data/processed/cv/v1_pre_f0 \
  --map-group agent_codex_=agent_claude_ --out data/processed/cv/v1_pre_codex_f0
agent-trace heldout-dataset --raw data/raw/v1 --source data/processed/cv/v1codex_pre_f0 \
  --map-group agent_claude_=agent_codex_ --out data/processed/cv/v1codex_pre_claude_f0
```

`scripts/agent_trace/pretrain_cv.py` does the rest: `bundle` packs the datasets into one folder
to upload, `run` trains every seed, fold, direction and arm (the arms differ in `task.init_from`
alone), and `report` compares the arms. `push_kernel.py --script` starts `run` on Kaggle, with
the pretrained weights attached from the run that made them.

The report averages recall and false positive rate over training seeds. Its intervals resample
workloads and seeds, and its p-values flip whole workloads (`report.compare_seeds`): the three
runs of a workload are nearly copies, so a test that counts sessions would overstate the evidence.
