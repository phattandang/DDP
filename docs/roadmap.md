# Roadmap

## agent_trace

| phase | goal | done when |
| --- | --- | --- |
| P0 | Scaffold | Repo, CI, synthetic pipeline end to end, `pytest` green on the laptop |
| P1 | Real traces | bpftrace probe verified on a real kernel; at least 8 workloads per category collected; network destination probe added |
| P2 | Trusted baseline | Session classifier with group-split test set, CIs, per-category slices, precision restated at realistic prevalence |
| P3 | Self-supervised pretraining | Next-event pretraining on unlabeled traces, then fine-tune; compare against P2 with a paired test |
| P4 | Hard negatives | Mine confident false positives, verify by hand, add to train and a frozen eval set; report slice FPRs before and after |
| P5 | DDP study | 1, 2 GPU throughput table on Kaggle, data-wait fraction, a 1-GPU vs 2-GPU equivalence result, a kill-and-resume demo; short write-up |

## climate (later)

See [climate-plan.md](climate-plan.md). Starts after P2, reusing the trainer, metrics and Kaggle workflow.

## Open questions

- What counts as a session for long-lived processes (servers, daemons)? Windowing is a stopgap.
- How far do controlled-run labels transfer to real machines? Needs a hand-verified slice of real data.
- Which agents and frameworks are in scope, and how is generalization to unseen ones measured?
