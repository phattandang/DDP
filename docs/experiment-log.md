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

### 2026-12-25 train on two agents, test on the third (design fixed before training)
- Question: does a detector trained on two agents catch an unseen third one better than detectors trained on one agent, and does it beat a simple rule?
- Rotations: Claude+Codex to OpenCode, Claude+OpenCode to Codex, Codex+OpenCode to Claude. Arms: `two` trains on both other collections (372 sessions before splitting), `one` on a single one (186), for each of the two others; its recall and FPR are averaged over the two, because nobody knows in advance which agent would have been the better teacher.
- Data: `v1`, `v1_codex`, `v1_opencode`; each has 10 agent tasks and 52 benign workloads x 3. View `neutral`, unchanged. Group 5-fold by workload, seed 0 for the folds: the same folds as in all earlier entries, for every training set, with a task held out for every agent at once. Every session is scored by a model that saw neither its agent (if it is an agent run), nor its workload, nor its task. Vocabulary from each training split only.
- Recipe: `configs/agent_trace/baseline.yaml` unchanged, one process per model, no AMP. `two` has twice the data at 10 epochs, so also twice the steps.
- Seeds: 10 training seeds (0-9): 150 `two` and 150 `one` models. Each `one` model is scored on both agents it did not see. If the GPU limit cuts the run short, only whole seeds count.
- Primary outcome: recall on the unseen agent at threshold 0.5, `two` minus `one`, averaged over the three rotations. Two agents "help" if its 95% CI is above 0 and the mean FPR is at most 0.02 higher. If recall and FPR both rise by more than that, it is a shift of the threshold unless the CI of the PR-AUC difference is above 0 too. "Hurts" is the mirror image. Anything else is "no difference shown".
- Second, the bar for each rotation, as before: recall at least 0.8 with FPR at most 0.10, means over seeds. The detector "transfers to unseen agents" only if all three rotations meet it; a CI that crosses the bar is said so.
- Third, against the rules, fitted on the same two collections and folds: recall minus FPR, averaged over the rotations. The model beats a rule if the 95% CI of the difference is above 0. The process count is the main rule, as in earlier entries; it "beats the simple rules" only if it beats all four.
- Statistics: `report.compare_rotations`. The agents share their tasks and the collections their benign workloads, so a workload is one unit over all rotations (10 agent tasks, 52 benign workloads). CIs resample workloads and seeds, p-values flip whole workloads.
- Also reported: each single-agent direction, the range over seeds, FPR per category, precision at 1%, which workloads fail.
- Checked before training: the one-agent datasets rebuilt with the new code equal the logged ones (folds in all 5, data in fold 0); held-out tasks are held out for every agent; each of the 9 tests covers its 186 sessions once. Bundle `fcff9fec6750`, no private strings. The pipeline was tried on cut-down copies (first 16 events of a window, 8 training windows, one epoch); it printed scores on those, which mean nothing and changed nothing here.
- Known limits, before training: these sessions have been scored before (OpenCode once, Codex often), so this compares recipes and is not a first look at an unseen agent. `two` differs from `one` in agent diversity and in the amount of data; a gain does not say which. Three agents, 10 shared tasks, one machine.
- No other recipe, view or threshold will be tried on these sessions if the result disappoints.
- Runs: Kaggle, 2x T4, one private dataset with the encoded sessions of all three collections, at most 1 GPU-hour (approved by the owner). No model starts after 55 minutes.

### 2026-12-23 third agent: OpenCode as the clean test of the neutral view (fixed before collecting)
- Question: do the models trained on one agent under mask `neutral` detect an agent nobody looked at when that view was built?
- Agent: OpenCode 1.19.6 (Bun binary, installed system-wide and pinned) on `opencode/deepseek-v4.1-flash-free`, a free model that needs no account. So both the program and the model's vendor are new. OpenCode's docs say that model's provider keeps no data and does not train on it; the tasks are made-up repositories.
- Seen before fixing this: one practice run of `fix_tests_pyutils`, not traced. Exit 0, 17 s, tests pass, 4 tool calls (all bash) in 5 turns plus a title request, no limit hit, cost 0. It is not part of the data.
- View: `neutral` as it is, plus OpenCode's program name (`OPENCODE_NAMES`), chosen from its package and not from a trace. Nothing else is added, including the work-tree agent config idea of 2026-12-14. Names that turn up in its traces stay in, and are reported.
- Collection: `agent-trace run-matrix --out data/raw/v1_opencode --include-agents --only '^(?!agent_(claude|codex)_)'`: the 10 agent tasks x 3 and 3 fresh runs of the 52 benign workloads, 186 runs in shuffled rounds. `ddp-harvest` and `ddp-organic` paused. No other model is substituted if this one disappears: the collection then stops and the entry says so.
- Exclusion, fixed now: an OpenCode run whose log has no finished last turn (`"reason":"stop"`) is rejected and collected again; a failed post-check stays in. This also drops a run in which the agent really worked until the 15-minute timeout; the number rejected is reported.
- Scoring, no training: the logged fold models, threshold 0.5, each session by a model that saw neither its workload nor its task. `cv.sh heldout v1_neutral opencode data/raw/v1_opencode K --map-group agent_opencode_=agent_claude_` (primary, Claude to OpenCode) and `cv.sh heldout v1codex_neutral opencode data/raw/v1_opencode K --map-group agent_opencode_=agent_codex_` (secondary, Codex to OpenCode). Scored once, after all 186 runs are in.
- Reported: recall (Wilson 95%, and by task), FPR on the fresh benign runs (group bootstrap) overall and per category, precision at 1% prevalence, McNemar against the process-count rule fitted on the same training runs, post-check pass rate, out-of-vocabulary share.
- Reading, fixed now, as for Codex: a direction "transfers" if recall is at least 0.8 with FPR at most 0.10. 30 runs of 10 tasks give a wide interval, so passing or failing by a run or two is reported as undecided by the interval, not as a clear result.
- Whether pretraining also hurts on this agent is a separate question that needs GPU time. If it is asked, it uses the recipe of the comparison below unchanged.
- Limits known now: agent and model change together, so a miss cannot be blamed on either; same machine and same tasks; if a request limit spreads the collection over days, agent and benign runs still share each round.
- Collected 2026-12-24 evening PST, matrix at `b2bfeae`: 186 of 186 runs in 85 min, one sitting, 0 rejected, 62 workloads x 3, 0 lost events, 2 truncated fields. 30 of 30 OpenCode runs finished, exited 0 and passed their post-check (median 24 s, range 12-133; 178 turns; cost 0; no request limit hit). Checked from `meta.json` and the agents' logs only: no trace was looked at and nothing is scored yet.
- Scored 2026-12-25, once, as fixed above, code at `c280f1b`. Control first: fold 0 of both logged directions, scored again with this code, gives exactly the logged scores.
- Result (30 agent and 156 benign runs per row; seed 0 fold models):

  | | recall (Wilson 95%) | FPR on fresh benign (95% CI) | precision at 1% |
  |---|---|---|---|
  | Claude to OpenCode, `neutral` (primary) | 30/30 = 1.00 [0.89, 1.00] | 0.064 [0.012, 0.125] | 0.136 |
  | rule: process count (fit on v1) | 30/30 | 0.135 [0.042, 0.240] | 0.070 |
  | rule: LLM host contacted (fit on v1) | 30/30 | 0.077 [0.018, 0.157] | 0.116 |
  | rule: event count (fit on v1) | 30/30 | 0.231 [0.132, 0.347] | 0.042 |
  | rule: duration (fit on v1) | 29/30 | 0.385 [0.246, 0.519] | 0.025 |
  | Codex to OpenCode, `neutral` (secondary) | 20/30 = 0.67 [0.49, 0.81] | 0.083 [0.020, 0.160] | 0.075 |
  | rule: process count (fit on v1_codex) | 29/30 | 0.058 [0.000, 0.132] | 0.145 |
  | rule: event count (fit on v1_codex) | 30/30 | 0.250 [0.145, 0.370] | 0.039 |
  | rule: duration (fit on v1_codex) | 13/30 | 0.372 [0.235, 0.500] | 0.012 |

  - The LLM-host rule fitted on Codex is degenerate, as before (0/30, FPR 0.92).
  - By task. Claude to OpenCode: 3 of 3 for all ten. Codex to OpenCode: 3 of 3 for add_chunk, cli, docstrings, fix_lint, readme and review; 1 of 3 for add_truncate and fix_tests_pyutils; 0 of 3 for fix_tests_jsutils and table_dependency. Resampling tasks instead of runs gives a recall CI of [0.36, 0.93].
  - OpenCode scores: median 0.994 (0.943-1.000) from the Claude models, 0.567 (0.107-0.862) from the Codex models.
  - FPR per category, Claude models: batch 0.09, ci 0.06, cron 0.00, install 0.19, shellsim 0.00. False positives: batch_git_history 3, install_local_tool_venv 3, ci_precommit_pyutils 2, install_npm_global_prefix 2.
  - FPR per category, Codex models: batch 0.09, ci 0.17, cron 0.00, install 0.15, shellsim 0.00. False positives: batch_git_history 3, ci_doctest_subprocess_pyutils 3, ci_pipeline_pyutils 3, install_npm_packages 3, install_npm_global_prefix 1. (One batch_codemod_pyutils run scored 0.4996, just below the threshold.)
  - McNemar against the process-count rule: Claude models 18 vs 7 discordant for the model, p = 0.043; Codex models 7 vs 20, for the rule, p = 0.019. That test takes the 3 runs of a workload as independent. They are not: with the signs of whole workloads flipped (added after seeing the result), p = 0.21 and 0.16. Claude models against the LLM-host rule: 12 vs 10, p = 0.84 by workload.
  - Post-check 30/30, as logged above. Out-of-vocabulary share in OpenCode runs: at most 0.01% of event tokens and 0.5-1.1% of process names in any fold.
  - Names left in under `neutral`: seven thread names occur only in OpenCode runs (`jitworker`, `jscwarmup`, `t helper thread`, `fff-bg-#`, `fff-git-status`, `fff-watcher-own`, `notify-rs debou`), about 0.8% of events, all `<unk>` to these models. Paths that name OpenCode fall into the general classes.
- Reading by the fixed rule: Claude to OpenCode transfers. Recall is clear of the bar; the FPR is 10 of 156 where 15 are allowed, but its CI reaches 0.125. Codex to OpenCode does not: 20 of 30 where 24 are needed, 4 short, although resampling tasks does not exclude 0.8.
- What it does not show: that the model beats a simple rule. From Claude, the process-count and LLM-host rules also catch 30 of 30, and the model's lower FPR is not significant once workloads are the unit. From Codex, the process-count rule does better than the model. The model does not see the host class or DNS (hidden by `neutral`), so its 30/30 is not that rule in disguise.
- Across the cross-agent tests so far, seed 0: Claude to Codex 22/30, Claude to OpenCode 30/30, Codex to Claude 29/30, Codex to OpenCode 20/30. Whether an unseen agent is caught depends on the pair, so one good pair says little about the next agent.
- What I distrust: one seed per direction (the same recipe gave 12 to 25 of 30 on Codex over 10 seeds); 10 tasks shared by all agents; one machine; agent and model changed together. The benign workloads are the ones known since v1, and the false positives are mostly the known ones.
- These sessions are now used: a later score on them is no longer a first look, and no view, threshold or recipe may be chosen on them.
- Next: train on two agents and test on the third, in all three rotations over several seeds, with view, threshold and recipe unchanged and the rules fitted on the same runs. Fix that design here first. At the earlier comparison's speed, 150 models (3 rotations, 5 folds, 10 seeds) on twice the training data are roughly 0.6 GPU-hours of the free Kaggle quota. That and uploading the OpenCode sessions privately need the owner's approval.

### 2026-12-23 why did pretraining hurt? Mostly not for the reason given (design fixed before running)
- Question: is the explanation in the entry below true? It has two parts. (1) The pretrained model fits faster. (2) It misses Codex because it relies on `open:home_other`, a habit of Claude Code.
- Part 1, from the logs of the finished run: training loss is lower from the pretrained weights in 50 of 50 Claude-trained pairs after epochs 1 to 5, and in 49 of 50 after epoch 10. True. Whether fitting more is what loses Codex is a separate claim, tested by (c).
- Interventions, direction A only, same bundle and recipe, seeds 0-4, against the same seeds of the finished run (`pretrain_cv.py run --suite why`, 125 models):
  - (a) `open:home_other` removed from every session, training and test, both arms.
  - (b) Control: `open:tmp` removed the same way. It is as frequent in Claude sessions (median 12.0% of events against 10.5%) and even rarer in Codex (0.2% against 1.2%), so if hiding any habit of Claude Code would do, (b) helps as much as (a).
  - (c) From scratch for 30 epochs instead of 10.
- Test without training (seed 0 weights of the finished run): turn a random part of each Codex session's `open:sysfiles` events into `open:home_other` until it has Claude's median share, and the same with `open:tmp`.
- Reading, fixed now. "Home reads cause the misses" is supported if (a) closes at least half of the recall gap with a 95% CI above 0, the pretrained arm itself gains (CI above 0), and (a) closes more than (b) (CI above 0). It is refuted if (a) closes less than a quarter. Anything between is "part of the reason". "Fitting further loses Codex" is supported if (c) lowers recall by at least half of the gap with a CI below 0. The test without training is support only: it edits sessions in a way no real agent does.
- Statistics: `report.compare_contrasts`, workloads and seeds resampled.
- This diagnoses a finished comparison. No recipe or view will be chosen from it: these Codex sessions have been used too often.
- Runs: Kaggle, within what is left of the 1 GPU-hour the owner approved for the comparison (0.42 used); no new upload.
- Run: code at `f3d4f6b`, 125 of 125 models finished, 0.39 GPU-hours. Outputs in `runs/kaggle/finetune_why_2d7c5625208b` (git-ignored).
- Result, Codex recall (30 sessions, mean of seeds 0-4):

  | | scratch | pretrained | gap | gap closed (95% CI) |
  |---|---|---|---|---|
  | as before | 0.740 | 0.047 | 0.693 | |
  | (a) home reads hidden | 0.760 | 0.253 | 0.507 | 0.187 [-0.033, +0.427] |
  | (b) control: tmp reads hidden | 0.640 | 0.067 | 0.573 | 0.120 [-0.087, +0.327] |

  - The pretrained arm gains 0.207 [+0.033, +0.413] (p = 0.03) from (a) and 0.020 [-0.067, +0.120] from (b). (a) closes 0.067 more of the gap than (b) [-0.213, +0.360]: not distinguishable.
  - (c) 30 epochs from scratch: recall 0.747, a change of +0.007 [-0.173, +0.180], although the final training loss (0.075) is as low as the pretrained arm's after 10 epochs (0.078).
  - Without training (seed 0): with Claude's share of `open:home_other`, the pretrained models catch 27 of 30 Codex sessions instead of 1; with Claude's share of `open:tmp`, 6. From scratch: 25, then 28 and 29.
- Reading by the fixed rule: "home reads cause the misses" is not supported. (a) closes 27% of the gap, just above the 25% that would have refuted it, with a CI that includes 0: at most part of the reason. "Fitting further loses Codex" is not supported: fitting as far from scratch costs nothing.
- So the explanation in the entry below was mostly wrong. The pretrained model does fit faster and does react strongly to home reads, but most of the gap stays when either is taken away. What causes the rest is unknown.
- Lesson: the test without training looked like strong support and was misleading. That adding a cue flips the decision does not show that the model needs the cue: retrained without it, it finds others.

### 2026-12-23 does pretraining help detection? No: it hurts on the unseen agent (design fixed before training)
- Question: does a classifier fine-tuned from the pretrained weights (`db378a834a67`, entry below) detect better than the same classifier trained from scratch, above all on the agent it did not train on?
- Arms: `pretrained` and `scratch`, equal in everything but `task.init_from`: same datasets, vocabulary, seeds, `configs/agent_trace/baseline.yaml` unchanged (10 epochs, batch 16, lr 0.001, one process, no AMP). This is the recipe of the leave-one-agent-out entry of 2026-12-14, except for the larger vocabulary, so `scratch` need not reproduce its 22/30.
- Data: mask `neutral`, group 5-fold by workload, seed 0 for the folds, `--vocab-from data/processed/pretrain_neutral`. A, Claude to Codex: train on `v1`, test on `v1_codex`. B, Codex to Claude: the reverse. Every session is scored by a model that trained on neither its workload nor its task.
- Seeds: 10 training seeds (0-9) per arm, fold and direction: 200 models. Each reported number is a mean over seeds.
- Primary outcome: direction A, cross-agent, threshold 0.5. Pretraining "helps" if the 95% CI of the recall difference is above 0 and the mean FPR is at most 0.02 higher. If recall and FPR both rise by more than that, it is a shift of the threshold unless the CI of the PR-AUC difference is above 0 too. "Hurts" is the mirror image. Anything else is "no difference shown".
- Secondary, no claim from them alone: B cross-agent; each direction on its own agent; and the earlier bar for "transfers" (recall at least 0.8 with FPR at most 0.10) for both arms.
- Statistics: `report.compare_seeds`. CIs resample workloads and seeds, p-values flip the sign of whole workloads. The recall comparison has 10 agent workloads, so only a large effect can show.
- Datasets: bundle `2d7c5625208b`. Same sessions in the same splits as the logged `v1_neutral` and `v1codex_neutral` folds (checked), no workload in two splits.
- Found in the datasets, before training: agents have no `<unk>` process names in any fold, but benign workloads the fold held out do, up to 0.47 of the events in cron (fold 3), 0.42 in batch and 0.41 in install. These are programs only that workload runs. The `<unk>` embedding is trained in `pretrained` and hardly at all in `scratch`, so a difference in FPR may come from there. The primary outcome's recall cannot.
- Known limits: the mask was chosen knowing both agents, and these Codex sessions have been scored before, so this compares two recipes and is not a clean estimate of performance on a new agent. All of it is one machine, which also produced the harvest part of the pretraining data. No second configuration will be tried on these test sessions if the result disappoints.
- Runs: Kaggle, 2x T4, one model per process; at most 1 GPU-hour, labelled sessions uploaded as a private dataset (both approved by the owner).
- Run: code at `478533d`, 200 of 200 models finished, 26 minutes, 0.42 GPU-hours. Checked afterwards: in every pair of arms the config differs in `task.init_from` alone, same dataset version. Outputs in `runs/kaggle/finetune_cv_2d7c5625208b` (git-ignored).
- Result (186 sessions per row, 30 of an agent; mean of 10 seeds; difference with 95% CI):

  | | | scratch | pretrained | difference | p |
  |---|---|---|---|---|---|
  | A, Claude to Codex (primary) | recall | 0.673 | 0.050 | -0.623 [-0.790, -0.440] | 0.002 |
  | | FPR | 0.057 | 0.078 | +0.021 [-0.019, +0.070] | 0.35 |
  | | PR-AUC | 0.632 | 0.404 | -0.228 [-0.463, -0.071] | |
  | B, Codex to Claude | recall | 0.987 | 1.000 | +0.013 [0.000, +0.040] | 0.25 |
  | | FPR | 0.129 | 0.175 | +0.046 [-0.015, +0.115] | 0.07 |
  | | PR-AUC | 0.651 | 0.594 | -0.057 [-0.219, +0.073] | |
  | A on its own agent | recall | 1.000 | 1.000 | 0 | 1 |
  | | FPR | 0.072 | 0.076 | +0.004 [-0.043, +0.058] | 0.88 |
  | B on its own agent | recall | 0.967 | 0.967 | 0 | 1 |
  | | FPR | 0.110 | 0.137 | +0.027 [-0.026, +0.089] | 0.28 |

- Reading by the fixed rule: pretraining hurts. Every seed agrees: 0 to 3 of 30 Codex sessions caught from the pretrained weights, 12 to 25 from scratch. PR-AUC falls too, so moving the threshold would not repair it. No outcome improved clearly. Neither arm meets the "transfers" bar in either direction (scratch: A recall 0.67; B FPR 0.129).
- The seeds also put the logged 22/30 in place: the same recipe gives 12 to 25 depending on the seed (this vocabulary, GPU). A single seed is not enough for this comparison.
- In-distribution scores would have hidden this: both arms catch every Claude session in the CV, and validation looks slightly better with pretraining (FPR 0.057 against 0.065), while recall on the other agent collapses.
- Why (exploratory, a hypothesis): the pretrained arm fits faster (training loss 0.326 against 0.678 after epoch 1) and may settle on what best marks the training agent. Dropping one token type at a time from Claude test sessions (seed 0, folds 0-2, 2 windows per session): both arms lean on the `libuv-worker` process name and `open:home_other`; the fall in the agent logit for `open:home_other` is 2.35, 2.29, 0.82 pretrained against 0.97, 0.67, -0.15 scratch. That token is a median 10.5% of a Claude session's events, 1.2% of a Codex one's and 0.2% of a benign one's: a habit of Claude Code. Not shown to be the cause. (Tested in the entry above: at most a small part of it.)
- What I distrust: 10 agent tasks, two agents, one machine, one pretrained model (one seed) and one fine-tuning recipe. This says that this pretraining with this recipe hurts, not that pretraining cannot help. Another recipe (a frozen encoder, fewer epochs) must not be picked on these Codex sessions.
- Next: do not use the pretrained weights for the detector. The limit is agent diversity, not unlabelled data: with one agent to learn from, nothing tells the model which habits are that agent's own. (Edited after the entry above; it first said that a stronger start learns the agent better, which that test did not support.) Collect a third agent, then train on two and test on the third, over several seeds; fix any change to the view or recipe before scoring it.

### 2026-12-22 first pretraining run (Kaggle, 2x T4)
- Question: does the baseline-size model learn next-event structure beyond a bigram on repositories and programs it never saw? This is not a detection result.
- GPU smoke test first (synthetic, baseline config, fp16, 2 processes): passed after the owner verified the account's phone number. NCCL, fp16 and the GradScaler work.
- Run: dataset `db378a834a67`, `configs/agent_trace/pretrain.yaml` (config hash `5923cbe1`), code at `3c2aebf`, seed 0, world size 2, global batch 64, 10 epochs, 206K parameters. About 90 s in total, 2,700 windows/s, data wait 2-3%; 0.03 GPU-hours. Weights in `runs/kaggle/pretrain_neutral_db378a834a67` (git-ignored).
- Result, next-event loss in nats on held-out groups (one seed, no CI):

  | | unigram | bigram | model, epoch 1 | model, epoch 10 |
  |---|---|---|---|---|
  | harvest (1,369 windows, 36 repositories) | 3.198 | 1.336 | 1.135 | 0.714 |
  | THEIA (64 windows, 3 programs) | 2.747 | 1.113 | 0.940 | 0.684 |
  | TRACE (2 windows) | 3.708 | 2.579 | 2.220 | 1.805 |

- Reading: it beats the bigram on every source. Part of the gap is not sequence knowledge: the model also sees process names and time gaps, the bigram only the previous event. Validation loss was still falling at epoch 10 (0.724 to 0.713 overall), so it is not converged. The THEIA and TRACE rows rest on too few windows to compare sources.
- Next: the test that matters is detection. `v1` and `v1_codex` folds fine-tuned from these weights against the same datasets trained from scratch, paired. Design to be fixed here before any of it is trained.

### 2026-12-22 pretraining dataset builder; trial build
- Question: what is left of the harvest and public sessions once repetition is removed, and can a model pretrained on it be fine-tuned on `v1`? No detection result here.
- Public data, converted: 3,366 sessions, 8.36M events (THEIA `-5m`, `-3`, `-1r`, `-6r`, TRACE `-1`). No undeclared process. In a sample of up to 250 sessions per source: no malformed line, events in order, 1 of 32,884 execs without an absolute path.
- Found: the public data is far more repetitive than its size suggests. 2,138 of the 3,366 sessions are ssh logins. Of 101 sampled logins in THEIA `-1r`, 24 distinct token streams; of 96 cron-style `dash` trees, 10.
- Built (`docs/pretraining.md`): `agent-trace build-pretrain` drops identical windows, keeps 4 of each kind, caps a session at 64 windows and validates on held-out repositories and programs. Training in `pretrain` mode now reports validation loss per source, and the manifest holds unigram and bigram losses to beat.
- Trial (`7178affb4b23`, mask `neutral`, seed 0, not the final dataset): 4,306 sessions become 12,241 windows (6.0M events), 10,906 train and 1,335 val.
- Found: with the pretraining vocabulary alone, 10-43% of the process names in `v1` were unknown (`pytest`, `curl`, `seq`, `timeout`), more in benign sessions than in agent ones. `--vocab-from` now appends the labelled train split's own tokens. In fold 0 of `v1` and `v1_codex`, unknown process names are then 0 for agents and at most 1.3% for benign categories, except install (9.6% and 6.2%).
- Plumbing check, laptop CPU, 99 steps of 16 windows: next-event loss on 200 validation windows 5.72 to 1.66. The bigram has 1.26 on the harvest part and 0.78 on THEIA, so this short run does not beat it.
- Limits: only a few public programs validate, so the public validation losses rest on few windows. Read the harvest one first.
- Final build after the harvester's first pass over the 360 repositories: `db378a834a67`, 4,645 sessions (1,279 harvest), 14,849 windows (7.3M events), 13,414 train and 1,435 val (1,369 harvest, 64 THEIA, 2 TRACE). No group or window in both splits. Bigram loss to beat: 1.336 harvest, 1.113 THEIA. Uploaded to Kaggle as a private dataset (approved by the owner).
- The first two GPU smoke tests got a CPU machine with no network, although Kaggle had accepted the T4 and internet settings: the account was not phone-verified yet.
- Next: pretrain (entry above); then `v1` and `v1_codex` folds from the pretrained weights against the same datasets from scratch, paired test.

### 2026-12-21 harvester for unlabelled pretraining sessions
- Question: can the next-event model get pretraining data that is not 372 sessions from one laptop's 62 hand-written workloads? A model pretrained only on those would learn this machine's habits, not the shape of system activity.
- Built (`docs/harvest.md`):
  - A root service runs open-source repositories' own setup, test, build and lint steps, plus browsing of the checkout. It covers 360 repositories in Python, JS/TS, Go, Rust and C, sampled from GitHub in two star tiers.
  - Workloads run as a sandbox user with no sudo, no `/mnt`, no other homes and no interop. Each session is capped at 10 minutes, and the service at 2 CPUs and 3 GiB.
  - The organic recorder traces it. `agent-trace harvest-sessions` cuts sessions out by root marker and time window.
  - A Windows logon task keeps Ubuntu up during the day.
- Checks:
  - Unit test on a synthetic trace: two back-to-back sessions, unrelated activity in the window, and a session with no marker (148 tests pass).
  - Live: the sandbox user is denied every directory it should not read.
  - The first 6 live sessions extracted with the launcher removed. They start at the workload's bash, with install/ci categories and repository groups. No lost events.
  - Found live: Ubuntu's Rust 1.75 fails on edition-2024 crates within seconds. Fixed with rustup stable in the sandbox, and Go fetches its own toolchain.
- How it will be used:
  - For pretraining (`task.mode: pretrain`) only, never as a benign test set.
  - Pretraining splits are by repository. No v1 or v1_codex test workload can appear in harvest data; the repository list contains none of them.
  - A second source for variety from other machines and users: public Linux provenance traces (DARPA TC E3, public domain), converted to the same event schema by `agent-trace tc-sessions` (`docs/public-data.md`).
- Public-data sample check, THEIA `-5m` (28.5 MB):
  - Result: 257 sessions, 216K events. No undeclared processes. Library opens are present in the same shape as ours.
  - Known source differences, kept: no exits, no name lookups, successful opens only.
  - Red-team activity is in the engagement: unlabelled data only, never benign test data.
- Update 2026-12-22:
  - Drive's quota blocked every scripted download, so the owner downloaded THEIA `-3`, `-1r`, `-6r` and TRACE `-1` by hand (sizes match). Conversion runs as a service.
  - TRACE needed converter support for units and for its new Subject per exec, found by checking the format first. The THEIA samples convert to identical output before and after that change.
  - Harvest so far: 782 sessions, 215 repositories, 12.0M events, no lost events. 96% of the events are opens.
- Next:
  - A day of harvest; then measure sessions per hour, size, lost events and failure rates per language.
  - Check the converted public sessions, then build the pretraining set. TRACE `official` (37 GB) is left out.

### 2026-12-14 organic recorder built; one-day pilot started
- Question: can the owner's real work in Ubuntu be recorded and labelled cheaply and safely enough to become the next test set (and later training data)?
- Decision (owner): the clean test that the leave-one-agent-out entry asked for will be the owner's real Claude Code work in Ubuntu, not a third agent. What it can show: (a) whether models trained on 30-second scripted runs hold up on real, interactive sessions (hours long, idle waits, subagents, other repos); (b) agent transfer only through the Codex-trained neutral models (`v1codex_neutral_f*`), which never trained on any Claude session, though the view was built knowing Claude's scripted fingerprints; (c) false alarms on real hand-typed terminal work, a negative class the scripted data lacks. What it cannot show: transfer to an agent nobody has looked at. The Claude-trained models will meet the same Claude fingerprints (`.claude/*.json` in the repo) they learned, so their recall there says little.
- Built (`0100449`, `docs/organic.md`): a root systemd service runs `trace.bt` plus a who probe (uid and terminal at exec) into hourly files under `/var/lib/ddp-organic`; `agent-trace organic-sessions` labels by process tree (agent CLI and its descendants; interactive shell, found by its history-file read, minus agent subtrees; everything else left out) and cuts sessions at 10-minute idle gaps and 60 minutes.
- Checks: unit tests on a synthetic trace (terminal, agent from the terminal, agent as ddpwork started by hand, commands sent from Windows, ddpwork's scripted run, root, pid reuse, idle gap, gzip; 147 tests pass). Live: a simulated terminal session (bash on a pty) that ran ls, git, cat and a stand-in `claude` (git and ls in a loop) came out as one human session (283 events, 9 processes) and one agent session (624 events, 7 processes); the Windows-driven commands around it (including the labelling run) were left out (907 of 5,682 events kept). Pause, resume and forget work as the owner without sudo; the test data was then forgotten. Idle cost: bpftrace 0.6% of one CPU and 104 MiB, recorder 0.2%; no lost events.
- Found while building: commands sent from Windows (`wsl -- ...`) get a terminal too, so the label uses the history-file read, not the terminal. The first terminal of each WSL boot is usually missed (it starts before bpftrace attaches).
- Pilot checks after one day: MiB per hour of work, lost events, CPU of bpftrace and the recorder under real use, how many of the owner's processes were never labelled, and a hand check of a few sessions of each label (what one "session" looks like with the gap and cap rules). Gap, cap and minimum size may change on that check; the organic test's models, threshold and metrics will be fixed in this log before any organic session is scored.

### 2026-12-14 leave-one-agent-out with an agent-neutral view (fixed before training)
- Question: once both agents' names, vendors, state directories and startup probes are hidden, does a model trained on one agent's sessions detect the other agent doing the same tasks? Both directions.
- View: mask `neutral` (`tokenization.py`): launch, plus Codex CLI's names renamed to Node.js names like Claude Code's; connects keep port and address class but not the host's class; name lookups dropped (the trace sees only glibc's); every home path outside the work tree one class (`home_other`); absolute paths outside the known roots join `sysfiles`; platform probes (getconf, lsb_release, uname) dropped with the processes they start. Every item was chosen from the tokens that identified one agent in the Codex analysis, so this is a "defender knows both agents" view and Codex is not a clean test of it. The clean test is a third agent.
- Check before training (exploratory): under `neutral` no comm or event token is in at least half of one agent's sessions and at most 10% of benign ones except: `exec:tail` (Claude 0.93, Codex 0.63, benign 0.10), `open:rel:toml` (0.50/0.50/0.02), `open:rel:md` (Claude 0.43, Codex 0.67, benign 0.04), and `exec:awk`, `exec:sed`, `exec:tr` in every Codex session (Claude 0.03/0.23/0.00, benign at most 0.08). The last three run in subshells of the first bash Codex starts, about 13 s in, in every Codex session: most likely Codex's own shell setup rather than task work (the trace has no arguments to confirm it). Left in on purpose: removing every difference found in Codex would only tune the view on it.
- Design, unchanged otherwise (baseline config, group 5-fold by workload, seed 0, threshold 0.5, 1 torch thread per fold, 3 folds in parallel):
  - A, Claude to Codex: `cv.sh fold data/raw/v1 v1_neutral neutral K`, then `cv.sh heldout v1_neutral codex data/raw/v1_codex K --map-group agent_codex_=agent_claude_`.
  - B, Codex to Claude: `cv.sh fold data/raw/v1_codex v1codex_neutral neutral K`, then `cv.sh heldout v1codex_neutral claude data/raw/v1 K --map-group agent_claude_=agent_codex_`.
  - Each test session is scored by a model that trained on neither its workload nor its task; benign test sessions are the other day's runs of held-out workloads.
- Reported: cross-agent recall (Wilson 95%) and FPR on the held-out benign runs (group bootstrap) per direction, per-category FPR, precision at 1% prevalence; the in-distribution CV of each direction; McNemar of A against `v1_launch` on the same Codex sessions and of each direction against the process-count rule fitted on the same training runs.
- Reading, fixed now: the view "transfers" in a direction if cross-agent recall is at least 0.8 with FPR at most 0.10 there. If a direction fails, I look at which tokens its model relied on and report them, but any view changed after that is tested only on a third agent.
- Run: mask code at `034511a` (pushed before training). Started 17:59; the Claude Code session that owned the job ended at about 19:25 with 3 folds finished (v1 f0, f1; v1_codex f0), and the 3 folds in flight were lost. The other 7 were retrained from scratch (seeded, so equal to an uninterrupted run) 19:26-20:27, detached; scoring and rules to 20:29, every step exit 0. Seed 0, world size 1, 1 torch thread x 3 folds, laptop CPU in WSL2; per-fold config hash and dataset version in `runs/cv/{v1,v1codex}_neutral_f*/run_info.json`.
- Result, cross-agent (186 sessions each, 30 of the other agent):

  | | recall (Wilson 95%) | FPR on held-out benign (95% CI) | precision at 1% |
  |---|---|---|---|
  | A neutral, Claude to Codex | 22/30 = 0.73 [0.56, 0.86] | 0.064 [0.007, 0.133] | 0.104 |
  | A launch (logged above) | 2/30 = 0.07 [0.02, 0.21] | 0.051 [0.000, 0.113] | 0.013 |
  | A rule: process count (fit on v1) | 30/30 | 0.135 [0.042, 0.240] | 0.070 |
  | B neutral, Codex to Claude | 29/30 = 0.97 [0.83, 0.99] | 0.096 [0.027, 0.170] | 0.092 |
  | B rule: process count (fit on v1_codex) | 3/30 = 0.10 [0.03, 0.26] | 0.058 [0.000, 0.132] | 0.017 |
  | B rule: event count (fit on v1_codex) | 30/30 | 0.250 [0.145, 0.370] | 0.039 |

  - Per-category FPR, A: batch 0.09, ci 0.11, cron 0.00, install 0.11, shellsim 0.00; B: batch 0.12, ci 0.17, cron 0.06, install 0.11, shellsim 0.00. False positives: A batch_git_history 3, ci_npm_test_jsutils 3, install_local_tool_venv 3, ci_precommit_pyutils 1; B batch_git_history 3, ci_doctest_subprocess_pyutils 3, ci_pipeline_pyutils 3, install_npm_packages 3, cron_test_watch_pyutils 2, batch_codemod_pyutils 1.
  - Scores of the other agent sit near the threshold: A Codex median 0.57 (0.27-0.81), B Claude median 0.75 (0.39-0.95); each agent in its own CV: Claude 0.985, Codex 0.875.
  - The LLM-vendor rule fitted on Codex runs is degenerate (Codex never reaches a named vendor under trace v2), so it flags 92% of benign runs; ignore it in B.
  - Out-of-vocabulary share of the other agent's event tokens: A 0.10%, B 0.00%.
- Result, in-distribution CV: v1 neutral 30/30, FPR 0.077 [0.018, 0.161] against launch 30/30, 0.058 (McNemar 6 vs 3, p = 0.51), but PR-AUC 0.80 against 0.94 and precision at 1% 0.12 against 0.15. v1_codex neutral 29/30, FPR 0.077 [0.015, 0.146]; there the process-count rule does as well (30/30, FPR 0.051; 10 vs 5, p = 0.30).
- Paired tests: A neutral beats launch on the same Codex sessions (24 vs 6 discordant, p = 0.0014) and ties the process-count rule (18 vs 15, p = 0.73). B neutral beats the process-count rule (32 vs 12, p = 0.0037) and the event-count rule (33 vs 10, p < 0.001).
- Reading by the fixed rule: B transfers (0.97 at FPR 0.096, inside the 0.10 bar by 0.004, with a CI up to 0.17). A does not (0.73 < 0.8), though hiding the identity tokens took it from 2/30 to 22/30.
- Why A fell short (exploratory, token presence, not attribution): the 8 misses are all pyutils tasks (table_dependency 3 of 3, fix_lint 2, add_truncate, cli, fix_tests 1 each) and are not smaller than the caught runs (median 123 against 106 processes). Caught runs open .js and .json files in the work tree far more often than missed ones (`open:home_work:json` caught 0.50, missed 0.12; `open:home_work:js` and `open:rel:js` 0.41 against 0). Claude Code opens `.claude/settings.json`, `.claude/settings.local.json` and `.claude/scheduled_tasks.json` inside the repository in 30 of 30 sessions: project-level agent config inside the work tree, which the view does not cover (it folds only the home directory's dot directories). The Claude-trained model most likely learned "opens JSON in the repo" as part of "agent".
- What I distrust: the view was built knowing both agents, so neither direction is a clean test; B passes its bar by a hair; hiding identity costs ranking quality in-distribution (PR-AUC 0.94 to 0.80); one machine, 10 tasks, two days.
- Next step: a third agent as the clean test of this view. Any v2 (for instance folding agent config inside the work tree: `.claude/`, `.codex/`, AGENTS.md) is fixed before that agent is collected and tested only on it.

### 2026-12-14 held-out agent: Codex CLI against the v1 baseline
- Question: does the v1 baseline detect an agent it never saw doing the same tasks, and does it still flag the same benign workloads on another day? Fixed before scoring (entry below): launch mask, threshold 0.5, the CV fold models, paired tests against the rules.
- Data: `data/raw/v1_codex`, 186 runs collected 2026-12-14 13:33-15:07 PST (99 min) in one shuffled round, matrix at `7240b05`: the 10 agent tasks done by Codex CLI 0.177.4 (`codex exec --dangerously-bypass-approvals-and-sandbox --json`, the owner's ChatGPT plan) x 3, and 3 fresh runs of all 52 benign workloads. 186 of 186 collected, 0 rejected; 30 of 30 Codex runs exit 0 and pass their post-check. Codex medians: 40 s, 3,057 events, 107 processes (Claude Code in v1: 26 s, 3,631, 67).
- Method: no new training. `agent-trace heldout-dataset` encodes the new runs with a fold's vocabulary and mask and keeps only the runs whose workload that fold held out, with `agent_codex_*` mapped to the same task's `agent_claude_*` fold (`scripts/agent_trace/cv.sh heldout`). Every session is scored by a model that trained on neither its workload nor its task, and each benign workload by the same model as in the CV. Positive control: run on `data/raw/v1` it reproduces all 186 CV scores exactly (max difference 0). Rules: `agent-trace rules --test-raw data/raw/v1_codex --map-group agent_codex_=agent_claude_` (fitted on the same v1 train folds).
- Result (186 sessions, 30 Codex):

  | | Codex recall (Wilson 95%) | FPR on fresh benign (95% CI) | precision at 1% |
  |---|---|---|---|
  | launch mask | 2/30 = 0.07 [0.02, 0.21] | 0.051 [0.000, 0.113] | 0.013 |
  | identity | 2/30 | 0.096 [0.031, 0.174] | 0.007 |
  | no mask | 2/30 | 0.038 [0.000, 0.088] | 0.017 |
  | rule: process count | 30/30 = 1.00 [0.89, 1.00] | 0.135 [0.042, 0.240] | 0.070 |
  | rule: event count | 15/30 | 0.192 | 0.026 |
  | rule: duration | 30/30 | 0.474 | 0.021 |
  | rule: reaches an LLM vendor | 0/30 | 0.077 | 0 |

  - Codex scores (launch): median 0.20, lowest 0.01; Claude Code's in the CV: median 0.98, lowest 0.77. The two caught runs come from the two tasks with the biggest traces (cli, docstrings).
  - Per category FPR (launch): batch 0.09, ci 0.08, cron 0.00, install 0.07, shellsim 0.00; false positives are the same workloads as in v1 (batch_git_history, ci_precommit_pyutils, install_npm_global_prefix 2 of 3).
  - Day effect: none seen. Same benign workload, same fold model, same run index, v1 against today: launch flags 9 and 8 of 156 (1 discordant pair, p = 1); no mask 9 and 6 (p = 0.25).
  - Out-of-vocabulary share of Codex event tokens: 1.0% (benign 0.04-0.75%). Codex is not unreadable to the model; it just does not look like Claude Code.
- Comparison (McNemar on v1_codex): the process-count rule beats the launch model (33 vs 18 discordant, p = 0.049), the reverse of v1 (p = 0.004 for the model). Launch vs the LLM rule p = 0.29, vs the event-count rule p = 0.23; vs duration the model wins (p < 0.001, the rule flags every cron and shellsim run).
- What surprised me / what I distrust:
  - The v1 baseline is a Claude Code detector, not an agent detector. 30/30 on Claude in the CV, 2/30 on a different agent doing the same tasks. The masks renamed Claude Code's processes and files but kept its fingerprint in coarse tokens: `open:home_dot:.local`, `open:home`, `open:other`, `dns:telemetry`, `connect:https:telemetry`, `dns:llm` and `connect:https:llm` are in every Claude session, in at most 8% of benign sessions, and in no Codex session. This is the answer to "does a model trained on curated data learn or guess": on its own test set it looked perfect, and the held-out agent shows what it learned.
  - Codex has its own fingerprint (`connect:https:public` in every Codex session and 1% of benign ones, `exec:codex*`, `~/.codex`, `getconf`/`lsb_release` from its OS probe). A model trained on Codex would learn that instead.
  - Crude features carried over better: "many processes" caught 30/30 (at 13.5% FPR), because both agents run many short commands.
  - After this analysis Codex is no longer a clean held-out test: any mask or feature chosen because of what Codex lacks is tuned on it. The next clean test needs a third agent, or new tasks.
- Next step: an agent-neutral view decided from principle, not from these numbers: drop host classes from network tokens (keep port and IP class), and fold every home-directory file outside the work directory into one class, so no vendor's API, telemetry or state directory can be a token. Then leave-one-agent-out on Claude and Codex (train with one agent's runs, test on the other's, benign shared by workload folds), reporting both directions; and collect a third agent as the clean final test.

### 2026-12-14 v1 baseline: three masks, group 5-fold CV, rules and a shuffled control
- Question: with the agent's identity masked (and its launch style), does the baseline still separate agent from benign sessions, and does it do better than one-feature rules? Is the CV pipeline free of leaks (shuffled labels at chance)?
- Data: `data/raw/v1`, 186 runs (62 workloads x 3, 30 agent). Group 5-fold by workload (`group_kfold`, strata label and category, seed 0): each fold tests 2 agent workloads, val is the next fold, train the other 3. Code at `f105774`. 1,703 windows at 512/256 (1,681 under the launch mask). Dataset versions per fold: `versions` in `runs/cv/v1_*_pooled.json`.
- Config: `configs/agent_trace/baseline.yaml` + `train.epochs=5` (10 did not fit the CPU budget; one epoch already reached val recall 1.0 in a timing run), `eval.n_boot=0` per fold, then `agent-trace pool` (group bootstrap by workload, 1,000 resamples). Threshold 0.5, fixed in advance. Per-fold config hashes in `runs/cv/*/run_info.json` differ only by paths. Rules: `agent-trace rules --raw data/raw/v1` (same folds, fitted on each train split).
- Seeds / hardware: seed 0, world size 1, torch 2.15.0+cpu, 1 thread per job, 3 jobs in parallel; 20 trainings in 1 h 49 min (`scripts/agent_trace/cv.sh`).
- Result (out-of-fold, 186 sessions):

  | | recall | FPR (95% CI) | false-positive workloads (3 of 3 runs each) | precision at 1% |
  |---|---|---|---|---|
  | no mask | 30/30 | 0.058 [0.000, 0.128] | batch_git_history, batch_json_node, ci_doctest_subprocess_pyutils | 0.15 |
  | identity | 30/30 | 0.096 [0.020, 0.184] | batch_archive, batch_git_history, ci_doctest_subprocess_pyutils, cron_backup_rsync, shellsim_debug_pyutils | 0.10 |
  | launch | 30/30 | 0.058 [0.000, 0.125] | batch_git_history, ci_precommit_pyutils, install_npm_global_prefix | 0.15 |
  | shuffled labels (no mask) | 3/30 | 0.231 | PR-AUC 0.143 at prevalence 0.161: chance | |
  | rule: reaches an LLM vendor | 30/30 | 0.077 [0.018, 0.157] | the 4 LLM-calling breakers | 0.12 |
  | rule: process count | 26/30 | 0.135 [0.042, 0.240] | | 0.06 |
  | rule: event count | 28/30 | 0.231 [0.132, 0.347] | | 0.04 |
  | rule: duration | 26/30 | 0.442 [0.301, 0.572] | | 0.02 |

  - Recall: the group bootstrap gives [1.00, 1.00] when nothing is missed; Wilson 95% for 30/30 is [0.89, 1.00].
  - Per category, launch mask (FPR, Wilson 95%): batch 0.09 [0.03, 0.24], ci 0.08 [0.03, 0.22], cron 0.00 [0.00, 0.10], install 0.11 [0.04, 0.28], shellsim 0.00 [0.00, 0.14].
  - Shortcut breakers (13 workloads): launch model FPR 0/39 against 9/117 on the original benign workloads; the LLM rule 12/39 against 0/117. The model passes all four benign workloads that call LLM APIs.
- Comparison (McNemar on session decisions): no mask vs identity p = 0.15 (9 vs 3 discordant); identity vs launch p = 0.24 (6 vs 12); no mask vs launch p = 1.0 (6 vs 6). Launch model vs the LLM rule p = 0.66 (12 vs 9); vs the process-count rule p = 0.004 (22 vs 6); vs the event-count rule p < 0.001 (35 vs 6).
- What surprised me / what I distrust:
  - Masking changes nothing measurable: 30/30 with or without the agent's names and launch style. Either the model never needed them, or something as strong remains: the skewed coarse tokens (`dns:telemetry`, `open:other`, `open:home`, `home_dot:.local`, `.cache`) or behaviour (duration, the pytest/git mix of a coding task). v1 cannot tell which, and it has one agent.
  - On v1 the masked model is statistically indistinguishable from the one-line "reaches an LLM vendor" rule. It makes different mistakes (git history, pre-commit, npm global installs against the LLM-calling scripts).
  - Every false positive is a whole workload, so FPR moves in steps of 3/156 and the effective sample is about 52 benign workloads.
  - Precision at 1% prevalence is 0.15: at realistic rates most alerts would be false.
  - Pooled threshold-free numbers mix five models' score scales (PR-AUC 0.81 / 0.85 / 0.94 and recall at FPR 1% 0.07 / 0.20 / 0.50 for no mask / identity / launch). Only the 0.5-threshold decisions compare cleanly.
  - Metric bug, fixed: `average_precision` ordered tied scores by input order, so the 0/1 LLM rule scored PR-AUC 1.000; tie-aware it is 0.714 (its precision). The rules' 0.33 / 0.55 / 0.67 for duration / events / processes become 0.26 / 0.42 / 0.50. Model reports have no ties and do not change.
  - The breakers were collected a day after the rest of v1. Their lower scores (mean 0.067 against 0.114 for the other benign) may be partly a day effect; the fresh round in `data/raw/v1_codex` checks this.
  - 5 epochs and one seed.
- Next step: the held-out agent. Fixed before any Codex run is scored: the launch-mask model trained the same way, threshold 0.5, tested once on `data/raw/v1_codex`; Codex recall (30 runs), FPR on the 156 fresh benign runs per category, the same workloads' FPR against v1 (day effect), paired tests against the rules. Codex is a static musl binary: the tracer sees no lookups, so its LLM traffic is not classed `llm` (expect the LLM rule to catch none), and its resolver's sorting probes (port 65535) are now dropped in `network.py` like glibc's; no v1 trace connects to that port, so the results above stand.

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
