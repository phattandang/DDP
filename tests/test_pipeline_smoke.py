"""End to end on synthetic traces: synth -> build-dataset -> train -> eval. Plumbing only."""

import json

import pytest

pytest.importorskip("torch")

from ddplab.agent_trace.cli import main  # noqa: E402


def test_synth_to_eval(tmp_path):
    raw, proc, runs = tmp_path / "raw", tmp_path / "proc", tmp_path / "runs"
    assert main(["synth", "--out", str(raw), "--n-workloads", "6", "--runs-per-workload", "2"]) == 0
    assert main(["build-dataset", "--raw", str(raw), "--out", str(proc), "--max-len", "64"]) == 0

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"""
data: {{processed_dir: {proc}}}
model: {{d_model: 16, n_heads: 2, n_layers: 1, dropout: 0.0}}
task: {{mode: classify, lm_weight: 0.1}}
train: {{epochs: 2, batch_size: 8, lr: 0.003, out_dir: {runs}, log_every: 0}}
eval: {{batch_size: 16, agg: mean, threshold: 0.5, n_boot: 50}}
"""
    )
    assert main(["train", "--config", str(cfg)]) == 0
    assert (runs / "final.pt").exists() and (runs / "run_info.json").exists()
    assert main(["eval", "--config", str(cfg), "--ckpt", str(runs / "final.pt"), "--split", "test"]) == 0
    rep = json.loads((runs / "eval_test.json").read_text())
    assert rep["n_sessions"] > 0 and "slices" in rep
