import json
import math

import pytest

from ddplab.agent_trace.parse import format_event
from ddplab.agent_trace.prepare import build_dataset, load_processed
from ddplab.agent_trace.pretrain import (
    Deduper,
    bigram_loss,
    build_pretrain,
    holdout_groups,
    source_and_group,
    spread,
)
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.synth import generate


def write_run(raw, run_id, workload, paths, label="benign"):
    run = raw / run_id
    run.mkdir(parents=True)
    events = [Event(1000 * i, "open", 5, 5, "prog", p) for i, p in enumerate(paths)]
    (run / "trace.tsv").write_text("".join(format_event(e) for e in events))
    meta = {"run_id": run_id, "label": label, "category": "other", "workload": workload,
            "host": "h", "preselected": True, "t_start_ns": 0, "t_end_ns": 10**9}  # fmt: skip
    (run / "meta.json").write_text(json.dumps(meta))


PLACES = ["/etc/a", "/proc/1", "/tmp/x", "/usr/lib/y", "/sys/z", "/dev/null", "rel.py", "/home/u/a.c"]


def varied(seed, n=80):
    """n opens whose order depends on seed, over a seed-dependent subset of path classes."""
    places = [p for i, p in enumerate(PLACES) if (seed + 1) >> i & 1] or PLACES[:1]
    return [places[(i * i + seed) % len(places)] for i in range(n)]


def test_public_files_of_one_setup_share_groups():
    assert source_and_group("tc_theia6r_sshd") == ("theia", "tc_theia_sshd")
    assert source_and_group("tc_theia5m_sshd") == ("theia", "tc_theia_sshd")
    assert source_and_group("tc_trace1_xfce4-panel") == ("trace", "tc_trace_xfce4-panel")
    assert source_and_group("harvest_o__r_x") == ("harvest", "harvest_o__r_x")


def test_deduper_drops_identical_and_caps_similar():
    d = Deduper(max_similar=2, seen={"z"})
    got = [d.admit(*k) for k in [("a", "s"), ("a", "s"), ("b", "s"), ("c", "s"), ("z", "t")]]
    assert got == [True, False, True, False, False]
    assert d.dropped == {"identical": 2, "similar": 1}
    assert spread(list(range(10)), 5) == [0, 2, 4, 6, 8] and spread([1], 5) == [1]


def test_a_dominant_group_never_validates():
    sizes = {"big": 1000, **{f"g{i}": 10 for i in range(9)}, "only": 5}
    source = {g: "s" for g in sizes} | {"only": "t"}
    for seed in range(20):
        held = holdout_groups(sizes, source, val_frac=0.2, max_val_share=0.2, seed=seed)
        assert len(held) == 2 and not held & {"big", "only"}


def test_bigram_beats_unigram_on_an_alternating_sequence():
    seq = [2, 3] * 200
    b = bigram_loss([seq], {"s": [seq]}, n_vocab=4)["s"]
    assert b["events"] == 399
    assert b["unigram"] == pytest.approx(math.log(2), abs=0.02) and b["bigram"] < 0.05


def test_build_pretrain_dedups_splits_by_group_and_lends_its_vocab(tmp_path):
    raw = tmp_path / "raw"
    for i in range(10):  # the same login over and over, across two recordings of one host
        write_run(raw, f"tc_{i}", f"tc_theia{1 + i % 2}r_sshd", varied(3))
    for i in range(20):
        write_run(raw, f"hv_{i}", f"harvest_o__r{i // 2}", varied(20 + i, 200))
    kw = {"max_len": 64, "min_freq": 1, "val_frac": 0.2}
    m = build_pretrain([str(raw)], str(tmp_path / "pre"), **kw)
    again = build_pretrain([str(raw)], str(tmp_path / "pre2"), workers=2, **kw)
    assert m["dataset_version"] == again["dataset_version"]  # parallel changes nothing

    data = load_processed(str(tmp_path / "pre"))
    items = data["items"]
    logins = [it for it in items if it["group"] == "tc_theia_sshd"]
    assert len(logins) == 1 and m["sources"]["theia"]["sessions"] == 10
    groups = {s: {items[i]["group"] for i in idx} for s, idx in data["splits"].items()}
    assert groups["val"] and not groups["train"] & groups["val"] and not groups["test"]
    windows = [(tuple(it["ev"]), tuple(it["comm"])) for it in items]
    assert len(set(windows)) == len(windows)  # none twice, across splits too
    assert set(m["val_loss_baselines"]) == {"harvest"}

    labelled = tmp_path / "labelled"
    generate(str(labelled), n_workloads=3, runs_per_workload=1, seed=0)
    pre = str(tmp_path / "pre")
    tuned = build_dataset(str(labelled), str(tmp_path / "ft"), max_len=64, vocab_from=pre)
    vocab = load_processed(str(tmp_path / "ft"))["vocab_ev"]
    assert vocab[: len(data["vocab_ev"])] == data["vocab_ev"]  # same ids as in pretraining
    assert len(vocab) == len(set(vocab)) > len(data["vocab_ev"])  # then the train split's own
    assert tuned["vocab_pretrained"][0] == len(data["vocab_ev"])
    with pytest.raises(ValueError, match="must match"):
        build_dataset(str(labelled), str(tmp_path / "x"), max_len=64, mask="launch", vocab_from=pre)


def test_pretrained_rows_are_kept_and_other_mismatches_are_errors():
    torch = pytest.importorskip("torch")
    from ddplab.agent_trace.model import TraceModel, load_pretrained

    old = TraceModel(n_ev=5, n_comm=4, d_model=8, n_heads=2, n_layers=1)
    new = TraceModel(n_ev=7, n_comm=4, d_model=8, n_heads=2, n_layers=1)
    fresh = new.ev.weight[5:].clone()
    load_pretrained(new, old.state_dict())
    assert torch.equal(new.ev.weight[:5], old.ev.weight) and torch.equal(new.ev.weight[5:], fresh)
    assert torch.equal(new.lm_head.weight[:5], old.lm_head.weight)
    assert torch.equal(new.cls_head.weight, old.cls_head.weight)
    with pytest.raises(RuntimeError):  # a vocabulary smaller than the pretrained one
        load_pretrained(TraceModel(n_ev=3, n_comm=4, d_model=8, n_heads=2, n_layers=1), old.state_dict())
    with pytest.raises(RuntimeError):
        load_pretrained(TraceModel(n_ev=7, n_comm=4, d_model=16, n_heads=2, n_layers=1), old.state_dict())


def test_labelled_or_private_runs_are_refused(tmp_path):
    write_run(tmp_path / "a", "r", "agent_x", varied(1), label="agent")
    write_run(tmp_path / "b", "r", "organic_human", varied(1))
    for raw in ("a", "b"):
        with pytest.raises(ValueError, match="must stay out"):
            build_pretrain([str(tmp_path / raw)], str(tmp_path / "out"))


def test_pretrain_then_fine_tune(tmp_path):
    pytest.importorskip("torch")
    from ddplab.agent_trace.cli import main

    raw, pre, ft = tmp_path / "raw", tmp_path / "pre", tmp_path / "ft"
    for i in range(20):
        write_run(raw, f"hv_{i}", f"harvest_o__r{i // 2}", varied(20 + i, 200))
    assert main(["build-pretrain", "--raw", str(raw), "--out", str(pre), "--max-len", "64",
                 "--min-freq", "1", "--val-frac", "0.2"]) == 0  # fmt: skip
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"""
data: {{processed_dir: {pre}}}
model: {{d_model: 16, n_heads: 2, n_layers: 1, dropout: 0.0}}
task: {{mode: pretrain}}
train: {{epochs: 3, batch_size: 4, lr: 0.01, out_dir: {tmp_path / "rp"}, log_every: 0}}
"""
    )
    assert main(["train", "--config", str(cfg)]) == 0
    rows = [json.loads(x) for x in (tmp_path / "rp" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["val_loss_harvest"] == pytest.approx(rows[-1]["val_loss_all"])
    assert rows[-1]["val_loss_all"] < rows[0]["val_loss_all"]

    labelled = tmp_path / "labelled"
    generate(str(labelled), n_workloads=6, runs_per_workload=1, seed=0)
    assert main(["build-dataset", "--raw", str(labelled), "--out", str(ft), "--max-len", "64",
                 "--vocab-from", str(pre)]) == 0  # fmt: skip
    assert main(["train", "--config", str(cfg), "--override", f"data.processed_dir={ft}",
                 "--override", "task.mode=classify", "--override", f"train.out_dir={tmp_path / 'rf'}",
                 "--override", f"task.init_from={tmp_path / 'rp' / 'final.pt'}"]) == 0  # fmt: skip
