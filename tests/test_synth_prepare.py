import gzip
import json

import pytest

from ddplab.agent_trace.prepare import build_dataset, build_heldout, map_group, permuted_labels
from ddplab.agent_trace.sessions import find_runs, load_run
from ddplab.agent_trace.synth import generate


def test_synth_runs_exclude_unrelated_pids(tmp_path):
    generate(str(tmp_path), n_workloads=2, runs_per_workload=1, seed=0)
    runs = find_runs(str(tmp_path))
    assert len(runs) == 10  # 5 categories x 2 workloads x 1 run
    s = load_run(runs[0])
    pids = {e.pid for e in s.events}
    assert 777 not in pids and 900 not in pids  # system noise and the collector are filtered


def test_build_dataset_splits_by_workload_without_leakage(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    generate(str(raw), n_workloads=6, runs_per_workload=2, seed=1)
    manifest = build_dataset(str(raw), str(out), max_len=128, stride=64, seed=0)

    assert manifest["n_sessions"] == 60
    for split in ("train", "val", "test"):
        assert manifest["sessions_per_split"][split] > 0
        assert manifest["positives_per_split"][split] > 0  # agents in every split
        # every category, hard negatives included, can be reported on val and test
        assert set(manifest["categories_per_split"][split]) == {
            "agent", "ci", "cron", "shell", "batch",
        }  # fmt: skip

    splits = json.loads((out / "splits.json").read_text())
    groups = {name: {g for _, g in pairs} for name, pairs in splits.items()}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])

    with gzip.open(out / "dataset.json.gz", "rt") as f:
        data = json.load(f)
    n = len(data["items"])
    covered = sorted(i for v in data["splits"].values() for i in v)
    assert covered == list(range(n))
    assert all(len(it["ev"]) <= 128 for it in data["items"])
    assert all(len(it["ev"]) == len(it["comm"]) == len(it["dt"]) for it in data["items"])


def test_folds_do_not_depend_on_the_mask(tmp_path):
    raw = tmp_path / "raw"
    generate(str(raw), n_workloads=3, runs_per_workload=1, seed=2)
    splits = []
    for mask in ("none", "launch"):
        out = tmp_path / mask
        m = build_dataset(str(raw), str(out), max_len=128, stride=64, mask=mask, n_folds=3, fold=1)
        assert m["mask"] == mask and m["fold"] == 1 and m["n_folds"] == 3
        assert m["positives_per_split"]["test"] > 0
        splits.append(json.loads((out / "splits.json").read_text()))
    assert splits[0] == splits[1]


def test_heldout_keeps_only_the_folds_held_out_workloads_with_the_source_vocab(tmp_path):
    raw, new = tmp_path / "raw", tmp_path / "new"
    generate(str(raw), n_workloads=3, runs_per_workload=1, seed=2)
    generate(str(new), n_workloads=3, runs_per_workload=2, seed=7)  # same workloads, new runs
    held = []
    for k in range(3):
        src = tmp_path / f"f{k}"
        build_dataset(str(raw), str(src), max_len=128, stride=64, mask="launch", n_folds=3, fold=k)
        m = build_heldout(str(new), str(tmp_path / f"h{k}"), str(src))
        assert m["mask"] == "launch" and m["max_len"] == 128
        src_test = {g for _, g in json.loads((src / "splits.json").read_text())["test"]}
        pairs = json.loads((tmp_path / f"h{k}" / "splits.json").read_text())
        assert {g for _, g in pairs["test"]} == src_test and not pairs["train"]
        assert m["n_sessions"] + m["n_skipped_trained_on"] == 30
        with gzip.open(tmp_path / f"h{k}" / "dataset.json.gz", "rt") as f:
            h = json.load(f)
        with gzip.open(src / "dataset.json.gz", "rt") as f:
            assert h["vocab_ev"] == json.load(f)["vocab_ev"]
        held += [sid for sid, _ in pairs["test"]]
    assert len(held) == len(set(held)) == 30  # every new session in exactly one fold


def test_heldout_maps_groups_and_rejects_unknown_workloads(tmp_path):
    raw = tmp_path / "raw"
    generate(str(raw), n_workloads=3, runs_per_workload=1, seed=2)
    build_dataset(str(raw), str(tmp_path / "src"), max_len=128, stride=64, n_folds=3, fold=0)
    assert map_group("agent_codex_fix", {"agent_codex_": "agent_claude_"}) == "agent_claude_fix"
    assert map_group("ci_lint", {"agent_codex_": "agent_claude_"}) == "ci_lint"
    with pytest.raises(ValueError, match="never saw"):
        build_heldout(str(raw), str(tmp_path / "h"), str(tmp_path / "src"), {"synth_": "x_"})


def test_permuted_labels_keep_one_label_per_group():
    groups = ["a", "a", "b", "c", "c", "d"]
    labels = [1, 1, 0, 0, 0, 1]
    new = permuted_labels(groups, labels, seed=0)
    assert new[0] == new[1] and new[3] == new[4]
    assert sorted({g: y for g, y in zip(groups, new, strict=True)}.values()) == [0, 0, 1, 1]


def _rename_agent(raw, agent):
    """Give a synthetic collection's agent workloads an agent's name, and its runs their own ids."""
    for run in sorted(raw.iterdir()):
        meta = json.loads((run / "meta.json").read_text())
        meta["run_id"] = f"{agent}_{meta['run_id']}"
        if meta["label"] == "agent":
            meta["workload"] = f"agent_{agent}_{meta['workload']}"
        (run / "meta.json").write_text(json.dumps(meta))


def test_two_agents_share_folds_with_one_and_hold_out_whole_tasks(tmp_path):
    raws = []
    for seed, agent in enumerate(("a", "b", "c")):
        raws.append(tmp_path / agent)
        generate(str(raws[-1]), n_workloads=3, runs_per_workload=2, seed=seed)
        _rename_agent(raws[-1], agent)
    group_map = {f"agent_{x}_": "agent_" for x in "abc"}
    kw = {"max_len": 128, "stride": 64, "n_folds": 3, "fold": 1, "group_map": group_map}

    def groups(d):
        pairs = json.loads((tmp_path / d / "splits.json").read_text())
        return {k: {g for _, g in v} for k, v in pairs.items()}

    build_dataset(str(raws[0]), str(tmp_path / "one"), **kw)
    m = build_dataset([str(r) for r in raws[:2]], str(tmp_path / "two"), **kw)
    assert m["n_sessions"] == 60
    assert groups("one") == groups("two")  # so models of one and of two agents pair up
    h = build_heldout(str(raws[2]), str(tmp_path / "held"), str(tmp_path / "two"), group_map)
    assert h["n_sessions"] == 10 and h["positives_per_split"]["test"] == 2
    held = {map_group(g, group_map) for g in groups("held")["test"]}
    assert held == groups("two")["test"] and not held & groups("two")["train"]
    with pytest.raises(ValueError, match="more than one run"):
        build_dataset([str(raws[0]), str(raws[0])], str(tmp_path / "twice"), **kw)
