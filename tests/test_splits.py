import pytest

from ddplab.agent_trace.splits import check_no_leakage, group_split, time_split


def _toy():
    groups, labels = [], []
    for label, prefix in ((0, "benign"), (1, "agent")):
        for g in range(6):
            for _ in range(3):
                groups.append(f"{prefix}_{g}")
                labels.append(label)
    return groups, labels


def test_group_split_is_disjoint_complete_and_stratified():
    groups, labels = _toy()
    split = group_split(groups, labels, seed=0)
    check_no_leakage(split, groups)
    all_idx = sorted(i for v in split.values() for i in v)
    assert all_idx == list(range(len(groups)))
    for name in ("train", "val", "test"):
        assert {labels[i] for i in split[name]} == {0, 1}, f"{name} lacks a class"


def test_group_split_is_deterministic():
    groups, labels = _toy()
    assert group_split(groups, labels, seed=3) == group_split(groups, labels, seed=3)


def test_check_no_leakage_raises():
    groups = ["a", "a", "b"]
    with pytest.raises(ValueError):
        check_no_leakage({"train": [0], "test": [1, 2]}, groups)


def test_time_split_orders_and_drops_gap():
    times = list(range(100))
    split = time_split(times, fracs=(0.7, 0.15, 0.15), gap=3)
    assert max(split["train"]) < min(split["val"]) < max(split["val"]) < min(split["test"])
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) < 100  # gap items dropped
    assert min(split["val"]) - max(split["train"]) > 3
