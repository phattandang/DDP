import pytest

from ddplab.agent_trace.splits import (
    check_no_leakage,
    fold_split,
    group_kfold,
    group_split,
    time_split,
)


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


def _categories(n_per_benign_category: int = 3):
    """6 agent workloads plus 4 benign categories, 2 runs per workload."""
    groups, labels, cats = [], [], []
    spec = [("agent", 1, 6)] + [(c, 0, n_per_benign_category) for c in ("ci", "batch", "cron", "shell")]
    for cat, label, n_workloads in spec:
        for w in range(n_workloads):
            for _ in range(2):
                groups.append(f"{cat}_{w}")
                labels.append(label)
                cats.append(cat)
    return groups, labels, cats


def test_category_strata_put_every_category_in_every_split():
    groups, labels, cats = _categories()
    for seed in range(20):  # label-only stratification misses categories for many of these seeds
        split = group_split(groups, labels, seed=seed, strata=cats)
        check_no_leakage(split, groups)
        for name in ("train", "val", "test"):
            assert {cats[i] for i in split[name]} == set(cats), f"seed {seed}: {name}"


def test_label_only_stratification_can_drop_a_category():
    # documents why prepare.py passes strata: without it some seed loses a category in test
    groups, labels, cats = _categories()
    missing = [
        seed
        for seed in range(20)
        if {cats[i] for i in group_split(groups, labels, seed=seed)["test"]} != set(cats)
    ]
    assert missing


def test_small_stratum_goes_to_train_with_warning():
    groups, labels, cats = _categories()
    groups += ["install_0", "install_0", "install_1"]
    labels += [0, 0, 0]
    cats += ["install"] * 3
    with pytest.warns(UserWarning, match="install"):
        split = group_split(groups, labels, seed=0, strata=cats)
    assert all(cats[i] != "install" for i in split["val"] + split["test"])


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


def test_group_kfold_tests_every_group_once():
    groups, labels = _toy()  # 6 benign and 6 agent groups, 3 items each
    folds = group_kfold(groups, labels, n_folds=3, seed=0)
    tested = []
    for k in range(3):
        split = fold_split(folds, k, 3)
        check_no_leakage(split, groups)
        assert sorted(i for v in split.values() for i in v) == list(range(len(groups)))
        for name in ("train", "val", "test"):  # 2 groups of each label per fold
            assert sum(labels[i] for i in split[name]) == 6, name
        tested.extend(split["test"])
    assert sorted(tested) == list(range(len(groups)))
    assert group_kfold(groups, labels, n_folds=3, seed=0) == folds


def test_group_kfold_needs_three_folds():
    groups, labels = _toy()
    with pytest.raises(ValueError):
        group_kfold(groups, labels, n_folds=2)
