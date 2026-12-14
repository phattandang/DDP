"""Leakage-safe splits (no torch).

Never split by individual event. Whole groups (workloads or hosts) go to exactly one split, so a
test number measures generalisation to unseen tasks or machines, not memory of ones seen.
"""

from __future__ import annotations

import random
import warnings
from collections import defaultdict
from collections.abc import Sequence


def group_split(
    groups: Sequence[str],
    labels: Sequence[int],
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    strata: Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Assign whole groups to train/val/test, stratified by label and optionally by `strata`.

    Returns {"train": [...], "val": [...], "test": [...]} of item indices. A group's stratum is
    (label, strata value) of its first member. Pass the category as `strata`: stratifying by
    label alone can put every workload of a hard-negative category (ci, batch, cron) into train,
    and then its false positive rate cannot be reported. A stratum with fewer than 3 groups goes
    entirely to train, with a warning (collect more workloads instead of splitting thinner).
    """
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError("fracs must sum to 1")
    if strata is None:
        strata = [""] * len(groups)
    members: dict[str, list[int]] = defaultdict(list)
    group_stratum: dict[str, tuple[int, str]] = {}
    for i, (g, y, s) in enumerate(zip(groups, labels, strata, strict=True)):
        members[g].append(i)
        group_stratum.setdefault(g, (y, s))

    rng = random.Random(seed)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for stratum in sorted(set(group_stratum.values())):
        gs = sorted(g for g, st in group_stratum.items() if st == stratum)
        rng.shuffle(gs)
        n = len(gs)
        n_val = max(1, round(n * fracs[1])) if n >= 3 else 0
        n_test = max(1, round(n * fracs[2])) if n >= 3 else 0
        n_train = n - n_val - n_test
        if n < 3:
            label, name = stratum
            warnings.warn(
                f"stratum label={label} {name!r} has only {n} group(s): all go to train, so it "
                "is missing from val and test",
                stacklevel=2,
            )
        for k, g in enumerate(gs):
            split = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
            out[split].extend(members[g])
    for v in out.values():
        v.sort()
    return out


def group_kfold(
    groups: Sequence[str],
    labels: Sequence[int],
    n_folds: int = 5,
    seed: int = 0,
    strata: Sequence[str] | None = None,
) -> list[int]:
    """Fold number of every item: whole groups per fold, each stratum spread over the folds.

    For small sets, where one held-out split would test two or three workloads of a class.
    Every group is tested exactly once over the folds, so out-of-fold scores cover every session
    and two models can be compared on all of them. Strata as in group_split; groups are dealt
    round robin, continuing across strata so the folds stay about the same size.
    """
    if n_folds < 3:
        raise ValueError("n_folds must be at least 3 (test, val and train folds)")
    if strata is None:
        strata = [""] * len(groups)
    group_stratum: dict[str, tuple[int, str]] = {}
    for g, y, s in zip(groups, labels, strata, strict=True):
        group_stratum.setdefault(g, (y, s))
    rng = random.Random(seed)
    fold_of: dict[str, int] = {}
    dealt = 0
    for stratum in sorted(set(group_stratum.values())):
        gs = sorted(g for g, st in group_stratum.items() if st == stratum)
        rng.shuffle(gs)
        if len(gs) < n_folds:
            warnings.warn(
                f"stratum {stratum!r} has {len(gs)} groups for {n_folds} folds: "
                "some folds test none of it",
                stacklevel=2,
            )
        for g in gs:
            fold_of[g] = dealt % n_folds
            dealt += 1
    return [fold_of[g] for g in groups]


def fold_split(fold_ids: Sequence[int], fold: int, n_folds: int) -> dict[str, list[int]]:
    """Test on fold `fold`, validate on the next fold, train on the rest."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds})")
    val_fold = (fold + 1) % n_folds
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, f in enumerate(fold_ids):
        out["test" if f == fold else "val" if f == val_fold else "train"].append(i)
    return out


def time_split(
    times: Sequence[float],
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    gap: float = 0.0,
) -> dict[str, list[int]]:
    """Train on the past, validate then test on the future, dropping items within `gap` of a cut."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    n = len(order)
    cut1 = times[order[min(n - 1, int(n * fracs[0]))]]
    cut2 = times[order[min(n - 1, int(n * (fracs[0] + fracs[1])))]]
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i in order:
        t = times[i]
        if t < cut1 - gap:
            out["train"].append(i)
        elif cut1 <= t < cut2 - gap:
            out["val"].append(i)
        elif t >= cut2:
            out["test"].append(i)
    return out


def check_no_leakage(split: dict[str, list[int]], groups: Sequence[str]) -> None:
    """Raise if any group appears in more than one split."""
    seen: dict[str, str] = {}
    for name, idxs in split.items():
        for i in idxs:
            g = groups[i]
            if g in seen and seen[g] != name:
                raise ValueError(f"group {g!r} appears in both {seen[g]!r} and {name!r}")
            seen[g] = name
