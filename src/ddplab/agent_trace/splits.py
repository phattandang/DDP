"""Leakage-safe splits (no torch).

Never split by individual event. Whole groups (workloads or hosts) go to exactly one split, so a
test number measures generalisation to unseen tasks or machines, not memory of ones seen.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence


def group_split(
    groups: Sequence[str],
    labels: Sequence[int],
    fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[int]]:
    """Assign whole groups to train/val/test, stratified by label.

    Returns {"train": [...], "val": [...], "test": [...]} of item indices. A group's label is
    the label of its first member. With fewer than 3 groups for a label, the extra splits stay
    empty for that label (collect more workloads instead of splitting thinner).
    """
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError("fracs must sum to 1")
    members: dict[str, list[int]] = defaultdict(list)
    group_label: dict[str, int] = {}
    for i, (g, y) in enumerate(zip(groups, labels, strict=True)):
        members[g].append(i)
        group_label.setdefault(g, y)

    rng = random.Random(seed)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for y in sorted(set(group_label.values())):
        gs = sorted(g for g, lab in group_label.items() if lab == y)
        rng.shuffle(gs)
        n = len(gs)
        n_val = max(1, round(n * fracs[1])) if n >= 3 else 0
        n_test = max(1, round(n * fracs[2])) if n >= 3 else 0
        n_train = n - n_val - n_test
        for k, g in enumerate(gs):
            split = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
            out[split].extend(members[g])
    for v in out.values():
        v.sort()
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
