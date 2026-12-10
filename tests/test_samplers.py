import pytest

torch = pytest.importorskip("torch")

from torch.utils.data.distributed import DistributedSampler  # noqa: E402

from ddplab.samplers import UniqueDistributedSampler  # noqa: E402


def test_unique_sampler_covers_each_index_exactly_once():
    n, world = 10, 3
    seen = []
    for r in range(world):
        seen += list(UniqueDistributedSampler(n, r, world))
    assert sorted(seen) == list(range(n))


def test_torch_sampler_pads_with_duplicates_unique_does_not():
    n, world = 10, 3
    padded = []
    for r in range(world):
        padded += list(DistributedSampler(list(range(n)), world, r, shuffle=False))
    assert len(padded) == 12 and len(set(padded)) == 10  # the double counting we avoid in eval
    assert sum(len(UniqueDistributedSampler(n, r, world)) for r in range(world)) == n


def test_bad_rank():
    with pytest.raises(ValueError):
        UniqueDistributedSampler(5, 2, 2)
