"""DDP correctness on CPU (gloo). Marked `ddp`: spawns processes, so a bit slower.

Core claim: 1 process with batch 8 equals 2 processes with batch 4 each (same global batch,
same data order, same init), up to float tolerance. Plus: resume gives the same result as an
uninterrupted run.
"""

import os

import pytest

torch = pytest.importorskip("torch")
import torch.multiprocessing as mp  # noqa: E402

from conftest import free_port  # noqa: E402
from ddplab import dist as D  # noqa: E402
from ddplab.trainer import TrainConfig, Trainer  # noqa: E402

pytestmark = pytest.mark.ddp

N, DIM = 32, 6


def _data():
    g = torch.Generator().manual_seed(123)
    x = torch.randn(N, DIM, generator=g)
    y = (x.sum(1, keepdim=True) > 0).float()
    return torch.utils.data.TensorDataset(x, y)


def _model(dropout: float = 0.0):
    torch.manual_seed(7)
    return torch.nn.Sequential(
        torch.nn.Linear(DIM, 8), torch.nn.Tanh(), torch.nn.Dropout(dropout), torch.nn.Linear(8, 1)
    )


def _step(model, batch):
    x, y = batch
    return torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)


def _run(rank, world, port, out_dir, batch, epochs, resume, result_path, dropout=0.0):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    info = D.setup(backend="gloo", force_cpu=True, rank=rank, world_size=world, local_rank=rank)
    cfg = TrainConfig(
        epochs=epochs, batch_size=batch, lr=0.05, optimizer="adamw", out_dir=out_dir,
        seed=3, resume=resume, log_every=0,
    )  # fmt: skip
    model = _model(dropout)
    Trainer(model, _data(), _step, cfg, info).fit()
    if info.is_main:
        torch.save({k: v.clone() for k, v in model.state_dict().items()}, result_path)
    D.cleanup()


def _train(world, batch, epochs, out_dir, resume=False, dropout=0.0):
    result = os.path.join(out_dir, "result.pt")
    args = (world, free_port(), out_dir, batch, epochs, resume, result, dropout)
    if world == 1:
        _run(0, *args)
    else:
        mp.spawn(_run, args=args, nprocs=world)
    return torch.load(result)


def _assert_close(a, b, tol=1e-5):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], atol=tol), f"{k} differs by {(a[k] - b[k]).abs().max()}"


def test_one_process_equals_two_processes_same_global_batch(tmp_path):
    single = _train(1, 8, 3, str(tmp_path / "one"))
    double = _train(2, 4, 3, str(tmp_path / "two"))
    _assert_close(single, double)


def test_weights_actually_change(tmp_path):
    init = _model().state_dict()
    out = _train(1, 8, 1, str(tmp_path / "x"))
    assert any(not torch.allclose(init[k], out[k]) for k in init)


def test_resume_matches_uninterrupted(tmp_path):
    full = _train(1, 8, 3, str(tmp_path / "full"))
    part = str(tmp_path / "part")
    _train(1, 8, 1, part)  # leaves last.pt at epoch 1
    resumed = _train(1, 8, 3, part, resume=True)
    _assert_close(full, resumed)


@pytest.mark.parametrize("world,batch", [(1, 8), (2, 4)])
def test_resume_with_dropout_matches_uninterrupted(tmp_path, world, batch):
    # dropout draws from the RNG, so this only holds if checkpoints restore every rank's RNG state
    full = _train(world, batch, 3, str(tmp_path / "full"), dropout=0.3)
    part = str(tmp_path / "part")
    _train(world, batch, 1, part, dropout=0.3)
    resumed = _train(world, batch, 3, part, resume=True, dropout=0.3)
    _assert_close(full, resumed)
