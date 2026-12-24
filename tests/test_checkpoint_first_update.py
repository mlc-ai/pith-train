"""
The first optimizer update after a model-only checkpoint load (CPU only, one process).

torch's get_state_dict runs a step with zero gradients on an optimizer without state and counts it.
Adam's bias correction then takes the first update for the second: with betas (0.9, 0.98) the weights
move by 0.74 of the learning rate instead of all of it.
"""

import logging

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from pithtrain.contexts import logging as logging_context
from pithtrain.contexts import training
from pithtrain.modules.checkpoint import load_checkpoint
from pithtrain.modules.optimizer import Muon


@pytest.fixture(autouse=True)
def cpu_training(tmp_path, monkeypatch):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    # Only the timing reduction needs a CUDA tensor when loading a model-only checkpoint.
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *args, device=None, **kw: tensor(*args, **kw))
    monkeypatch.setattr(logging_context, "stdout", logging.getLogger("test"), raising=False)
    for name in ("model", "optimizers", "schedulers"):
        monkeypatch.setattr(training, name, None, raising=False)
    monkeypatch.setattr(training, "offloaded", False)
    yield
    dist.destroy_process_group()


def build(seed):
    """
    Put a fresh model with Muon for the weight and AdamW for the bias into the training context.
    """
    torch.manual_seed(seed)
    training.model = nn.Linear(4, 4)
    training.optimizers = (
        Muon([training.model.weight], lr=1e-3),
        AdamW([training.model.bias], lr=1e-3, betas=(0.9, 0.98)),
    )
    training.schedulers = tuple(LambdaLR(opt, lambda step: 1.0) for opt in training.optimizers)


def update(seed):
    torch.manual_seed(seed)
    for param in training.model.parameters():
        param.grad = torch.randn_like(param)
    for optimizer in training.optimizers:
        optimizer.step()


def assert_weights(expected):
    for name, param in training.model.state_dict().items():
        assert torch.equal(param, expected[name]), name


def weights():
    return {name: param.clone() for name, param in training.model.state_dict().items()}


def test_first_update_after_a_model_only_load(tmp_path):
    build(seed=0)
    dcp.save({"app": {"model": weights()}}, checkpoint_id=tmp_path / "torch-dcp/00000000")
    update(seed=2)
    expected = weights()

    build(seed=1)
    load_checkpoint(tmp_path, 0)
    assert all(not opt.state for opt in training.optimizers)
    update(seed=2)
    assert_weights(expected)
