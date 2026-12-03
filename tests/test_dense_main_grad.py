"""Bitwise regression tests for direct FSDP2 BF16 weight-gradient accumulation."""

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
from pithtrain.operators.linear import BF16Linear


class TwoLinears(nn.Module):
    """
    Two BF16 projections for testing repeated and skipped weight-gradient contributions.
    """

    def __init__(self):
        """
        Create two independent bias-free BF16 projections.
        """
        super().__init__()
        self.first = BF16Linear(32, 32, bias=False)
        self.second = BF16Linear(32, 32, bias=False)

    def forward(self, x, case):
        """
        Return the sum of both projections, optionally reusing the first weight or detaching the
        second branch.
        """
        first = self.first(x)
        if case == "repeated":
            first = first + self.first(2 * x)
        second = self.second(x)
        if case == "skipped":
            second = second.detach()
        return first + second


@pytest.fixture(scope="module")
def fsdp_mesh():
    """
    Provide a one-rank CUDA mesh and tear down its process group after the tests.
    """
    dist.init_process_group(
        "nccl-legacy",
        store=dist.HashStore(),
        rank=0,
        world_size=1,
        device_id=torch.device("cuda:0"),
    )
    try:
        yield init_device_mesh("cuda", (1,))
    finally:
        dist.destroy_process_group()


def weight_grad_bits(mesh, case, lazy, backend):
    """
    Return local weight-gradient bits across two steps for the selected case, accumulation mode and
    backend. Check that the accumulation buffers are released after each step.
    """
    torch.manual_seed(0)
    model = TwoLinears().cuda()
    if backend is not None:
        model.forward = torch.compile(model.forward, fullgraph=True, backend=backend)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    install_wgrad_accumulation(model, lazy=lazy)

    generator = torch.Generator(device="cuda").manual_seed(1)
    steps = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        for microbatch in range(4):
            model.set_requires_gradient_sync(case != "deferred" or microbatch == 3)
            inputs = torch.randint(-5, 6, (16, 32), device="cuda", generator=generator)
            model(inputs.to(torch.bfloat16), case).sum().backward()
        steps.append(torch.stack([p.grad.to_local().view(torch.int32) for p in model.parameters()]))
        assert model.first.main_grad.untyped_storage().nbytes() == 0
        assert model.second.main_grad.untyped_storage().nbytes() == 0
    return torch.stack(steps)


@pytest.mark.parametrize("case", ["default", "deferred", "repeated", "skipped"])
@pytest.mark.parametrize("backend", [None, "inductor"], ids=["eager", "inductor"])
def test_first_write_main_grad(fsdp_mesh, case, backend):
    """
    Check that lazy first-write accumulation matches zero-then-add bit for bit in eager and compiled
    backward.
    """
    with torch._dynamo.config.patch(recompile_limit=16):
        first_write = weight_grad_bits(fsdp_mesh, case, True, backend)
        zero_then_add = weight_grad_bits(fsdp_mesh, case, False, backend)
    assert torch.equal(first_write, zero_then_add)
