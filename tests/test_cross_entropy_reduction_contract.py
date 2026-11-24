"""CPU coverage for the real CE wrapper and training objective.

The native log_prob kernels remain GPU-only. A Torch substitute with their
contract exercises the production autograd/reduction interface without claiming
CUDA equivalence; the sum reduction runs the real PyTorch fp32 path.
"""

import ast
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_nodes(relative, names, namespace):
    path = ROOT / relative
    nodes = [
        node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class TorchLogProb:
    """Independent FP32 oracle with the log_prob kernels' contract: the forward gives each row's
    log-probability of its target (0 for a target outside [0, V)), the backward writes the logits
    gradient into inp. calls counts forward calls."""

    def __init__(self):
        self.calls = 0

    @staticmethod
    def _logp(logits, target):
        valid = (target >= 0) & (target < logits.shape[1])
        rows = F.log_softmax(logits, dim=-1)
        picked = rows.gather(1, target.clamp(0, logits.shape[1] - 1)[:, None]).squeeze(1)
        return torch.where(valid, picked, torch.zeros_like(picked))

    def fwd(self, inp, target, inv_temperature):
        self.calls += 1
        assert inv_temperature == 1.0
        logp = self._logp(inp.float(), target)
        unused = torch.zeros_like(logp)  # entropy, row_max, log_sum: only passed back to bwd
        return logp, unused, unused, unused

    def bwd(self, inp, target, row_max, log_sum, entropy, grad_logp, grad_entropy, inv_temperature):
        assert inv_temperature == 1.0 and not grad_entropy.any()
        with torch.enable_grad():
            logits = inp.detach().float().requires_grad_()
            logp = self._logp(logits, target)
            gradient = torch.autograd.grad((logp * grad_logp).sum(), logits)[0]
        inp.copy_(gradient.to(inp.dtype))


def wrapper():
    kernel = TorchLogProb()
    namespace = load_nodes(
        "pithtrain/operators/cross_entropy.py",
        {"CrossEntropy", "cross_entropy", "fp32_cross_entropy_sum_"},
        dict(torch=torch, F=F, log_prob_fwd=kernel.fwd, log_prob_bwd=kernel.bwd),
    )
    return namespace["cross_entropy"], kernel


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("valid_count", [0, 1, 3, 62, 257])
def test_real_wrapper_reduction_loss_and_backward_arity(reduction, dtype, valid_count):
    ce, kernel = wrapper()
    values = torch.linspace(-2, 2, 32, dtype=dtype).repeat(257, 1)
    labels = torch.arange(257) % 32
    labels[valid_count:] = -100
    inputs = values.clone().requires_grad_()
    expected = values.float().requires_grad_()
    if reduction == "mean":
        expected_loss = F.cross_entropy(expected, labels, reduction="none").sum()
        expected_loss = expected_loss / max(valid_count, 1)
    else:
        expected_loss = F.cross_entropy(expected, labels, reduction="sum")
    expected_loss.backward()
    loss = ce(inputs, labels, reduction=reduction)
    loss.backward()
    assert kernel.calls == (1 if reduction == "mean" else 0)
    torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, expected.grad.to(dtype), rtol=0, atol=0)
    assert inputs.grad[labels == -100].count_nonzero() == 0
    assert not torch.cuda.is_initialized()


def test_default_remains_mean_and_invalid_reductions_fail_before_kernel():
    ce, kernel = wrapper()
    values = torch.linspace(-1, 1, 40).reshape(5, 8).to(torch.bfloat16)
    labels = torch.tensor([0, 1, -100, 3, 4])
    default, explicit = values.clone().requires_grad_(), values.clone().requires_grad_()
    a, b = ce(default, labels), ce(explicit, labels, reduction="mean")
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(default.grad, explicit.grad, rtol=0, atol=0)
    assert kernel.calls == 2
    for invalid in ("none", "batchmean", None, 0):
        with pytest.raises(ValueError, match="reduction must be"):
            ce(values.clone(), labels, reduction=invalid)
    assert kernel.calls == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("valid_count", [0, 1, 3, 62, 257])
def test_real_objective_requests_sum_before_low_precision_gradient_storage(dtype, valid_count):
    ce, kernel = wrapper()
    objective = load_nodes(
        "pithtrain/tasks/pretrain_lm.py",
        {"objective"},
        dict(torch=torch, Tuple=Tuple, cross_entropy=ce),
    )["objective"]
    values = torch.linspace(-2, 2, 32, dtype=dtype).repeat(1, 257, 1)
    labels = (torch.arange(257) % 32).reshape(1, 257)
    labels[:, valid_count:] = -100
    actual, expected = values.clone().requires_grad_(), values.float().requires_grad_()
    loss, detached = objective((actual,), (labels,))
    loss.backward()
    reference = F.cross_entropy(expected.flatten(0, 1), labels.flatten(), reduction="sum")
    reference.backward()
    assert kernel.calls == 0
    assert detached.requires_grad is False
    torch.testing.assert_close(loss, reference, rtol=0, atol=0)
    torch.testing.assert_close(detached, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual.grad, expected.grad.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_strict_sum_preserves_destructive_api_and_reference_rounding(dtype, all_ignored):
    ce, kernel = wrapper()
    generator = torch.Generator().manual_seed(37)
    values = torch.randn((7, 3072), generator=generator).to(dtype)
    labels = torch.randint(3072, (7,), generator=generator)
    labels[1::3] = -100
    if all_ignored:
        labels.fill_(-100)
    expected = values.detach().float().clone().requires_grad_()
    expected_loss = F.cross_entropy(expected, labels, reduction="sum")
    expected_loss.backward()
    prior = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actual = values.clone().requires_grad_()
        loss = ce(actual, labels, reduction="sum")
        # The public destructive API and BF16 gradient storage remain intact.
        torch.testing.assert_close(actual.detach(), expected.grad.to(dtype), rtol=0, atol=0)
        loss.backward()
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(actual.grad, expected.grad.to(dtype), rtol=0, atol=0)
        assert kernel.calls == 0
        torch.use_deterministic_algorithms(False)
        relaxed = values.clone()
        torch.testing.assert_close(ce(relaxed, labels, reduction="sum"), loss, rtol=0, atol=0)
        torch.testing.assert_close(relaxed, actual.grad, rtol=0, atol=0)
        assert kernel.calls == 0
    finally:
        torch.use_deterministic_algorithms(prior, warn_only=warn_only)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 7])
def test_sum_row_chunks_change_no_row_gradient(dtype, chunk_rows):
    namespace = load_nodes(
        "pithtrain/operators/cross_entropy.py",
        {"fp32_cross_entropy_sum_"},
        dict(torch=torch, F=F),
    )
    generator = torch.Generator().manual_seed(53)
    values = torch.randn((7, 512), generator=generator).to(dtype)
    labels = torch.randint(512, (7,), generator=generator)
    labels[2::3] = -100
    whole, chunked = values.clone(), values.clone()
    total = namespace["fp32_cross_entropy_sum_"](whole, labels, -100)
    parts = namespace["fp32_cross_entropy_sum_"](chunked, labels, -100, chunk_rows * 4 * 512)
    torch.testing.assert_close(chunked, whole, rtol=0, atol=0)
    torch.testing.assert_close(parts, total, rtol=1e-6, atol=0)
