"""
The CrossEntropy operator (log_prob_fwd / log_prob_bwd) at the log_prob cases with ignore_index and
a grad_output other than 1, against float64: loss within LOSS_REL, gradient within one bf16 rounding.
"""

import pytest
import torch

from pithtrain.operators.cross_entropy import chunked_linear_cross_entropy, cross_entropy
from pithtrain.operators.linear import BF16LinearFunc
from tests.kernels.cases import params
from tests.kernels.common import (
    GRAD_SLACK,
    IGNORE,
    half_ulp_bf16,
    log_prob_inputs,
    log_prob_reference,
    record,
)

LOSS_REL = 6e-7


def exact_ce(logits: torch.Tensor, target: torch.Tensor) -> tuple[float, int]:
    total, count = 0.0, 0
    for _, logp, valid, safe in log_prob_reference(logits, target):
        nll = -logp.gather(1, safe[:, None]).squeeze(1)
        total += float(nll[valid].sum())
        count += int(valid.sum())
    return total / max(count, 1), max(count, 1)


def grad_ratio(grad: torch.Tensor, logits: torch.Tensor, target: torch.Tensor, scale: float) -> tuple[float, float]:  # fmt: skip
    """
    Worst gradient error in units of one bf16 rounding, and the off-target gradient's scale bias.
    """
    worst, dot, norm = 0.0, 0.0, 0.0
    for rows, logp, valid, safe in log_prob_reference(logits, target):
        p = logp.exp()
        exact = p.scatter_add(1, safe[:, None], -torch.ones_like(safe[:, None], dtype=p.dtype))
        exact = exact * scale * valid[:, None]
        tol = half_ulp_bf16(exact) + GRAD_SLACK * scale * p
        err = (grad[rows].double() - exact).abs()
        zero_rows = ~valid
        if bool(zero_rows.any()):
            assert bool((grad[rows][zero_rows] == 0).all()), "ignored rows must get zero gradient"
        worst = max(worst, float((err / (tol + 1e-300)).max()))
        off_target = exact.scatter(1, safe[:, None], 0.0)
        dot += float((grad[rows].double() * off_target).sum())
        norm += float((off_target * off_target).sum())
    return worst, dot / norm - 1.0


GRAD_OUTPUT = 1.0 / 3.0


@pytest.mark.parametrize("case", params("log_prob"))
def test_cross_entropy_op_grad_output(case: dict) -> None:
    logits, target = log_prob_inputs(case)
    want, count = exact_ce(logits, target)
    leaf = logits.clone().requires_grad_(True)
    loss = cross_entropy(leaf.clone(), target, IGNORE)
    (loss * GRAD_OUTPUT).backward()
    loss_rel = abs(loss.item() - want) / abs(want)
    assert loss_rel <= LOSS_REL, f"loss {float(loss)} vs {want}: rel {loss_rel:.3g}"
    ratio, bias = grad_ratio(leaf.grad, logits, target, GRAD_OUTPUT / count)
    record(case["id"], "op_grad_output", loss_rel=loss_rel, grad_ratio=ratio, grad_bias=bias)
    assert ratio <= 1.0, f"gradient error {ratio:.3g}x one bf16 rounding (scale bias {bias:.3g})"


@pytest.mark.parametrize("chunk_size", [16, 31, 64, 128])
def test_chunked_linear_cross_entropy(chunk_size: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(1234)
    hidden = torch.randn((103, 64), device="cuda", generator=rng, dtype=torch.bfloat16) * 0.1
    weight = torch.randn((256, 64), device="cuda", generator=rng, dtype=torch.bfloat16) * 0.1
    target = torch.randint(weight.size(0), (hidden.size(0),), device="cuda", generator=rng)
    target[:16] = IGNORE
    target[20::7] = IGNORE

    x, x_ref = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    main_grad = torch.empty_like(weight, dtype=torch.float32)
    ref_grad = torch.empty_like(main_grad)
    for grad in (main_grad, ref_grad):
        grad.untyped_storage().resize_(0)
    loss = chunked_linear_cross_entropy(x, weight, target, main_grad, chunk_size)
    logits = BF16LinearFunc.apply(x_ref, weight, ref_grad, True)
    loss_ref = cross_entropy(logits, target, IGNORE) * (target != IGNORE).sum()
    (loss * GRAD_OUTPUT).backward()
    (loss_ref * GRAD_OUTPUT).backward()
    torch.testing.assert_close(loss, loss_ref)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=5e-3, atol=1e-4)
    torch.testing.assert_close(main_grad, ref_grad, rtol=5e-3, atol=1e-4)
