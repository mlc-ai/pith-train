"""
Cross-entropy of the lm_head logits: the mean through the log_prob kernels, the sum in PyTorch's
fp32 arithmetic.
"""

import torch
import torch.nn.functional as F

from pithtrain.kernels import log_prob_bwd, log_prob_fwd

__all__ = ["cross_entropy"]


def fp32_cross_entropy_sum_(
    inp: torch.Tensor, target: torch.Tensor, ignore_index: int, chunk_bytes: int | None = None
) -> torch.Tensor:
    """
    Summed cross-entropy of the row-contiguous logits inp (N, V) in PyTorch's fp32 arithmetic,
    overwriting inp with its gradient rounded once to inp's dtype; returns the fp32 loss. chunk_bytes
    bounds each fp32 (rows, V) temporary by taking the rows in chunks, which changes the order of
    the loss's sum but no row's gradient; None takes all rows at once.
    """
    num_rows, num_cols = inp.shape
    chunk_rows = num_rows if chunk_bytes is None else chunk_bytes // (4 * max(num_cols, 1))
    chunk_rows = max(chunk_rows, 1)
    loss = torch.zeros((), dtype=torch.float32, device=inp.device)
    for start in range(0, num_rows, chunk_rows):
        rows = slice(start, start + chunk_rows)
        with torch.enable_grad():
            logits = inp[rows].detach().float().requires_grad_()
            chunk_loss = F.cross_entropy(
                logits, target[rows], ignore_index=ignore_index, reduction="sum"
            )
            gradient = torch.autograd.grad(chunk_loss, logits)[0]
        inp[rows].copy_(gradient)
        loss += chunk_loss.detach()
    return loss


class CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, target, ignore_index, reduction):
        ctx.reduction = reduction
        if reduction == "sum":
            # The kernels divide the gradient by the target count before rounding it, and a later
            # multiply by the count would round it again. Strict training (deterministic
            # algorithms) takes all rows at once; otherwise each fp32 temporary is at most 256 MiB.
            if inp.stride(-1) != 1 or inp.stride(-2) != inp.shape[-1]:
                inp = inp.contiguous()
            deterministic = torch.are_deterministic_algorithms_enabled()
            chunk_bytes = None if deterministic else 1 << 28
            loss = fp32_cross_entropy_sum_(inp, target, ignore_index, chunk_bytes)
            ctx.save_for_backward(inp.detach())
            return loss
        num_cols = inp.shape[1]
        if inp.stride(-1) != 1 or inp.stride(-2) != num_cols:
            inp = inp.contiguous()
        valid = target != ignore_index
        # log_prob drops a target outside [0, V); an ignore_index inside it is mapped out.
        if 0 <= ignore_index < num_cols:
            target = torch.where(valid, target, -1)
        elif target.stride(-1) != 1:
            target = target.contiguous()
        logp, entropy, row_max, log_sum = log_prob_fwd(inp, target, 1.0)
        count = valid.sum().clamp_min(1).float()
        ctx.save_for_backward(inp.detach(), target, row_max, log_sum, entropy, count)
        return (0.0 - logp.sum()) / count  # +0 (not -0) when every row is ignored

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.reduction == "sum":
            (inp,) = ctx.saved_tensors
            inp.mul_(grad_output.to(inp.dtype))
            return inp, None, None, None
        inp, target, row_max, log_sum, entropy, count = ctx.saved_tensors
        rows = inp.shape[0]
        # fp32, so the logits gradient is rounded once
        grad_logp = (-grad_output.float() / count).expand(rows)
        grad_entropy = grad_logp.new_zeros(()).expand(rows)
        log_prob_bwd(inp, target, row_max, log_sum, entropy, grad_logp, grad_entropy, 1.0)
        return inp, None, None, None


def cross_entropy(
    inp: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Cross-entropy of logits inp (N, V) against target (N,), as a float32 scalar; targets equal
    to ignore_index are left out. reduction "mean" (default) divides by the number of counted
    targets; "sum" does not, for token-weighted training that normalizes the accumulated fp32
    gradients once after the data-parallel reduction. Computes in fp32 and overwrites inp with its
    gradient, in inp's dtype. "mean" runs the log_prob kernels; "sum" runs PyTorch's fp32
    cross-entropy, all rows at once under deterministic algorithms and otherwise in row chunks of
    bounded fp32 memory.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    return CrossEntropy.apply(inp, target, ignore_index, reduction)
