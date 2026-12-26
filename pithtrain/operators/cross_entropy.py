"""
Mean cross-entropy of the lm_head logits through the log_prob kernels.
"""

import torch
import torch.nn.functional as F

from pithtrain.kernels import log_prob_bwd, log_prob_fwd
from pithtrain.operators.linear import wgrad_accumulate_cuda

__all__ = ["chunked_linear_cross_entropy", "cross_entropy"]


class CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, target, ignore_index):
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
        inp, target, row_max, log_sum, entropy, count = ctx.saved_tensors
        rows = inp.shape[0]
        # fp32, so the logits gradient is rounded once
        grad_logp = (-grad_output.float() / count).expand(rows)
        grad_entropy = grad_logp.new_zeros(()).expand(rows)
        log_prob_bwd(inp, target, row_max, log_sum, entropy, grad_logp, grad_entropy, 1.0)
        return inp, None, None


def cross_entropy(
    inp: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Mean cross-entropy of inp (N, V); the backward overwrites inp with its gradient.
    """
    return CrossEntropy.apply(inp, target, ignore_index)


class ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, main_grad, chunk_size):
        stats = []
        loss = hidden.new_zeros((), dtype=torch.float32)
        for x, y in zip(hidden.split(chunk_size), target.split(chunk_size), strict=True):
            logp, entropy, row_max, log_sum = log_prob_fwd(F.linear(x, weight), y, 1.0)
            loss = loss - logp.sum()
            stats.extend((row_max, log_sum, entropy))
        ctx.save_for_backward(hidden, weight, target, *stats)
        ctx.main_grad = main_grad
        ctx.chunk_size = chunk_size
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, target, *stats = ctx.saved_tensors
        dx = torch.empty_like(hidden)
        chunks = zip(
            hidden.split(ctx.chunk_size),
            target.split(ctx.chunk_size),
            dx.split(ctx.chunk_size),
            stats[::3],
            stats[1::3],
            stats[2::3],
            strict=True,
        )
        grad_logp = -grad_output.float()
        grad_entropy = grad_logp.new_zeros(())
        for x, y, grad_x, row_max, log_sum, entropy in chunks:
            logits = F.linear(x, weight)
            rows = x.size(0)
            log_prob_bwd(
                logits,
                y,
                row_max,
                log_sum,
                entropy,
                grad_logp.expand(rows),
                grad_entropy.expand(rows),
                1.0,
            )
            torch.mm(logits, weight, out=grad_x)
            wgrad_accumulate_cuda(ctx.main_grad, logits.t(), x, lazy=True)
            del logits
        return dx, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    main_grad: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """
    Sum token cross-entropy after a BF16 projection from (N, H) to (N, V). Out-of-vocabulary
    targets, including -100, contribute zero. Keep only per-token statistics and recompute each
    chunk's logits in backward, accumulating its weight gradient into the lazy FP32 main_grad.
    """
    return ChunkedLinearCrossEntropy.apply(hidden, weight, target, main_grad, chunk_size)
