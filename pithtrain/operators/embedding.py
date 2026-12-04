"""
Embedding backward that adds token rows directly into an FP32 main gradient.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _EmbeddingMainGrad(torch.autograd.Function):
    """
    Embedding autograd node that accumulates weight gradients directly into an FP32 main_grad
    buffer.
    """

    @staticmethod
    def forward(ctx, tokens, weight, main_grad):
        """
        Look up token rows in the weight table and retain the indices and accumulation target for
        backward.
        """
        ctx.save_for_backward(tokens)
        ctx.main_grad = main_grad
        return F.embedding(tokens, weight)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Add each token's output gradient to its FP32 weight-gradient row in place. Initialize a
        released buffer to zero and sum repeated token IDs.
        """
        (tokens,) = ctx.saved_tensors
        main_grad = ctx.main_grad
        storage = main_grad.untyped_storage()
        if storage.nbytes() == 0:
            storage.resize_(main_grad.numel() * main_grad.element_size())
            main_grad.zero_()
        rows = grad_output.reshape(-1, main_grad.shape[1]).float()
        indices = tokens.reshape(-1)
        if main_grad.is_cuda:
            main_grad.index_put_((indices.long(),), rows, accumulate=True)
        else:
            main_grad.index_add_(0, indices, rows)
        return None, None, None


class EmbeddingWithMainGrad(nn.Embedding):
    """
    Embedding layer that accumulates weight gradients into the FP32 main_grad supplied by the
    sharding runtime.
    """

    main_grad: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Return token embeddings, using FP32 main_grad accumulation in backward when a buffer is
        available and gradients are enabled.
        """
        if self.main_grad is None or not torch.is_grad_enabled():
            return super().forward(tokens)
        return _EmbeddingMainGrad.apply(tokens, self.weight, self.main_grad)
