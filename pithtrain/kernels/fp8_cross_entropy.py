"""
Fused Hopper cross-entropy for dense FP8 training.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_cross_entropy_fwd_bwd", "fp8_cross_entropy_supported"]


def fp8_cross_entropy_supported() -> bool:
    """
    Whether the SM90 fused loss kernel is available.
    """
    return ARCH_MAJOR == 9


def fp8_cross_entropy_fwd_bwd(inp: torch.Tensor, target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the FP32 mean loss and the rounded gradient of the FP8 training recipe on SM90.
    Input is BF16 logits (N, V), target is integer (N,) with indices in [0, V) or ignore_index.
    The mean gradient is rounded to BF16, then multiplied by the active count cast to BF16.
    When logits are contiguous, the gradient overwrites them. Otherwise it uses a contiguous copy.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_cross_entropy_sm90 import fp8_cross_entropy_sm90
            return fp8_cross_entropy_sm90(inp, target, ignore_index)
        case _:
            raise NotImplementedError("Fused FP8 cross-entropy requires SM90")
