import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_wgrad", "fp8_dense_supported"]


def fp8_dense_supported() -> bool:
    """
    Whether the SM90 dense FP8 training kernels are available.
    """
    return ARCH_MAJOR == 9


def fp8_wgrad(grad: torch.Tensor, grad_scale: torch.Tensor, activation: torch.Tensor, activation_scale: torch.Tensor, out: torch.Tensor) -> None:
    """
    Overwrite row-major FP32 out (M, N) with the FP8 weight gradient grad @ activation.T.

    grad (M, K) and activation (N, K) are aligned row-major E4M3 matrices. grad_scale is FP32
    (M, ceil(K / 128)); activation_scale is FP32 (ceil(N / 128), ceil(K / 128)). Requires SM90.
    """
    from pithtrain.kernels.fp8_wgrad_sm90 import fp8_wgrad_sm90
    fp8_wgrad_sm90(grad, grad_scale, activation, activation_scale, out)
