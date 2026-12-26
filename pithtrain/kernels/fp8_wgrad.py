import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_wgrad", "fp8_dense_supported", "fp8_pack_dense_backward_scales"]


def fp8_pack_dense_backward_scales(row: torch.Tensor, transposed: torch.Tensor, compact: torch.Tensor, input_features: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    In one SM100 launch, prepare the two 1x128 gradient scales and the 128x128 activation
    transpose scale for the dense input-gradient and weight-gradient GEMMs. All three inputs
    are FP32. Returns the packed int32 DeepGEMM operands. SM90 consumes the FP32 scales as-is.
    """
    match ARCH_MAJOR:
        case 9:
            return row, transposed, compact
        case 10:
            from pithtrain.kernels.fp8_wgrad_sm100 import fp8_pack_dense_backward_scales_sm100
            return fp8_pack_dense_backward_scales_sm100(row, transposed, compact, input_features)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")


def fp8_dense_supported() -> bool:
    """
    Whether the dense FP8 training kernels are available.
    """
    return ARCH_MAJOR in (9, 10)


def fp8_wgrad(grad: torch.Tensor, grad_scale: torch.Tensor, activation: torch.Tensor, activation_scale: torch.Tensor, out: torch.Tensor, accumulate: bool = False) -> None:
    """
    Overwrite row-major FP32 out (M, N) with the FP8 weight gradient grad @ activation.T.

    grad (M, K) and activation (N, K) are aligned row-major E4M3 matrices. grad_scale is FP32
    (M, ceil(K / 128)); activation_scale is FP32 (ceil(N / 128), ceil(K / 128)).
    With accumulate=True the kernel adds the product in place instead of overwriting out.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_wgrad_sm90 import fp8_wgrad_sm90
            fp8_wgrad_sm90(grad, grad_scale, activation, activation_scale, out, accumulate)
        case 10:
            from pithtrain.kernels.fp8_wgrad_sm100 import fp8_wgrad_sm100
            fp8_wgrad_sm100(grad, grad_scale, activation, activation_scale, out, accumulate)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")
