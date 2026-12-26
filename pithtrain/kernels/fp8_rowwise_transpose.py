import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_quant_grad", "fp8_quant_delta_grad"]


def fp8_quant_grad(x: torch.Tensor, *, packed: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rowwise 1x128 FP8 of x and of x.T from one read of x, returning (x_fp8, x_scale, xt_fp8,
    xt_scale): the grad_output operands of the dense FP8 linear's dgrad and wgrad.

    x is 2-D (M, N) bf16 (fp32 also accepted), any M and N, any strides; not modified. x_fp8 is e4m3
    (M, N) contiguous with fp32 x_scale of logical shape (M, ceil(N / 128)). xt_fp8 is e4m3 (N, M)
    contiguous with fp32 xt_scale of logical shape (N, ceil(M / 128)). Scale strides are
    unspecified: both MN-major on SM90, column-major on SM100.
    With packed=True on SM100, both scales are returned as MN-major int32 E8M0 for DeepGEMM.

    Per 128-element block (a partial block uses its valid elements):
    scale = 2^ceil(log2(max(amax, 1e-4) / 448)) (E8M0), fp8 = e4m3(x / scale) rounded to nearest
    even with saturation. Both architectures return the same bytes and scale values.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_rowwise_transpose_sm90 import fp8_quant_grad_sm90
            return fp8_quant_grad_sm90(x)
        case 10:
            from pithtrain.kernels.fp8_rowwise_transpose_sm100 import fp8_quant_grad_sm100
            return fp8_quant_grad_sm100(x, packed)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_quant_delta_grad(grad, value, gate, weight, inverse_rms, *, eps: float = 1e-6, packed: bool = False):
    """
    Quantize the BF16-rounded gradient of the DeltaNet SiLU gate.

    SM100 accepts contiguous BF16 grad, value and gate as (M, K) or (M, heads, 128), and a shared
    FP32 or BF16 weight (128,). Pass None for inverse_rms to recompute it with eps. A supplied
    contiguous FP32 inverse_rms has M * K / 128 entries in token/head order. SM90 takes aligned
    BF16 matrices with both dimensions divisible by 128, precomputed inverse RMS, and FP32 weight.
    Returns rowwise E4M3 (M, K) and (K, M) with the scale layouts of fp8_quant_grad.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_rowwise_transpose_sm90 import fp8_quant_delta_grad_sm90
            return fp8_quant_delta_grad_sm90(grad, value, gate, weight, inverse_rms)
        case 10:
            from pithtrain.kernels.fp8_rowwise_transpose_sm100 import fp8_quant_delta_grad_sm100
            assert grad.shape == value.shape == gate.shape and value.ndim in (2, 3)
            assert grad.dtype == value.dtype == gate.dtype == torch.bfloat16
            assert grad.is_contiguous() and value.is_contiguous() and gate.is_contiguous() and weight.shape == (128,) and weight.is_contiguous()
            assert (value.ndim == 2 or value.shape[-1] == 128) and value.shape[-1] % 128 == 0
            assert weight.dtype in (torch.float32, torch.bfloat16)
            assert inverse_rms is None or (inverse_rms.dtype == torch.float32 and inverse_rms.numel() == value.numel() // 128)
            return fp8_quant_delta_grad_sm100(grad.flatten(1), value.flatten(1), gate.flatten(1), weight, inverse_rms, eps, packed)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
