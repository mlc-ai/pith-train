import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_quant_act", "fp8_quant_swiglu", "fp8_quant_delta_gate"]


def fp8_quant_act(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rowwise 1x128 FP8 of x and 128x128 blockwise FP8 of x.T from one read of x, returning (x_fp8,
    x_scale, xt_fp8, xt_scale): the activation operands of the dense FP8 linear.

    x is 2-D (M, K) bf16 (fp16 / fp32 also accepted), any M and K, any strides; not modified. x_fp8
    is e4m3 (M, K) contiguous with fp32 x_scale of logical shape (M, ceil(K / 128)), strides
    unspecified (MN-major on SM90, column-major on SM100). xt_fp8 is e4m3 (K, M) contiguous with one
    scale per 128x128 tile: fp32 xt_scale (ceil(K / 128), ceil(M / 128)), row-major.

    Per block (a partial block uses its valid elements): scale = 2^ceil(log2(max(amax, 1e-4) / 448))
    (E8M0), fp8 = e4m3(x / scale) rounded to nearest even with saturation. Both architectures return
    the same bytes and scale values.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm90 import fp8_quant_act_sm90
            return fp8_quant_act_sm90(x)
        case 10:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm100 import fp8_quant_act_sm100
            return fp8_quant_act_sm100(x)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_quant_swiglu(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize BF16-rounded silu(gate) * up with the same two layouts as fp8_quant_act, without
    changing either input. Requires aligned contiguous BF16 matrices of the same shape, whole
    128-element tiles, and SM90.
    """
    from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm90 import fp8_quant_act_sm90
    return fp8_quant_act_sm90(gate, up)


def fp8_quant_delta_gate(x: torch.Tensor, weight: torch.Tensor, inverse_rms: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize the BF16-rounded result of RMS normalization, weighting and SiLU gating.

    x and gate are aligned contiguous BF16 (M, K), with both dimensions multiples of 128.
    weight is FP32 (128,), reused for each 128-column head. inverse_rms is contiguous FP32
    (M, K / 128), one inverse RMS per row and head. Returns the same E4M3 tensors and FP32
    scales as fp8_quant_act. Requires SM90.
    """
    from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm90 import fp8_quant_act_sm90
    return fp8_quant_act_sm90(x, weight, inverse_rms, gate)
