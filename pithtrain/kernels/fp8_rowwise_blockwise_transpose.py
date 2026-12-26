import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_quant_act", "fp8_quant_swiglu", "fp8_quant_delta_gate"]


def fp8_quant_act(x: torch.Tensor, *, packed: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rowwise 1x128 FP8 of x and 128x128 blockwise FP8 of x.T from one read of x, returning (x_fp8,
    x_scale, xt_fp8, xt_scale): the activation operands of the dense FP8 linear.

    x is 2-D (M, K) bf16 (fp16 / fp32 also accepted), any M and K, any strides; not modified. x_fp8
    is e4m3 (M, K) contiguous with fp32 x_scale of logical shape (M, ceil(K / 128)), strides
    unspecified (MN-major on SM90, column-major on SM100). xt_fp8 is e4m3 (K, M) contiguous with one
    scale per 128x128 tile: fp32 xt_scale (ceil(K / 128), ceil(M / 128)), row-major.
    With packed=True on SM100, both scales are MN-major int32 E8M0, with the transposed scale
    repeated over the 128 output channels of each tile. SM90 retains the FP32 layout.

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
            return fp8_quant_act_sm100(x, packed)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_quant_swiglu(gate: torch.Tensor, up: torch.Tensor, *, packed: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize BF16-rounded silu(gate) * up with the same two layouts as fp8_quant_act, without
    changing either input. Requires aligned contiguous BF16 matrices of the same shape, whole
    128-element tiles. With packed=True on SM100, both scales use the packed fp8_quant_act
    layouts.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm90 import fp8_quant_act_sm90
            return fp8_quant_act_sm90(gate, up)
        case 10:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm100 import fp8_quant_swiglu_sm100
            return fp8_quant_swiglu_sm100(gate, up, packed)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")


def fp8_quant_delta_gate(x: torch.Tensor, weight: torch.Tensor, inverse_rms: torch.Tensor | None, gate: torch.Tensor, *, eps: float = 1e-6, packed: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize the BF16-rounded result of RMS normalization, weighting and SiLU gating.

    SM100 accepts contiguous BF16 x and gate as (M, K) or (M, heads, 128), and a shared FP32
    or BF16 weight (128,). Pass None for inverse_rms to normalize in the quantizer with eps.
    A supplied contiguous FP32 inverse_rms has M * K / 128 entries in token/head order.
    SM90 takes aligned BF16 matrices with both dimensions divisible by 128, precomputed inverse
    RMS, and FP32 weight. Returns the same E4M3 tensors and scale layouts as fp8_quant_act.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm90 import fp8_quant_act_sm90
            return fp8_quant_act_sm90(x, weight, inverse_rms, gate)
        case 10:
            from pithtrain.kernels.fp8_rowwise_blockwise_transpose_sm100 import fp8_quant_delta_gate_sm100
            assert x.shape == gate.shape and x.ndim in (2, 3) and x.dtype == gate.dtype == torch.bfloat16
            assert x.is_contiguous() and gate.is_contiguous() and weight.shape == (128,) and weight.is_contiguous()
            assert (x.ndim == 2 or x.shape[-1] == 128) and x.shape[-1] % 128 == 0
            assert weight.dtype in (torch.float32, torch.bfloat16)
            assert inverse_rms is None or (inverse_rms.dtype == torch.float32 and inverse_rms.numel() == x.numel() // 128)
            return fp8_quant_delta_gate_sm100(x.flatten(1), weight, inverse_rms, gate.flatten(1), eps, packed)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
