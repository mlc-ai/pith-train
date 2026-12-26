"""
Dispatch the Delta-Matching attention used by the Qwen3.5 training recipes.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["delta_matching_supported", "delta_matching_fwd", "delta_matching_fwd_fake", "delta_matching_bwd"]


def delta_matching_supported(head_dim: int, sequence: int) -> bool:
    """
    Whether the device and geometry support this causal Delta-Matching path.
    """
    if sequence <= 0:
        return False
    return (ARCH_MAJOR in (9, 10) and head_dim == 256 and sequence % 128 == 0) or (ARCH_MAJOR == 9 and head_dim == 128 and sequence % 256 == 0)


def delta_matching_fwd(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Causal attention with BF16 BSHD inputs and grouped query heads on SM90 (head dim 128 or
    256) and SM100 (head dim 256). Returns a new BF16 BSHD output and the matched backward's
    state: E4M3 Q/K/V and FP32 block scales, E4M3 K/Q transposes on SM90, then FP32 BHS logsumexp.
    The sequence length is a multiple of 256 for head dim 128 or 128 for head dim 256.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.delta_matching_fwd_sm90 import delta_matching_fwd_sm90
            out, lse, q8, qs, qt, k8, ks, kt, v8, vs = delta_matching_fwd_sm90(query, key, value, query.shape[-1] ** -0.5)
            return out, q8, qs, k8, ks, v8, vs, kt, qt, lse.view(query.shape[0], query.shape[2], query.shape[1])
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_fwd_sm100
            return delta_matching_fwd_sm100(query, key, value)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")


def delta_matching_fwd_fake(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> list[torch.Tensor]:
    """
    Create fake tensors with the shapes, dtypes and layouts of delta_matching_fwd's results.
    """
    batch, sequence, heads, dim = query.shape
    kv_heads = key.shape[2]
    lse = query.new_empty((batch, heads, sequence), dtype=torch.float32)
    output = [query.new_empty(query.shape)]
    match ARCH_MAJOR:
        case 9:
            for count, rows in ((heads, 16384 // dim), (kv_heads, 8192 // dim), (kv_heads, 8192 // dim)):
                output.append(query.new_empty((batch * count, sequence, dim), dtype=torch.float8_e4m3fn))
                output.append(query.new_empty((batch * count, sequence // rows), dtype=torch.float32))
            for count in (kv_heads, heads):
                output.append(query.new_empty((batch * count, dim, sequence), dtype=torch.float8_e4m3fn))
        case 10:
            for operand in (query, key, value):
                output.append(operand.new_empty(operand.shape, dtype=torch.float8_e4m3fn))
                output.append(operand.new_empty((batch, operand.shape[2], sequence // 32), dtype=torch.float32))
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")
    return [*output, lse]


def delta_matching_bwd(grad_out: torch.Tensor, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Matched causal backward. Consumes BF16 BSHD output gradient and the FP8 operands,
    scales, transposes and logsumexp from delta_matching_fwd. Returns BF16 BSHD dQ, dK and dV
    with grouped dK and dV reduced over the query heads in each group.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.delta_matching_bwd_sm90 import delta_matching_bwd_prepare_sm90, delta_matching_bwd_sm90
            q8, qs, k8, ks, v8, vs, kt, qt, lse = state
            sm90_state = lse.flatten(0, 1), q8, qs, qt, k8, ks, kt, v8, vs
            backward_state = delta_matching_bwd_prepare_sm90(grad_out, sm90_state)
            return delta_matching_bwd_sm90(grad_out, sm90_state, backward_state, grad_out.shape[-1] ** -0.5)
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_bwd_sm100
            return delta_matching_bwd_sm100(grad_out, state)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")
