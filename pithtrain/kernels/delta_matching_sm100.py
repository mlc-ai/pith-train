import torch

__all__ = ["delta_matching_fwd_sm100", "delta_matching_bwd_sm100"]


def delta_matching_fwd_sm100(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Run the native D256 forward and return just the operands used by the matched backward.
    """
    from delta_matching.sm100.api_hd256 import dm_fwd_hd256_from_bf16

    q, k, v = (tensor if tensor.stride(-1) == 1 else tensor.contiguous() for tensor in (q, k, v))
    out, lse, (q8, qs, k8, ks, v8, vs, _) = dm_fwd_hd256_from_bf16(q, k, v, causal=True)
    return out, q8, qs, k8, ks, v8, vs, lse


def delta_matching_bwd_sm100(dout: torch.Tensor, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize dO, compute matched delta, and run the native D256 backward.
    """
    from delta_matching.sm100.attention_bwd_hd256_sm100 import attention_bwd_hd256
    from delta_matching.sm100.pass0_hd256 import dm_delta_hd256
    from delta_matching.sm100.quant import quant_do_delta

    q8, qs, k8, ks, v8, vs, lse = state
    do8, dos, _ = quant_do_delta(dout.contiguous(), None)
    delta = dm_delta_hd256(q8, qs, k8, ks, v8, vs, do8, dos, lse, causal=True)
    return attention_bwd_hd256(q8, qs, k8, ks, v8, vs, do8, dos, lse, delta, causal=True)
