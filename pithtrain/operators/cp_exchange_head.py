"""
Ulysses-style context parallelism exchanges zigzag tokens for full sequences of local heads.

    chunk (CP = 4):  0  1  2  3  4  5  6  7
    rank:            0  1  2  3  3  2  1  0
"""

import torch
from torch.distributed import ProcessGroup, all_to_all_single, get_rank, get_world_size
from torch.distributed.distributed_c10d import _resolve_process_group

from pithtrain.operators.cp_sequence import zigzag_spans, zigzag_varlen_index
from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func

__all__ = ["cp_exchange_head"]


@torch.library.custom_op("pithtrain::head_all_to_all", mutates_args=())
def _head_all_to_all(send: torch.Tensor, group_name: str) -> torch.Tensor:
    recv = torch.empty_like(send)
    all_to_all_single(recv, send, group=_resolve_process_group(group_name))
    return recv


@_head_all_to_all.register_fake
def _(send: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(send)


def _setup_context(ctx, inputs: tuple, output: torch.Tensor) -> None:
    _, ctx.group_name = inputs


def _backward(ctx, grad: torch.Tensor) -> tuple:
    return _head_all_to_all(grad.contiguous(), ctx.group_name), None


_head_all_to_all.register_autograd(_backward, setup_context=_setup_context)


def _pack_heads(x: torch.Tensor, cp_size: int) -> torch.Tensor:
    # Keep peer first for the all-to-all. Flatten each peer's head and feature axes for packing.
    return x.unflatten(2, (cp_size, -1)).permute(2, 0, 1, 3, 4).flatten(3)


def cp_exchange_head(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    cp_group: ProcessGroup,
    cu_seqlens: torch.Tensor | None = None,
    *,
    window_size: tuple[int | None, int | None] = (None, None),
    learnable_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Causal attention over the cp_group ranks. q (B, S_local, Hq, D), k (B, S_local, Hkv, D)
    and v (B, S_local, Hkv, Dv) are in zigzag order. Hq and Hkv must be divisible by cp_size.
    For packed input, B is one and cu_seqlens holds the whole sample's document boundaries,
    padded per document to a multiple of 2 * cp_size. The sink has one logit per query head.
    Returns (B, S_local, Hq, Dv) in q.dtype, in the same zigzag layout.
    """
    batch, local_seq, num_heads, qk_dim = q.shape
    cp_size = get_world_size(cp_group)
    num_kv_heads, v_dim = v.shape[-2:]
    local_heads, local_kv_heads = num_heads // cp_size, num_kv_heads // cp_size
    full_seq = local_seq * cp_size

    if cu_seqlens is None:
        # A dense sample only needs to permute its 2 * CP blocks, not individual tokens.
        blocks = [
            span.start
            for rank in range(cp_size)
            for span in zigzag_spans(rank, cp_size, 2 * cp_size)
        ]
        to_rank_order = torch.tensor(blocks, device=q.device)
        to_sequence_order = torch.tensor(
            sorted(range(len(blocks)), key=blocks.__getitem__), device=q.device
        )
    else:
        to_rank_order = torch.cat(
            [zigzag_varlen_index(rank, cp_size, cu_seqlens, full_seq) for rank in range(cp_size)]
        )
        to_sequence_order = to_rank_order.argsort()

    send = torch.cat(
        (_pack_heads(q, cp_size), _pack_heads(k, cp_size), _pack_heads(v, cp_size)), dim=-1
    )
    recv = _head_all_to_all(send, cp_group.group_name).transpose(0, 1)
    ordered = recv.reshape(batch, to_rank_order.numel(), -1, send.shape[-1])
    ordered = ordered.index_select(1, to_sequence_order).flatten(1, 2)
    q, k, v = ordered.split(
        (local_heads * qk_dim, local_kv_heads * qk_dim, local_kv_heads * v_dim), dim=-1
    )
    q, k, v = (
        q.unflatten(-1, (local_heads, qk_dim)),
        k.unflatten(-1, (local_kv_heads, qk_dim)),
        v.unflatten(-1, (local_kv_heads, v_dim)),
    )
    sink = (
        learnable_sink.narrow(0, get_rank(cp_group) * local_heads, local_heads)
        if learnable_sink is not None
        else None
    )
    kwargs = dict(softmax_scale=sm_scale, causal=True, window_size=window_size, learnable_sink=sink)
    if cu_seqlens is None:
        out = flash_attn_func(q, k, v, **kwargs)
    else:
        out = flash_attn_varlen_func(
            q.squeeze(0), k.squeeze(0), v.squeeze(0), cu_seqlens, full_seq, **kwargs
        ).unsqueeze(0)

    send = out.reshape(batch, to_rank_order.numel(), -1, local_heads, v_dim)
    send = send.index_select(1, to_rank_order).reshape(
        batch, cp_size, local_seq, local_heads, v_dim
    )
    recv = _head_all_to_all(send.transpose(0, 1).contiguous(), cp_group.group_name)
    return recv.permute(1, 2, 0, 3, 4).reshape(batch, local_seq, num_heads, v_dim)
