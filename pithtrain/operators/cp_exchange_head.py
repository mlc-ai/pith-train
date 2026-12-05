"""
Ulysses-style context parallelism exchanges contiguous sequence shards for local head shards.

    rank (CP = 4):  0       1       2       3
    before:         S0 × H  S1 × H  S2 × H  S3 × H
    after:          S × H0  S × H1  S × H2  S × H3
"""

import torch
from torch.distributed import ProcessGroup, all_to_all_single, get_rank, get_world_size
from torch.distributed.distributed_c10d import _resolve_process_group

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
    and v (B, S_local, Hkv, Dv) hold contiguous sequence shards in rank order. Hq and Hkv
    must be divisible by cp_size. For packed input, B is one and cu_seqlens holds the whole
    sample's document boundaries. The sink has one logit per query head.
    Returns (B, S_local, Hq, Dv) in q.dtype and in the input sharding.
    """
    batch, local_seq, num_heads, qk_dim = q.shape
    cp_size = get_world_size(cp_group)
    num_kv_heads, v_dim = v.shape[-2:]
    local_heads, local_kv_heads = num_heads // cp_size, num_kv_heads // cp_size
    full_seq = local_seq * cp_size

    group_name = cp_group.group_name
    send = torch.cat(tuple(_pack_heads(x, cp_size) for x in (q, k, v)), dim=-1)
    recv = _head_all_to_all(send, group_name).transpose(0, 1).flatten(1, 2)
    widths = local_heads * qk_dim, local_kv_heads * qk_dim, local_kv_heads * v_dim
    q, k, v = recv.split(widths, dim=-1)
    q, k, v = (
        q.unflatten(-1, (local_heads, qk_dim)),
        k.unflatten(-1, (local_kv_heads, qk_dim)),
        v.unflatten(-1, (local_kv_heads, v_dim)),
    )
    sink = None
    if learnable_sink is not None:
        sink = learnable_sink.narrow(0, get_rank(cp_group) * local_heads, local_heads)
    kwargs = dict(softmax_scale=sm_scale, causal=True, window_size=window_size, learnable_sink=sink)
    if cu_seqlens is None:
        out = flash_attn_func(q, k, v, **kwargs)
    else:
        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        out = flash_attn_varlen_func(q, k, v, cu_seqlens, full_seq, **kwargs).unsqueeze(0)

    send = out.reshape(batch, cp_size, local_seq, local_heads, v_dim)
    recv = _head_all_to_all(send.transpose(0, 1).contiguous(), group_name)
    return recv.permute(1, 2, 0, 3, 4).reshape(batch, local_seq, num_heads, v_dim)
