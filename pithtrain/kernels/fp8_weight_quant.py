"""
Picker of the weight-side 128x128 blockwise FP8 quantization: the blockwise transposes of a weight
and the FP8 parameter all-gather kernels.

The blockwise transposes are also called inside torch.compile regions. SM90 runs the CuTe-DSL kernel
there behind an opaque op defined in fp8_weight_quant_sm90; SM100 runs the TIRx kernel through a
torch.library custom op with a fake implementation, so a compiled region calls it as an opaque
op. The all-gather kernels are CuTe-DSL on SM90 and TIRx on SM100. Every scale is row-major: the
E8M0 2^ceil(log2(max(amax, 1e-4) / 448)) of its 128x128 tile's amax.
"""

from typing import Any, Optional, Sequence

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_pack_transpose", "fp8_pack_gathered_transpose", "fp8_scales", "fp8_scales_multi", "fp8_shard_amax", "fp8_shard_amax_multi", "fp8_shard_cast", "fp8_quant_weight", "fp8_quant_weight_grouped"]


@torch.library.custom_op("pithtrain::fp8_quant_weight_sm100", mutates_args=())
def fp8_quant_weight_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The SM100 fp8_quant_weight as an op torch.compile does not trace into.
    """
    from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_quant_weight_sm100
    return fp8_quant_weight_sm100(x)


@fp8_quant_weight_op.register_fake
def fp8_quant_weight_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = x.shape
    num_row_tiles, num_col_tiles = (N + 127) // 128, (K + 127) // 128
    return x.new_empty((N, K), dtype=torch.float8_e4m3fn), x.new_empty((num_row_tiles, num_col_tiles), dtype=torch.float32), x.new_empty((K, N), dtype=torch.float8_e4m3fn), x.new_empty((num_col_tiles, num_row_tiles), dtype=torch.float32)


@torch.library.custom_op("pithtrain::fp8_quant_weight_grouped_sm100", mutates_args=())
def fp8_quant_weight_grouped_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The SM100 fp8_quant_weight_grouped as an op torch.compile does not trace into.
    """
    from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_quant_weight_grouped_sm100
    return fp8_quant_weight_grouped_sm100(x)


@fp8_quant_weight_grouped_op.register_fake
def fp8_quant_weight_grouped_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    G, N, K = x.shape
    num_row_tiles, num_col_tiles = (N + 127) // 128, (K + 127) // 128
    return x.new_empty((G, N, K), dtype=torch.float8_e4m3fn), x.new_empty((G, num_row_tiles, num_col_tiles), dtype=torch.float32), x.new_empty((G, K, N), dtype=torch.float8_e4m3fn), x.new_empty((G, num_col_tiles, num_row_tiles), dtype=torch.float32)


def fp8_quant_weight(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    128x128 blockwise FP8 of a weight and its transpose from one read.

    x is 2-D (N, K) bf16 (or fp32), any N, K and strides (a partial tile is quantized over its valid
    elements). w_fp8 is e4m3 (N, K), w_scale fp32 (ceil(N / 128), ceil(K / 128)); wt_fp8 is e4m3
    (K, N), exactly w_fp8.T, and wt_scale is w_scale.T. All outputs are fresh and contiguous.
    Callable inside torch.compile regions.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_quant_weight_sm90
            # detached: the op has no autograd formula, and the outputs carry no gradient
            return fp8_quant_weight_sm90(x.detach())
        case 10:
            # detached: the custom op has no autograd formula, and the outputs carry no gradient.
            # Only a torch.compile trace needs the opaque op; eager calls skip its dispatch.
            if torch.compiler.is_compiling():
                return fp8_quant_weight_op(x.detach())
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_quant_weight_sm100
            return fp8_quant_weight_sm100(x.detach())
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_quant_weight_grouped(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    fp8_quant_weight of each expert of a grouped weight x, 3-D (G, N, K) bf16 (or fp32),
    any strides. Returns w_fp8 e4m3 (G, N, K), w_scale fp32 (G, ceil(N / 128), ceil(K / 128)),
    wt_fp8 e4m3 (G, K, N) and wt_scale fp32 (G, ceil(K / 128), ceil(N / 128)), all contiguous.
    Tiles never straddle experts. Callable inside torch.compile regions.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_quant_weight_grouped_sm90
            return fp8_quant_weight_grouped_sm90(x.detach())
        case 10:
            if torch.compiler.is_compiling():
                return fp8_quant_weight_grouped_op(x.detach())
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_quant_weight_grouped_sm100
            return fp8_quant_weight_grouped_sm100(x.detach())
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_shard_amax(shard: torch.Tensor, amax: torch.Tensor, row_offset: int, group_offset: int) -> None:
    """
    In place: the 128x128-tile amax of one row shard of a (G, N, K) weight, written into the
    shared amax grid.

    shard is fp32 (g_local, local_rows, K) contiguous: rows [row_offset, row_offset + local_rows) of
    experts [group_offset, group_offset + g_local) (a 2-D weight is G = 1). amax is fp32
    (G, ceil(N / 128), ceil(K / 128)) with contiguous rows. Each tile the shard touches is
    overwritten with max(|bf16(x)|) over the shard's elements in it; other entries are left alone.
    Zero the grid first; a MAX all-reduce over the shards then gives the amax of the whole bf16
    weight. NaN inputs are out of contract.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_shard_amax_sm90
            return fp8_shard_amax_sm90(shard, amax, row_offset, group_offset)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_shard_amax_sm100
            fp8_shard_amax_sm100(shard, amax, row_offset, group_offset)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_shard_cast(shard: torch.Tensor, amax: torch.Tensor, out: torch.Tensor, row_offset: int, group_offset: int) -> None:
    """
    In place: the FP8 cast of one row shard with the scales of the reduced amax grid.

    shard, row_offset and group_offset are as in fp8_shard_amax; amax is the reduced grid (read
    only). out, e4m3 of the shard's shape and contiguous, is overwritten with e4m3(bf16(x) / scale).
    The gathered shards equal the w_fp8 of fp8_quant_weight_grouped on the bf16 weight.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_shard_cast_sm90
            return fp8_shard_cast_sm90(shard, amax, out, row_offset, group_offset)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_shard_cast_sm100
            fp8_shard_cast_sm100(shard, amax, out, row_offset, group_offset)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_scales(amax: torch.Tensor, scale: torch.Tensor, scale_t: torch.Tensor) -> None:
    """
    In place: scale fp32 (G, R, C) and scale_t fp32 (G, C, R), both contiguous, overwritten with the
    E8M0 scales of the contiguous fp32 (G, R, C) amax grid (scale_t[g] = scale[g].T).
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_scales_sm90
            return fp8_scales_sm90(amax, scale, scale_t)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_scales_sm100
            fp8_scales_sm100(amax, scale, scale_t)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_pack_transpose(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    In place: x, a one-byte-element (G, N, K) contiguous tensor, and its per-expert transpose
    (G, K, N), written back to back into out, a contiguous one-byte-element buffer of at least
    2 * x.numel() elements.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_pack_transpose_sm90
            return fp8_pack_transpose_sm90(x, out)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_pack_transpose_sm100
            fp8_pack_transpose_sm100(x, out)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_pack_gathered_transpose(shards: torch.Tensor, out: torch.Tensor, *, rows: Optional[int] = None, scales: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None) -> None:
    """
    Concatenate rank-major byte shards (ranks, shard_rows, K) with unit column stride. Write the
    first N rows and their transpose back to back into the contiguous output buffer of at least
    2*N*K bytes. N defaults to ranks * shard_rows. With (scale, scale_out, scale_t), copy the FP32
    128x128 block scale grid to contiguous scale_out and scale_t. SM100 also accepts packed int32
    MN-major outputs allocated by fp8_packed_scale_like and writes the expanded E8M0 bytes.
    """
    ranks, shard_rows, K = shards.shape
    N = ranks * shard_rows if rows is None else rows
    if not 0 <= N <= ranks * shard_rows:
        raise ValueError("rows must be between zero and the total number of gathered rows")
    if shards.stride(2) != 1 or shards.element_size() != 1:
        raise ValueError("shards must have one-byte elements and unit column stride")
    if out.device != shards.device or not out.is_contiguous() or out.element_size() != 1 or out.numel() < 2 * N * K:
        raise ValueError("out must be a contiguous byte tensor on the same device with room for both layouts")
    data = shards if shards.dtype == torch.uint8 else shards.view(torch.uint8)
    packed = out if out.dtype == torch.uint8 and out.ndim == 1 else out.view(torch.uint8).view(-1)
    packed_scales = False
    if scales is not None:
        scale, scale_out, scale_t = scales
        shape = ((N + 127) // 128, (K + 127) // 128)
        if scale.dtype != torch.float32 or scale.shape != shape or any(t.device != shards.device for t in scales):
            raise ValueError("the source must be a FP32 128x128 scale grid on the same device as its outputs")
        packed_scales = ARCH_MAJOR == 10 and scale_out.dtype == scale_t.dtype == torch.int32
        if packed_scales:
            if scale_out.shape != (N, (shape[1] + 3) // 4) or scale_t.shape != (K, (shape[0] + 3) // 4):
                raise ValueError("packed scale shapes must match the SM100 GEMM operands")
        elif scale_out.dtype != torch.float32 or scale_t.dtype != torch.float32 or scale_out.shape != shape or scale_t.shape != shape[::-1] or not scale_out.is_contiguous() or not scale_t.is_contiguous():
            raise ValueError("FP32 scale outputs must be contiguous grids matching the 128x128 tiles")
    scales_copied = False
    if N * K:
        match ARCH_MAJOR:
            case 9:
                if N == ranks * shard_rows and shard_rows % 128 == 0 and K % 16 == 0 and data.stride(1) == K and (data.data_ptr() | data.stride(0)) % 4 == 0 and packed.data_ptr() % 16 == 0:
                    from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_pack_gathered_transpose_sm90
                    fp8_pack_gathered_transpose_sm90(data, packed)
                else:
                    weight = packed[:N * K].view(N, K)
                    weight.copy_(data.reshape(-1, K)[:N])
                    packed[N * K:2 * N * K].view(K, N).copy_(weight.T)
            case 10:
                from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_pack_gathered_transpose_sm100
                scales_copied = fp8_pack_gathered_transpose_sm100(data, packed, N, scales, packed_scales)
            case _:
                raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
    if scales is not None and not scales_copied:
        if packed_scales:
            from pithtrain.kernels.fp8_gemm import fp8_pack_dense_weight_scale
            scale_out.copy_(fp8_pack_dense_weight_scale(scale, N, K))
            scale_t.copy_(fp8_pack_dense_weight_scale(scale.T.contiguous(), K, N))
        else:
            scale_out.copy_(scale)
            scale_t.copy_(scale.T)


def fp8_shard_amax_multi(shards: Sequence[torch.Tensor], amaxes: Sequence[torch.Tensor], row_offsets: Sequence[int], group_offsets: Sequence[int]) -> Optional[Any]:
    """
    A callable that runs fp8_shard_amax for every (shard, amax, row_offset, group_offset) of the
    lists in one launch.

    It records the tensors' addresses, so it stays valid only while none of them is reallocated.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_shard_amax_multi_sm90
            return fp8_shard_amax_multi_sm90(shards, amaxes, row_offsets, group_offsets)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_shard_amax_multi_sm100
            return fp8_shard_amax_multi_sm100(shards, amaxes, row_offsets, group_offsets)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_scales_multi(amaxes: Sequence[torch.Tensor], scales: Sequence[torch.Tensor], scales_t: Sequence[torch.Tensor]) -> Optional[Any]:
    """
    A callable that runs fp8_scales for every (amax, scale, scale_t) of the lists in one launch.
    Same address caveat as fp8_shard_amax_multi.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_weight_quant_sm90 import fp8_scales_multi_sm90
            return fp8_scales_multi_sm90(amaxes, scales, scales_t)
        case 10:
            from pithtrain.kernels.fp8_weight_quant_sm100 import fp8_scales_multi_sm100
            return fp8_scales_multi_sm100(amaxes, scales, scales_t)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
