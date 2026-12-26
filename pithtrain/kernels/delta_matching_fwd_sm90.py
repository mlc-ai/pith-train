"""
Causal E4M3 QK and PV with online FP32 softmax and row-wise probability group scales.
"""

import operator

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.utils import LayoutEnum, SmemAllocator
from cutlass.utils.hopper_helpers import get_smem_layout_atom
from quack.layout_utils import reshape_acc_to_mn
from quack.reduce import warp_reduce

from pithtrain.kernels.arch import SM_COUNT
from pithtrain.kernels.cute_ptx_sm90 import asm, to_ir
from pithtrain.kernels.delta_matching_sm90 import BLOCK_QUERY, LOG2_E, allocate_staged_operand, copy_tma_operand, issue_multiply_tile, launch_delta_matching_kernel, make_mma, make_operand_tma, multiply_tile, quantize_centered_kv, quantize_delta_matching

__all__ = ["delta_matching_fwd_sm90"]


@cute.jit
def read_tile_scales(s_key_scale, s_value_scale, stage, query_scale, GROUPS: cutlass.Constexpr):
    key_scales, value_scales = cute.make_rmem_tensor(GROUPS, Float32), cute.make_rmem_tensor(GROUPS, Float32)
    for group in cutlass.range_constexpr(GROUPS):
        key_scales[group] = (query_scale * s_key_scale[group, stage]) * LOG2_E
        value_scales[group] = s_value_scale[group, stage]
    return key_scales, value_scales


@cute.jit
def scale_causal_scores(scores, coords, key_scales, query_start, key_start, IS_DIAGONAL: cutlass.Constexpr, GROUP_KEYS: cutlass.Constexpr):
    rows, positions = reshape_acc_to_mn(scores), reshape_acc_to_mn(coords)
    COLS_PER_GROUP = GROUP_KEYS // 4
    for group_idx in cutlass.range_constexpr(cute.size(key_scales)):
        for row_idx in cutlass.range_constexpr(cute.size(rows, mode=[0])):
            for col_idx in cutlass.range_constexpr(COLS_PER_GROUP):
                elem_col = group_idx * COLS_PER_GROUP + col_idx
                value = rows[row_idx, elem_col] * key_scales[group_idx]
                if cutlass.const_expr(IS_DIAGONAL):
                    query_row, key_col = positions[row_idx, elem_col]
                    if key_start + key_col > query_start + query_row:
                        value = Float32(float("-inf"))
                rows[row_idx, elem_col] = value


@cute.jit
def pack_probability_operand(rows, basis, fragment, group_idx: cutlass.Constexpr, GROUP_KEYS: cutlass.Constexpr, tidx):
    # WGMMA C assigns two consecutive keys per lane, while register A uses four.
    # Each four-lane group exchanges two packed words per 16-key half.
    quad_lane = tidx % 4
    choose_first = quad_lane == 0 or quad_lane == 3
    lane_first = (quad_lane // 2) ^ (3 * (quad_lane % 2))
    selector_low = 0x5410 if choose_first else 0x1054
    selector_high = 0x7632 if choose_first else 0x3276
    quad_mask = (28 << 8) | 31
    words = cute.recast_tensor(fragment, Int32)
    for half_idx in cutlass.range_constexpr(GROUP_KEYS // 16):
        values = cute.make_rmem_tensor(8, Float32)
        for elem_idx in cutlass.range_constexpr(8):
            if cutlass.const_expr(GROUP_KEYS == 32):
                row_idx = elem_idx // 4
                col_idx = (GROUP_KEYS // 4) * group_idx + half_idx * 4 + elem_idx % 4
            else:
                row_idx = (elem_idx // 2) % 2
                col_idx = (GROUP_KEYS // 4) * group_idx + half_idx * 4 + (elem_idx // 4) * 2 + elem_idx % 2
            values[elem_idx] = 448.0 * cute.math.exp2(rows[row_idx, col_idx] - basis[row_idx], fastmath=True)
        codes = cute.make_rmem_tensor(8, Float8E4M3FN)
        codes.store(values.load().to(Float8E4M3FN))
        packed = cute.recast_tensor(codes, Int32)
        if cutlass.const_expr(GROUP_KEYS == 32):
            # The value-twin producer already arranges these keys in register-A order.
            words[2 * half_idx] = packed[0]
            words[2 * half_idx + 1] = packed[1]
        else:
            low = packed[0] if choose_first else packed[1]
            high = packed[1] if choose_first else packed[0]
            low = cute.arch.shuffle_sync(low, offset=lane_first, mask_and_clamp=quad_mask)
            high = cute.arch.shuffle_sync(high, offset=lane_first ^ 1, mask_and_clamp=quad_mask)
            words[2 * half_idx] = Int32(cute.arch.prmt(low, high, selector_low))
            words[2 * half_idx + 1] = Int32(cute.arch.prmt(low, high, selector_high))


@cute.jit
def encode_probability_group(scores, fragment, row_max, maxima, weight, value_scale, group_idx: cutlass.Constexpr, GROUP_KEYS: cutlass.Constexpr, tidx):
    rows = reshape_acc_to_mn(scores)  # (query rows, key columns)
    basis = cute.make_rmem_tensor(2, Float32)
    for row_idx in cutlass.range_constexpr(cute.size(rows, mode=[0])):
        basis[row_idx] = cute.arch.fmax(maxima[row_idx, group_idx], row_max[row_idx] - 12.0)
        weight[row_idx] = cute.math.exp2(basis[row_idx] - row_max[row_idx], fastmath=True) * (value_scale / 448.0)
    pack_probability_operand(rows, basis, fragment, group_idx, GROUP_KEYS, tidx)


@cute.jit
def prepare_value_scales(maxima, value_scales, row_max, final_weights, ratios, tidx, GROUPS: cutlass.Constexpr):
    # A quad computes four group scales for each query row in parallel.
    lane = tidx % 4
    quad_mask = (28 << 8) | 31
    for row in cutlass.range_constexpr(2):
        group_max, value_scale = maxima[row, 0], value_scales[0]
        for group in cutlass.range_constexpr(1, GROUPS):
            group_max = maxima[row, group] if lane == group else group_max
            value_scale = value_scales[group] if lane == group else value_scale
        basis = cute.arch.fmax(group_max, row_max[row] - 12.0)
        weight = cute.math.exp2(basis - row_max[row], fastmath=True) * (value_scale / 448.0)
        previous = cute.arch.shuffle_sync(weight, offset=(lane + 3) % 4, mask_and_clamp=quad_mask)
        ratio = previous * cute.arch.rcp_approx(weight)
        bounded = cute.arch.fmin(cute.arch.fmax(ratio, 1e-30), 1e30)
        final_weights[row] = weight
        ratios[row] = bounded


@dsl_user_op
def apply_key_scale(value, scale, *, loc=None, ip=None):
    operands = [to_ir(item, Float32, loc, ip) for item in (value, scale)]
    return Float32(asm(T.f32(), operands, "mul.rn.f32 $0, $1, $2;", "=f,f,f"))


@cute.jit
def dense_group_max(rows, row: cutlass.Constexpr, begin: cutlass.Constexpr):
    left = cute.arch.fmax(cute.arch.fmax(rows[row, begin], rows[row, begin + 1]), cute.arch.fmax(rows[row, begin + 2], rows[row, begin + 3]))
    right = cute.arch.fmax(cute.arch.fmax(rows[row, begin + 4], rows[row, begin + 5]), cute.arch.fmax(rows[row, begin + 6], rows[row, begin + 7]))
    return cute.arch.fmax(left, right)


@cute.jit
def update_probability_tile(scores, weights, ratios, operands, key_scales, value_scales, row_max, row_sum, rescale, tidx, GROUP_KEYS: cutlass.Constexpr, GROUPS: cutlass.Constexpr, GROUP_QUERY_HEADS: cutlass.Constexpr, DELAY_SCALE: cutlass.Constexpr):
    rows = reshape_acc_to_mn(scores)
    GROUP_COLUMNS = GROUP_KEYS // 4
    maxima, tile_sums = cute.make_rmem_tensor((2, GROUPS), Float32), cute.make_rmem_tensor(2, Float32)
    tile_sums.fill(0.0)
    for row in cutlass.range_constexpr(2):
        tile_max = Float32(float("-inf"))
        for group in cutlass.range_constexpr(GROUPS):
            if cutlass.const_expr(GROUP_QUERY_HEADS):
                group_max = dense_group_max(rows, row, group * GROUP_COLUMNS)
            else:
                group_max = Float32(float("-inf"))
                for col in cutlass.range_constexpr(GROUP_COLUMNS):
                    group_max = cute.arch.fmax(group_max, rows[row, group * GROUP_COLUMNS + col])
            maximum = warp_reduce(group_max, cute.arch.fmax, threads_in_group=4)
            if cutlass.const_expr(DELAY_SCALE):
                maximum = apply_key_scale(maximum, key_scales[group])
            maxima[row, group] = maximum
            tile_max = cute.arch.fmax(tile_max, maximum)
        next_max = cute.arch.fmax(row_max[row], tile_max)
        rescale[row] = cute.math.exp2(row_max[row] - next_max, fastmath=True)
        row_max[row] = next_max

    if cutlass.const_expr(GROUP_QUERY_HEADS):
        prepare_value_scales(maxima, value_scales, row_max, weights[None, GROUPS - 1], ratios, tidx, GROUPS)
    for group in cutlass.range_constexpr(GROUPS):
        basis = cute.make_rmem_tensor(2, Float32)
        for row in cutlass.range_constexpr(2):
            for col in cutlass.range_constexpr(GROUP_COLUMNS):
                index = group * GROUP_COLUMNS + col
                value = rows[row, index]
                if cutlass.const_expr(DELAY_SCALE):
                    value = apply_key_scale(value, key_scales[group])
                    rows[row, index] = value
                tile_sums[row] += cute.math.exp2(value - row_max[row], fastmath=True)
            if cutlass.const_expr(GROUP_QUERY_HEADS):
                basis[row] = cute.arch.fmax(maxima[row, group], row_max[row] - 12.0)
        fragment = operands[None, None, None, group]
        if cutlass.const_expr(GROUP_QUERY_HEADS):
            pack_probability_operand(rows, basis, fragment, group, GROUP_KEYS, tidx)
        else:
            encode_probability_group(scores, fragment, row_max, maxima, weights[None, group], value_scales[group], group, GROUP_KEYS, tidx)
    for row in cutlass.range_constexpr(2):
        tile_sum = warp_reduce(tile_sums[row], operator.add, threads_in_group=4)
        row_sum[row] = row_sum[row] * rescale[row] + tile_sum


@cute.jit
def value_basis_ratios(weights, GROUPS: cutlass.Constexpr):
    ratios = cute.make_rmem_tensor((2, GROUPS - 1), Float32)
    for group_idx in cutlass.range_constexpr(1, GROUPS):
        for row_idx in cutlass.range_constexpr(2):
            ratio = weights[row_idx, group_idx - 1] * cute.arch.rcp_approx(weights[row_idx, group_idx])
            ratios[row_idx, group_idx - 1] = cute.arch.fmin(cute.arch.fmax(ratio, 1e-30), 1e30)
    return ratios


@cute.jit
def rebase_value_accumulator(accumulator, ratio):
    rows = reshape_acc_to_mn(accumulator)
    for row_idx in cutlass.range_constexpr(cute.size(rows, mode=[0])):
        rows[row_idx, None].store(rows[row_idx, None].load() * ratio[row_idx])


@dsl_user_op
def promote_output_f32(previous, partial, rescale, weight, FUSE_PREVIOUS, *, loc=None, ip=None):
    if FUSE_PREVIOUS:
        instructions = "{ .reg .f32 promoted; mul.rn.f32 promoted, $2, $4; fma.rn.f32 $0, $1, $3, promoted; }"
    else:
        instructions = "{ .reg .f32 scaled; mul.rn.f32 scaled, $1, $3; fma.rn.f32 $0, $2, $4, scaled; }"
    operands = [to_ir(value, Float32, loc, ip) for value in (previous, partial, rescale, weight)]
    return Float32(asm(T.f32(), operands, instructions, "=f,f,f,f,f"))


@cute.jit
def promote_output_row(output, partial, rescale, weight, FUSE_PREVIOUS: cutlass.Constexpr):
    for col_idx in cutlass.range_constexpr(cute.size(output)):
        output[col_idx] = promote_output_f32(output[col_idx], partial[col_idx], rescale, weight, FUSE_PREVIOUS)


@cute.jit
def promote_cached_output_row(output, partial, rescale, weight, FUSE_PREVIOUS: cutlass.Constexpr):
    for pair_idx in cutlass.range_constexpr(cute.size(output) // 2):
        destination = cute.local_tile(output, (2,), (pair_idx,))
        previous = destination.load()
        updated = cute.make_rmem_tensor(2, Float32)
        for elem_idx in cutlass.range_constexpr(2):
            updated[elem_idx] = promote_output_f32(previous[elem_idx], partial[pair_idx * 2 + elem_idx], rescale, weight, FUSE_PREVIOUS,)
        destination.store(updated.load())


@cute.jit
def output_slab(acc_output, cached_output, slab: cutlass.Constexpr, SLABS: cutlass.Constexpr):
    if cutlass.const_expr(SLABS == 2 and slab == SLABS - 1):
        return cached_output
    else:
        return acc_output[None, None, None, slab]


@cute.jit
def accumulate_value_tile(acc_output, cached_output, mma, mma_thread, s_values, weights, ratios, operands,
                          rescale, stage_idx, GROUP_KEYS: cutlass.Constexpr, GROUPS: cutlass.Constexpr,
                          VALUE_COLUMNS: cutlass.Constexpr, SLABS: cutlass.Constexpr, GROUP_QUERY_HEADS: cutlass.Constexpr):
    if cutlass.const_expr(GROUP_QUERY_HEADS):
        quad_mask = (28 << 8) | 31
        lane_weights = weights[None, GROUPS - 1]
        current_ratio, last_weights = cute.make_rmem_tensor(2, Float32), cute.make_rmem_tensor(2, Float32)
    else:
        tile_ratios = value_basis_ratios(weights, GROUPS)
        last_weights = weights[None, GROUPS - 1]
    for slab in cutlass.range_constexpr(SLABS):
        acc_tile = cute.make_rmem_tensor(mma_thread.partition_shape_C((BLOCK_QUERY, VALUE_COLUMNS)), Float32)
        for group in cutlass.range_constexpr(GROUPS):
            if cutlass.const_expr(group > 0):
                if cutlass.const_expr(GROUP_QUERY_HEADS):
                    rebase_value_accumulator(acc_tile, current_ratio)
                else:
                    rebase_value_accumulator(acc_tile, tile_ratios[None, group - 1])
            if cutlass.const_expr(GROUP_QUERY_HEADS):
                source = s_values[None, None, stage_idx]
                value_tile = cute.local_tile(source, (VALUE_COLUMNS, GROUP_KEYS), (slab, group))
            else:
                source = s_values[None, None, stage_idx * GROUPS + group]
                value_tile = cute.local_tile(source, (VALUE_COLUMNS, GROUP_KEYS), (slab, 0))
            probability = operands[None, None, None, group]
            if cutlass.const_expr(GROUP_QUERY_HEADS):
                issue_multiply_tile(mma, mma_thread, acc_tile, probability, value_tile, group > 0)
                if cutlass.const_expr(group < GROUPS - 1):
                    # Read the next FP32 ratio while the current PV group executes.
                    for row in cutlass.range_constexpr(2):
                        current_ratio[row] = cute.arch.shuffle_sync(ratios[row], offset=group + 1, mask_and_clamp=quad_mask)
                elif cutlass.const_expr(slab == 0):
                    for row in cutlass.range_constexpr(2):
                        last_weights[row] = cute.arch.shuffle_sync(lane_weights[row], offset=GROUPS - 1, mask_and_clamp=quad_mask)
                warpgroup.wait_group(0)
            else:
                multiply_tile(mma, mma_thread, acc_tile, probability, value_tile, group > 0)
        output, partial = reshape_acc_to_mn(output_slab(acc_output, cached_output, slab, SLABS)), reshape_acc_to_mn(acc_tile)
        for row in cutlass.range_constexpr(2):
            if cutlass.const_expr(SLABS == 2):
                fuse_previous = slab != 0 or row != 1
                if cutlass.const_expr(slab == 1):
                    promote_cached_output_row(output[row, None], partial[row, None], rescale[row], last_weights[row], fuse_previous)
                else:
                    promote_output_row(output[row, None], partial[row, None], rescale[row], last_weights[row], fuse_previous)
            else:
                promoted = partial[row, None].load() * last_weights[row]
                output[row, None].store(output[row, None].load() * rescale[row] + promoted)


@cute.jit
def store_attention(mOut, mLse, acc_output, cached_output, row_sum, row_max, mma_thread, query_block_idx, head_idx, tidx, VALUE_COLUMNS: cutlass.Constexpr, SLABS: cutlass.Constexpr):
    H = cute.size(mOut, mode=[2])
    target = mOut[head_idx // H, None, head_idx % H, None]
    positions = reshape_acc_to_mn(mma_thread.partition_C(cute.make_identity_tensor((BLOCK_QUERY, VALUE_COLUMNS))))
    if tidx % 4 == 0:
        for row_idx in cutlass.range_constexpr(cute.size(row_sum)):
            token_idx = query_block_idx * BLOCK_QUERY + positions[row_idx, 0][0]
            mLse[head_idx, token_idx] = (row_max[row_idx] + cute.math.log2(row_sum[row_idx], fastmath=True)) * (1.0 / LOG2_E)
    for slab in cutlass.range_constexpr(SLABS):
        out_tile = cute.local_tile(target, (BLOCK_QUERY, VALUE_COLUMNS), (query_block_idx, slab))
        output, accum = reshape_acc_to_mn(mma_thread.partition_C(out_tile)), reshape_acc_to_mn(output_slab(acc_output, cached_output, slab, SLABS))
        for row_idx in cutlass.range_constexpr(cute.size(row_sum)):
            rcp = cute.arch.rcp_approx(row_sum[row_idx])
            output[row_idx, None].store((accum[row_idx, None].load() * rcp).to(BFloat16))


@cute.jit
def attention_output_layout(DIM: cutlass.Constexpr):
    kind = get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, DIM)
    atom = warpgroup.make_smem_layout_atom(kind, BFloat16)
    return cute.tile_to_shape(atom, (BLOCK_QUERY, DIM), (0, 1))


@cute.jit
def make_attention_output_tma(mOut):
    B, N, H, head_dim = mOut.shape
    layout = cute.make_layout((N, head_dim, H, B), stride=(H * head_dim, 1, head_dim, N * H * head_dim))
    target = cute.make_tensor(mOut.iterator, layout)
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), target, attention_output_layout(head_dim), (BLOCK_QUERY, head_dim),)


@dsl_user_op
def synchronize_output_group(barrier_id, *, loc=None, ip=None):
    operand = to_ir(barrier_id, Int32, loc, ip)
    asm(None, [operand], "barrier.cta.sync $0, 128;", "r,~{memory}", side_effects=True)


@cute.jit
def store_attention_tma(output_copy, mLse, cache_base, acc_output, cached_output, row_sum, row_max, mma_thread, query_block, head_idx, num_heads, tidx, sync_id, VALUE_COLUMNS: cutlass.Constexpr, SLABS: cutlass.Constexpr):
    positions = reshape_acc_to_mn(mma_thread.partition_C(cute.make_identity_tensor((BLOCK_QUERY, VALUE_COLUMNS))))
    if tidx % 4 == 0:
        for row in cutlass.range_constexpr(cute.size(row_sum)):
            token = query_block * BLOCK_QUERY + positions[row, 0][0]
            mLse[head_idx, token] = (row_max[row] + cute.math.log2(row_sum[row], fastmath=True)) * (1.0 / LOG2_E)

    # Normalize the old upper FP32 slab before recycling its storage for TMA.
    upper, reciprocals = cute.make_rmem_tensor(mma_thread.partition_shape_C((BLOCK_QUERY, VALUE_COLUMNS)), BFloat16), cute.make_rmem_tensor(2, Float32)
    cached_rows, upper_rows = reshape_acc_to_mn(cached_output), reshape_acc_to_mn(upper)
    for row in cutlass.range_constexpr(2):
        reciprocals[row] = cute.arch.rcp_approx(row_sum[row])
        upper_rows[row, None].store((cached_rows[row, None].load() * reciprocals[row]).to(BFloat16))
    synchronize_output_group(sync_id)
    dim = VALUE_COLUMNS * SLABS
    layout = attention_output_layout(dim)
    shared_ptr = cute.recast_ptr(cache_base, layout.inner, BFloat16)
    shared = cute.make_tensor(shared_ptr, layout.outer)
    for slab in cutlass.range_constexpr(SLABS):
        out_tile = cute.local_tile(shared, (BLOCK_QUERY, VALUE_COLUMNS), (0, slab))
        output = mma_thread.partition_C(out_tile)
        if cutlass.const_expr(slab == 1):
            output.store(upper.load())
        else:
            out_rows, accum = reshape_acc_to_mn(output), reshape_acc_to_mn(acc_output[None, None, None, 0])
            for row in cutlass.range_constexpr(2):
                out_rows[row, None].store((accum[row, None].load() * reciprocals[row]).to(BFloat16))

    cute.arch.fence_proxy("async.shared", space="cta")
    synchronize_output_group(sync_id)
    if tidx < 32:
        atom, output_tensor = output_copy
        out = output_tensor[None, None, head_idx % num_heads, head_idx // num_heads]
        tile = cute.local_tile(out, (BLOCK_QUERY, dim), (query_block, 0))
        shared_source, destination = cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(shared, 0, 2), cute.group_modes(tile, 0, 2),)
        cute.copy(atom, shared_source, destination)
        cute.arch.cp_async_bulk_commit_group()


class CausalAttention:
    """
    Persistent causal work with a PV-first consumer schedule.
    """
    def __init__(self, head_dim, group_query_heads):
        self.head_dim = head_dim
        self.group_keys, self.tile_keys = 8192 // head_dim, 32768 // head_dim
        self.groups = self.tile_keys // self.group_keys
        self.value_columns = min(head_dim, 128)
        self.group_query_heads = group_query_heads
        self.stages = 1 if group_query_heads else 2
        self.consumer_groups = 3 if group_query_heads else 2
        self.load_group, self.compute_group_start = 0, 1
        self.consumer_registers = 160 if group_query_heads else 240
        self.load_registers = 24
        self.heads_per_task = self.consumer_groups if group_query_heads else 1
        self.query_blocks_per_task = 1 if group_query_heads else self.consumer_groups
        self.head_step = 1 if group_query_heads else 0
        self.query_block_step = 0 if group_query_heads else 1

    @cute.jit
    def __call__(self, mQuery, mQueryScale, mKey, mKeyScale, mValueT, mValueScale, mOut, mLse, mTicket, stream):
        H, N, head_dim = mQuery.shape
        query_copy, key_copy = make_operand_tma(mQuery, BLOCK_QUERY, head_dim), make_operand_tma(mKey, self.tile_keys, head_dim)
        value_keys = self.tile_keys if self.group_query_heads else self.group_keys
        value_copy = make_operand_tma(mValueT, head_dim, value_keys)
        inputs = (mQueryScale, mKeyScale, mValueScale, mOut, mLse)
        query_groups = N // (BLOCK_QUERY * self.query_blocks_per_task)
        ctas = min(SM_COUNT, query_groups * (H // self.heads_per_task))
        output_copy = make_attention_output_tma(mOut) if cutlass.const_expr(self.group_query_heads) else None
        self.kernel(inputs, (query_copy, key_copy, value_copy), output_copy, mTicket, query_groups, ctas).launch(grid=(ctas, 1, 1), block=((1 + self.consumer_groups) * 128, 1, 1), stream=stream,)

    @cute.kernel
    def kernel(self, inputs, copies, output_copy, mTicket, QUERY_GROUPS: cutlass.Constexpr, CTAS: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group = warp // 4
        query_heads, key_heads = cute.size(inputs[0], mode=[0]), cute.size(inputs[1], mode=[0])
        allocator = SmemAllocator()
        s_query = allocate_staged_operand(allocator, BLOCK_QUERY, self.head_dim, self.consumer_groups)
        s_keys = allocate_staged_operand(allocator, self.tile_keys, self.head_dim, self.stages)
        value_keys = self.tile_keys if self.group_query_heads else self.group_keys
        value_stages = self.stages if self.group_query_heads else self.stages * self.groups
        s_values = allocate_staged_operand(allocator, self.head_dim, value_keys, value_stages)
        s_output_cache = None
        if cutlass.const_expr(self.head_dim == 256):
            # Each lane accesses pairs of adjacent FP32 values.
            cache_layout = cute.make_layout((128, (2, 32), self.consumer_groups), stride=(2, (1, 256), 8192))
            s_output_cache = allocator.allocate_tensor(Float32, cache_layout, 128)
        scales_layout = cute.make_layout((self.groups, self.stages), stride=(1, self.groups))
        s_key_scale, s_value_scale = allocator.allocate_tensor(Float32, scales_layout, 16), allocator.allocate_tensor(Float32, scales_layout, 16)
        buffers = (s_query, s_keys, s_values, s_key_scale, s_value_scale)
        work_slot = allocator.allocate_tensor(Int32, cute.make_layout(1), 4)
        barriers = self.initialize_barriers(allocator, tidx)

        task_count = QUERY_GROUPS * (query_heads // self.heads_per_task)
        if warp_group == self.load_group:
            cute.arch.setmaxregister_decrease(self.load_registers)
            if tidx == 0:
                self.produce_work(inputs[1], inputs[2], copies, buffers, barriers, work_slot, mTicket, bx, task_count, query_heads, key_heads, QUERY_GROUPS, CTAS)
        else:
            cute.arch.setmaxregister_increase(self.consumer_registers)
            consumer_group = warp_group - self.compute_group_start
            self.consume_work(inputs, output_copy, buffers, s_output_cache, barriers, work_slot, task_count, query_heads, key_heads, consumer_group, tidx, QUERY_GROUPS)

    @cute.jit
    def produce_work(self, mKeyScale, mValueScale, copies, buffers, barriers, work_slot, mTicket, bx, task_count, query_heads, key_heads, QUERY_GROUPS: cutlass.Constexpr, CTAS: cutlass.Constexpr):
        task_idx, tile_base, wave = bx, Int32(0), Int32(0)
        while task_idx < task_count:
            head_idx, query_block, last_tile, key_head = self.work_item(task_idx, query_heads, key_heads, QUERY_GROUPS)
            work_slot[0] = task_idx
            self.load_loop(copies, buffers, barriers, mKeyScale, mValueScale, query_block, head_idx, key_head, last_tile, tile_base)
            task_idx = CTAS + cute.arch.atomic_add(mTicket.iterator, Int32(1), sem="relaxed", scope="gpu")
            tile_base += last_tile + 1
            cute.arch.mbarrier_wait(barriers[5], wave % 2)
            wave += 1
        # The sentinel releases the consumers from their next query wait.
        work_slot[0] = task_count
        cute.arch.mbarrier_arrive(barriers[0])

    @cute.jit
    def consume_work(self, inputs, output_copy, buffers, s_output_cache, barriers, work_slot, task_count, query_heads, key_heads, consumer_group, tidx, QUERY_GROUPS: cutlass.Constexpr):
        tile_base, wave = Int32(0), Int32(0)
        task_idx = self.read_work(work_slot, barriers[0], 0)
        while task_idx < task_count:
            head_idx, query_block, last_tile, key_head = self.work_item(task_idx, query_heads, key_heads, QUERY_GROUPS)
            self.compute_loop(inputs, output_copy, buffers, s_output_cache, barriers, query_block + consumer_group * self.query_block_step, head_idx + consumer_group * self.head_step, key_head, last_tile, consumer_group, tidx % 128, tile_base)
            tile_base += last_tile + 1
            wave += 1
            task_idx = self.read_work(work_slot, barriers[0], wave % 2)
        if cutlass.const_expr(self.group_query_heads):
            if tidx % 128 < 32:
                cute.arch.cp_async_bulk_wait_group(0)

    @cute.jit
    def read_work(self, work_slot, ready, phase):
        cute.arch.mbarrier_wait(ready, phase)
        return work_slot[0]

    @cute.jit
    def work_item(self, task_idx, query_heads, key_heads, QUERY_GROUPS: cutlass.Constexpr):
        head_groups = query_heads // self.heads_per_task
        head_idx = (task_idx % head_groups) * self.heads_per_task
        query_block = (QUERY_GROUPS - 1 - task_idx // head_groups) * self.query_blocks_per_task
        last_tile = query_block * BLOCK_QUERY // self.tile_keys
        key_head = head_idx // (query_heads // key_heads)
        return head_idx, query_block, last_tile, key_head

    @cute.jit
    def initialize_barriers(self, allocator, tidx):
        base = allocator.allocate_tensor(Int64, cute.make_layout(2 + 4 * self.stages), 8).iterator
        query_ready = base
        key_ready, key_empty = base + 1, base + 1 + self.stages
        value_ready, value_empty = base + 1 + 2 * self.stages, base + 1 + 3 * self.stages
        query_empty = base + 1 + 4 * self.stages
        if tidx == 0:
            cute.arch.mbarrier_init(query_ready, 1)
            cute.arch.mbarrier_init(query_empty, self.consumer_groups)
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(key_ready + stage, 2)
                cute.arch.mbarrier_init(value_ready + stage, 1)
                cute.arch.mbarrier_init(key_empty + stage, self.consumer_groups)
                cute.arch.mbarrier_init(value_empty + stage, self.consumer_groups)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        return query_ready, key_ready, key_empty, value_ready, value_empty, query_empty

    @cute.jit
    def load_loop(self, copies, buffers, barriers, mKeyScale, mValueScale, query_block, head_idx, key_head, last_tile, tile_base):
        query_copy, key_copy, value_copy = copies
        s_query, s_keys, s_values, s_key_scale, s_value_scale = buffers
        query_ready, key_ready, key_empty, value_ready, value_empty, query_empty = barriers
        cute.arch.mbarrier_arrive_and_expect_tx(query_ready, cute.size(s_query))
        for group_idx in cutlass.range_constexpr(self.consumer_groups):
            copy_tma_operand(query_copy, s_query[None, None, group_idx], query_block + group_idx * self.query_block_step, 0, head_idx + group_idx * self.head_step, query_ready)
        for tile_offset in range(last_tile + 1):
            stream_offset = tile_base + tile_offset
            stage, phase = stream_offset % self.stages, (stream_offset // self.stages) % 2
            tile_idx = last_tile - tile_offset
            if stream_offset >= self.stages:
                cute.arch.mbarrier_wait(key_empty + stage, phase ^ 1)
            k_ready = key_ready + stage
            cute.arch.mbarrier_arrive_and_expect_tx(k_ready, self.tile_keys * self.head_dim)
            copy_tma_operand(key_copy, s_keys[None, None, stage], tile_idx, 0, key_head, k_ready)
            key_scale_tile = cute.local_tile(mKeyScale[key_head, None], (self.groups,), (tile_idx,))
            value_scale_tile = cute.local_tile(mValueScale[key_head, None], (self.groups,), (tile_idx,))
            s_key_scale[None, stage].store(key_scale_tile.load())
            s_value_scale[None, stage].store(value_scale_tile.load())
            # K readiness includes the TMA transaction and both ordinary stores.
            cute.arch.mbarrier_arrive(k_ready)
            if stream_offset >= self.stages:
                cute.arch.mbarrier_wait(value_empty + stage, phase ^ 1)
            v_ready = value_ready + stage
            cute.arch.mbarrier_arrive_and_expect_tx(v_ready, self.tile_keys * self.head_dim)
            if cutlass.const_expr(self.group_query_heads):
                copy_tma_operand(value_copy, s_values[None, None, stage], 0, tile_idx, key_head, v_ready)
            else:
                for group_idx in cutlass.range_constexpr(self.groups):
                    s_value = s_values[None, None, stage * self.groups + group_idx]
                    copy_tma_operand(value_copy, s_value, 0, tile_idx * self.groups + group_idx, key_head, v_ready)

    @cute.jit
    def build_probabilities(self, s_key_scale, s_value_scale, stage, query, key, mma, thread, row_max, row_sum, rescale, weights, ratios, probabilities, query_start, tile_idx, scale, tidx, key_empty, peer_barrier, MASKED: cutlass.Constexpr):
        shape = (BLOCK_QUERY, self.tile_keys)
        # The QK destination is born after the previous tile's PV fragment dies.
        scores = cute.make_rmem_tensor(thread.partition_shape_C(shape), Float32)
        issue_multiply_tile(mma, thread, scores, query, key, False)
        if cutlass.const_expr(not MASKED and not self.group_query_heads):
            cute.arch.barrier_arrive(barrier_id=peer_barrier, number_of_threads=256)
        key_scales, value_scales = read_tile_scales(s_key_scale, s_value_scale, stage, scale, self.groups)
        warpgroup.wait_group(0)
        if tidx == 0:
            cute.arch.mbarrier_arrive(key_empty)
        coords = thread.partition_C(cute.make_identity_tensor(shape))
        DELAY_SCALE = self.group_query_heads and not MASKED
        if cutlass.const_expr(not DELAY_SCALE):
            scale_causal_scores(scores, coords, key_scales, query_start, tile_idx * self.tile_keys, MASKED, self.group_keys)
        update_probability_tile(scores, weights, ratios, probabilities, key_scales, value_scales, row_max, row_sum, rescale, tidx, self.group_keys, self.groups, self.group_query_heads, DELAY_SCALE)

    @cute.jit
    def compute_loop(self, inputs, output_copy, buffers, s_output_cache, barriers, query_block, head_idx, key_head, last_tile, consumer_group, tidx, tile_base):
        mQueryScale, mKeyScale, mValueScale, mOut, mLse = inputs
        s_queries, s_keys, s_values, s_key_scale, s_value_scale = buffers
        query_ready, key_ready, key_empty, value_ready, value_empty, query_empty = barriers
        query = s_queries[None, None, consumer_group]
        mma_score, mma_value = make_mma(self.tile_keys), make_mma(self.value_columns, use_register_operand=True)
        score_thread, value_thread = mma_score.get_slice(tidx), mma_value.get_slice(tidx)
        out_shape = value_thread.partition_shape_C((BLOCK_QUERY, self.value_columns))
        SLABS = self.head_dim // self.value_columns
        REGISTER_SLABS = SLABS - 1 if SLABS == 2 else SLABS
        acc_output = cute.make_rmem_tensor((*out_shape, REGISTER_SLABS), Float32)
        acc_output.fill(0.0)
        cached_output = None
        if cutlass.const_expr(SLABS == 2):
            lane_cache = s_output_cache[tidx, None, consumer_group]
            fragment_layout = acc_output[None, None, None, 0].layout
            cached_output = cute.make_tensor(lane_cache.iterator, cute.composition(lane_cache.layout, fragment_layout))
            if cutlass.const_expr(not self.group_query_heads):
                cached_output.fill(0.0)
        row_max, row_sum, rescale = (cute.make_rmem_tensor(2, Float32) for _ in range(3))
        row_max.fill(float("-inf"))
        row_sum.fill(0.0)
        prob_shape = value_thread.partition_shape_A((BLOCK_QUERY, self.group_keys))
        probabilities, weights = cute.make_rmem_tensor((*prob_shape, self.groups), Float8E4M3FN), cute.make_rmem_tensor((2, self.groups), Float32)
        ratios = cute.make_rmem_tensor(2, Float32) if cutlass.const_expr(self.group_query_heads) else None
        query_start = query_block * BLOCK_QUERY
        scale = mQueryScale[head_idx, query_start // (2 * self.group_keys)]
        own_barrier, peer_barrier = 1 + consumer_group, 2 - consumer_group

        first_stage, first_phase = tile_base % self.stages, (tile_base // self.stages) % 2
        cute.arch.mbarrier_wait(key_ready + first_stage, first_phase)
        self.build_probabilities(s_key_scale, s_value_scale, first_stage, query, s_keys[None, None, first_stage],
                                 mma_score, score_thread, row_max, row_sum, rescale, weights, ratios, probabilities,
                                 query_start, last_tile, scale, tidx, key_empty + first_stage,
                                 peer_barrier, True)
        sync_id = consumer_group + 1
        if cutlass.const_expr(self.group_query_heads):
            if tidx < 32:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            synchronize_output_group(sync_id)
            cached_output.fill(0.0)
        else:
            if consumer_group == 1:
                cute.arch.barrier_arrive(barrier_id=1, number_of_threads=256)

        for tile_offset in range(last_tile):
            stream_offset = tile_base + tile_offset
            stage, phase = stream_offset % self.stages, (stream_offset // self.stages) % 2
            tile_idx = last_tile - tile_offset
            cute.arch.mbarrier_wait(value_ready + stage, phase)
            if cutlass.const_expr(not self.group_query_heads):
                cute.arch.barrier(barrier_id=own_barrier, number_of_threads=256)
            accumulate_value_tile(acc_output, cached_output, mma_value, value_thread, s_values, weights, ratios, probabilities, rescale, stage, self.group_keys, self.groups, self.value_columns, SLABS, self.group_query_heads)
            if tidx == 0:
                cute.arch.mbarrier_arrive(value_empty + stage)
            next_offset = stream_offset + 1
            next_stage, next_phase = next_offset % self.stages, (next_offset // self.stages) % 2
            cute.arch.mbarrier_wait(key_ready + next_stage, next_phase)
            self.build_probabilities(s_key_scale, s_value_scale, next_stage, query, s_keys[None, None, next_stage],
                                     mma_score, score_thread, row_max, row_sum, rescale, weights, ratios, probabilities,
                                     query_start, tile_idx - 1, scale, tidx, key_empty + next_stage,
                                     peer_barrier, False)

        # Drain the last turn so the named barriers start empty for the next query pair.
        if cutlass.const_expr(not self.group_query_heads):
            if consumer_group == 0:
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
        if tidx == 0:
            cute.arch.mbarrier_arrive(query_empty)
        tail_offset = tile_base + last_tile
        stage, phase = tail_offset % self.stages, (tail_offset // self.stages) % 2
        cute.arch.mbarrier_wait(value_ready + stage, phase)
        accumulate_value_tile(acc_output, cached_output, mma_value, value_thread, s_values, weights, ratios, probabilities, rescale, stage, self.group_keys, self.groups, self.value_columns, SLABS, self.group_query_heads)
        if tidx == 0:
            cute.arch.mbarrier_arrive(value_empty + stage)
        if cutlass.const_expr(self.group_query_heads):
            cache_base = s_output_cache[None, None, consumer_group].iterator
            num_heads = cute.size(mOut, mode=[2])
            store_attention_tma(output_copy, mLse, cache_base, acc_output, cached_output, row_sum, row_max, value_thread, query_block, head_idx, num_heads, tidx, sync_id, self.value_columns, SLABS)
        else:
            store_attention(mOut, mLse, acc_output, cached_output, row_sum, row_max, value_thread, query_block, head_idx, tidx, self.value_columns, SLABS)


@cute.jit
def launch_forward_attention(mQuery, mQueryScale, mKey, mKeyScale, mValueT, mValueScale, mOut, mLse, mTicket, stream):
    head_dim = mQuery.shape[2]
    heads_per_kv = mQuery.shape[0] // mKey.shape[0]
    group_query_heads = head_dim == 256 and heads_per_kv % 3 == 0
    CausalAttention(head_dim, group_query_heads)(mQuery, mQueryScale, mKey, mKeyScale, mValueT, mValueScale, mOut, mLse, mTicket, stream,)


def delta_matching_fwd_sm90(query, key, value, softmax_scale):
    """
    Quantize inputs and compute causal FP8 attention and its backward state on SM90.
    """
    B, N, H, head_dim = query.shape
    group_keys = 8192 // head_dim
    query_codes, query_scales, query_t = quantize_delta_matching(query, group_keys * 2, input_scale=softmax_scale)
    ticket = torch.empty(1, dtype=torch.int32, device=query.device)
    if head_dim == 256:
        (key_codes, key_scales, key_t), (value_codes, value_scales, value_t) = quantize_centered_kv(key, value, ticket)
    else:
        key_codes, key_scales, key_t = quantize_delta_matching(key, group_keys, key_mean_ticket=ticket)
        value_codes, value_scales, value_t = quantize_delta_matching(value, group_keys)
    out = torch.empty((B, N, H, head_dim), dtype=query.dtype, device=query.device)
    lse = torch.empty((B * H, N), dtype=torch.float32, device=query.device)
    launch_delta_matching_kernel("delta_matching_forward", launch_forward_attention, (query_codes, query_scales, key_codes, key_scales, value_t, value_scales, out, lse, ticket))
    return (out, lse, query_codes, query_scales, query_t, key_codes, key_scales, key_t, value_codes, value_scales)
