"""
SM90 FP8 weight-gradient GEMM with FP32 block-scaled accumulation.
"""

from struct import pack, unpack

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Float8E4M3FN, GridConstant, Int16, Int32, Int64
from cutlass._mlir.dialects import math
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import select_
from cutlass.experimental.cuda import TensorMap, TensorMapL2Promotion, TensorMapSwizzle
from cutlass.experimental.cuda import create_tensor_map_tiled as make_tma_map
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from pithtrain.kernels.arch import SM_COUNT
from pithtrain.kernels.cute_compile_sm90 import fake, fake_stream
from pithtrain.kernels.fp8_scale_layout import to_mn_major

__all__ = ["fp8_wgrad_sm90"]

BLOCK_K, SMEM_CAPACITY = 128, 232448
CACHE = {}


def divide_up(size, divisor):
    return (size + divisor - 1) // divisor


def align_up(size, alignment):
    return divide_up(size, alignment) * alignment


def round_float32(value):
    return unpack("f", pack("f", value))[0]


def shared_footprint(block_m, block_n, num_k):
    scale_columns = 1 if BLOCK_K % block_n == 0 else 2
    scale_bytes = align_up(4 * num_k * scale_columns, 8)
    reserved, stage_bytes = align_up(4 * block_m * block_n, 1024) + 256 + scale_bytes, BLOCK_K * (block_m + block_n) + align_up(4 * block_m, 128)
    return reserved, stage_bytes


def select_layout(M, N, K, num_sms):
    best_cycles = float("inf")
    best_layout = None
    num_k = divide_up(K, BLOCK_K)
    for cluster_m, cluster_n in ((1, 1), (1, 2), (2, 1)):
        if num_sms % (cluster_m * cluster_n):
            continue
        for block_m in (64, 128):
            for block_n in range(16, 193, 16):
                if block_n > BLOCK_K and BLOCK_K % (block_n - BLOCK_K):
                    continue
                out_bytes = 4 * block_m * block_n
                reserved, stage_bytes = shared_footprint(block_m, block_n, num_k)
                stages = min(16, (SMEM_CAPACITY - reserved) // stage_bytes)
                min_stages = 3 if block_m * block_n >= 128 * 192 else 4
                if stages < min_stages:
                    continue

                tiles = divide_up(M, block_m) * divide_up(N, block_n)
                waves = divide_up(tiles, num_sms)
                if waves == 1 and cluster_m * cluster_n > 1:
                    continue
                l2_bytes = K * (block_m // cluster_n + block_n // cluster_m) + out_bytes
                l1_bytes = K * (block_m + max(64, block_m) + 2 * block_n) + 2 * out_bytes
                l2_cycles = l2_bytes * tiles // min(64 * num_sms, 6153)
                l1_cycles = l1_bytes * tiles // (128 * num_sms)
                capacity = round_float32(waves * num_sms)
                efficiency, traffic_cycles = round_float32(round_float32(tiles) / capacity), round_float32(max(l1_cycles, l2_cycles))
                cycles = int(round_float32(traffic_cycles / efficiency))
                if cycles < best_cycles:
                    best_cycles = cycles
                    best_layout = (block_m, block_n, stages, cluster_m, cluster_n)

    if best_layout is None:
        raise ValueError("no SM90 FP8 wgrad layout fits the requested dimensions")
    return best_layout


class WeightGradient:
    def __init__(self, M, N, K, num_sms, accumulate):
        layout = select_layout(M, N, K, num_sms)
        self.block_m, self.block_n, self.stages, cluster_m, cluster_n = layout
        self.num_m, self.num_n = divide_up(M, self.block_m), divide_up(N, self.block_n)
        self.num_k = divide_up(K, BLOCK_K)
        self.N, self.num_sms = N, num_sms
        self.accumulate = accumulate
        self.cluster_size, self.multicast_a = cluster_m * cluster_n, cluster_n > 1
        self.uniform_scale = BLOCK_K % self.block_n == 0
        self.scale_columns = 1 if self.uniform_scale else 2
        self.math_threads = self.block_m * 2
        self.num_compute_warps = self.math_threads // 32
        self.prefetch_warp, self.barrier_warp, self.load_warp = self.num_compute_warps, self.num_compute_warps + 1, self.num_compute_warps + 2
        primary, secondary = self.block_m, self.block_n
        if self.multicast_a:
            primary, secondary = secondary, primary
        group_cost = lambda width: width * primary + divide_up(num_sms, width) * secondary
        self.group_tiles = min((8, 16), key=group_cost)
        reserved, per_stage = shared_footprint(self.block_m, self.block_n, self.num_k)
        self.shared_bytes = reserved + self.stages * per_stage
        self.transaction_bytes = BLOCK_K * (self.block_m + self.block_n) + 4 * self.block_m

    @cute.jit
    def __call__(self, mGrad, mGradScale, mActivation, mActivationScale, mOut, stream):
        block_m, block_n = self.block_m, self.block_n
        fp8_type, fp32_type = Float8E4M3FN, Float32
        promote = TensorMapL2Promotion.l2_256b
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, fp8_type)
        grad_layout = cute.tile_to_shape(atom, (block_m, BLOCK_K, self.stages), (0, 1, 2))
        activation_layout = cute.tile_to_shape(atom, (block_n, BLOCK_K, self.stages), (0, 1, 2))
        grad_scale_layout = cute.make_layout((block_m, self.stages), stride=(1, align_up(block_m, 32)))
        out_layout = cute.make_layout((block_m, block_n), stride=(block_n, 1))
        K, M, N = mGrad.shape[1], mGrad.shape[0], mActivation.shape[0]
        grad_pitch, activation_pitch = Int64(mGrad.stride[0]) // 16, Int64(mActivation.stride[0]) // 16
        grad_map, activation_map = self.input_map(mGrad, [K, M], grad_pitch, block_m), self.input_map(mActivation, [K, N], activation_pitch, block_n)
        grad_scale_map = self.scale_map(mGradScale, block_m)
        out_base, out_pitch = mOut.iterator.toint(), Int64(mOut.stride[0]) // 4
        out_map = make_tma_map(out_base, fp32_type, [N, M], [out_pitch], [block_n, block_m], l2_promotion=promote)
        smem_source, major = warpgroup.OperandSource.SMEM, warpgroup.OperandMajorMode.K
        operation = warpgroup.MmaF8Op(fp8_type, fp8_type, fp32_type, (64, block_n, 32), smem_source, major, major)
        tiled_mma = cute.make_tiled_mma(cute.make_mma_atom(operation), (block_m // 64, 1, 1))
        layouts = (out_layout, grad_layout, activation_layout, grad_scale_layout)
        maps = (grad_map, activation_map, grad_scale_map, out_map)
        kernel = self.kernel(tiled_mma, layouts, *maps, mActivationScale, mOut)
        cluster = (self.cluster_size, 1, 1) if self.cluster_size > 1 else None
        grid, block = (self.num_sms, 1, 1), (self.math_threads + 128, 1, 1)
        launch = dict(grid=grid, block=block, cluster=cluster, smem=self.shared_bytes)
        kernel.launch(**launch, min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def input_map(self, tensor, shape, pitch, rows: cutlass.Constexpr):
        base, tile_shape = tensor.iterator.toint(), [BLOCK_K, rows]
        swizzle, promotion = TensorMapSwizzle.s128b, TensorMapL2Promotion.l2_256b
        fp8_type = Float8E4M3FN
        return make_tma_map(base, fp8_type, shape, [pitch], tile_shape, swizzle=swizzle, l2_promotion=promotion)

    @cute.jit
    def scale_map(self, tensor, rows: cutlass.Constexpr):
        base, pitch = tensor.iterator.toint(), Int64(tensor.stride[1]) // 4
        shape, tile_shape = [align_up(tensor.shape[0], 4), self.num_k], [rows, 1]
        return make_tma_map(base, Float32, shape, [pitch], tile_shape)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, layouts: tuple, grad: GridConstant[TensorMap], activation: GridConstant[TensorMap], grad_scale: GridConstant[TensorMap], out: GridConstant[TensorMap], mActivationScale: cute.Tensor, mOut: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        out_layout, grad_layout, activation_layout, grad_scale_layout = layouts
        smem = cutlass.utils.SmemAllocator()
        s_out = smem.allocate_tensor(Float32, out_layout, byte_alignment=1024)
        fp8_type = Float8E4M3FN
        grad_outer, grad_swizzle = grad_layout.outer, grad_layout.inner
        activation_outer, activation_swizzle = activation_layout.outer, activation_layout.inner
        s_grad = smem.allocate_tensor(fp8_type, grad_outer, byte_alignment=1024, swizzle=grad_swizzle)
        s_activation = smem.allocate_tensor(fp8_type, activation_outer, byte_alignment=1024, swizzle=activation_swizzle)
        s_grad_scale = smem.allocate_tensor(Float32, grad_scale_layout, byte_alignment=16)
        scale_layout = cute.make_layout((self.num_k, self.scale_columns))
        s_activation_scale = smem.allocate_tensor(Float32, scale_layout, byte_alignment=8)
        stages = self.stages
        full, empty = smem.allocate_array(Int64, stages), smem.allocate_array(Int64, stages)
        if warp == self.prefetch_warp:
            self.prefetch_maps(grad, activation, grad_scale, out)
        if warp == self.barrier_warp:
            self.initialize_barriers(full, empty)
        if cutlass.const_expr(self.cluster_size > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        inputs = (s_grad, s_activation, s_grad_scale, s_activation_scale)
        barriers = (full, empty)
        if warp >= self.num_compute_warps:
            cute.arch.warpgroup_reg_dealloc(40)
            if warp == self.load_warp:
                with cute.arch.elect_one():
                    maps = (grad, activation, grad_scale)
                    self.load_loop(bx, maps, inputs[:3], barriers)
        else:
            regs = 248 if self.block_m == 64 else 232
            cute.arch.warpgroup_reg_alloc(regs)
            self.compute_loop(tidx, warp, bx, tiled_mma, inputs, barriers, s_out, out, mActivationScale, mOut)

    @cute.jit
    def prefetch_maps(self, grad, activation, grad_scale, out):
        with cute.arch.elect_one():
            for descriptor_idx in cutlass.range_constexpr(4):
                nvvm.prefetch_tensormap((grad, activation, grad_scale, out)[descriptor_idx].get_ptr())

    @cute.jit
    def initialize_barriers(self, full, empty):
        with cute.arch.elect_one():
            for stage_idx in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full + stage_idx, 1)
                cute.arch.mbarrier_init(empty + stage_idx, self.num_compute_warps * self.cluster_size)
            cute.arch.mbarrier_init_fence()

    @cute.jit
    def tile_coords(self, tile_idx):
        primary, secondary = self.num_m, self.num_n
        if cutlass.const_expr(self.multicast_a):
            primary, secondary = self.num_n, self.num_m
        tiles_per_group = secondary * self.group_tiles
        first_tile = tile_idx // tiles_per_group * self.group_tiles
        group_width = cutlass.min(self.group_tiles, primary - first_tile)
        in_group = tile_idx % tiles_per_group
        if cutlass.const_expr(self.cluster_size > 1 and primary % 2):
            if group_width % 2:
                paired_width = group_width - 1
                paired_tiles = paired_width * secondary
                if in_group < paired_tiles:
                    group_width = paired_width
                else:
                    in_group = in_group - paired_tiles
                    first_tile = first_tile + paired_width
                    group_width = 1
        primary_tile, secondary_tile = first_tile + in_group % group_width, in_group // group_width
        if cutlass.const_expr(self.multicast_a):
            return secondary_tile, primary_tile, group_width > 1
        else:
            return primary_tile, secondary_tile, group_width > 1

    @cute.jit
    def load_input(self, descriptor, stage_addr, barrier, col_idx, row_idx, multicast: cutlass.Constexpr = False):
        tensor_map, coords = descriptor.get_ptr(), [col_idx, row_idx]
        if cutlass.const_expr(multicast):
            mask = Int16(3)
            load_cluster = nvvm.cp_async_bulk_tensor_shared_cluster_global
            load_cluster(stage_addr, tensor_map, coords, barrier, [], multicast_mask=mask)
        else:
            nvvm.cp_async_bulk_tensor_shared_cta_global(stage_addr, tensor_map, coords, barrier)

    @cute.jit
    def advance_stage(self, stage, phase):
        next_stage = select_(stage == self.stages - 1, Int32(0), stage + 1)
        return next_stage, phase ^ Int32(next_stage == 0)

    @cute.jit
    def load_loop(self, bx, maps, inputs, barriers):
        grad, activation, grad_scale = maps
        s_grad, s_activation, s_grad_scale = inputs
        full, empty = barriers
        stage, phase = Int32(0), Int32(0)
        block_m, block_n = self.block_m, self.block_n
        for tile_idx in cutlass.range(bx, self.num_m * self.num_n, self.num_sms):
            tile_m, tile_n, paired = self.tile_coords(tile_idx)
            row_m, row_n = tile_m * block_m, tile_n * block_n
            for k_tile in cutlass.range(self.num_k, unroll=1):
                cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
                barrier, col_idx = full + stage, k_tile * BLOCK_K
                grad_stage = s_grad.iterator + stage * (block_m * BLOCK_K)
                activation_stage, grad_scale_stage = s_activation.iterator + stage * (block_n * BLOCK_K), s_grad_scale.iterator + stage * align_up(block_m, 32)
                if cutlass.const_expr(self.multicast_a):
                    if paired:
                        if bx % 2 == 0:
                            self.load_input(grad, grad_stage, barrier, col_idx, row_m, True)
                            self.load_input(grad_scale, grad_scale_stage, barrier, row_m, k_tile, True)
                    else:
                        self.load_input(grad, grad_stage, barrier, col_idx, row_m)
                        self.load_input(grad_scale, grad_scale_stage, barrier, row_m, k_tile)
                else:
                    self.load_input(grad, grad_stage, barrier, col_idx, row_m)
                    self.load_input(grad_scale, grad_scale_stage, barrier, row_m, k_tile)
                if cutlass.const_expr(self.cluster_size > 1 and not self.multicast_a):
                    if paired:
                        if bx % 2 == 0:
                            self.load_input(activation, activation_stage, barrier, col_idx, row_n, True)
                    else:
                        self.load_input(activation, activation_stage, barrier, col_idx, row_n)
                else:
                    self.load_input(activation, activation_stage, barrier, col_idx, row_n)
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.transaction_bytes)
                stage, phase = self.advance_stage(stage, phase)
        if cutlass.const_expr(self.cluster_size > 1):
            for _ in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
                stage, phase = self.advance_stage(stage, phase)

    @cute.jit
    def compute_loop(self, tidx, warp, bx, tiled_mma, inputs, barriers, s_out, out, mActivationScale, mOut):
        s_grad, s_activation, s_grad_scale, s_activation_scale = inputs
        full, empty = barriers
        warpgroup_base = cute.arch.make_warp_uniform(warp // 4 * 128)
        mma_slice = tiled_mma.get_slice(warpgroup_base)
        grad_fragment = mma_slice.make_fragment_A(mma_slice.partition_A(s_grad))
        activation_fragment = mma_slice.make_fragment_B(mma_slice.partition_B(s_activation))
        identity = cute.make_identity_tensor((self.block_m, self.block_n))
        partial = cute.make_rmem_tensor(cute.shape(mma_slice.partition_C(identity)), Float32)
        fragment_shape = (self.block_n // 2,)
        partial_flat = cute.make_tensor(partial.iterator, cute.make_layout(fragment_shape))
        accumulator = cute.make_rmem_tensor(fragment_shape, Float32)
        row_lo = tidx // 32 * 16 + tidx % 32 // 4
        stage, phase = Int32(0), Int32(0)
        for tile_idx in cutlass.range(bx, self.num_m * self.num_n, self.num_sms):
            tile_m, tile_n, _ = self.tile_coords(tile_idx)
            n_offset = tile_n * self.block_n
            first_scale_groups = cutlass.min(self.block_n, BLOCK_K - n_offset % BLOCK_K) // 8
            active_cols = cutlass.min(self.block_n, self.N - n_offset)
            scale_rows = select_(active_cols > first_scale_groups * 8, Int32(2), Int32(1))
            first_scale = n_offset // BLOCK_K
            for scale_idx in cutlass.range(tidx, self.num_k * scale_rows, self.math_threads):
                k_tile, scale_row = scale_idx % self.num_k, scale_idx // self.num_k
                s_activation_scale[k_tile, scale_row] = mActivationScale[first_scale + scale_row, k_tile]
            cute.arch.barrier(barrier_id=1, number_of_threads=self.math_threads)
            accumulator.fill(0.0)
            for k_tile in cutlass.range(self.num_k, unroll=8):
                stage = cute.arch.make_warp_uniform(stage)
                cute.arch.mbarrier_wait(full + stage, phase)
                grad_lo, grad_hi = s_grad_scale[row_lo, stage], s_grad_scale[row_lo + 8, stage]
                warpgroup.fence()
                for mma_k in cutlass.range_constexpr(BLOCK_K // 32):
                    grad_operand, activation_operand = grad_fragment[None, None, mma_k, stage], activation_fragment[None, None, mma_k, stage]
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, mma_k != 0)
                    cute.gemm(tiled_mma, partial, grad_operand, activation_operand, partial)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                lane = tidx % 32
                if cutlass.const_expr(self.cluster_size == 1):
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty + stage)
                else:
                    if lane < self.cluster_size:
                        target = lane
                        if cutlass.const_expr(self.num_m % 2 and self.num_n % 2):
                            has_peer = (tile_idx ^ 1) < self.num_m * self.num_n
                            target = select_(has_peer, lane, tile_idx % 2)
                        cute.arch.mbarrier_arrive(empty + stage, target)
                act_scale_lo = s_activation_scale[k_tile, 0]
                act_scale_hi = act_scale_lo
                if cutlass.const_expr(not self.uniform_scale):
                    if first_scale_groups * 8 < active_cols:
                        act_scale_hi = s_activation_scale[k_tile, 1]
                scale_lo, scale_hi = grad_lo * act_scale_lo, grad_hi * act_scale_lo
                next_scale_lo, next_scale_hi = grad_lo * act_scale_hi, grad_hi * act_scale_hi
                for group in cutlass.range_constexpr(self.block_n // 8):
                    scale_row_lo, scale_row_hi = scale_lo, scale_hi
                    if cutlass.const_expr(not self.uniform_scale):
                        first = group < first_scale_groups
                        scale_row_lo, scale_row_hi = select_(first, scale_lo, next_scale_lo), select_(first, scale_hi, next_scale_hi)
                    self.promote(accumulator, partial_flat, group, (scale_row_lo, scale_row_lo, scale_row_hi, scale_row_hi))
                stage, phase = self.advance_stage(stage, phase)
            self.store_tile(tidx, accumulator, s_out, out, tile_m, tile_n, mOut)
            cute.arch.sync_warp()

    @cute.jit
    def promote(self, accumulator, partial, group: cutlass.Constexpr, scales: tuple):
        for entry in cutlass.range_constexpr(4):
            element_idx = group * 4 + entry
            product, scale = partial[element_idx].ir_value(), scales[entry].ir_value()
            accumulator[element_idx] = Float32(math.fma(product, scale, accumulator[element_idx].ir_value()))

    @cute.jit
    def store_tile(self, tidx, accumulator, s_out, out, tile_m, tile_n, mOut):
        if tidx == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
        row_lo = tidx // 32 * 16 + tidx % 32 // 4
        col_pair = tidx % 4 * 2
        for group in cutlass.range_constexpr(self.block_n // 8):
            col_idx = col_pair + group * 8
            base = s_out.iterator + row_lo * self.block_n + col_idx
            layout = cute.make_layout((2, 2), stride=(1, 8 * self.block_n))
            tile, values = cute.make_tensor(base, layout), cute.make_tensor(accumulator.iterator + group * 4, cute.make_layout((2, 2)))
            values.store(values.load() + Float32(0))
            if cutlass.const_expr(self.accumulate):
                global_row, global_col = tile_m * self.block_m + row_lo, tile_n * self.block_n + col_idx
                for row in cutlass.range_constexpr(2):
                    row_idx = global_row + 8 * row
                    if row_idx < mOut.shape[0]:
                        for col in cutlass.range_constexpr(2):
                            if global_col + col < self.N:
                                values[col, row] = mOut[row_idx, global_col + col] + values[col, row]
            cute.autovec_copy(values, tile)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
        if tidx == 0:
            coords = [tile_n * self.block_n, tile_m * self.block_m]
            nvvm.cp_async_bulk_tensor_global_shared_cta(out.get_ptr(), s_out.iterator, coords)
            cute.arch.cp_async_bulk_commit_group()


def fp8_wgrad_sm90(grad, grad_scale, activation, activation_scale, out, accumulate):
    """
    Write or accumulate the FP32 Hopper weight gradient with one scale product per K block.
    """
    M, K = grad.shape
    N, num_sms = activation.shape[0], SM_COUNT
    grad_scale = to_mn_major(grad_scale)
    tensors = (grad, grad_scale, activation, activation_scale, out)
    key = ("fp8_wgrad", M, N, K, num_sms, accumulate, tuple(tensor.stride() for tensor in tensors))
    compiled = CACHE.get(key)
    if compiled is None:
        dtypes = (Float8E4M3FN, Float32, Float8E4M3FN, Float32, Float32)
        operands = []
        for operand_idx, (dtype, tensor) in enumerate(zip(dtypes, tensors)):
            if operand_idx == 3:
                operands.append(fake(dtype, tuple(tensor.shape), tensor.stride(), 4))
            else:
                dims = tensor.shape
                shape = tuple(cute.sym_int32() if size == 1 else size for size in dims)
                operands.append(fake(dtype, shape, tensor.stride()))
        operation = WeightGradient(M, N, K, num_sms, accumulate)
        compiled = cute.compile(operation, *operands, fake_stream(), options="--enable-tvm-ffi")
        CACHE[key] = compiled
    compiled(*tensors)
