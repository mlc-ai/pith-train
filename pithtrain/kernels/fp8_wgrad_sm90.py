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

from pithtrain.kernels.cute_compile_sm90 import fake, fake_stream
from pithtrain.kernels.fp8_scale_layout import to_mn_major

__all__ = ["fp8_wgrad_sm90", "fp8_wgrad_sm90_can_tile"]

BLOCK_K = 128
SMEM_CAPACITY = 232448
CACHE = {}


def divide_up(size, divisor):
    return (size + divisor - 1) // divisor


def align_up(size, alignment):
    return divide_up(size, alignment) * alignment


def round_float32(value):
    return unpack("f", pack("f", value))[0]


def shared_footprint(block_m, block_n, num_k, rowwise):
    scale_columns = 1 if BLOCK_K % block_n == 0 else 2
    scale_bytes = 0 if rowwise else align_up(4 * num_k * scale_columns, 8)
    reserved = align_up(4 * block_m * block_n, 1024) + 256 + scale_bytes
    stage_bytes = BLOCK_K * (block_m + block_n) + align_up(4 * block_m, 128)
    if rowwise:
        stage_bytes += align_up(4 * block_n, 128)
    return reserved, stage_bytes


def fp8_wgrad_sm90_can_tile(num_k, rowwise):
    """
    Whether the smallest tile can fit four stages.
    """
    reserved, stage_bytes = shared_footprint(64, 16, num_k, rowwise)
    return reserved + 4 * stage_bytes <= SMEM_CAPACITY


def select_layout(M, N, K, num_sms, rowwise):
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
                if rowwise and block_n > 128:
                    continue
                out_bytes = 4 * block_m * block_n
                reserved, stage_bytes = shared_footprint(block_m, block_n, num_k, rowwise)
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
                efficiency = round_float32(round_float32(tiles) / capacity)
                traffic_cycles = round_float32(max(l1_cycles, l2_cycles))
                cycles = int(round_float32(traffic_cycles / efficiency))
                if cycles < best_cycles:
                    best_cycles = cycles
                    best_layout = (block_m, block_n, stages, cluster_m, cluster_n)

    if best_layout is None:
        raise ValueError("no SM90 FP8 wgrad layout fits the requested dimensions")
    return best_layout


class WeightGradient:
    def __init__(self, M, N, K, num_sms, rowwise):
        layout = select_layout(M, N, K, num_sms, rowwise)
        self.block_m, self.block_n, self.stages, cluster_m, cluster_n = layout
        self.num_m, self.num_n = divide_up(M, self.block_m), divide_up(N, self.block_n)
        self.num_k = divide_up(K, BLOCK_K)
        self.N, self.num_sms, self.rowwise = N, num_sms, rowwise
        self.cluster_size, self.multicast_a = cluster_m * cluster_n, cluster_n > 1
        self.uniform_scale = BLOCK_K % self.block_n == 0
        self.scale_columns = 1 if self.uniform_scale else 2
        self.math_threads = self.block_m * 2
        primary, secondary = self.block_m, self.block_n
        if self.multicast_a:
            primary, secondary = secondary, primary
        group_cost = lambda width: width * primary + divide_up(num_sms, width) * secondary
        self.group_tiles = min((8, 16), key=group_cost)
        reserved, per_stage = shared_footprint(self.block_m, self.block_n, self.num_k, rowwise)
        self.shared_bytes = reserved + self.stages * per_stage
        self.transaction_bytes = BLOCK_K * (self.block_m + self.block_n) + 4 * self.block_m
        if rowwise:
            self.transaction_bytes += 4 * self.block_n

    @cute.jit
    def __call__(self, m_grad, m_grad_scale, m_act, m_act_scale, m_out, stream):
        bm, bn = self.block_m, self.block_n
        fp8, fp32 = Float8E4M3FN, Float32
        promote = TensorMapL2Promotion.l2_256b
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, fp8)
        grad_layout = cute.tile_to_shape(atom, (bm, BLOCK_K, self.stages), (0, 1, 2))
        act_layout = cute.tile_to_shape(atom, (bn, BLOCK_K, self.stages), (0, 1, 2))
        grad_scale_layout = cute.make_layout((bm, self.stages), stride=(1, align_up(bm, 32)))
        act_scale_layout = cute.make_layout((bn, self.stages), stride=(1, align_up(bn, 32)))
        out_layout = cute.make_layout((bm, bn), stride=(bn, 1))
        k, m, n = m_grad.shape[1], m_grad.shape[0], m_act.shape[0]
        grad_pitch, act_pitch = Int64(m_grad.stride[0]) // 16, Int64(m_act.stride[0]) // 16
        grad_map = self.input_map(m_grad, [k, m], grad_pitch, bm)
        act_map = self.input_map(m_act, [k, n], act_pitch, bn)
        grad_scale_map = self.scale_map(m_grad_scale, bm)
        act_scale_map = grad_scale_map
        if cutlass.const_expr(self.rowwise):
            act_scale_map = self.scale_map(m_act_scale, bn)
        out_base, out_pitch = m_out.iterator.toint(), Int64(m_out.stride[0]) // 4
        out_map = make_tma_map(out_base, fp32, [n, m], [out_pitch], [bn, bm], l2_promotion=promote)
        smem_source, major = warpgroup.OperandSource.SMEM, warpgroup.OperandMajorMode.K
        operation = warpgroup.MmaF8Op(fp8, fp8, fp32, (64, bn, 32), smem_source, major, major)
        mma = cute.make_tiled_mma(cute.make_mma_atom(operation), (bm // 64, 1, 1))
        layouts = (out_layout, grad_layout, act_layout, grad_scale_layout, act_scale_layout)
        maps = (grad_map, act_map, grad_scale_map, act_scale_map, out_map)
        kernel = self.kernel(mma, layouts, *maps, m_act_scale)
        cluster = (self.cluster_size, 1, 1) if self.cluster_size > 1 else None
        grid, block = (self.num_sms, 1, 1), (self.math_threads + 128, 1, 1)
        launch = dict(grid=grid, block=block, cluster=cluster, smem=self.shared_bytes)
        kernel.launch(**launch, min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def input_map(self, tensor, shape, pitch, rows: cutlass.Constexpr):
        base, box = tensor.iterator.toint(), [BLOCK_K, rows]
        swizzle, l2 = TensorMapSwizzle.s128b, TensorMapL2Promotion.l2_256b
        fp8 = Float8E4M3FN
        return make_tma_map(base, fp8, shape, [pitch], box, swizzle=swizzle, l2_promotion=l2)

    @cute.jit
    def scale_map(self, tensor, rows: cutlass.Constexpr):
        base, pitch = tensor.iterator.toint(), Int64(tensor.stride[1]) // 4
        shape, box = [align_up(tensor.shape[0], 4), self.num_k], [rows, 1]
        return make_tma_map(base, Float32, shape, [pitch], box)

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, layouts: tuple,
        grad: GridConstant[TensorMap], act: GridConstant[TensorMap],
        grad_scale: GridConstant[TensorMap], act_scale: GridConstant[TensorMap],
        out: GridConstant[TensorMap], m_act_scale: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        math_warps = self.math_threads // 32
        out_layout, grad_layout, act_layout, grad_scale_layout, act_scale_layout = layouts
        smem = cutlass.utils.SmemAllocator()
        s_out = smem.allocate_tensor(Float32, out_layout, byte_alignment=1024)
        fp8 = Float8E4M3FN
        grad_outer, grad_swizzle = grad_layout.outer, grad_layout.inner
        act_outer, act_swizzle = act_layout.outer, act_layout.inner
        s_grad = smem.allocate_tensor(fp8, grad_outer, byte_alignment=1024, swizzle=grad_swizzle)
        s_act = smem.allocate_tensor(fp8, act_outer, byte_alignment=1024, swizzle=act_swizzle)
        s_grad_scale = smem.allocate_tensor(Float32, grad_scale_layout, byte_alignment=16)
        if cutlass.const_expr(self.rowwise):
            s_act_scale = smem.allocate_tensor(Float32, act_scale_layout, byte_alignment=128)
        else:
            scale_layout = cute.make_layout((self.num_k, self.scale_columns))
            s_act_scale = smem.allocate_tensor(Float32, scale_layout, byte_alignment=8)
        stages = self.stages
        full, empty = smem.allocate_array(Int64, stages), smem.allocate_array(Int64, stages)
        if warp == math_warps:
            with cute.arch.elect_one():
                for descriptor in cutlass.range_constexpr(4):
                    nvvm.prefetch_tensormap((grad, act, grad_scale, out)[descriptor].get_ptr())
                if cutlass.const_expr(self.rowwise):
                    nvvm.prefetch_tensormap(act_scale.get_ptr())
        if warp == math_warps + 1:
            with cute.arch.elect_one():
                for slot in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + slot, 1)
                    cute.arch.mbarrier_init(empty + slot, math_warps * self.cluster_size)
                cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.cluster_size > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        inputs = (s_grad, s_act, s_grad_scale, s_act_scale)
        barriers = (full, empty)
        if warp >= math_warps:
            cute.arch.warpgroup_reg_dealloc(40)
            if warp == math_warps + 2:
                with cute.arch.elect_one():
                    maps = (grad, act, grad_scale, act_scale)
                    self.load_loop(bx, maps, inputs, barriers)
        else:
            regs = 248 if self.block_m == 64 else 232
            cute.arch.warpgroup_reg_alloc(regs)
            self.compute_loop(tidx, warp, bx, mma, inputs, barriers, s_out, out, m_act_scale)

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
    def load_input(self, descriptor, dst, barrier, col, row, multicast: cutlass.Constexpr = False):
        tensor_map, coords = descriptor.get_ptr(), [col, row]
        if cutlass.const_expr(multicast):
            mask = Int16(3)
            load_cluster = nvvm.cp_async_bulk_tensor_shared_cluster_global
            load_cluster(dst, tensor_map, coords, barrier, [], multicast_mask=mask)
        else:
            nvvm.cp_async_bulk_tensor_shared_cta_global(dst, tensor_map, coords, barrier)

    @cute.jit
    def advance_stage(self, stage, phase):
        next_stage = select_(stage == self.stages - 1, Int32(0), stage + 1)
        return next_stage, phase ^ Int32(next_stage == 0)

    @cute.jit
    def load_loop(self, bx, maps, inputs, barriers):
        grad, act, grad_scale, act_scale = maps
        s_grad, s_act, s_grad_scale, s_act_scale = inputs
        full, empty = barriers
        stage, phase = Int32(0), Int32(0)
        bm, bn = self.block_m, self.block_n
        for tile_idx in cutlass.range(bx, self.num_m * self.num_n, self.num_sms):
            tile_m, tile_n, paired = self.tile_coords(tile_idx)
            row_m, row_n = tile_m * bm, tile_n * bn
            for k_tile in cutlass.range(self.num_k, unroll=1):
                cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
                barrier, col = full + stage, k_tile * BLOCK_K
                a = s_grad.iterator + stage * (bm * BLOCK_K)
                b = s_act.iterator + stage * (bn * BLOCK_K)
                a_scale = s_grad_scale.iterator + stage * align_up(bm, 32)
                if cutlass.const_expr(self.multicast_a):
                    if paired:
                        if bx % 2 == 0:
                            self.load_input(grad, a, barrier, col, row_m, True)
                            self.load_input(grad_scale, a_scale, barrier, row_m, k_tile, True)
                    else:
                        self.load_input(grad, a, barrier, col, row_m)
                        self.load_input(grad_scale, a_scale, barrier, row_m, k_tile)
                else:
                    self.load_input(grad, a, barrier, col, row_m)
                    self.load_input(grad_scale, a_scale, barrier, row_m, k_tile)
                if cutlass.const_expr(self.cluster_size > 1 and not self.multicast_a):
                    if paired:
                        if bx % 2 == 0:
                            self.load_input(act, b, barrier, col, row_n, True)
                    else:
                        self.load_input(act, b, barrier, col, row_n)
                else:
                    self.load_input(act, b, barrier, col, row_n)
                if cutlass.const_expr(self.rowwise):
                    b_scale = s_act_scale.iterator + stage * align_up(bn, 32)
                    self.load_input(act_scale, b_scale, barrier, row_n, k_tile)
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.transaction_bytes)
                stage, phase = self.advance_stage(stage, phase)
        if cutlass.const_expr(self.cluster_size > 1):
            for _ in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
                stage, phase = self.advance_stage(stage, phase)

    @cute.jit
    def compute_loop(self, tidx, warp, bx, mma, inputs, barriers, s_out, out, m_act_scale):
        s_grad, s_act, s_grad_scale, s_act_scale = inputs
        full, empty = barriers
        warpgroup_base = cute.arch.make_warp_uniform(warp // 4 * 128)
        mma_slice = mma.get_slice(warpgroup_base)
        a_desc = mma_slice.make_fragment_A(mma_slice.partition_A(s_grad))
        b_desc = mma_slice.make_fragment_B(mma_slice.partition_B(s_act))
        identity = cute.make_identity_tensor((self.block_m, self.block_n))
        partial = cute.make_rmem_tensor(cute.shape(mma_slice.partition_C(identity)), Float32)
        fragment_shape = (self.block_n // 2,)
        partial_flat = cute.make_tensor(partial.iterator, cute.make_layout(fragment_shape))
        accumulator = cute.make_rmem_tensor(fragment_shape, Float32)
        row_lo = tidx // 32 * 16 + tidx % 32 // 4
        col_pair = tidx % 4 * 2
        stage, phase = Int32(0), Int32(0)
        for tile_idx in cutlass.range(bx, self.num_m * self.num_n, self.num_sms):
            tile_m, tile_n, _ = self.tile_coords(tile_idx)
            n_offset = tile_n * self.block_n
            former = cutlass.min(self.block_n, BLOCK_K - n_offset % BLOCK_K) // 8
            if cutlass.const_expr(not self.rowwise):
                active_cols = cutlass.min(self.block_n, self.N - n_offset)
                scale_rows = select_(active_cols > former * 8, Int32(2), Int32(1))
                first_scale = n_offset // BLOCK_K
                for idx in cutlass.range(tidx, self.num_k * scale_rows, self.math_threads):
                    k_tile, scale_row = idx % self.num_k, idx // self.num_k
                    s_act_scale[k_tile, scale_row] = m_act_scale[first_scale + scale_row, k_tile]
                cute.arch.barrier(barrier_id=1, number_of_threads=self.math_threads)
            accumulator.fill(0.0)
            for k_tile in cutlass.range(self.num_k, unroll=8):
                stage = cute.arch.make_warp_uniform(stage)
                cute.arch.mbarrier_wait(full + stage, phase)
                grad_lo, grad_hi = s_grad_scale[row_lo, stage], s_grad_scale[row_lo + 8, stage]
                warpgroup.fence()
                for mma_k in cutlass.range_constexpr(BLOCK_K // 32):
                    a, b = a_desc[None, None, mma_k, stage], b_desc[None, None, mma_k, stage]
                    mma.set(warpgroup.Field.ACCUMULATE, mma_k != 0)
                    cute.gemm(mma, partial, a, b, partial)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                if cutlass.const_expr(self.rowwise):
                    for group in cutlass.range_constexpr(self.block_n // 8):
                        col = group * 8 + col_pair
                        b_lo, b_hi = s_act_scale[col, stage], s_act_scale[col + 1, stage]
                        scales = (grad_lo * b_lo, grad_lo * b_hi, grad_hi * b_lo, grad_hi * b_hi)
                        self.promote(accumulator, partial_flat, group, scales)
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
                if cutlass.const_expr(not self.rowwise):
                    b_lo = s_act_scale[k_tile, 0]
                    b_hi = b_lo
                    if cutlass.const_expr(not self.uniform_scale):
                        if former * 8 < active_cols:
                            b_hi = s_act_scale[k_tile, 1]
                    lo, hi = grad_lo * b_lo, grad_hi * b_lo
                    lo_next, hi_next = grad_lo * b_hi, grad_hi * b_hi
                    for group in cutlass.range_constexpr(self.block_n // 8):
                        a, b = lo, hi
                        if cutlass.const_expr(not self.uniform_scale):
                            first = group < former
                            a, b = select_(first, lo, lo_next), select_(first, hi, hi_next)
                        self.promote(accumulator, partial_flat, group, (a, a, b, b))
                stage, phase = self.advance_stage(stage, phase)
            self.store_tile(tidx, accumulator, s_out, out, tile_m, tile_n)
            cute.arch.sync_warp()

    @cute.jit
    def promote(self, accumulator, partial, group: cutlass.Constexpr, scales: tuple):
        for entry in cutlass.range_constexpr(4):
            idx = group * 4 + entry
            product, scale = partial[idx].ir_value(), scales[entry].ir_value()
            accumulator[idx] = Float32(math.fma(product, scale, accumulator[idx].ir_value()))

    @cute.jit
    def store_tile(self, tidx, accumulator, s_out, out, tile_m, tile_n):
        if tidx == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
        row_lo = tidx // 32 * 16 + tidx % 32 // 4
        col_pair = tidx % 4 * 2
        for group in cutlass.range_constexpr(self.block_n // 8):
            col = col_pair + group * 8
            base = s_out.iterator + row_lo * self.block_n + col
            layout = cute.make_layout((2, 2), stride=(1, 8 * self.block_n))
            tile = cute.make_tensor(base, layout)
            values = cute.make_tensor(accumulator.iterator + group * 4, cute.make_layout((2, 2)))
            values.store(values.load() + Float32(0))
            cute.autovec_copy(values, tile)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
        if tidx == 0:
            coords = [tile_n * self.block_n, tile_m * self.block_m]
            nvvm.cp_async_bulk_tensor_global_shared_cta(out.get_ptr(), s_out.iterator, coords)
            cute.arch.cp_async_bulk_commit_group()


def fp8_wgrad_sm90(grad, grad_scale, activation, activation_scale, out, *, num_sms):
    """
    Write the fresh FP32 Hopper weight gradient with one scale product per K block.
    """
    M, K = grad.shape
    N, num_k = activation.shape[0], divide_up(K, BLOCK_K)
    rowwise = activation_scale.shape == (N, num_k)
    grad_scale = to_mn_major(grad_scale)
    if rowwise:
        activation_scale = to_mn_major(activation_scale)
    tensors = (grad, grad_scale, activation, activation_scale, out)
    key = (M, N, K, num_sms, rowwise, tuple(tensor.stride() for tensor in tensors))
    compiled = CACHE.get(key)
    if compiled is None:
        dtypes = (Float8E4M3FN, Float32, Float8E4M3FN, Float32, Float32)
        operands = []
        for idx, (dtype, tensor) in enumerate(zip(dtypes, tensors)):
            if idx == 3 and not rowwise:
                operands.append(fake(dtype, tuple(tensor.shape), tensor.stride(), 4))
            else:
                dims = tensor.shape
                shape = tuple(cute.sym_int32() if dim == 1 else dim for dim in dims)
                operands.append(fake(dtype, shape, tensor.stride()))
        operation = WeightGradient(M, N, K, num_sms, rowwise)
        compiled = cute.compile(operation, *operands, fake_stream(), options="--enable-tvm-ffi")
        CACHE[key] = compiled
    compiled(*tensors)
