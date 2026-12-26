import functools

import deep_gemm
import torch
import tvm_tirx
from tirx_kernels import tirx_lite as txl

__all__ = ["fp8_wgrad_sm100", "fp8_pack_dense_backward_scales_sm100"]

TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": {"compiler": "nvcc", "target_format": "cubin"}}})
THREADS = 128


def pack_scale_tile(scale, out, rows, cols, stride_row, stride_col, cta, group_size):
    """
    Pack four exponent bytes per value. The compact operand shares a scale across 128 rows.
    """
    index = cta * THREADS + txl.thread_id()
    aligned_rows = (rows + 3) // 4 * 4
    row, word_col = index % aligned_rows, index // aligned_rows
    with txl.if_(word_col * 4 < cols), txl.then_():
        word = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.if_(row < rows), txl.then_():
            scale_row = row // group_size
            for byte in range(4):
                col = 4 * word_col + byte
                with txl.if_(col < cols), txl.then_():
                    bits = txl.local_scalar("uint32")
                    txl.ptx.ld.global_.b32(bits, scale.ptr_to([scale_row * stride_row + col * stride_col]))
                    exponent = txl.bitwise_and(txl.shift_right(bits, txl.uint32(23)), txl.uint32(255))
                    txl.assign(word, txl.bitwise_or(word, txl.shift_left(exponent, txl.uint32(8 * byte))))
        txl.ptx.st.global_.b32(out.ptr_to([index]), word)


@functools.cache
def backward_scale_packer():
    """
    Retain the executable and its entry function.
    """
    @txl.kernel()
    def fp8_pack_dense_backward_scales(row: txl.Tensor((txl.int64(),), txl.f32), transposed: txl.Tensor((txl.int64(),), txl.f32), compact: txl.Tensor((txl.int64(),), txl.f32), row_out: txl.Tensor((txl.int64(),), txl.i32), transposed_out: txl.Tensor((txl.int64(),), txl.i32), compact_out: txl.Tensor((txl.int64(),), txl.i32), row_rows: txl.int32, row_cols: txl.int32, row_s0: txl.int64, row_s1: txl.int64, transposed_rows: txl.int32, transposed_cols: txl.int32, transposed_s0: txl.int64, transposed_s1: txl.int64, compact_rows: txl.int32, compact_cols: txl.int32, compact_s0: txl.int64, compact_s1: txl.int64, row_ctas: txl.int32, transposed_ctas: txl.int32, total_ctas: txl.int32):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=total_ctas, block=THREADS))
        cta = txl.cta_id()
        compact_start = row_ctas + transposed_ctas
        with txl.if_(cta < row_ctas), txl.then_():
            pack_scale_tile(row, row_out, row_rows, row_cols, row_s0, row_s1, cta, 1)
        with txl.if_(txl.And(cta >= row_ctas, cta < compact_start)), txl.then_():
            pack_scale_tile(transposed, transposed_out, transposed_rows, transposed_cols, transposed_s0, transposed_s1, cta - row_ctas, 1)
        with txl.if_(cta >= compact_start), txl.then_():
            pack_scale_tile(compact, compact_out, compact_rows, compact_cols, compact_s0, compact_s1, cta - compact_start, 128)

    executable = fp8_pack_dense_backward_scales.compile(TARGET)
    return executable, executable["main"]


def fp8_pack_dense_backward_scales_sm100(row, transposed, compact, input_features):
    """
    Pack the two 1x128 gradient scales and the 128x128 activation transpose in one launch.
    All inputs are FP32. Outputs have the MN-major, TMA-aligned int32 layout of DeepGEMM.
    """
    def operand(scale, rows):
        cols = scale.shape[1]
        stride_row, stride_col = scale.stride()
        span = (scale.shape[0] - 1) * stride_row + (cols - 1) * stride_col + 1
        source = scale.as_strided((span,), (1,))
        out = torch.empty(((cols + 3) // 4, (rows + 3) // 4 * 4), device=scale.device, dtype=torch.int32)
        return source, out, (rows, cols, stride_row, stride_col)

    row_src, row_out, row_dims = operand(row, row.shape[0])
    transposed_src, transposed_out, transposed_dims = operand(transposed, transposed.shape[0])
    compact_src, compact_out, compact_dims = operand(compact, input_features)
    row_ctas, transposed_ctas, compact_ctas = ((out.numel() + THREADS - 1) // THREADS for out in (row_out, transposed_out, compact_out))
    _, pack = backward_scale_packer()
    pack(row_src, transposed_src, compact_src, row_out.flatten(), transposed_out.flatten(), compact_out.flatten(), *row_dims, *transposed_dims, *compact_dims, row_ctas, transposed_ctas, row_ctas + transposed_ctas + compact_ctas)
    return row_out.T[: row.shape[0]], transposed_out.T[: transposed.shape[0]], compact_out.T[:input_features]


def fp8_wgrad_sm100(grad, grad_scale, activation, activation_scale, out, accumulate):
    """
    Run the Blackwell FP8 wgrad GEMM directly into an FP32 buffer.
    """
    deep_gemm.fp8_fp4_gemm_nt((grad, grad_scale), (activation, activation_scale), out, c=out if accumulate else None, disable_ue8m0_cast=grad_scale.dtype == activation_scale.dtype == torch.int32)
