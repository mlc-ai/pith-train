"""
FP32 DeltaNet gate arithmetic shared by the SM100 activation and gradient quantizers.
"""

import functools

import torch
import tirx_kernels.tirx_lite as txl
import tvm_tirx

__all__ = ["DELTA_GATE_TARGET", "delta_gate_chunk", "delta_gate_inverse_rms", "delta_gate_load", "delta_gate_load_rms", "delta_gate_load_weight", "delta_gate_table"]


# PyTorch SiLU uses expf, so keep NVCC from substituting its fast approximation.
DELTA_GATE_TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": {"compiler": "nvcc", "target_format": "cubin", "nvcc": []}}})


def mul_rn(left, right):
    result = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(result, left, right)
    return result


def widen_word(word):
    return txl.reinterpret(word << txl.uint32(16), ty="float32"), txl.reinterpret(word & txl.uint32(0xFFFF0000), ty="float32")


def delta_gate_load(tensor, offset):
    """
    Load 16 adjacent bytes in four words.
    """
    words = txl.alloc_local([4], "uint32")
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], tensor.ptr_to([offset]))
    return words


def delta_gate_load_rms(inverse_rms, row_head):
    rms = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(rms, inverse_rms.ptr_to([row_head]))
    return rms


def delta_gate_load_weight(weight, dtype, col):
    if dtype == "bfloat16":
        words = delta_gate_load(weight, col)
        return tuple(value for i in range(4) for value in widen_word(words[i]))
    lo, hi = delta_gate_load(weight, col), delta_gate_load(weight, col + 4)
    return tuple(txl.reinterpret(words[i], ty="float32") for words in (lo, hi) for i in range(4))


def sum_four_squares(word0, word1):
    values = (*widen_word(word0), *widen_word(word1))
    return ((mul_rn(values[0], values[0]) + mul_rn(values[1], values[1])) + mul_rn(values[2], values[2])) + mul_rn(values[3], values[3])


def delta_gate_inverse_rms(lo, hi, eps):
    """
    Reproduce CUDA mean's FP32 summation of a 128-wide row. The eight lanes hold the 32
    four-element vectors as four groups of eight, with virtual lanes 2*i and 2*i+1 at lane i.
    """
    sums = txl.alloc_local([2], "float32")
    for pair in range(2):
        txl.assign(sums[pair], sum_four_squares(lo[2 * pair], lo[2 * pair + 1]) + sum_four_squares(hi[2 * pair], hi[2 * pair + 1]))
    peer = txl.local_scalar("uint32")
    for offset in (4, 2, 1):
        for pair in range(2):
            txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(sums[pair], ty="uint32"), txl.uint32(offset), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(sums[pair], sums[pair] + txl.reinterpret(peer, ty="float32"))
    rms = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.f32(rms, mul_rn(sums[0] + sums[1], txl.float32(1.0 / 128.0)) + eps)
    return rms


def gate_terms(gate, backward):
    one = txl.float32(1.0)
    denominator = one + txl.call_pure_extern("expf", -gate, ty=txl.float32)
    quotient = txl.local_scalar("float32")
    if not backward:
        txl.ptx.div.rn.f32(quotient, gate, denominator)
        return (quotient,)
    txl.ptx.div.rn.f32(quotient, one, denominator)
    factor = txl.local_scalar("float32")
    txl.ptx.fma.rn.f32(factor, gate, one - quotient, one)
    return quotient, factor


GATE_VALUES = 1 << 16
TABLE_THREADS = 256


@functools.cache
def gate_table_kernel(backward):
    columns = 2 if backward else 1

    @txl.kernel()
    def fp8_delta_gate_table(table: txl.Tensor((columns * GATE_VALUES,), txl.f32)):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GATE_VALUES // TABLE_THREADS, block=TABLE_THREADS))
        code = txl.cta_id() * TABLE_THREADS + txl.thread_id()
        gate = txl.reinterpret(txl.cast(code, "uint32") << txl.uint32(16), ty="float32")
        terms = gate_terms(gate, backward)
        for i in range(columns):
            txl.ptx.st.global_.f32(table.ptr_to([columns * code + i]), terms[i])

    executable = fp8_delta_gate_table.compile(DELTA_GATE_TARGET)
    return executable, executable["main"]


def delta_gate_table(device, backward):
    """
    Precompute the exact FP32 SiLU terms for every possible BF16 gate.
    """
    table = torch.empty(((2 if backward else 1) * GATE_VALUES,), dtype=torch.float32, device=device)
    gate_table_kernel(backward)[1](table)
    return table


def load_gate_terms(table, code, backward):
    if not backward:
        value = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(value, table.ptr_to([code]))
        return (value,)
    sigmoid, factor = txl.local_scalar("uint32"), txl.local_scalar("uint32")
    txl.ptx.ld.global_.v2.b32(sigmoid, factor, table.ptr_to([2 * code]))
    return txl.reinterpret(sigmoid, ty="float32"), txl.reinterpret(factor, ty="float32")


def mul_pair(left, right):
    result = txl.local_scalar("uint64")
    txl.ptx.mul.rn.f32x2(result, left, right)
    return result


def delta_gate_chunk(out, x_words, gate_words, weight, inverse_rms, table, grad_words=None):
    """
    Compute and BF16-round eight values before either FP8 reduction reads them.
    """
    backward = grad_words is not None
    pair = txl.cuda.make_float2
    if backward:
        rms_pair = pair(inverse_rms, inverse_rms)
    for idx in range(4):
        x_lo, x_hi = widen_word(x_words[idx])
        weight_lo, weight_hi = weight[2 * idx], weight[2 * idx + 1]
        code_lo, code_hi = gate_words[idx] & txl.uint32(0xFFFF), gate_words[idx] >> txl.uint32(16)
        gate_lo, gate_hi = load_gate_terms(table, code_lo, backward), load_gate_terms(table, code_hi, backward)
        if backward:
            values = mul_pair(mul_pair(pair(x_lo, x_hi), rms_pair), pair(weight_lo, weight_hi))
            values = mul_pair(pair(*widen_word(grad_words[idx])), values)
            values = mul_pair(mul_pair(values, pair(gate_lo[0], gate_hi[0])), pair(gate_lo[1], gate_hi[1]))
            lo, hi = txl.cuda.float2_x(values), txl.cuda.float2_y(values)
        else:
            lo = mul_rn(mul_rn(mul_rn(x_lo, inverse_rms), weight_lo), gate_lo[0])
            hi = mul_rn(mul_rn(mul_rn(x_hi, inverse_rms), weight_hi), gate_hi[0])
        txl.ptx.cvt.rn.bf16x2.f32(out[idx], hi, lo)
