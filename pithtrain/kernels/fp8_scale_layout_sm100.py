import torch
from tirx_kernels import tirx_lite as txl

from pithtrain.kernels.fp8_scale_layout import fp8_packed_scale_like

__all__ = ["packed_scale_buffer", "packed_scale_bytes", "store_packed_scale_byte"]


def packed_scale_buffer(rows, blocks, device):
    """
    Allocate the byte storage and its logical MN-major int32 DeepGEMM view.
    """
    packed = fp8_packed_scale_like(rows, blocks, device)
    return packed_scale_bytes(packed), packed


def packed_scale_bytes(packed):
    """
    View all the allocated words, including padded rows, as one contiguous byte vector.
    """
    rows, words = packed.shape
    return packed.as_strided(((rows + 3) // 4 * 4 * words,), (1,)).view(torch.uint8)


def store_packed_scale_byte(out, row, block, rows, blocks, scale_bits):
    """
    Store an E8M0 exponent at the byte position for this row and 128-element block.
    """
    padded_rows = (txl.cast(rows, "int64") + 3) // 4 * 4
    offset = ((block // 4) * padded_rows + txl.cast(row, "int64")) * 4 + block % 4
    exponent = txl.cast(txl.shift_right(scale_bits, txl.uint32(23)), "uint8")
    txl.ptx.st.global_.b8(out.ptr_to([offset]), exponent)
    with txl.if_(block + 1 == blocks), txl.then_():
        for pad in (1, 2, 3):
            with txl.if_(block % 4 + pad < 4), txl.then_():
                txl.ptx.st.global_.b8(out.ptr_to([offset + pad]), txl.uint8(0))
