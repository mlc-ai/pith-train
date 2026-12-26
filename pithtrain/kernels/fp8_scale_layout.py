"""
Layout and allocation for FP32 1x128 activation scales. SM90 stores contiguous columns padded
to 16 bytes with strides (1, align(num_rows, 4)). SM100 stores unpadded contiguous columns.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["act_scale_like", "fp8_packed_scale_like", "is_mn_major", "mn_major_scale", "mn_pad", "to_mn_major"]


def fp8_packed_scale_like(rows: int, blocks: int, device: torch.device) -> torch.Tensor:
    """
    Allocate an SM100 DeepGEMM MN-major int32 scale for the given number of 128-element blocks.
    """
    aligned_rows = (rows + 3) // 4 * 4
    return torch.empty(((blocks + 3) // 4, aligned_rows), dtype=torch.int32, device=device)[:, :rows].T


def mn_pad(num_rows: int) -> int:
    """
    Row count of one MN-major column: num_rows rounded up to 16 bytes of fp32.
    """
    return (num_rows + 3) & ~3


def mn_major_scale(num_rows: int, num_k_blocks: int, device: torch.device) -> torch.Tensor:
    """
    Uninitialized fp32 (num_rows, num_k_blocks) scale on device in the MN-major layout.
    """
    return torch.empty_strided((num_rows, num_k_blocks), (1, mn_pad(num_rows)), dtype=torch.float32, device=device)


def is_mn_major(scale: torch.Tensor) -> bool:
    """
    Whether scale is a 2-D scale in the MN-major layout.
    """
    return scale.dim() == 2 and scale.stride(0) == 1 and scale.stride(1) == mn_pad(scale.shape[0])


def to_mn_major(scale: torch.Tensor) -> torch.Tensor:
    """
    The scale in the MN-major layout for TMA, with an aligned base and full padded columns.
    """
    num_rows, num_k_blocks = scale.shape
    padded_rows = mn_pad(num_rows)
    storage_end = scale.storage_offset() + padded_rows * num_k_blocks
    if is_mn_major(scale) and scale.data_ptr() % 16 == 0 and storage_end * scale.element_size() <= scale.untyped_storage().nbytes():
        return scale
    out = torch.empty((num_k_blocks, padded_rows), dtype=torch.float32, device=scale.device).T[:num_rows]
    out.copy_(scale)
    return out


def act_scale_like(num_rows: int, num_k_blocks: int, device: torch.device) -> torch.Tensor:
    """
    Uninitialized FP32 (num_rows, num_k_blocks) scale on device, including meta.
    Matches fp8_quant_act and fp8_quant_grad: 16-byte column padding on SM90 and
    strides (1, num_rows) on SM100. Uses the architecture probed at import.
    """
    match ARCH_MAJOR:
        case 9:
            return mn_major_scale(num_rows, num_k_blocks, device)
        case 10:
            return torch.empty((num_k_blocks, num_rows), dtype=torch.float32, device=device).T
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
