"""
The MN-major 1x128 FP8 scale layout DeepGEMM's SM90 GEMMs read without a transpose kernel: a (mn,
sf_k) fp32 scale with strides (1, align(mn, 4)), each K block a contiguous column padded to 16
bytes. The SM90 quantization kernels write it directly; 128x128 weight scales stay row-major.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["act_scale_like", "is_mn_major", "mn_major_scale", "mn_pad", "to_mn_major"]


def mn_pad(mn: int) -> int:
    """
    Row count of one MN-major column: mn rounded up to 16 bytes of fp32.
    """
    return (mn + 3) & ~3


def mn_major_scale(mn: int, sf_k: int, device: torch.device) -> torch.Tensor:
    """
    Uninitialized fp32 (mn, sf_k) scale on device in the MN-major layout.
    """
    return torch.empty_strided((mn, sf_k), (1, mn_pad(mn)), dtype=torch.float32, device=device)


def is_mn_major(sf: torch.Tensor) -> bool:
    """
    Whether sf is a 2-D scale in the MN-major layout.
    """
    return sf.dim() == 2 and sf.stride(0) == 1 and sf.stride(1) == mn_pad(sf.shape[0])


def to_mn_major(sf: torch.Tensor) -> torch.Tensor:
    """
    The scale in the MN-major layout with a 16-byte base and full padded columns for TMA.
    """
    mn, sf_k = sf.shape
    padded_mn = mn_pad(mn)
    storage_end = sf.storage_offset() + padded_mn * sf_k
    if is_mn_major(sf) and sf.data_ptr() % 16 == 0 and storage_end * sf.element_size() <= sf.untyped_storage().nbytes():
        return sf
    out = torch.empty((sf_k, padded_mn), dtype=torch.float32, device=sf.device).T[:mn]
    out.copy_(sf)
    return out


def act_scale_like(mn: int, sf_k: int, device: torch.device) -> torch.Tensor:
    """
    Uninitialized fp32 (mn, sf_k) tensor on device (meta included) with the strides this library's
    quantization ops give a 1x128 activation scale (fp8_quant_act / fp8_quant_grad: MN-major padded
    to 16 bytes per column on SM90, column-major (strides (1, mn)) on SM100), for fake and meta
    implementations. The architecture is the one probed at import, not that of device.
    """
    match ARCH_MAJOR:
        case 9:
            return mn_major_scale(mn, sf_k, device)
        case 10:
            return torch.empty((sf_k, mn), dtype=torch.float32, device=device).T
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
