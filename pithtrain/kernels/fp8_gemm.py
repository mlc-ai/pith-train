"""
Every 1x128 activation scale is fp32 of logical shape (rows, ceil(K / 128)) with unspecified strides
(MN-major on SM90; on SM100 column-major from fp8_quant_act / fp8_quant_grad, row-major from the
grouped and fused quantizations); the GEMMs take either.
"""

import deep_gemm
import torch

from pithtrain.kernels.arch import ARCH_MAJOR
from pithtrain.kernels.fp8_rowwise_blockwise_transpose import fp8_quant_act
from pithtrain.kernels.fp8_rowwise_kmajor import fp8cast_rowwise_kmajor
from pithtrain.kernels.fp8_rowwise_transpose import fp8_quant_grad
from pithtrain.kernels.fp8_wgrad import fp8_pack_dense_backward_scales, fp8_wgrad

__all__ = ["fp8_channels_as_rows", "fp8_dense_scale_packing_supported", "fp8_pack_dense_weight_scale", "fp8_pack_dense_activation_scale", "fp8_gemm_fwd", "fp8_gemm_bwd", "fp8_fused_experts_supported", "fp8_gemm_nt", "fp8_grouped_wgrad_empty", "fp8_grouped_gemm", "k_grouped_fp8_gemm", "k_grouped_safe_size", "fp8_group_indices", "fp8_quant_grouped"]


def fp8_dense_scale_packing_supported() -> bool:
    """
    Whether the dense FP8 GEMM accepts prepacked E8M0 operand scales.
    """
    return ARCH_MAJOR == 10


def fp8_pack_dense_weight_scale(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """
    Pack a FP32 128x128 scale grid for an E4M3 weight of shape (rows, cols) on SM100.
    Returns the new MN-major int32 E8M0 operand DeepGEMM otherwise builds at each call.
    The weight's 128-row scale is replicated per row without changing its value.
    """
    return deep_gemm.transform_sf_into_required_layout(scale, rows, cols, (128, 128))


def fp8_pack_dense_activation_scale(scale: torch.Tensor) -> torch.Tensor:
    """
    Pack a FP32 (M, ceil(K / 128)) rowwise activation scale for E4M3 DeepGEMM on SM100.
    Returns E8M0 packed four bytes per int32, with MN-major TMA-aligned strides.
    """
    return deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(scale)


def fp8_gemm_nt(a_fp8: torch.Tensor, a_scale: torch.Tensor, b_fp8: torch.Tensor, b_scale: torch.Tensor, M: int, N: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    out = a @ b.T, fresh, fp32 accumulation. dtype must be bf16 (DeepGEMM on SM90 rejects others).

    - a_fp8: e4m3 (M, K) row-major, or as fp8_channels_as_rows returns it; a_scale: its 1x128
      scale, fp32 (M, ceil(K / 128)), any strides, or the packed int32 layout from
      fp8_pack_dense_activation_scale on SM100.
    - b_fp8: e4m3 (N, K) row-major; b_scale: its 128x128 scale, fp32 (ceil(N / 128), ceil(K / 128))
      row-major, as fp8_quant_weight returns it. On SM100 it can instead be the int32 E8M0
      layout from fp8_pack_dense_weight_scale.
    """
    out = torch.empty((M, N), device=device, dtype=dtype)
    deep_gemm.fp8_fp4_gemm_nt((a_fp8, a_scale), (b_fp8, b_scale), out, disable_ue8m0_cast=a_scale.dtype == b_scale.dtype == torch.int32)
    return out


def fp8_channels_as_rows(x_ch: torch.Tensor, x_ch_scale: torch.Tensor, num_rows: int, num_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The per-channel pair of fp8_quant_grouped (or of a fused quantization op) over a single group
    of num_rows rows and num_channels channels, as the a operand of fp8_gemm_nt with the channels
    as rows: (e4m3 (num_channels, num_rows), 1x128 scale (num_channels, num_rows / 128)). Views, no
    copy: SM90's K-major data as it lies, SM100's (num_rows, num_channels) data transposed (the
    MN-major operand DeepGEMM's SM100 GEMM reads). Packed SM100 scales retain their int32 layout.
    """
    match ARCH_MAJOR:
        case 9:
            return x_ch.view(num_channels, num_rows), x_ch_scale
        case 10:
            return x_ch.view(num_rows, num_channels).T, x_ch_scale.T
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_gemm_fwd(input_2d: torch.Tensor, weight_fp8: torch.Tensor, scale_weight: torch.Tensor, *, packed: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward FP8 linear y = x @ W.T, returning (output, input_t_fp8, scale_input_t).

    - input_2d: x, bf16 (M, K), quantized rowwise 1x128.
    - weight_fp8, scale_weight: W, e4m3 (N, K) with its 128x128 scale, as
      fp8_quant_weight returns it.
    - output: fresh (M, N) in input_2d's dtype.
    - input_t_fp8, scale_input_t: x.T (K, M) e4m3 quantized per 128x128 tile, scale fp32
      (ceil(K / 128), ceil(M / 128)) row-major; the activation operand of fp8_gemm_bwd. With
      packed=True on SM100, the activation quantizer produces packed MN-major E8M0 scales.
    """
    M, N = input_2d.shape[0], weight_fp8.shape[0]
    input_fp8, scale_input, input_t_fp8, scale_input_t = fp8_quant_act(input_2d, packed=packed)
    output = fp8_gemm_nt(input_fp8, scale_input, weight_fp8, scale_weight, M, N, input_2d.device, input_2d.dtype)
    return output, input_t_fp8, scale_input_t


def fp8_gemm_bwd(grad_2d: torch.Tensor, weight_t_fp8: torch.Tensor, scale_weight_t: torch.Tensor, input_t_fp8: torch.Tensor, scale_input_t: torch.Tensor, k: int, main_grad: torch.Tensor | None = None, quantized_grad: tuple[torch.Tensor, ...] | None = None, accumulate: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Backward FP8 linear of y = x @ W.T, returning (grad_input, weight_grad).

    - grad_2d: the gradient of y, bf16 (M, N).
    - weight_t_fp8, scale_weight_t: W.T, e4m3 (k, N) with its 128x128 scale (the transpose
      pair of fp8_quant_weight).
    - input_t_fp8, scale_input_t: x.T (k, M) blockwise, as fp8_gemm_fwd returns them.
    - k: the input features.
    - grad_input = grad @ W, fresh (M, k); weight_grad = grad.T @ x, fresh (N, k) (not accumulated);
      both in grad_2d's dtype by default. With a dedicated FP32 main_grad, write the weight
      gradient there (add to it in place if accumulate is true) and return None for it.
    - quantized_grad: optional prequantized fp8_quant_grad operands with identical scales.
    """
    M, N = grad_2d.shape
    packed = scale_input_t.dtype == torch.int32
    if quantized_grad is None:
        quantized_grad = fp8_quant_grad(grad_2d, packed=packed)
    grad_fp8, scale_grad, grad_t_fp8, scale_grad_t = quantized_grad
    if ARCH_MAJOR == 10 and not packed and M and N and k:
        scale_grad, scale_grad_t, scale_input_t = fp8_pack_dense_backward_scales(scale_grad, scale_grad_t, scale_input_t, k)
    grad_input = fp8_gemm_nt(grad_fp8, scale_grad, weight_t_fp8, scale_weight_t, M, k, grad_2d.device, grad_2d.dtype)
    if main_grad is not None:
        fp8_wgrad(grad_t_fp8, scale_grad_t, input_t_fp8, scale_input_t, main_grad, accumulate)
        return grad_input, None
    weight_grad = fp8_gemm_nt(grad_t_fp8, scale_grad_t, input_t_fp8, scale_input_t, N, k, grad_2d.device, grad_2d.dtype)
    return grad_input, weight_grad


def m_grouped_fp8_gemm_nt(a, b, out, grouped_mm_offs, M, group_indices=None):
    """
    SM90 branch of fp8_grouped_gemm: DeepGEMM's m-grouped contiguous FP8 GEMM into out. SM100 never
    calls it; fp8_grouped_gemm runs fp8_grouped_gemm_sm100 there (the m-grouped forward and dgrad).
    """
    if group_indices is None:
        group_indices = fp8_group_indices(grouped_mm_offs, M)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, out, group_indices)


K_GROUPED_MAX_ROWS = 65536
"""
Rows per call of DeepGEMM's SM90 k-grouped FP8 GEMM: it fails to launch (CUDA_ERROR_INVALID_VALUE)
once all groups' rows reach 116224, which imbalanced routing reaches, so larger calls are split.
"""


def pad_k_major_channels(x: tuple[torch.Tensor, torch.Tensor], group_rows: list, num_padded_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    A K-major grouped operand (flat data of (N, k_g) row-major blocks, scales (N, rows / 128))
    re-laid out with num_padded_channels >= N; the extra channels are zero data with unit scales.
    """
    data, scale = x
    num_channels, num_blocks = scale.shape
    num_rows = sum(group_rows)
    out = data.new_zeros(num_padded_channels * num_rows)
    row_start = 0
    for num_group_rows in group_rows:
        if num_group_rows:
            row_end = row_start + num_group_rows
            out_block = out[row_start * num_padded_channels : row_end * num_padded_channels].view(num_padded_channels, num_group_rows)
            out_block[:num_channels].copy_(data[row_start * num_channels : row_end * num_channels].view(num_channels, num_group_rows))
        row_start += num_group_rows
    out_scale = torch.ones((num_blocks, num_padded_channels), device=scale.device, dtype=scale.dtype).T
    out_scale[:num_channels].copy_(scale)
    return out, out_scale


def k_grouped_runs_transposed(M: int, N: int) -> bool:
    """
    Whether the SM90 k-grouped FP8 GEMM of an (M, N) output runs transposed (see k_grouped_call).
    """
    return -(-M // 128) % 2 == 1 and -(-N // 128) % 2 == 0


def k_grouped_call(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor, group_rows: list, group_rows_tensor: torch.Tensor) -> None:
    """
    One deep_gemm.k_grouped_fp8_gemm_nt_contiguous call accumulating into out, made safe from a
    DeepGEMM SM90 deadlock: the kernel runs 2-CTA clusters along M (block_m = 128, cluster_m = 2)
    and never finishes when ceil(M / 128) * ceil(N / block_n) is odd, M being the first operand's
    channels (e.g. (M, N) = (2880, 2880), (2880, 1024), (5760, 2880) hang). An even M-block count is
    always safe, so when a's is odd the call computes the transposed product b a^T if b's is even,
    and otherwise pads a's channels to a multiple of 256 with zeros.
    """
    M, N = a[1].shape[0], b[1].shape[0]
    if -(-M // 128) % 2 == 0:
        deep_gemm.k_grouped_fp8_gemm_nt_contiguous(a, b, out, group_rows, group_rows_tensor, c=out)
    elif k_grouped_runs_transposed(M, N):
        # fp8_grouped_wgrad_empty stores out transposed for this case, so it accumulates in place.
        out_t = out.transpose(1, 2)
        if out_t.is_contiguous():
            deep_gemm.k_grouped_fp8_gemm_nt_contiguous(b, a, out_t, group_rows, group_rows_tensor, c=out_t)
            return
        out_t = out_t.contiguous()
        deep_gemm.k_grouped_fp8_gemm_nt_contiguous(b, a, out_t, group_rows, group_rows_tensor, c=out_t)
        out.copy_(out_t.transpose(1, 2))
    else:
        M_padded = -(-M // 256) * 256
        out_padded = out.new_zeros((out.shape[0], M_padded, out.shape[2]))
        out_padded[:, :M].copy_(out)
        a_padded = pad_k_major_channels(a, group_rows, M_padded)
        deep_gemm.k_grouped_fp8_gemm_nt_contiguous(a_padded, b, out_padded, group_rows, group_rows_tensor, c=out_padded)
        out.copy_(out_padded[:, :M])


def k_grouped_fp8_gemm_nt(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor, group_rows: list, group_rows_tensor: torch.Tensor) -> None:
    """
    Accumulates into out in calls of at most K_GROUPED_MAX_ROWS rows. Runs of whole groups are
    contiguous slices of the K-major operands; a group longer than the limit is cut along k and
    accumulates chunk by chunk. Scale slices keep the parent's MN-major strides, so DeepGEMM reads
    them as is.
    """
    if sum(group_rows) <= K_GROUPED_MAX_ROWS:
        k_grouped_call(a, b, out, group_rows, group_rows_tensor)
        return
    channels = (a[1].shape[0], b[1].shape[0])

    def call_run(group_start: int, group_end: int, row_start: int, row_end: int, chunk: tuple[int, int] | None) -> None:
        """
        One k_grouped_call over groups [group_start, group_end), which span rows
        [row_start, row_end). With a chunk, process just that row range within its group.
        """
        operands = []
        for (data, scale), num_channels in zip((a, b), channels):
            if chunk is None:
                data, scale = data[row_start * num_channels : row_end * num_channels], scale[:, row_start // 128 : row_end // 128]
            else:
                num_group_rows = row_end - row_start
                chunk_start, chunk_end = chunk
                data = data[row_start * num_channels : row_end * num_channels].view(num_channels, num_group_rows)[:, chunk_start:chunk_end].contiguous().view(-1)
                scale = scale[:, (row_start + chunk_start) // 128 : (row_start + chunk_end) // 128]
            operands.append((data, scale))
        run_group_rows = group_rows[group_start:group_end] if chunk is None else [chunk[1] - chunk[0]]
        run_group_rows_tensor = group_rows_tensor[group_start:group_end] if chunk is None else torch.tensor(run_group_rows, dtype=group_rows_tensor.dtype, device=group_rows_tensor.device)
        out_slice = out[group_start:group_end]
        k_grouped_call(operands[0], operands[1], out_slice, run_group_rows, run_group_rows_tensor)

    # A run is the groups since group_start (from row_start); group_row_start is group_idx's first row.
    group_start, row_start, group_row_start = 0, 0, 0
    for group_idx, num_group_rows in enumerate(group_rows):
        group_row_end = group_row_start + num_group_rows
        if num_group_rows > K_GROUPED_MAX_ROWS:
            if group_idx > group_start:
                call_run(group_start, group_idx, row_start, group_row_start, None)
            for chunk_start in range(0, num_group_rows, K_GROUPED_MAX_ROWS):
                call_run(group_idx, group_idx + 1, group_row_start, group_row_end, (chunk_start, min(chunk_start + K_GROUPED_MAX_ROWS, num_group_rows)))
            group_start, row_start = group_idx + 1, group_row_end
        elif group_row_end - row_start > K_GROUPED_MAX_ROWS:
            call_run(group_start, group_idx, row_start, group_row_start, None)
            group_start, row_start = group_idx, group_row_start
        group_row_start = group_row_end
    if len(group_rows) > group_start:
        call_run(group_start, len(group_rows), row_start, group_row_start, None)


def k_grouped_fp8_gemm(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor, group_rows: list, group_rows_tensor: torch.Tensor) -> None:
    """
    FP8 grouped weight gradient, accumulated in place: out[g] += a_g^T b_g in FP32 for each group g.

    - out: fp32 (G, N, K), contiguous or as fp8_grouped_wgrad_empty returns it.
    - a, b: the per-channel FP8 data and scales (x_ch_fp8, x_ch_scale) of fp8_quant_grouped (or
      of the fused quantization ops) of the grad_output (N channels) and of the input (K channels),
      over the same grouped rows.
    - group_rows (host list) and group_rows_tensor (int32, device): per-group row counts, multiples of 128.
    - Either operand may have more channels than out (zero-padded, as the fused ops' padded=True
      writes it); the extra channels are dropped. Only the SM90 fused ops produce such operands.
    """
    match ARCH_MAJOR:
        case 9:
            G, N, K = out.shape
            num_a_channels, num_b_channels = a[1].shape[0], b[1].shape[0]
            if (num_a_channels, num_b_channels) == (N, K):
                k_grouped_fp8_gemm_nt(a, b, out, group_rows, group_rows_tensor)
                return
            if num_a_channels % 256 != 0 and num_b_channels % 256 == 0:
                out_padded = torch.zeros((G, num_b_channels, num_a_channels), device=out.device, dtype=torch.float32)
                k_grouped_fp8_gemm_nt(b, a, out_padded, group_rows, group_rows_tensor)
                out.add_(out_padded[:, :K, :N].transpose(1, 2))
            else:
                out_padded = torch.zeros((G, num_a_channels, num_b_channels), device=out.device, dtype=torch.float32)
                k_grouped_fp8_gemm_nt(a, b, out_padded, group_rows, group_rows_tensor)
                out.add_(out_padded[:, :N, :K])
        case 10:
            from pithtrain.kernels.fp8_grouped_gemm_sm100 import k_grouped_fp8_gemm_sm100
            k_grouped_fp8_gemm_sm100((a[0], a[1].contiguous()), (b[0], b[1].contiguous()), out, group_rows, group_rows_tensor)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_grouped_wgrad_empty(size: torch.Size, device: torch.device) -> torch.Tensor:
    """
    Uninitialized fp32 main_grad of shape size for an FP8 grouped weight (G, N, K), laid out so
    k_grouped_fp8_gemm accumulates into it in place: a transposed view of (G, K, N) storage where
    SM90 computes the product transposed, otherwise contiguous.
    """
    if len(size) == 3 and ARCH_MAJOR == 9:
        G, N, K = size
        if k_grouped_runs_transposed(N, K):
            return torch.empty((G, K, N), dtype=torch.float32, device=device).transpose(1, 2)
    return torch.empty(size, dtype=torch.float32, device=device)


def fp8_fused_experts_supported() -> bool:
    """
    Whether the fused FP8 expert ops run on this device (the activation-fused quantizations,
    scatter_quant, the fused dense SwiGLU MLP): True on SM90 and SM100.
    """
    return ARCH_MAJOR in (9, 10)


def fp8_quant_grouped(x: torch.Tensor, grouped_mm_offs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FP8 operands of a grouped-GEMM input from one read: (x_fp8, x_scale, x_ch_fp8, x_ch_scale).

    - x: bf16 (M, K) contiguous, rows grouped by expert, each group padded to a multiple of 128
      rows; grouped_mm_offs: int32 cumulative group ends (last = M). SM90 also takes fp16 or fp32
      x with any strides and base alignment, and int64 or non-contiguous offsets.
    - x_fp8 e4m3 (M, K), x_scale fp32 (M, ceil(K / 128)): rowwise 1x128, the a operand of
      fp8_grouped_gemm.
    - x_ch_fp8, x_ch_scale: per-channel (128 rows x 1 within each group), the operand of
      k_grouped_fp8_gemm. SM90: K-major per group (group g's (K, group_rows[g]) row-major block flat at
      offs[g-1] * K), scale (K, M / 128). SM100: (M, K), scale (M / 128, K).

    Per 128-element block, scale = the power of two at or above max(amax, 1e-4) / 448 (at least
    2^-126) and fp8 = e4m3_satfinite(x / scale), for blocks without NaN and with a finite amax. An
    infinite amax gives scale inf on SM90 and 2^127 on SM100. On SM90 a block holding NaN gets the
    scale bits 0x80000000 and fp8 = e4m3_satfinite(x * r) with r the bits 0xFF000000 (its amax
    compares |x| bit patterns, where NaN is largest).
    """
    match ARCH_MAJOR:
        case 9:
            return fp8cast_rowwise_kmajor(x, grouped_mm_offs)
        case 10:
            from pithtrain.kernels.fp8_rowwise_colwise_sm100 import fp8_quant_grouped_sm100
            return fp8_quant_grouped_sm100(x, grouped_mm_offs)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_grouped_gemm(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor], N: int, grouped_mm_offs: torch.Tensor, group_indices: torch.Tensor | None = None) -> torch.Tensor:
    """
    m-grouped FP8 GEMM into a fresh bf16 (M, N) tensor: rows [offs[g-1], offs[g]) are
    a_g @ b[g].T, fp32 accumulation.

    - a: (fp8 (M, K), 1x128 scale (M, ceil(K / 128))) as fp8_quant_grouped returns them.
    - b: (fp8 (G, N, K), 128x128 scale (G, ceil(N / 128), ceil(K / 128))) as
      fp8_quant_weight_grouped returns them.
    - grouped_mm_offs: int32 (G,) cumulative group ends, each group a multiple of 128 rows.
    - group_indices: optional hint from fp8_group_indices, computed when None.
    """
    match ARCH_MAJOR:
        case 9:
            M = a[0].shape[0]
            out = torch.empty((M, N), device=a[0].device, dtype=torch.bfloat16)
            m_grouped_fp8_gemm_nt(a, b, out, grouped_mm_offs, M, group_indices=group_indices)
            return out
        case 10:
            from pithtrain.kernels.fp8_grouped_gemm_sm100 import fp8_grouped_gemm_sm100
            # The TIRx kernel reads row-major scales; a fused op's MN-major scale is copied.
            return fp8_grouped_gemm_sm100((a[0], a[1].contiguous()), b, N, grouped_mm_offs)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def k_grouped_safe_size(N: int) -> int:
    """
    Channel count (a multiple of 256) to lay out a k-grouped wgrad operand with so DeepGEMM's SM90
    k-grouped GEMM can take it as the first operand without the 2-CTA deadlock (see k_grouped_call).
    """
    return -(-N // 256) * 256


def fp8_group_indices(grouped_mm_offs: torch.Tensor, M: int) -> torch.Tensor | None:
    """
    The group-id hint of fp8_grouped_gemm, reusable by every m-grouped GEMM over the same rows;
    None on SM100, which takes none.

    On SM90: int32 (M,) per-row group ids, e.g. grouped_mm_offs = [128, 256, 384, 512] gives
    [0, ..., 1, ..., 2, ..., 3, ...]; rows at or past the last offset get the last group.
    """
    if ARCH_MAJOR != 9:
        return None
    from pithtrain.kernels.group_indices_sm90 import group_indices, supports_group_indices
    if supports_group_indices(grouped_mm_offs, M):
        return group_indices(grouped_mm_offs, M)
    row_indices = torch.arange(M, device=grouped_mm_offs.device)
    group_ids = torch.searchsorted(grouped_mm_offs, row_indices, right=True).to(torch.int32)
    group_ids.clamp_(max=grouped_mm_offs.shape[0] - 1)
    return group_ids
