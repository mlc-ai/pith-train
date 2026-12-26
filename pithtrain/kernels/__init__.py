"""
PithTrain's kernel library: __all__ is its interface, each name's docstring its contract.
"""

from pithtrain.kernels.bf16_expert_gemm import bf16_expert_down_dgrad, bf16_expert_gate_up_dgrad, bf16_expert_down_fwd, bf16_expert_gate_up_fwd, bf16_expert_down_wgrad, bf16_expert_gate_up_wgrad
from pithtrain.kernels.bf16_expert_slots import bf16_expert_gather_rows, bf16_expert_gather_sum, bf16_expert_group_slots, bf16_expert_segment_sum
from pithtrain.kernels.bf16_expert_support import bf16_experts_supported
from pithtrain.kernels.causal_conv1d import causal_conv1d_bwd, causal_conv1d_fwd, causal_conv1d_empty
from pithtrain.kernels.clamped_swiglu import clamped_swiglu_bwd, clamped_swiglu_fwd
from pithtrain.kernels.delta_matching import delta_matching_bwd, delta_matching_fwd, delta_matching_fwd_fake, delta_matching_supported
from pithtrain.kernels.ep_dispatch import ep_dispatch_recv_idx, ep_dispatch_send_idx
from pithtrain.kernels.flash_attn_memoize import memoized_launch
from pithtrain.kernels.fp8_clamped_swiglu_quant import fp8_clamped_swiglu_bwd, fp8_clamped_swiglu_kmajor, fp8_clamped_swiglu_rowwise
from pithtrain.kernels.fp8_gemm import fp8_channels_as_rows, fp8_dense_scale_packing_supported, fp8_pack_dense_weight_scale, fp8_pack_dense_activation_scale, fp8_gemm_fwd, fp8_gemm_bwd, fp8_fused_experts_supported, fp8_gemm_nt, fp8_grouped_wgrad_empty, fp8_grouped_gemm, k_grouped_fp8_gemm, fp8_group_indices, fp8_quant_grouped
from pithtrain.kernels.fp8_rowwise_blockwise_transpose import fp8_quant_act, fp8_quant_delta_gate, fp8_quant_swiglu
from pithtrain.kernels.fp8_rowwise_transpose import fp8_quant_delta_grad, fp8_quant_grad
from pithtrain.kernels.fp8_scale_layout import act_scale_like, fp8_packed_scale_like
from pithtrain.kernels.fp8_scatter_quant import scatter_quant
from pithtrain.kernels.fp8_silu_mul_quant import fp8_silu_mul_bwd, fp8_silu_mul_gu_bwd, fp8_silu_mul_fwd, fp8_silu_mul_gu_fwd
from pithtrain.kernels.fp8_weight_quant import fp8_pack_gathered_transpose, fp8_pack_transpose, fp8_scales, fp8_scales_multi, fp8_shard_amax, fp8_shard_amax_multi, fp8_shard_cast, fp8_quant_weight, fp8_quant_weight_grouped
from pithtrain.kernels.fp8_wgrad import fp8_dense_supported, fp8_wgrad
from pithtrain.kernels.gated_delta_rule_cp import chunk_gdr_cp_bwd_post, chunk_gdr_cp_bwd_pre, chunk_gdr_cp_fwd_post, chunk_gdr_cp_fwd_pre, chunk_gdr_cp_supported, gated_delta_rule_cp_plan, gated_delta_rule_cp_supported, gdr_cp_bwd_local, gdr_cp_bwd_output, gdr_cp_bwd_states, gdr_cp_fwd_local, gdr_cp_fwd_output, gdr_cp_merge
from pithtrain.kernels.gated_delta_rule_pinned import chunk_gdr_bwd_pinned, chunk_gdr_fwd_pinned, gated_delta_rule_pinned_supported
from pithtrain.kernels.group_bias_add import group_bias_add
from pithtrain.kernels.log_prob import log_prob_bwd, log_prob_fwd
from pithtrain.kernels.segment_sum import segment_sum
from pithtrain.kernels.silu_mul import silu_mul_bwd, silu_mul_fwd
from pithtrain.kernels.compile_options import stage_compile_options
from pithtrain.kernels.token_scatter import scatter_by_expert
from pithtrain.kernels.tuning import tune_kernels

__all__ = []

# FP8 dense GEMMs and activation quantization
__all__.append("act_scale_like")
__all__.append("fp8_packed_scale_like")
__all__.append("fp8_gemm_fwd")
__all__.append("fp8_gemm_bwd")
__all__.append("fp8_gemm_nt")
__all__.append("fp8_wgrad")
__all__.append("fp8_dense_supported")
__all__.append("fp8_channels_as_rows")
__all__.append("fp8_dense_scale_packing_supported")
__all__.append("fp8_pack_dense_weight_scale")
__all__.append("fp8_pack_dense_activation_scale")
__all__.append("fp8_quant_act")
__all__.append("fp8_quant_delta_gate")
__all__.append("fp8_quant_swiglu")
__all__.append("fp8_quant_grad")
__all__.append("fp8_quant_delta_grad")

# FP8 grouped (expert) GEMMs
__all__.append("fp8_fused_experts_supported")
__all__.append("fp8_grouped_wgrad_empty")
__all__.append("fp8_grouped_gemm")
__all__.append("k_grouped_fp8_gemm")
__all__.append("fp8_group_indices")
__all__.append("fp8_quant_grouped")

# FP8 weight quantization and parameter all-gather
__all__.append("fp8_pack_transpose")
__all__.append("fp8_pack_gathered_transpose")
__all__.append("fp8_scales")
__all__.append("fp8_scales_multi")
__all__.append("fp8_shard_amax")
__all__.append("fp8_shard_amax_multi")
__all__.append("fp8_shard_cast")
__all__.append("fp8_quant_weight")
__all__.append("fp8_quant_weight_grouped")

# Fused activation + FP8 quantization of the experts
__all__.append("fp8_clamped_swiglu_bwd")
__all__.append("fp8_clamped_swiglu_kmajor")
__all__.append("fp8_clamped_swiglu_rowwise")
__all__.append("scatter_quant")
__all__.append("fp8_silu_mul_bwd")
__all__.append("fp8_silu_mul_gu_bwd")
__all__.append("fp8_silu_mul_fwd")
__all__.append("fp8_silu_mul_gu_fwd")

# Elementwise, loss and reduction kernels
__all__.append("causal_conv1d_bwd")
__all__.append("causal_conv1d_fwd")
__all__.append("causal_conv1d_empty")
__all__.append("clamped_swiglu_bwd")
__all__.append("clamped_swiglu_fwd")
__all__.append("group_bias_add")
__all__.append("segment_sum")
__all__.append("silu_mul_bwd")
__all__.append("silu_mul_fwd")

# Log-probability
__all__.append("log_prob_bwd")
__all__.append("log_prob_fwd")

# MoE routing and token movement
__all__.append("ep_dispatch_recv_idx")
__all__.append("ep_dispatch_send_idx")
__all__.append("scatter_by_expert")

# FlashAttention-4 launch memoization
__all__.append("memoized_launch")

# BF16 fused experts (CuTe on SM90, TIRx on SM100)
__all__.append("bf16_expert_down_dgrad")
__all__.append("bf16_expert_gate_up_dgrad")
__all__.append("bf16_expert_down_fwd")
__all__.append("bf16_expert_gate_up_fwd")
__all__.append("bf16_expert_gather_rows")
__all__.append("bf16_expert_gather_sum")
__all__.append("bf16_expert_group_slots")
__all__.append("bf16_expert_down_wgrad")
__all__.append("bf16_expert_gate_up_wgrad")
__all__.append("bf16_experts_supported")
__all__.append("bf16_expert_segment_sum")

# Gated DeltaNet pinned launches (CuTe on SM90, TIRx on SM100)
__all__.append("chunk_gdr_bwd_pinned")
__all__.append("chunk_gdr_fwd_pinned")
__all__.append("gated_delta_rule_pinned_supported")

# Gated DeltaNet under context parallelism: CuTe-DSL pieces of FLA's structure on SM90, TIRx stages on SM100
__all__.append("chunk_gdr_cp_bwd_post")
__all__.append("chunk_gdr_cp_bwd_pre")
__all__.append("chunk_gdr_cp_fwd_post")
__all__.append("chunk_gdr_cp_fwd_pre")
__all__.append("chunk_gdr_cp_supported")
__all__.append("gated_delta_rule_cp_plan")
__all__.append("gated_delta_rule_cp_supported")
__all__.append("gdr_cp_bwd_local")
__all__.append("gdr_cp_bwd_output")
__all__.append("gdr_cp_bwd_states")
__all__.append("gdr_cp_fwd_local")
__all__.append("gdr_cp_fwd_output")
__all__.append("gdr_cp_merge")

# Launch-config tuning
__all__.append("tune_kernels")

# Inductor options of the models' compiled stages
__all__.append("stage_compile_options")

# Causal Delta-Matching FP8 attention
__all__.append("delta_matching_fwd")
__all__.append("delta_matching_fwd_fake")
__all__.append("delta_matching_bwd")
__all__.append("delta_matching_supported")
