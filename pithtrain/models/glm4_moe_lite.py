"""
zai-org/GLM-4.7-Flash.

The checkpoint's multi-token-prediction layer, model.layers.47 (DeepSeek-V3's MTP), is one more
decoder layer whose input is a projection of the normalized trunk output and the embedding of the
next token, and whose output goes through its own norm and the shared head to predict the token
two positions ahead. The last stage holds it under that key, and the epilog runs it after the
decoder layers. As in Megatron (mtp_detach_heads), its loss trains only its own weights: the trunk
output, the embedding and the head are detached on its path.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig

from pithtrain.contexts import distributed, training
from pithtrain.kernels import (
    bf16_experts_supported,
    fp8_fused_experts_supported,
    fp8_quant_grouped,
    stage_compile_options,
)
from pithtrain.models.interface import RoutingInfo
from pithtrain.modules.load_balance import (
    MoELoadBalanceLossInjector,
    MoELoadBalanceLossTracker,
    replay_indices,
)
from pithtrain.operators.cp_head import cp_head
from pithtrain.operators.cp_ring import cp_ring_mla
from pithtrain.operators.cp_sequence import cp_position_ids
from pithtrain.operators.ep_dispatch import prepare_dispatch
from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func
from pithtrain.operators.fp8_experts import fp8_scatter_quant, fp8_swiglu_experts
from pithtrain.operators.fp8_swiglu_mlp import fp8_swiglu_mlp
from pithtrain.operators.fp8_swiglu_mlp import fusable as fp8_mlp_fusable
from pithtrain.operators.linear import BF16Linear
from pithtrain.operators.silu_mul import silu_mul
from pithtrain.operators.token_scatter import (
    padded_index_gather,
    precompute_group_indices,
    scatter_for_grouped_gemm,
)
from pithtrain.pipeline.execution import ChunkRecord, model_forward
from pithtrain.pipeline.layout import layer_ids

__all__ = [
    "Glm4MoeLiteDecoderLayer",
    "Glm4MoeLiteMTPLayer",
    "Glm4MoeLiteMoE",
    "Glm4MoeLiteStage",
    "Glm4MoeLiteTopkRouter",
]


class Glm4MoeLiteRotaryEmbedding(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig) -> None:
        super().__init__()
        inv_freq, attn_scale = self.compute_rope_params(config)
        self.set_cos_sin(config, inv_freq, attn_scale)

    @staticmethod
    def yarn_find_correction_range(
        beta_fast: float, beta_slow: float, dim: int, base: float, max_position_embeddings: int
    ) -> tuple[int, int]:
        def correction_dim(num_rotations: float) -> float:
            log_num = math.log(max_position_embeddings / (num_rotations * 2 * math.pi))
            log_den = math.log(base)
            return dim * log_num / (2 * log_den)

        low = math.floor(correction_dim(beta_fast))
        high = math.ceil(correction_dim(beta_slow))
        return max(low, 0), min(high, dim - 1)

    @staticmethod
    def yarn_get_mscale(factor: float, mscale: float) -> float:
        return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0

    @staticmethod
    def yarn_linear_ramp_mask(low: float, high: float, dim: int) -> torch.Tensor:
        high = high + 0.001 if low == high else high
        linear_func = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
        return torch.clamp(linear_func, 0, 1)

    def compute_rope_params(self, config: Glm4MoeLiteConfig) -> tuple[torch.Tensor, float]:
        rope_scaling = config.rope_scaling
        base, dim = rope_scaling["rope_theta"], config.qk_rope_head_dim
        match rope_scaling["rope_type"]:
            case "yarn":
                factor = rope_scaling["factor"]
                original_max_position_embeddings = rope_scaling["original_max_position_embeddings"]
                beta_fast, beta_slow = rope_scaling["beta_fast"], rope_scaling["beta_slow"]
                mscale, mscale_all_dim = rope_scaling["mscale"], rope_scaling["mscale_all_dim"]
                exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
                freq_extra = 1.0 / base**exponents
                freq_inter = 1.0 / (factor * base**exponents)
                args = beta_fast, beta_slow, dim, base, original_max_position_embeddings
                low, high = self.yarn_find_correction_range(*args)
                ramp = self.yarn_linear_ramp_mask(low, high, dim // 2).float()
                inv_freq_mask = 1.0 - ramp
                inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask
                scale = self.yarn_get_mscale(factor, mscale)
                attn_scale = float(scale / self.yarn_get_mscale(factor, mscale_all_dim))
                return inv_freq, attn_scale
            case "default":
                return 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), 1.0
            case other:
                raise ValueError(f"unsupported rope_type: {other!r}")

    def set_cos_sin(
        self, config: Glm4MoeLiteConfig, inv_freq: torch.Tensor, attn_scale: float
    ) -> None:
        positions = torch.arange(config.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * attn_scale).to(torch.bfloat16)
        sin = (emb.sin() * attn_scale).to(torch.bfloat16)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, S: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:S], self.sin[:S]


class Glm4MoeLiteMLP(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, intermediate_size: int | None = None):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = training.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = training.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = training.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if training.fp8 and fp8_fused_experts_supported() and fp8_mlp_fusable(x):
            return fp8_swiglu_mlp(self.gate_proj, self.up_proj, self.down_proj, x)
        quantized_x = training.Linear.quantize_input(x)
        gate = self.gate_proj(x, quantized_x)
        up = self.up_proj(x, quantized_x)
        return self.down_proj(silu_mul(gate, up))

    def reference_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class Glm4MoeLiteExperts(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, num_experts: int):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = config.moe_intermediate_size
        self.top_k = getattr(config, "num_experts_per_tok", num_experts)
        self.gate_proj = training.GroupedLinear(num_experts, hidden_size, intermediate_size)
        self.up_proj = training.GroupedLinear(num_experts, hidden_size, intermediate_size)
        self.down_proj = training.GroupedLinear(num_experts, intermediate_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        grouped_mm_offs: torch.Tensor,
        ks: list | None = None,
        ks_tensor: torch.Tensor | None = None,
        quantized_input: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        group_indices = precompute_group_indices(grouped_mm_offs, x.shape[0])
        if training.fp8 and fp8_fused_experts_supported() and x.shape[0]:
            args = (x, grouped_mm_offs, ks, ks_tensor, group_indices, quantized_input)
            return fp8_swiglu_experts(self.gate_proj, self.up_proj, self.down_proj, *args)
        offs, groups = grouped_mm_offs, group_indices
        kwargs = dict(grouped_mm_offs=offs, ks=ks, ks_tensor=ks_tensor, group_indices=groups)
        use_shared_quant = training.fp8 and x.shape[0]
        quantized_x = fp8_quant_grouped(x.detach(), grouped_mm_offs) if use_shared_quant else None
        gate = self.gate_proj(x, **kwargs, quantized_input=quantized_x)
        up = self.up_proj(x, **kwargs, quantized_input=quantized_x)
        return self.down_proj(silu_mul(gate, up), **kwargs)

    def uses_bf16_cute(self) -> bool:
        return not training.fp8 and bf16_experts_supported(self.gate_proj.num_groups)

    def forward_from_tokens(
        self,
        gathered: torch.Tensor,
        expert_idxs: torch.Tensor,
        expand_idx: torch.Tensor | None,
        expert_counts: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Return expert outputs and reverse shuffle indices, or slot-ordered outputs and None.
        """
        if not training.fp8:
            from pithtrain.operators.bf16_experts import bf16_swiglu_experts

            args = (gathered, expert_idxs, expand_idx, self.top_k)
            return bf16_swiglu_experts(self.gate_proj, self.up_proj, self.down_proj, *args), None
        G = self.gate_proj.num_groups
        args = gathered, expert_idxs, G, expand_idx, expert_counts
        x, reverse, offs, ks, ks_tensor, quant = fp8_scatter_quant(*args)
        # self.forward, not self(...): calling the module re-enters FSDP's input cast.
        out = self.forward(x, offs, ks=ks, ks_tensor=ks_tensor, quantized_input=quant)
        return out, reverse


class Glm4MoeLiteTopkRouter(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        topk_method = getattr(config, "topk_method", "noaux_tc")
        if topk_method != "noaux_tc":
            raise ValueError(f"Unsupported GLM-4.7 topk_method: {topk_method}")
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.num_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.load_balance_loss_fn = None
        self.router_replay = None
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        bias = torch.zeros(self.n_routed_experts)
        self.e_score_correction_bias = nn.Parameter(bias, requires_grad=False)

    def forward(
        self, hidden_states: torch.Tensor, replay_idx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32), None)
        scores = logits.sigmoid()
        if replay_idx is not None:
            topk_idx = replay_idx
        else:
            scores_for_choice = scores + self.e_score_correction_bias.type(torch.float32)
            num_tokens = scores.shape[0]
            grouped = scores_for_choice.view(num_tokens, self.num_group, -1)
            group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            group_size = self.num_experts // self.num_group
            mask = group_mask.unsqueeze(-1).expand(num_tokens, self.num_group, group_size)
            score_mask = mask.reshape(num_tokens, -1)
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
            topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weight = scores.gather(-1, topk_idx)
        if self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        if self.load_balance_loss_fn is None:
            return topk_idx, topk_weight, None
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        lb_loss = self.load_balance_loss_fn(probs, topk_idx, self.n_routed_experts, self.top_k)
        # Token-weight the injected lb gradient so train_step's 1/num_tokens grad scale leaves it
        # correctly normalized (it bypasses the token-weighted objective). lb_loss stays unscaled.
        topk_weight = MoELoadBalanceLossInjector.apply(topk_weight, lb_loss * topk_weight.shape[0])
        return topk_idx, topk_weight, lb_loss


class Glm4MoeLiteMoE(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        self.num_experts_per_tok = config.num_experts_per_tok
        self.experts_per_rank = config.n_routed_experts // distributed.ep_size
        self.n_routed_experts = config.n_routed_experts
        self.experts = Glm4MoeLiteExperts(config, self.experts_per_rank)
        self.gate = Glm4MoeLiteTopkRouter(config)
        intermediate_size = config.moe_intermediate_size * config.n_shared_experts
        self.shared_experts = Glm4MoeLiteMLP(config=config, intermediate_size=intermediate_size)

    def reference_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        identity = hidden_states
        orig_shape = hidden_states.shape
        replay_idx = replay_indices(self.gate, hidden_states, self.num_experts_per_tok)
        topk_idx, topk_weight, lb_loss = self.gate(hidden_states, replay_idx)
        if lb_loss is not None:
            MoELoadBalanceLossTracker.add(lb_loss)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        expert_idxs = topk_idx.view(-1)
        tokens = hidden_states.unsqueeze(1).expand(-1, self.num_experts_per_tok, -1)
        tokens = tokens.reshape(-1, hidden_states.shape[-1])
        local = self.experts_per_rank
        args = tokens, expert_idxs, local
        tokens, reverse, offs, ks, ks_tensor = scatter_for_grouped_gemm(*args)
        outs = self.experts(tokens, offs, ks=ks, ks_tensor=ks_tensor)[reverse]
        weighted = outs.view(*topk_idx.shape, -1) * topk_weight.unsqueeze(-1)
        y = weighted.sum(dim=1).to(outs.dtype)
        y = y.view(*orig_shape) + self.shared_experts(identity)
        return y


class Glm4MoeLiteAttention(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig):
        super().__init__()
        hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.q_lora_rank = config.q_lora_rank
        if self.q_lora_rank is None:
            self.q_proj = training.Linear(hidden_size, self.num_heads * self.q_head_dim, bias=False)
        else:
            self.q_a_proj = training.Linear(hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            q_size = self.num_heads * self.q_head_dim
            self.q_b_proj = training.Linear(self.q_lora_rank, q_size, bias=False)
        a_size = self.kv_lora_rank + self.qk_rope_head_dim
        b_size = self.num_heads * (self.qk_nope_head_dim + self.v_head_dim)
        self.kv_a_proj_with_mqa = training.Linear(hidden_size, a_size, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = training.Linear(self.kv_lora_rank, b_size, bias=False)
        self.o_proj = training.Linear(self.num_heads * self.v_head_dim, hidden_size, bias=False)
        self.softmax_scale = self.q_head_dim ** (-0.5)
        rope_scaling = config.rope_scaling
        if rope_scaling is not None and rope_scaling.get("mscale_all_dim", 0):
            factor, dim_scale = rope_scaling["factor"], rope_scaling["mscale_all_dim"]
            mscale = Glm4MoeLiteRotaryEmbedding.yarn_get_mscale(factor, dim_scale)
            self.softmax_scale = self.softmax_scale * mscale * mscale

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_rotary_posemb(
        q: torch.Tensor, k: torch.Tensor, rotary_posemb: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = rotary_posemb
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        B, S, H, D = q.shape
        q = q.view(B, S, H, D // 2, 2).transpose(4, 3).reshape(B, S, H, D)
        B, S, H, D = k.shape
        k = k.view(B, S, H, D // 2, 2).transpose(4, 3).reshape(B, S, H, D)
        q_embed = (q * cos) + (Glm4MoeLiteAttention.rotate_half(q) * sin)
        k_embed = (k * cos) + (Glm4MoeLiteAttention.rotate_half(k) * sin)
        return q_embed, k_embed

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.size()
        q_in_proj = self.q_proj if self.q_lora_rank is None else self.q_a_proj
        quantized_hidden = training.Linear.quantize_input(hidden_states)
        q = q_in_proj(hidden_states, quantized_hidden)
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states, quantized_hidden)
        if self.q_lora_rank is not None:
            q = self.q_b_proj(self.q_a_layernorm(q))
        heads = self.num_heads
        nope, rope, vdim = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        q = q.view(B, S, heads, self.q_head_dim)
        q_nope, q_pe = q.split((nope, rope), dim=-1)
        compressed_kv, k_pe = compressed_kv.split((self.kv_lora_rank, rope), dim=-1)
        k_pe = k_pe.view(B, S, 1, rope)
        normed_kv = self.kv_a_layernorm(compressed_kv)
        q_pe, k_pe = self.apply_rotary_posemb(q_pe, k_pe, rotary_posemb)
        scale, group = self.softmax_scale, distributed.cp_group
        mode = training.cp_mode if distributed.cp_size > 1 else None
        match mode:
            case "ring":
                quant = self.kv_b_proj.get_quantized_weight() if training.fp8 else None
                kv, pe, w = normed_kv.contiguous(), k_pe.contiguous(), self.kv_b_proj.weight
                attn_output = cp_ring_mla(q_nope, q_pe, kv, pe, w, scale, nope, vdim, group, quant)
            case _:
                kv = self.kv_b_proj(normed_kv).view(B, S, heads, nope + vdim)
                k_nope, v = kv.split((nope, vdim), dim=-1)
                q = torch.cat((q_nope, q_pe), dim=-1)
                k = torch.cat((k_nope, k_pe.expand(-1, -1, heads, -1)), dim=-1)
                match mode:
                    case "head":
                        attn_output = cp_head(q, k, v, scale, group, cu_seqlens)
                    case _ if cu_seqlens is not None:
                        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0).contiguous()
                        opts = dict(softmax_scale=scale, causal=True)
                        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, S, **opts)
                        attn_output = attn_output.unsqueeze(0)
                    case _:
                        attn_output = flash_attn_func(q, k, v.contiguous(), scale, causal=True)
        attn_output = attn_output.reshape(B, S, self.num_heads * self.v_head_dim)
        attn_output = self.o_proj(attn_output)
        return attn_output


class Glm4MoeLiteDecoderLayer(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, layer_id: int):
        super().__init__()
        self.idx = layer_id
        self.self_attn = Glm4MoeLiteAttention(config=config)
        has_experts = layer_id >= config.first_k_dense_replace
        self.mlp = Glm4MoeLiteMoE(config) if has_experts else Glm4MoeLiteMLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @torch.compile(fullgraph=True, options={"cpp_wrapper": True, **stage_compile_options()})
    def forward_stage1_compute(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
        replay_idx: torch.Tensor | None = None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if isinstance(self.mlp, Glm4MoeLiteMLP):
            return hidden_states, residual, None, None, None
        residual = residual + self.mlp.shared_experts(hidden_states)
        topk_idx, topk_weight, lb_loss = self.mlp.gate(hidden_states, replay_idx)
        return hidden_states, residual, topk_idx, topk_weight, lb_loss

    def forward_stage1(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RoutingInfo | None]:
        replay_idx = None
        if isinstance(self.mlp, Glm4MoeLiteMoE):
            replay_idx = replay_indices(self.mlp.gate, hidden_states, self.mlp.num_experts_per_tok)
        args = hidden_states, rotary_posemb, cu_seqlens, replay_idx
        hidden_states, residual, ids, weights, lb_loss = self.forward_stage1_compute(*args)
        if isinstance(self.mlp, Glm4MoeLiteMLP):
            return hidden_states, residual, None
        if lb_loss is not None:
            MoELoadBalanceLossTracker.add(lb_loss)
        experts, local = self.mlp.n_routed_experts, self.mlp.experts_per_rank
        size, group = distributed.ep_size, distributed.ep_group
        args = hidden_states, ids, weights, experts, size, local, group
        dispatch_tokens, routing = prepare_dispatch(*args)
        return dispatch_tokens, residual, routing

    def keeps_stage3_input(self) -> bool:
        """
        The BF16 CuTe experts read gathered_tokens again in their weight gradient, so the pipeline
        must not free them.
        """
        return (
            not training.fp8 and hasattr(self.mlp, "experts") and self.mlp.experts.uses_bf16_cute()
        )

    def forward_stage3(
        self,
        gathered_tokens: torch.Tensor,
        expert_idxs: torch.Tensor | None = None,
        expand_idx: torch.Tensor | None = None,
        expert_counts: list[int] | None = None,
    ) -> torch.Tensor:
        if isinstance(self.mlp, Glm4MoeLiteMLP):
            return self.mlp(gathered_tokens)
        if training.fp8 and fp8_fused_experts_supported():
            expand = expand_idx if distributed.ep_size > 1 else None
            args = gathered_tokens, expert_idxs, expand, expert_counts
            outs, reverse = self.mlp.experts.forward_from_tokens(*args)
            del gathered_tokens
            return padded_index_gather(outs, reverse)
        if self.keeps_stage3_input():
            expand = expand_idx if distributed.ep_size > 1 else None
            args = gathered_tokens, expert_idxs, expand, None
            return self.mlp.experts.forward_from_tokens(*args)[0]
        if distributed.ep_size > 1:
            gathered_tokens = padded_index_gather(gathered_tokens, expand_idx)
        args = gathered_tokens, expert_idxs, self.mlp.experts_per_rank
        opts = dict(group_counts=expert_counts)
        tokens, reverse, offs, ks, ks_tensor = scatter_for_grouped_gemm(*args, **opts)
        del gathered_tokens
        outs = self.mlp.experts(tokens, offs, ks=ks, ks_tensor=ks_tensor)
        return padded_index_gather(outs, reverse)

    @torch.compile(fullgraph=True, options={"cpp_wrapper": True, **stage_compile_options()})
    def forward_stage5(
        self,
        moe_outs: torch.Tensor,
        moe_local_idxs: torch.Tensor | None,
        topk_weight: torch.Tensor | None,
        residual: torch.Tensor,
    ):
        if not isinstance(self.mlp, Glm4MoeLiteMoE):
            return residual + moe_outs
        if distributed.ep_size == 1:
            weighted = moe_outs.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)
            return residual + weighted.sum(dim=1).to(moe_outs.dtype).view(*residual.shape)
        permuted_probs = topk_weight.view(-1)[moe_local_idxs]
        token_indices = moe_local_idxs // topk_weight.shape[1]
        weighted = (moe_outs.float() * permuted_probs.unsqueeze(-1)).to(moe_outs.dtype)
        aggregated = moe_outs.new_zeros(topk_weight.shape[0], moe_outs.shape[-1])
        aggregated.scatter_add_(0, token_indices[:, None].expand_as(weighted), weighted)
        return residual + aggregated.view(*residual.shape)

    def reference_forward(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp.reference_forward(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Glm4MoeLiteMTPLayer(Glm4MoeLiteDecoderLayer):
    """
    The multi-token-prediction layer: a decoder layer between the input projection of the
    normalized next-token embeddings and trunk hidden states and its own final norm. The
    checkpoint's copies of the embedding and of the head under this layer are not loaded: the
    layer shares the trunk's.
    """

    def __init__(self, config: Glm4MoeLiteConfig, layer_id: int):
        super().__init__(config, layer_id)
        self.enorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = training.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.shared_head = nn.Module()
        self.shared_head.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward_mtp_input(self, embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.eh_proj(torch.cat([self.enorm(embeds), self.hnorm(hidden_states)], dim=-1))

    def forward_mtp_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.shared_head.norm(hidden_states)


class Glm4MoeLiteStage(nn.Module):
    def __init__(self, config: Glm4MoeLiteConfig, phase: int):
        super().__init__()
        if not getattr(config, "rope_interleave", True):
            raise ValueError("GLM-4.7 without rope_interleave is not supported")
        match phase:
            case 0:
                stage_count = distributed.pp_size * 2
                stage_index = distributed.pp_rank
            case 1:
                stage_count = distributed.pp_size * 2
                stage_index = stage_count - 1 - distributed.pp_rank
            case -1:
                stage_count = 1
                stage_index = 0
            case _:
                raise ValueError("phase must be 0, 1, or -1, got %d" % phase)
        self.stage_index, self.stage_count = stage_index, stage_count
        self.hidden_size = config.hidden_size
        self.chunk_record: ChunkRecord | None = None

        self.rotary_emb = Glm4MoeLiteRotaryEmbedding(config)
        self.embed_tokens, self.norm, self.lm_head = None, None, None
        if stage_index == 0:
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        if stage_index == stage_count - 1:
            self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.lm_head = BF16Linear(config.hidden_size, config.vocab_size, bias=False)
        layout = training.pp_layout if phase != -1 else (config.num_hidden_layers,)
        ids, cls = layer_ids(layout, stage_index), Glm4MoeLiteDecoderLayer
        self.layers = nn.ModuleDict({str(i): cls(config, i) for i in ids})
        num_mtp_layers = getattr(config, "num_nextn_predict_layers", 0)
        if num_mtp_layers > 1:
            raise NotImplementedError(f"{num_mtp_layers} MTP layers; at most one is supported")
        self.mtp_key = None
        if num_mtp_layers == 1 and self.stage_index == self.stage_count - 1:
            self.mtp_key = str(config.num_hidden_layers)
            self.layers[self.mtp_key] = Glm4MoeLiteMTPLayer(config, config.num_hidden_layers)
        # The MTP layer embeds the next tokens with the trunk's embedding, which the first stage
        # holds: the single-device model has it here, and setup_model links the last stage of the
        # pipeline to the first (a bound method, so the state dict holds the embedding once).
        self.mtp_embed = self.forward_prolog if self.embed_tokens is not None else None

    @property
    def mtp_layer(self) -> Glm4MoeLiteMTPLayer | None:
        return None if self.mtp_key is None else self.layers[self.mtp_key]

    def forward_posemb(
        self, S: int, cu_seqlens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rank, size = distributed.cp_rank, distributed.cp_size
        assert cu_seqlens is None or size == 1 or training.cp_mode == "head"
        full_seq = S * size
        ids = cp_position_ids(rank, size, full_seq, cu_seqlens)
        cos, sin = self.rotary_emb(full_seq)
        return cos[ids].unsqueeze(0), sin[ids].unsqueeze(0)

    def forward_prolog(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(hidden_states)

    def forward_epilog(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        return self.lm_head(hidden_states)

    def forward_mtp_input(
        self, hidden_states: torch.Tensor, next_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.norm(hidden_states)
        embeds = self.mtp_embed(next_tokens).detach()
        mtp_input = self.mtp_layer.forward_mtp_input(embeds, hidden_states.detach())
        return hidden_states, mtp_input

    def forward_mtp_heads(
        self, hidden_states: torch.Tensor, mtp_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mtp_hidden_states = self.mtp_layer.forward_mtp_norm(mtp_hidden_states)
        return self.lm_head.forward_shared(hidden_states, mtp_hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        next_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        """
        next_tokens, the ids of the tokens after each input token, feed the MTP layer of the last
        stage; the other stages take none.
        """
        epilog_inputs = () if next_tokens is None else (next_tokens,)
        return model_forward(self, hidden_states, self.chunk_record, cu_seqlens, epilog_inputs)

    def reference_forward(
        self,
        hidden_states: torch.Tensor,
        next_tokens: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        if self.stage_index == 0:
            hidden_states = self.forward_prolog(hidden_states)
        rotary_posemb = self.forward_posemb(hidden_states.shape[1], cu_seqlens)
        for layer in self.layers.values():
            if layer is not self.mtp_layer:
                hidden_states = layer.reference_forward(hidden_states, rotary_posemb, cu_seqlens)
        if self.stage_index == self.stage_count - 1:
            if self.mtp_layer is None:
                return self.forward_epilog(hidden_states)
            hidden_states, mtp_hidden_states = self.forward_mtp_input(hidden_states, next_tokens)
            mtp_hidden_states = self.mtp_layer.reference_forward(mtp_hidden_states, rotary_posemb, cu_seqlens)  # fmt: skip
            return self.forward_mtp_heads(hidden_states, mtp_hidden_states)
        return hidden_states
