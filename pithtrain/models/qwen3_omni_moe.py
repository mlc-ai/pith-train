"""Native Qwen3-Omni Thinker text backbone, following Transformers' text classes.

This stage supports text pretraining. Audio/vision encoders, DeepStack feature
insertion, audiovisual position construction and the Talker remain separate work.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig

from pithtrain.contexts import distributed, training
from pithtrain.models.interface import RoutingInfo, Stage5RouteMetadata, Stage5RoutingInfo
from pithtrain.models.qwen3_omni_stage5_policy import validate_omni_stage5_aggregation
from pithtrain.modules.load_balance import (
    MoELoadBalanceLossInjector,
    MoELoadBalanceLossTracker,
    replay_indices,
)
from pithtrain.operators.cp_sequence import zigzag_spans
from pithtrain.operators.ep_dispatch import prepare_dispatch
from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func
from pithtrain.operators.grouped_linear import GroupedLinearFunc
from pithtrain.operators.linear import BF16Linear
from pithtrain.operators.ring_attention import ring_attention_func
from pithtrain.operators.token_scatter import padded_index_gather, scatter_for_grouped_gemm
from pithtrain.pipeline.dualpipev import layer_partition
from pithtrain.pipeline.execution import ChunkRecord, model_forward


class Qwen3OmniMoeThinkerTextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3OmniMoeTextConfig):
        super().__init__()
        rope = config.rope_parameters
        if rope["rope_type"] != "default":
            raise NotImplementedError("Thinker currently supports default RoPE only")
        self.base, self.head_dim = rope["rope_theta"], config.head_dim
        self.mrope_section = tuple(rope["mrope_section"])
        if len(self.mrope_section) != 3 or sum(self.mrope_section) != self.head_dim // 2:
            raise ValueError("mrope_section must partition half of head_dim into T/H/W sections")

        # Match HF's CPU FP32 construction even when this module is built on CUDA/meta.
        # Plain constants keep dtype/device moves and strict buffer/checkpoint keys unchanged.
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device="cpu") / self.head_dim
            )
        )
        self.inv_freq = tuple(inv_freq.tolist())

    @torch.no_grad()
    def forward(self, position_ids, dtype):
        inv_freq = torch.tensor(self.inv_freq, dtype=torch.float32, device=position_ids.device)
        freq = position_ids.float().unsqueeze(-1) * inv_freq
        outputs = []
        for values in (freq.cos(), freq.sin()):
            mixed = values[0].clone()
            for axis in (1, 2):
                section = slice(axis, self.mrope_section[axis] * 3, 3)
                mixed[..., section] = values[axis, ..., section]
            outputs.append(torch.cat((mixed, mixed), dim=-1).to(dtype))
        return tuple(outputs)


class Qwen3OmniMoeThinkerTextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        value = hidden_states.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * value.to(dtype)


class Qwen3OmniMoeThinkerTextExperts(nn.Module):
    def __init__(self, config, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(
            torch.empty(num_experts, 2 * config.moe_intermediate_size, config.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, config.hidden_size, config.moe_intermediate_size)
        )

    def forward(self, x, grouped_mm_offs, ks=None, ks_tensor=None):
        if x.shape[0] == 0:
            gate, up = F.linear(x, self.gate_up_proj[0]).chunk(2, dim=-1)
            return F.linear(F.silu(gate) * up, self.down_proj[0])
        gate, up = GroupedLinearFunc.apply(x, self.gate_up_proj, grouped_mm_offs).chunk(2, dim=-1)
        # Match HF's BF16 SiLU output before multiplication. Fusing the two
        # roundings can perturb later top-k routes and their expert gradients.
        activated = F.silu(gate) * up
        return GroupedLinearFunc.apply(activated, self.down_proj, grouped_mm_offs)


class Qwen3OmniMoeThinkerTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = self.num_experts_per_tok = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size))
        self.load_balance_loss_fn = self.router_replay = None

    def forward(self, hidden_states, replay_idx=None):
        logits = F.linear(hidden_states.reshape(-1, hidden_states.shape[-1]), self.weight)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(scores, self.top_k, dim=-1)
        if replay_idx is not None:
            indices = replay_idx
            weights = scores.gather(-1, indices)
        if self.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        # Omni casts selected probabilities back to the router-logit dtype.
        weights = weights.to(logits.dtype)
        lb_loss = None
        if self.load_balance_loss_fn is not None:
            lb_loss = self.load_balance_loss_fn(scores, indices, self.num_experts, self.top_k)
            weights = MoELoadBalanceLossInjector.apply(weights, lb_loss * weights.shape[0])
        return indices, weights, lb_loss


def _combine_expert_order(moe_outs, topk_weight, moe_local_idxs, output_dtype, slot_order=None):
    """Combine slots already ordered by increasing expert ID, matching HF eager.

    The unique EP return indices restore token/slot order without a floating
    scatter reduction. Round the weighted product before each serial addition;
    a single sum over K (even sorted) has different BF16 arithmetic. Expert
    GEMMs and dispatch remain grouped. Compiled callers preserve precision casts.
    """
    if moe_local_idxs is not None:
        slots = moe_outs.new_zeros(topk_weight.numel(), moe_outs.shape[-1])
        moe_outs = slots.index_copy(0, moe_local_idxs, moe_outs)
    outputs = (
        moe_outs.view(*topk_weight.shape, -1)
        if slot_order is None
        else moe_outs.reshape(*topk_weight.shape, moe_outs.shape[-1])
    )
    if slot_order is not None:
        outputs = outputs.gather(1, slot_order[..., None].expand_as(outputs))
        topk_weight = topk_weight.gather(1, slot_order)
    result = torch.zeros_like(outputs[:, 0], dtype=output_dtype)
    for slot in range(topk_weight.shape[1]):
        product = outputs[:, slot] * topk_weight[:, slot, None]
        result = result + product.to(output_dtype)
    return result


def _combine_expert_sum(moe_outs, topk_weight, moe_local_idxs, output_dtype):
    """Match HF grouped experts: BF16 products, one FP32-accumulating K sum.

    Dispatch return indices restore the original top-k slots before reducing.
    Keep the serial eager helper separate: Talker relies on that arithmetic.
    """
    if moe_local_idxs is not None:
        slots = moe_outs.new_zeros(topk_weight.numel(), moe_outs.shape[-1])
        moe_outs = slots.index_copy(0, moe_local_idxs, moe_outs)
    outputs = moe_outs.view(*topk_weight.shape, -1)
    products = outputs * topk_weight[..., None]
    return products.sum(dim=1).to(output_dtype)


class Qwen3OmniMoeThinkerTextSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.omni_stage5_aggregation = validate_omni_stage5_aggregation(
            training.omni_stage5_aggregation
        )
        self.deterministic_token_layout = training.deterministic_token_layout
        if config.num_experts % distributed.ep_size:
            raise ValueError("num_experts must be divisible by expert_parallel_size")
        self.experts_per_rank = config.num_experts // distributed.ep_size
        self.experts = Qwen3OmniMoeThinkerTextExperts(config, self.experts_per_rank)
        self.gate = Qwen3OmniMoeThinkerTextTopKRouter(config)

    def reference_forward(self, hidden_states):
        shape = hidden_states.shape
        policy = getattr(self, "omni_stage5_aggregation", "grouped_sum")
        replay_idx = replay_indices(self.gate, hidden_states, self.num_experts_per_tok)
        indices, weights, lb_loss = self.gate(hidden_states, replay_idx)
        if lb_loss is not None:
            MoELoadBalanceLossTracker.add(lb_loss)
        # Preserve HF top-k slot order; expert dispatch handles grouping independently.
        flat = hidden_states.reshape(-1, shape[-1])
        repeated = flat[:, None].expand(-1, self.num_experts_per_tok, -1).reshape(-1, shape[-1])
        tokens, reverse, offs, ks, sizes = scatter_for_grouped_gemm(
            repeated, indices.reshape(-1), self.experts_per_rank, deterministic=True
        )
        outputs = padded_index_gather(self.experts(tokens, offs, ks, sizes), reverse)
        if policy == "hf_eager_expert_id_serial":
            return _combine_expert_order(
                outputs, weights, None, hidden_states.dtype, slot_order=indices.argsort(dim=-1)
            ).view(shape)
        if policy != "grouped_sum":
            raise ValueError("Unknown Thinker aggregation policy")
        return _combine_expert_sum(outputs, weights, None, hidden_states.dtype).view(shape)


class Qwen3OmniMoeThinkerTextMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = training.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    reference_forward = forward


class Qwen3OmniMoeThinkerTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q_proj = training.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = training.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = training.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = training.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3OmniMoeThinkerTextRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3OmniMoeThinkerTextRMSNorm(self.head_dim, config.rms_norm_eps)

    @staticmethod
    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def forward(self, hidden_states, rotary_posemb, cu_seqlens=None):
        b, s, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)
        cos, sin = (value.unsqueeze(2) for value in rotary_posemb)
        q, k = q * cos + self.rotate_half(q) * sin, k * cos + self.rotate_half(k) * sin
        if distributed.cp_size > 1:
            output = ring_attention_func(
                q, k, v, sm_scale=self.scaling, cp_group=distributed.cp_group
            )
        elif cu_seqlens is not None:
            output = flash_attn_varlen_func(
                q.squeeze(0),
                k.squeeze(0),
                v.squeeze(0),
                cu_seqlens,
                s,
                softmax_scale=self.scaling,
                causal=True,
            ).unsqueeze(0)
        else:
            output = flash_attn_func(q, k, v, softmax_scale=self.scaling, causal=True)
        return self.o_proj(output.reshape(b, s, -1))


class Qwen3OmniMoeThinkerTextDecoderLayer(nn.Module):
    canonical_expert_rows = False

    def __init__(self, config, layer_id):
        super().__init__()
        self.idx = layer_id
        self.omni_stage5_aggregation = validate_omni_stage5_aggregation(
            training.omni_stage5_aggregation
        )
        self.self_attn = Qwen3OmniMoeThinkerTextAttention(config, layer_id)
        self.is_moe = (
            layer_id not in config.mlp_only_layers
            and config.num_experts > 0
            and (layer_id + 1) % config.decoder_sparse_step == 0
        )
        self.mlp = (
            Qwen3OmniMoeThinkerTextSparseMoeBlock(config)
            if self.is_moe
            else Qwen3OmniMoeThinkerTextMLP(config)
        )
        self.input_layernorm = Qwen3OmniMoeThinkerTextRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3OmniMoeThinkerTextRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    @torch.compile(fullgraph=True, options={"emulate_precision_casts": True})
    def _forward_stage1_normalize(self, hidden_states, rotary_posemb, cu_seqlens=None):
        residual = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), rotary_posemb, cu_seqlens
        )
        return self.post_attention_layernorm(residual), residual

    def forward_stage1_compute(
        self, hidden_states, rotary_posemb, cu_seqlens=None, replay_idx=None
    ):
        hidden_states, residual = self._forward_stage1_normalize(
            hidden_states, rotary_posemb, cu_seqlens
        )
        # Keep routing outside the compiled region: fusing its BF16 probability
        # boundary changed routes/VJPs in the retained seed739 regression.
        routing = self.mlp.gate(hidden_states, replay_idx) if self.is_moe else (None, None, None)
        return hidden_states, residual, *routing

    def forward_stage1(
        self, hidden_states, rotary_posemb, cu_seqlens=None
    ) -> tuple[torch.Tensor, torch.Tensor, RoutingInfo | Stage5RoutingInfo | None]:
        replay_idx = (
            replay_indices(self.mlp.gate, hidden_states, self.mlp.num_experts_per_tok)
            if self.is_moe
            else None
        )
        hidden_states, residual, indices, weights, lb_loss = self.forward_stage1_compute(
            hidden_states, rotary_posemb, cu_seqlens, replay_idx
        )
        if not self.is_moe:
            return hidden_states, residual, None
        if lb_loss is not None:
            MoELoadBalanceLossTracker.add(lb_loss)
        serial = (
            getattr(self, "omni_stage5_aggregation", "grouped_sum") == "hf_eager_expert_id_serial"
        )
        # The serial Stage5 policy wraps the routing here, so its dispatch finishes at once even when
        # DualPipeV defers stage 1 dispatches (training.defer_dispatch); grouped_sum defers like the
        # other MoE layers.
        defer = training.defer_dispatch
        training.defer_dispatch = defer and not serial
        try:
            # Preserve top-k slots for the HF grouped-expert reduction.
            tokens, routing = prepare_dispatch(
                hidden_states,
                indices,
                weights,
                self.mlp.num_experts,
                distributed.ep_size,
                self.mlp.experts_per_rank,
                distributed.ep_group,
                deterministic=self.mlp.deterministic_token_layout,
            )
        finally:
            training.defer_dispatch = defer
        if serial:
            routing = Stage5RoutingInfo(routing, Stage5RouteMetadata.from_expert_ids(indices))
        return tokens, residual, routing

    def forward_stage3(
        self, gathered_tokens, expert_idxs=None, expand_idx=None, expert_counts=None
    ):
        if not self.is_moe:
            return self.mlp(gathered_tokens)
        if distributed.ep_size > 1:
            gathered_tokens = padded_index_gather(gathered_tokens, expand_idx)
        # expert_counts, the rows per local expert from the dispatch, saves the host copy of the
        # group sizes.
        tokens, reverse, offs, ks, sizes = scatter_for_grouped_gemm(
            gathered_tokens,
            expert_idxs,
            self.mlp.experts_per_rank,
            group_counts=expert_counts,
            deterministic=self.mlp.deterministic_token_layout,
            canonical=self.canonical_expert_rows,
        )
        return padded_index_gather(self.mlp.experts(tokens, offs, ks, sizes), reverse)

    def _forward_stage5(
        self, moe_outs, moe_local_idxs, topk_weight, residual, *, stage5_metadata=None
    ):
        if not self.is_moe:
            if stage5_metadata is not None:
                raise ValueError("Dense Stage5 cannot consume route metadata")
            return residual + moe_outs
        policy = getattr(self, "omni_stage5_aggregation", "grouped_sum")
        if policy == "hf_eager_expert_id_serial":
            if stage5_metadata is None:
                raise ValueError(
                    "hf_eager_expert_id_serial requires per-microbatch global route metadata"
                )
            if (
                stage5_metadata.global_expert_ids.shape != topk_weight.shape
                or stage5_metadata.expert_order.shape != topk_weight.shape
            ):
                raise ValueError("Stage5 metadata must match original router slots")
            combined = _combine_expert_order(
                moe_outs,
                topk_weight,
                moe_local_idxs,
                residual.dtype,
                slot_order=stage5_metadata.expert_order,
            )
            return residual + combined.view_as(residual)
        if policy != "grouped_sum" or stage5_metadata is not None:
            raise ValueError("Stage5 policy and route metadata disagree")
        combined = _combine_expert_sum(
            moe_outs,
            topk_weight,
            moe_local_idxs if distributed.ep_size > 1 else None,
            residual.dtype,
        )
        return residual + combined.view_as(residual)

    @torch.compile(fullgraph=True, options={"emulate_precision_casts": True})
    def forward_stage5(self, moe_outs, moe_local_idxs, topk_weight, residual):
        return self._forward_stage5(moe_outs, moe_local_idxs, topk_weight, residual)

    @torch.compile(fullgraph=True, options={"emulate_precision_casts": True})
    def forward_stage5_with_metadata(
        self, moe_outs, moe_local_idxs, topk_weight, residual, *, stage5_metadata
    ):
        return self._forward_stage5(
            moe_outs, moe_local_idxs, topk_weight, residual, stage5_metadata=stage5_metadata
        )

    def reference_forward(self, hidden_states, rotary_posemb, cu_seqlens=None):
        residual = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), rotary_posemb, cu_seqlens
        )
        return residual + self.mlp.reference_forward(self.post_attention_layernorm(residual))


class Qwen3OmniMoeThinkerMediaDecoderLayer(Qwen3OmniMoeThinkerTextDecoderLayer):
    """Keep the validated media gradient boundaries while text uses compiled stages."""

    def forward_stage1_compute(
        self, hidden_states, rotary_posemb, cu_seqlens=None, replay_idx=None
    ):
        residual = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), rotary_posemb, cu_seqlens
        )
        hidden_states = self.post_attention_layernorm(residual)
        routing = self.mlp.gate(hidden_states, replay_idx) if self.is_moe else (None, None, None)
        return hidden_states, residual, *routing

    def forward_stage5(self, moe_outs, moe_local_idxs, topk_weight, residual):
        return self._forward_stage5(moe_outs, moe_local_idxs, topk_weight, residual)


class Qwen3OmniMoeThinkerTextModel(nn.Module):
    input_modalities = ("text",)

    def __init__(self, config: Qwen3OmniMoeTextConfig, phase: int, *, decoder_layer_factory=None):
        super().__init__()
        if training.fp8:
            raise NotImplementedError("Thinker fused experts currently support BF16 training only")
        if config.tie_word_embeddings or config.attention_dropout or config.hidden_act != "silu":
            raise NotImplementedError("Thinker requires untied embeddings, zero dropout and SiLU")
        if config.decoder_sparse_step < 1:
            raise ValueError("decoder_sparse_step must be positive")
        if phase == -1:
            self.stage_count, self.stage_index = 1, 0
        elif phase in (0, 1):
            self.stage_count = 2 * distributed.pp_size
            self.stage_index = (
                distributed.pp_rank if phase == 0 else self.stage_count - 1 - distributed.pp_rank
            )
        else:
            raise ValueError("phase must be -1, 0 or 1")
        self.hidden_size = config.hidden_size
        self.chunk_record: ChunkRecord | None = None
        self.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(config)
        self.embed_tokens = self.norm = self.lm_head = None
        if self.stage_index == 0:
            self.embed_tokens = nn.Embedding(
                config.vocab_size, config.hidden_size, config.pad_token_id
            )
        if self.stage_index == self.stage_count - 1:
            self.norm = Qwen3OmniMoeThinkerTextRMSNorm(config.hidden_size, config.rms_norm_eps)
            self.lm_head = BF16Linear(config.hidden_size, config.vocab_size, bias=False)
        # Media subclasses must choose their layer before allocation. Replacing
        # an already-built stack temporarily retains two full decoder stacks.
        if decoder_layer_factory is None:
            decoder_layer_factory = Qwen3OmniMoeThinkerTextDecoderLayer
        self.layers = nn.ModuleDict(
            {
                str(i): decoder_layer_factory(config, i)
                for i in layer_partition(
                    config.num_hidden_layers, self.stage_count, self.stage_index
                )
            }
        )

    def forward_posemb(self, length, cu_seqlens=None):
        device = distributed.device
        if cu_seqlens is not None:
            if distributed.cp_size != 1:
                raise NotImplementedError("Packed Thinker sequences require CP=1")
            starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
            positions = torch.arange(length, device=device) - torch.repeat_interleave(
                starts, ends - starts
            )
        else:
            spans = zigzag_spans(
                distributed.cp_rank, distributed.cp_size, length * distributed.cp_size
            )
            positions = torch.cat(
                [torch.arange(span.start, span.stop, device=device) for span in spans]
            )
        return self.rotary_emb(positions.view(1, 1, -1).expand(3, -1, -1), training.PARAM_DTYPE)

    def forward_prolog(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward_epilog(self, hidden_states):
        return self.lm_head(self.norm(hidden_states))

    def forward(self, hidden_states, cu_seqlens=None):
        return model_forward(self, hidden_states, self.chunk_record, cu_seqlens)

    def reference_forward(self, hidden_states, cu_seqlens=None):
        if self.stage_index == 0:
            hidden_states = self.forward_prolog(hidden_states)
        rotary_posemb = self.forward_posemb(hidden_states.shape[1], cu_seqlens)
        for layer in self.layers.values():
            hidden_states = layer.reference_forward(hidden_states, rotary_posemb, cu_seqlens)
        if self.stage_index == self.stage_count - 1:
            hidden_states = self.forward_epilog(hidden_states)
        return hidden_states
