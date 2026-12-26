"""
Dense Qwen3.5 text tower, including checkpoints published as Qwen3.8-27B.
"""

import torch
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from pithtrain.contexts import distributed, training
from pithtrain.kernels import stage_compile_options
from pithtrain.models.qwen35_moe import (
    Qwen35MoeAttention,
    Qwen35MoeGatedDeltaNet,
    Qwen35MoeRMSNorm,
    Qwen35MoeRotaryEmbedding,
    Qwen35MoeTextStage,
)
from pithtrain.operators.cp_sequence import (
    contiguous_to_zigzag,
    cp_position_ids,
    zigzag_to_contiguous,
)
from pithtrain.operators.cross_entropy import chunked_linear_cross_entropy
from pithtrain.operators.delta_matching import delta_matching_attn_func
from pithtrain.operators.embedding import EmbeddingWithMainGrad
from pithtrain.operators.gated_delta_rule import PreserveGatedDeltaRuleOutput
from pithtrain.operators.linear import (
    BF16Linear,
    FP8LinearWithMainGrad,
    FP8SwiGLUInput,
    FP8SwiGLUMainGrad,
    fp8_swiglu_down,
)
from pithtrain.operators.silu_mul import silu_mul

__all__ = ["Qwen35TextModel", "Qwen35TextStage"]


class Qwen35Attention(Qwen35MoeAttention):
    """
    Apply gated causal attention with optional FP8 Delta-Matching.
    """

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor | None
    ) -> torch.Tensor:
        if not training.fp8_attention:
            return super().attend(q, k, v, cu_seqlens)
        if cu_seqlens is not None:
            raise ValueError("Delta-Matching requires unpacked input")
        return delta_matching_attn_func(q, k, v)


class Qwen35MLP(nn.Module):
    """
    Apply the dense SwiGLU feed-forward network.
    """

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        """
        Construct the gate, up, and down projections.
        """
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported Qwen3.5 MLP activation: {config.hidden_act}")
        self.gate_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = training.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project, gate, and reduce the hidden states.
        """
        if isinstance(self.gate_proj, FP8LinearWithMainGrad):
            input_gradient_link, *quantized_x = FP8SwiGLUInput.apply(x.flatten(0, -2))
            output_gradient_link, hidden_fp8, hidden_scale = self.gate_up(
                input_gradient_link, quantized_x
            )
            weight_fp8, weight_scale, _, _ = self.down_proj.get_quantized_weight()
            output = fp8_swiglu_down(
                output_gradient_link, weight_fp8, weight_scale, hidden_fp8, hidden_scale
            )
            return output.view(*x.shape[:-1], self.down_proj.out_features)
        quantized_x = self.gate_proj.quantize_input(x)
        gate = self.gate_proj(x, quantized_x)
        up = self.up_proj(x, quantized_x)
        return self.down_proj(silu_mul(gate, up))

    def gate_up(self, input_gradient_link, quantized_x):
        """
        Checkpoint the gate and up projections using quantized inputs.
        """
        projections = self.gate_proj, self.up_proj, self.down_proj
        return FP8SwiGLUMainGrad.apply(
            input_gradient_link,
            quantized_x,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
            tuple(projection.get_quantized_weight() for projection in projections),
            tuple(projection.main_grad for projection in projections),
        )


class Qwen35DecoderLayer(nn.Module):
    """
    Run hybrid attention and a dense MLP in DualPipeV stages.
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        """
        Build the layer and identify its context-parallel layout transitions.
        """
        super().__init__()
        self.idx = layer_idx
        layer_types = config.layer_types
        self.layer_type = layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen35MoeGatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen35Attention(config)
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type: {self.layer_type}")
        self.mlp = Qwen35MLP(config)
        H, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = Qwen35MoeRMSNorm(H, eps=eps)
        self.post_attention_layernorm = Qwen35MoeRMSNorm(H, eps=eps)

        linear = [layer_type == "linear_attention" for layer_type in layer_types]
        previous_is_linear = layer_idx > 0 and linear[layer_idx - 1]
        next_is_linear = layer_idx + 1 < len(linear) and linear[layer_idx + 1]
        sharded_linear = distributed.cp_size > 1 and self.is_linear and training.cp_mode == "ring"
        self.to_contiguous = sharded_linear and not previous_is_linear
        self.to_zigzag = sharded_linear and not next_is_linear

    @torch.compile(
        fullgraph=True,
        options={
            **stage_compile_options(),
            "_pre_fusion_custom_pass": PreserveGatedDeltaRuleOutput(),
        },
    )
    def forward_stage1(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """
        Run the layer's attention and return the normalized MLP input, its residual and an empty
        routing slot, converting to contiguous context order at the start of a linear-attention run.
        """
        if self.to_contiguous:
            hidden_states = zigzag_to_contiguous(hidden_states, distributed.cp_group)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_linear:
            hidden_states = self.linear_attn(hidden_states, cu_seqlens)
        else:
            hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        residual = residual + hidden_states
        return self.post_attention_layernorm(residual), residual, None

    def forward_stage3(
        self,
        gathered_tokens: torch.Tensor,
        expert_idxs: torch.Tensor | None = None,
        expand_idx: torch.Tensor | None = None,
        expert_counts: list[int] | None = None,
    ) -> torch.Tensor:
        """
        Apply the dense token-wise MLP.
        """
        return self.mlp(gathered_tokens)

    @torch.compile(fullgraph=True, options=stage_compile_options() or None)
    def forward_stage5(
        self,
        moe_outs: torch.Tensor,
        moe_local_idxs: torch.Tensor | None,
        topk_weight: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add the MLP output and restore the next layer's sequence layout.
        """
        hidden_states = residual + moe_outs
        if self.to_zigzag:
            hidden_states = contiguous_to_zigzag(hidden_states, distributed.cp_group)
        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run attention and the dense MLP with residuals, restoring zigzag context order at the end of
        a linear-attention run.
        """
        hidden_states, residual, _ = self.forward_stage1(hidden_states, rotary_posemb, cu_seqlens)
        hidden_states = self.forward_stage3(hidden_states)
        return self.forward_stage5(hidden_states, None, None, residual)

    def reference_forward(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply attention and the MLP outside the pipeline schedule.
        """
        if self.to_contiguous:
            hidden_states = zigzag_to_contiguous(hidden_states, distributed.cp_group)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_linear:
            hidden_states = self.linear_attn(hidden_states, cu_seqlens)
        else:
            hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        if self.to_zigzag:
            hidden_states = contiguous_to_zigzag(hidden_states, distributed.cp_group)
        return hidden_states


class Qwen35TextStage(Qwen35MoeTextStage):
    """
    A dense Qwen3.5 pipeline stage with hybrid attention and dense decoder blocks.
    """

    decoder_layer_class = Qwen35DecoderLayer


class Qwen35LMHead(BF16Linear):
    """
    Project to vocabulary logits or compute summed cross-entropy in bounded token chunks.
    """

    def forward(
        self, hidden: torch.Tensor, labels: torch.Tensor | None = None, chunk_size: int = 0
    ) -> torch.Tensor:
        if labels is None:
            return super().forward(hidden)
        return chunked_linear_cross_entropy(
            hidden.flatten(0, -2), self.weight, labels.flatten(), self.main_grad, chunk_size
        )


class Qwen35TextModel(nn.Module):
    """
    The complete dense Qwen3.5 text tower with a standard autograd forward.
    """

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        """
        Build the dense text tower and share the token embedding and output projection weight when
        configured.
        """
        super().__init__()
        embedding = EmbeddingWithMainGrad if config.tie_word_embeddings else nn.Embedding
        self.embed_tokens = embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = Qwen35MoeRotaryEmbedding(config)
        num_layers = config.num_hidden_layers
        self.layers = nn.ModuleList(Qwen35DecoderLayer(config, i) for i in range(num_layers))
        self.norm = Qwen35MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = Qwen35LMHead(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self, tokens: torch.Tensor, labels: torch.Tensor | None = None, head_chunk_size: int = 0
    ) -> torch.Tensor:
        """
        Return vocabulary logits, or summed cross-entropy when labels and a chunk size are given.
        """
        hidden_states = self.embed_tokens(tokens)
        cp_rank, cp_size = distributed.cp_rank, distributed.cp_size
        full_seq = tokens.size(1) * cp_size
        position_ids = cp_position_ids(cp_rank, cp_size, full_seq)
        cos, sin = self.rotary_emb(full_seq)
        rotary_posemb = cos[position_ids].unsqueeze(0), sin[position_ids].unsqueeze(0)
        for layer in self.layers:
            hidden_states = layer(hidden_states, rotary_posemb)
        hidden = self.norm(hidden_states)
        if labels is None:
            return self.lm_head(hidden)
        return self.lm_head(hidden, labels, head_chunk_size)
