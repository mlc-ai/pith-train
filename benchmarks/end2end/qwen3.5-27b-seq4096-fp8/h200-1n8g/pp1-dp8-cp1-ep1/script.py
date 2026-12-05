"""
Benchmark FP8 Qwen3.5-27B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1.
"""

from functools import partial
from itertools import batched
from pathlib import Path

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model):
    """
    Checkpoint token mixers in the first 60 layers and the FP8 MLP gate/up computations.
    Shard two decoder layers at a time for ZeRO-3.
    """
    ops = torch.ops.pithtrain
    recompute = (ops.fp8_linear_fwd_prequantized.default, ops.qwen35_causal_conv1d.default)
    save = (
        ops.fp8_quantize_activation.default,
        ops.gated_delta_rule_dense_fwd.default,
        ops.flash_attn4_mha_fwd.default,
    )

    def policy(ctx, op, *args, **kwargs):
        if op in recompute:
            return CheckpointPolicy.MUST_RECOMPUTE
        if op in save:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_SAVE

    replay_projections = dict(
        use_reentrant=False,
        preserve_rng_state=False,
        context_fn=partial(create_selective_checkpoint_contexts, policy),
    )

    saved_ops = [torch.ops.aten.mm.default, torch.ops.aten.addmm.default]
    replay_mixer = dict(
        use_reentrant=False,
        preserve_rng_state=False,
        context_fn=partial(create_selective_checkpoint_contexts, saved_ops),
    )
    replay_gate_up = dict(
        use_reentrant=False,
        preserve_rng_state=False,
    )
    for i, layer in enumerate(model.layers):
        mixer = layer.linear_attn if layer.is_linear else layer.self_attn
        mixer.forward = partial(checkpoint, mixer.forward, **replay_projections)
        layer.mlp.gate_up.forward = partial(checkpoint, layer.mlp.gate_up.forward, **replay_gate_up)
        if i < len(model.layers) - 4:
            layer.forward_stage1 = partial(checkpoint, layer.forward_stage1, **replay_mixer)

    bf16, fp32 = torch.bfloat16, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False)
    for layers in batched(model.layers, 2):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
    model.embed_tokens.set_unshard_in_backward(False)
    fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-27b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.prepare = prepare
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 8
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = True
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
