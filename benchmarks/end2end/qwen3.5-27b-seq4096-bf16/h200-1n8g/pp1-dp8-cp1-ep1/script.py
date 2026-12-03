"""Benchmark Qwen3.5-27B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

from itertools import batched
from pathlib import Path

import torch
from torch.distributed._composable import checkpoint
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import create_selective_checkpoint_contexts

from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model):
    """
    Selectively checkpoint the first 52 of 64 decoder layers, the fewest that fit in memory, and
    the MLPs of the last 12, saving the matmul, Gated DeltaNet and FA4 forward outputs. Shard two
    decoder layers at a time for ZeRO-3.
    """
    saved_ops = [
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.pithtrain.gated_delta_rule_dense_fwd.default,
        torch.ops.pithtrain.flash_attn4_mha_fwd.default,
    ]

    for i, layer in enumerate(model.layers):
        target = layer if i < len(model.layers) - 12 else layer.mlp
        checkpoint(
            target,
            context_fn=lambda: create_selective_checkpoint_contexts(saved_ops),
            preserve_rng_state=False,
        )

    bf16, fp32 = torch.bfloat16, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False)
    for layers in batched(model.layers, 2):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=True)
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
training.micro_batch_size = 2
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
