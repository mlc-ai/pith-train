"""Benchmark Qwen3.5 dense with FSDP2 on GB200."""

import argparse
from functools import partial
from itertools import batched
from pathlib import Path
from types import MethodType

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from pithtrain.kernels import stage_compile_options
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.operators.gated_delta_rule import PreserveGatedDeltaRuleOutput
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def push_range(name, *_):
    torch.cuda.nvtx.range_push(name)


def pop_range(*_):
    torch.cuda.nvtx.range_pop()


def profile_lm_head(_module, inputs, output):
    pop_range()
    backward_range = None

    def start_backward(_gradient):
        nonlocal backward_range
        backward_range = torch.cuda.nvtx.range_start("lm_head_backward")

    def end_backward(_gradient):
        torch.cuda.nvtx.range_end(backward_range)

    output.register_hook(start_backward)
    inputs[0].register_hook(end_backward)


def profiled_optimizer(cfg):
    optimizers = make_adamw_optimizer(cfg)
    for optimizer in optimizers:
        optimizer.register_step_pre_hook(partial(push_range, "optimizer"))
        optimizer.register_step_post_hook(pop_range)
    return optimizers


def mark_graph_step(_module, _inputs):
    torch.compiler.cudagraph_mark_step_begin()


def enable_gdn_forward_graphs(model):
    layer_type = type(model.layers[0])
    stage1 = layer_type.forward_stage1.__wrapped__
    stage5 = layer_type.forward_stage5.__wrapped__

    @torch.compile(
        fullgraph=True,
        options={
            **stage_compile_options(),
            "_pre_fusion_custom_pass": PreserveGatedDeltaRuleOutput(),
            "triton.cudagraphs": True,
        },
    )
    def forward(layer, hidden_states, rotary_posemb, cu_seqlens=None):
        with torch._dynamo.override_cudagraphs(fwd=True, bwd=False):
            hidden, residual, _ = stage1(layer, hidden_states, rotary_posemb, cu_seqlens)
            hidden = layer.forward_stage3(hidden)
            return stage5(layer, hidden, None, None, residual)

    for layer in model.layers:
        if layer.is_linear:
            layer.forward = MethodType(forward, layer)
    model.register_forward_pre_hook(mark_graph_step, prepend=True)


def prepare(
    model,
    group_size,
    reshard,
    replay,
    profile,
    cuda_graphs=False,
    *,
    recompute=0,
    keep_gathered=0,
    forward_prefetch=False,
):
    if cuda_graphs:
        enable_gdn_forward_graphs(model)
    if replay:
        ops = torch.ops.pithtrain
        save = [
            torch.ops.aten.mm.default,
            torch.ops.aten.addmm.default,
            ops.gated_delta_rule_dense_fwd.default,
            ops.flash_attn4_mha_fwd.default,
            ops.delta_matching_attn_fwd.default,
            ops.fp8_quantize_activation.default,
            ops.fp8_quantize_packed_linear_input.default,
        ]
        for layer in model.layers[:replay]:
            layer.forward_stage1 = partial(
                checkpoint,
                layer.forward_stage1,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=partial(create_selective_checkpoint_contexts, save),
            )
    for layer in model.layers[:recompute]:
        layer.forward = partial(
            checkpoint, layer.forward, use_reentrant=False, preserve_rng_state=False
        )
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    groups = []
    for idx, layers in enumerate(batched(model.layers, group_size)):
        keep = idx * group_size + len(layers) > len(model.layers) - keep_gathered
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=reshard and not keep)
        groups.append(layers[0])
        if cuda_graphs and any(layer.is_linear for layer in layers):
            layers[0].set_keep_unsharded_storage(True, recurse=False)
    if forward_prefetch:
        for current, following in zip(groups, groups[1:]):
            current.set_modules_to_forward_prefetch([following])
    # Put tied parameters in the same FSDP group.
    if model.embed_tokens.weight is model.lm_head.weight:
        fully_shard([model.embed_tokens, model.lm_head], mp_policy=mp, reshard_after_forward=False)
    else:
        fully_shard(model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
        model.embed_tokens.set_unshard_in_backward(False)
        fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)
    if profile:
        head = model.lm_head
        head.register_forward_pre_hook(partial(push_range, "lm_head_forward"))
        head.register_forward_hook(profile_lm_head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("0.8b", "2b", "4b", "9b", "27b"))
    parser.add_argument("precision", choices=("bf16", "fp8"))
    parser.add_argument("microbatch", type=int, choices=(1, 2, 4, 8, 16))
    parser.add_argument("group", type=int)
    parser.add_argument("reshard", type=int, choices=(0, 1))
    parser.add_argument("replay", type=int)
    parser.add_argument(
        "--recompute", type=int, default=0, help="Checkpoint this many decoder blocks"
    )
    parser.add_argument(
        "--keep-gathered",
        type=int,
        default=0,
        help="Retain the final decoder groups covering this many layers",
    )
    parser.add_argument("--forward-prefetch", action="store_true")
    parser.add_argument("--head-chunk-size", type=int, default=0)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--profile-step", type=int)
    args = parser.parse_args()
    if args.replay and args.recompute:
        parser.error("choose attention replay or block recompute")
    cfg = PretrainLMCfg()
    cfg.dataset = Path("/synthetic")
    cfg.distributed.pipeline_parallel_size = 1
    cfg.distributed.context_parallel_size = 1
    cfg.distributed.expert_parallel_size = 1
    t = cfg.training
    t.fp8 = args.precision == "fp8"
    t.fp8_attention = t.fp8
    t.model = Path("examples/pretrain_lm", f"qwen3.5-{args.model}")
    t.prepare = partial(
        prepare,
        group_size=args.group,
        reshard=bool(args.reshard),
        replay=args.replay,
        profile=args.profile_step is not None,
        cuda_graphs=(
            t.fp8 and args.model == "0.8b" and not (args.reshard or args.replay or args.recompute)
        ),
        recompute=args.recompute,
        keep_gathered=args.keep_gathered,
        forward_prefetch=args.forward_prefetch,
    )
    t.optimizer = make_adamw_optimizer
    t.scheduler = make_constant_scheduler
    t.lr = 1e-5
    t.max_steps = args.steps
    t.micro_batch_size = args.microbatch
    t.global_batch_size = 64
    t.head_chunk_size = args.head_chunk_size
    t.sequence_length = 4096
    t.benchmark = True
    if args.profile_step is not None:
        t.optimizer = profiled_optimizer
        t.nsys_start = args.profile_step - 1
        t.nsys_stop = args.profile_step
        t.max_steps = args.profile_step
    launch(cfg)


if __name__ == "__main__":
    main()
