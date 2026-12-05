"""
Execution for each stage in the schedule.

Each decoder layer is split into five stages so the pipeline scheduler can interleave different
micro-batches and overlap the compute of one with the communication of another.

- Stage 1: pre-dispatch compute.
- Stage 2: dispatch all-to-all.
- Stage 3: expert compute.
- Stage 4: combine all-to-all.
- Stage 5: post-combine compute.

Each stage has a forward (_f) and a backward (_b) function; stage 3 also has a weight-gradient
function (_w). The layer_forward / layer_backward and model_forward / model_backward functions run
the same stages in order without overlap.

run_backward is derived from dualpipe/utils.py in DeepSeek's DualPipe project
(https://github.com/deepseek-ai/DualPipe), licensed under the MIT License. Copyright (c) 2025
DeepSeek. See pithtrain/pipeline/LICENSE for the full license text.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.cuda.nvtx as nvtx
import torch.distributed
from torch.autograd import Variable

from pithtrain.contexts import distributed, training
from pithtrain.contexts.weight_grad_store import WeightGradStore
from pithtrain.models.interface import AllToAllSplits, LayerProtocol, RoutingInfo, StageProtocol
from pithtrain.operators.all_to_all import all_to_all_async, direct_all_to_all

__all__ = [
    "ChunkRecord",
    "ExecutionCtx",
    "clear_layer_records",
    "create_chunk_record",
    "deferred_dispatch",
    "epilog_f",
    "finish_dispatch",
    "layer_backward",
    "layer_forward",
    "model_backward",
    "model_forward",
    "prolog_b",
    "prolog_f",
    "run_backward",
    "stage1_b",
    "stage1_f",
    "stage1_stage5_b",
    "stage2_b",
    "stage2_f",
    "stage3_b",
    "stage3_f",
    "stage3_w",
    "stage4_b",
    "stage4_f",
    "stage5_b",
    "stage5_f",
    "stage5_stage1_f",
]


def run_backward(tensors: List[torch.Tensor], grad_tensors: List[torch.Tensor]) -> None:
    pairs = [(tensor, grad) for tensor, grad in zip(tensors, grad_tensors) if tensor is not None]
    if not pairs:
        return
    tensors, grad_tensors = map(tuple, zip(*pairs))
    kwargs = dict(
        keep_graph=False,
        create_graph=False,
        allow_unreachable=True,
        accumulate_grad=True,
    )
    with torch.autograd.set_multithreading_enabled(False):
        Variable._execution_engine.run_backward(tensors, grad_tensors, **kwargs)


@dataclass(slots=True)
class ExecutionCtx:
    comm_stream: torch.cuda.Stream

    comp_stream: torch.cuda.Stream = field(default_factory=torch.cuda.default_stream)

    fwd_event: torch.cuda.Event = field(default_factory=torch.cuda.Event)
    """
    Recorded after forward compute; comm_stream waits on it before a forward all-to-all.
    """

    bwd_event: torch.cuda.Event = field(default_factory=torch.cuda.Event)
    """
    Recorded after backward compute; comm_stream waits on it before a backward all-to-all.
    """

    fwd_comm_work: Optional[torch.distributed.Work] = None

    bwd_comm_work: Optional[torch.distributed.Work] = None

    fwd_comm_deferred_free: List[torch.Tensor] = field(default_factory=list)
    """
    Tensors whose storage is freed by the next stage that waits on fwd_comm_work. Callers append
    the inputs of an asynchronous forward all-to-all here.
    """


def comm_all_to_all(ctx: ExecutionCtx, send_tensor: torch.Tensor, output_splits: List[int], input_splits: List[int]):  # fmt: skip
    stream = ctx.comm_stream
    # Two direct stream switches instead of a torch.cuda.stream context, which costs more host time.
    prev = torch._C._cuda_getCurrentStream(stream.device_index)
    torch._C._cuda_setStream(stream.stream_id, stream.device_index, stream.device_type)
    try:
        return all_to_all_async(send_tensor, output_splits, input_splits, distributed.ep_group)
    finally:
        torch._C._cuda_setStream(*prev)


class Stage1Args(NamedTuple):
    """
    The layer input, and the detached copy stage 1 reads (its grad is the input gradient).
    """

    prev_hidden_states: torch.Tensor
    next_hidden_states: torch.Tensor


class Stage1Outs(NamedTuple):
    dispatch_tokens: torch.Tensor
    residual: torch.Tensor
    topk_weight: Optional[torch.Tensor] = None


@dataclass(slots=True)
class Stage1Record:
    args: Optional[Stage1Args] = None
    outs: Optional[Stage1Outs] = None


def stage1_f(ctx: ExecutionCtx, layer: LayerProtocol, hidden_states: torch.Tensor, rotary_posemb: Tuple[torch.Tensor, torch.Tensor], cu_seqlens: Optional[torch.Tensor] = None):  # fmt: skip
    nvtx.range_push("layer%02d.stage1_f" % layer.idx)
    record = Stage1Record()

    prev_hidden_states = hidden_states
    next_hidden_states = hidden_states.detach().requires_grad_()
    record.args = Stage1Args(prev_hidden_states, next_hidden_states)

    dispatch_tokens, residual, routing = layer.forward_stage1(next_hidden_states, rotary_posemb, cu_seqlens)  # fmt: skip
    ctx.comp_stream.record_event(ctx.fwd_event)

    topk_weight = routing.topk_weight if routing is not None else None
    record.outs = Stage1Outs(dispatch_tokens, residual, topk_weight)

    nvtx.range_pop()
    return record, dispatch_tokens, residual, routing


def stage1_b(ctx: ExecutionCtx, layer: LayerProtocol, record: Stage1Record, grad_tensors: tuple):
    nvtx.range_push("layer%02d.stage1_b" % layer.idx)

    if ctx.bwd_comm_work is not None:
        ctx.bwd_comm_work.wait()

    run_backward(record.outs, grad_tensors)

    hidden_states_grad = record.args.next_hidden_states.grad
    record.args.prev_hidden_states.grad = hidden_states_grad

    nvtx.range_pop()
    return hidden_states_grad


@dataclass(slots=True)
class Stage2Record:
    splits: Optional[AllToAllSplits] = None


def stage2_f(ctx: ExecutionCtx, layer: LayerProtocol, dispatch_tokens: torch.Tensor, dispatch_splits: Optional[AllToAllSplits]):  # fmt: skip
    nvtx.range_push("layer%02d.stage2_f" % layer.idx)
    record = Stage2Record()

    ctx.comm_stream.wait_event(ctx.fwd_event)

    dispatch_tokens = dispatch_tokens.detach()
    record.splits = dispatch_splits
    if dispatch_splits is not None:
        gathered_tokens, ctx.fwd_comm_work = comm_all_to_all(ctx, dispatch_tokens, dispatch_splits.output_splits, dispatch_splits.input_splits)  # fmt: skip
    else:
        gathered_tokens, ctx.fwd_comm_work = dispatch_tokens, None

    nvtx.range_pop()
    return record, gathered_tokens


def stage2_b(ctx: ExecutionCtx, layer: LayerProtocol, record: Stage2Record, grad_tensors: tuple):
    nvtx.range_push("layer%02d.stage2_b" % layer.idx)

    ctx.comm_stream.wait_event(ctx.bwd_event)

    if record.splits is not None:
        dispatch_tokens_grad, ctx.bwd_comm_work = comm_all_to_all(ctx, grad_tensors[0], record.splits.input_splits, record.splits.output_splits)  # fmt: skip
    else:
        dispatch_tokens_grad = grad_tensors[0]
        ctx.bwd_comm_work = None

    nvtx.range_pop()
    return dispatch_tokens_grad


class Stage3Args(NamedTuple):
    gathered_tokens: torch.Tensor


class Stage3Outs(NamedTuple):
    moe_outs: torch.Tensor


@dataclass(slots=True)
class Stage3Record:
    args: Optional[Stage3Args] = None
    outs: Optional[Stage3Outs] = None


def drain_deferred_free(ctx: ExecutionCtx) -> None:
    for tensor in ctx.fwd_comm_deferred_free:
        tensor.untyped_storage().resize_(0)
    ctx.fwd_comm_deferred_free.clear()


def layer_keeps_stage3_input(layer: LayerProtocol) -> bool:
    keeps = getattr(layer, "keeps_stage3_input", None)
    return keeps is not None and keeps()


def stage3_f(ctx: ExecutionCtx, layer: LayerProtocol, gathered_tokens: torch.Tensor, expert_idxs: Optional[torch.Tensor], expand_idx: Optional[torch.Tensor] = None, expert_counts: Optional[list[int]] = None):  # fmt: skip
    nvtx.range_push("layer%02d.stage3_f" % layer.idx)
    record = Stage3Record()

    gathered_tokens = gathered_tokens.detach().requires_grad_()
    record.args = Stage3Args(gathered_tokens)

    if ctx.fwd_comm_work is not None:
        ctx.fwd_comm_work.wait()
    drain_deferred_free(ctx)

    moe_outs = layer.forward_stage3(gathered_tokens, expert_idxs, expand_idx, expert_counts)
    record.outs = Stage3Outs(moe_outs)
    # The backward needs only the grad of gathered_tokens, so free its values: only with EP, where
    # it does not share storage with dispatch_tokens, and when stage 3 did not save it.
    if expert_idxs is not None and ctx.fwd_comm_work is not None and not layer_keeps_stage3_input(layer):  # fmt: skip
        gathered_tokens.untyped_storage().resize_(0)

    ctx.comp_stream.record_event(ctx.fwd_event)

    nvtx.range_pop()
    return record, moe_outs


def stage3_b(ctx: ExecutionCtx, layer: LayerProtocol, record: Stage3Record, grad_tensors: tuple):
    nvtx.range_push("layer%02d.stage3_b" % layer.idx)

    if ctx.bwd_comm_work is not None:
        ctx.bwd_comm_work.wait()

    WeightGradStore.enabled = True
    run_backward(record.outs, grad_tensors)
    WeightGradStore.enabled = False

    ctx.comp_stream.record_event(ctx.bwd_event)

    gathered_tokens_grad = record.args.gathered_tokens.grad

    nvtx.range_pop()
    return gathered_tokens_grad


def stage3_w(layer: LayerProtocol):
    """
    Queue the weight gradients deferred since the last flush, then run the oldest queued group.
    """
    nvtx.range_push("layer%02d.stage3_w" % layer.idx)

    WeightGradStore.flush()
    WeightGradStore.pop()

    nvtx.range_pop()


@dataclass(slots=True)
class Stage4Record:
    splits: Optional[AllToAllSplits] = None


def stage4_f(ctx: ExecutionCtx, layer: LayerProtocol, moe_outs: torch.Tensor, combine_splits: Optional[AllToAllSplits]):  # fmt: skip
    nvtx.range_push("layer%02d.stage4_f" % layer.idx)
    record = Stage4Record()

    moe_outs = moe_outs.detach()
    ctx.comm_stream.wait_event(ctx.fwd_event)

    record.splits = combine_splits
    if combine_splits is not None:
        moe_outs, ctx.fwd_comm_work = comm_all_to_all(ctx, moe_outs, combine_splits.input_splits, combine_splits.output_splits)  # fmt: skip
    else:
        ctx.fwd_comm_work = None

    nvtx.range_pop()
    return record, moe_outs


def stage4_b(ctx: ExecutionCtx, layer: LayerProtocol, record: Stage4Record, grad_tensors: tuple):
    nvtx.range_push("layer%02d.stage4_b" % layer.idx)

    ctx.comm_stream.wait_event(ctx.bwd_event)

    if record.splits is not None:
        moe_outs_grad, ctx.bwd_comm_work = comm_all_to_all(ctx, grad_tensors[0], record.splits.output_splits, record.splits.input_splits)  # fmt: skip
    else:
        moe_outs_grad = grad_tensors[0]
        ctx.bwd_comm_work = None

    nvtx.range_pop()
    return moe_outs_grad


class Stage5Args(NamedTuple):
    moe_outs: torch.Tensor
    topk_weight: torch.Tensor
    residual: torch.Tensor


class Stage5Outs(NamedTuple):
    hidden_states: torch.Tensor


@dataclass(slots=True)
class Stage5Record:
    args: Optional[Stage5Args] = None
    outs: Optional[Stage5Outs] = None


def stage5_f(ctx: ExecutionCtx, layer: LayerProtocol, moe_outs: torch.Tensor, routing: Optional[RoutingInfo], residual: torch.Tensor):  # fmt: skip
    nvtx.range_push("layer%02d.stage5_f" % layer.idx)
    record = Stage5Record()

    moe_outs = moe_outs.detach().requires_grad_()
    topk_weight = routing.topk_weight if routing is not None else None
    topk_weight = topk_weight.detach().requires_grad_() if topk_weight is not None else None
    residual = residual.detach().requires_grad_()
    record.args = Stage5Args(moe_outs, topk_weight, residual)

    if ctx.fwd_comm_work is not None:
        ctx.fwd_comm_work.wait()
    drain_deferred_free(ctx)

    moe_local_idxs = routing.moe_local_idxs if routing is not None else None
    hidden_states = layer.forward_stage5(moe_outs, moe_local_idxs, topk_weight, residual)
    record.outs = Stage5Outs(hidden_states)

    nvtx.range_pop()
    return record, hidden_states


def stage5_b(ctx: ExecutionCtx, layer: LayerProtocol, record: Stage5Record, grad_tensors: tuple):
    nvtx.range_push("layer%02d.stage5_b" % layer.idx)

    run_backward(record.outs, grad_tensors)

    ctx.comp_stream.record_event(ctx.bwd_event)

    moe_outs_grad, topk_weight_grad, residual_grad = [arg.grad if arg is not None else None for arg in record.args]  # fmt: skip

    nvtx.range_pop()
    return moe_outs_grad, topk_weight_grad, residual_grad


def stage5_stage1_f(ctx: ExecutionCtx, prev_layer: LayerProtocol, next_layer: LayerProtocol, moe_outs: torch.Tensor, routing: Optional[RoutingInfo], residual: torch.Tensor, rotary_posemb: Tuple[torch.Tensor, torch.Tensor], cu_seqlens: Optional[torch.Tensor] = None):  # fmt: skip
    nvtx.range_push("layer%02d_stage5_f_layer%02d_stage1_f" % (prev_layer.idx, next_layer.idx))

    moe_outs = moe_outs.detach().requires_grad_()
    topk_weight = routing.topk_weight if routing is not None else None
    topk_weight = topk_weight.detach().requires_grad_() if topk_weight is not None else None
    residual = residual.detach().requires_grad_()
    stage5_args = Stage5Args(moe_outs, topk_weight, residual)

    if ctx.fwd_comm_work is not None:
        ctx.fwd_comm_work.wait()
    drain_deferred_free(ctx)

    moe_local_idxs = routing.moe_local_idxs if routing is not None else None
    fused = getattr(next_layer, "forward_stage5_stage1", None)
    if fused is not None:
        dispatch_tokens, next_residual, next_routing = fused(prev_layer, moe_outs, moe_local_idxs, topk_weight, residual, rotary_posemb, cu_seqlens)  # fmt: skip
    else:
        hidden_states = prev_layer.forward_stage5(moe_outs, moe_local_idxs, topk_weight, residual)
        dispatch_tokens, next_residual, next_routing = next_layer.forward_stage1(hidden_states, rotary_posemb, cu_seqlens)  # fmt: skip
    ctx.comp_stream.record_event(ctx.fwd_event)

    next_topk_weight = next_routing.topk_weight if next_routing is not None else None
    stage1_outs = Stage1Outs(dispatch_tokens, next_residual, next_topk_weight)

    nvtx.range_pop()
    return stage5_args, stage1_outs, dispatch_tokens, next_residual, next_routing


@contextmanager
def deferred_dispatch():
    """
    Stage 1 calls inside this scope return a pending dispatch in place of the dispatch tokens and
    None for the routing (see LayerProtocol.forward_stage1); finish it with finish_dispatch.
    """
    training.defer_dispatch = True
    try:
        yield
    finally:
        training.defer_dispatch = False


def finish_dispatch(ctx: ExecutionCtx, outs: Stage1Outs, pending):
    """
    Finish a dispatch that stage 1 issued under deferred_dispatch, once the caller has enqueued
    independent GPU work behind it. Returns the stage 1 outs with the dispatched tokens, the tokens
    and the routing.
    """
    nvtx.range_push("dispatch_finish")
    dispatch_tokens, routing = pending.finish()
    # The token gather runs after the event stage 1 recorded; stage 2 waits on this one.
    ctx.comp_stream.record_event(ctx.fwd_event)
    nvtx.range_pop()
    outs = outs._replace(dispatch_tokens=dispatch_tokens, topk_weight=routing.topk_weight)
    return outs, dispatch_tokens, routing


def stage1_stage5_b(ctx: ExecutionCtx, next_layer: LayerProtocol, prev_layer: LayerProtocol, stage1_outs: Stage1Outs, stage5_args: Stage5Args, grad_tensors: tuple):  # fmt: skip
    nvtx.range_push("layer%02d_stage5_b_layer%02d_stage1_b" % (prev_layer.idx, next_layer.idx))

    if ctx.bwd_comm_work is not None:
        ctx.bwd_comm_work.wait()

    run_backward(stage1_outs, grad_tensors)

    ctx.comp_stream.record_event(ctx.bwd_event)

    moe_outs_grad, topk_weight_grad, residual_grad = [arg.grad if arg is not None else None for arg in stage5_args]  # fmt: skip

    nvtx.range_pop()
    return moe_outs_grad, topk_weight_grad, residual_grad


class PrologOuts(NamedTuple):
    hidden_states: torch.Tensor


@dataclass(slots=True)
class PrologRecord:
    outs: Optional[PrologOuts] = None


def prolog_f(module: StageProtocol, hidden_states: torch.Tensor, record: PrologRecord) -> torch.Tensor:  # fmt: skip
    """
    Run the first stage's token embedding, save its output for backward and return the hidden
    states.
    """
    nvtx.range_push("prolog_f")
    hidden_states = module.forward_prolog(hidden_states)
    record.outs = PrologOuts(hidden_states)
    nvtx.range_pop()
    return hidden_states


def prolog_b(module: StageProtocol, record: PrologRecord, grad_tensors: tuple):
    """
    Backpropagate the supplied gradients through the recorded first-stage prolog output.
    """
    nvtx.range_push("prolog_b")

    run_backward(record.outs, grad_tensors)

    nvtx.range_pop()


class EpilogArgs(NamedTuple):
    hidden_states: torch.Tensor


@dataclass(slots=True)
class EpilogRecord:
    args: Optional[EpilogArgs] = None
    mtp: Optional["LayerRecord"] = None
    """
    The records of the MTP layer's stages, with the layer's detached input and output around them.
    """
    mtp_input: Optional[torch.Tensor] = None
    mtp_output: Optional[torch.Tensor] = None


def decoder_layers(module: StageProtocol) -> List[LayerProtocol]:
    """
    The layers the pipeline runs in order: every entry of module.layers but the MTP layer, which
    the epilog runs.
    """
    return [layer for layer in module.layers.values() if layer is not module.mtp_layer]


def epilog_f(
    module: StageProtocol,
    hidden_states: torch.Tensor,
    record: EpilogRecord,
    epilog_inputs: Tuple[torch.Tensor, ...] = (),
    rotary_posemb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
):
    """
    The loss backward fills the grad of the detached input saved in record, the gradient handed to
    the decoder layers. With an MTP layer the epilog returns (logits, mtp_logits); the layer runs
    through the stages of layer_forward, between its detached input and output, so epilog_b can
    run its backward the same way.
    """
    nvtx.range_push("epilog_f")
    hidden_states = hidden_states.detach().requires_grad_()
    record.args = EpilogArgs(hidden_states)
    mtp_layer = module.mtp_layer
    if mtp_layer is None:
        logits = module.forward_epilog(hidden_states)
        nvtx.range_pop()
        return logits
    (next_tokens,) = epilog_inputs
    hidden_states, mtp_input = module.forward_mtp_input(hidden_states, next_tokens)
    record.mtp_input = mtp_input
    mtp_output = layer_forward(mtp_layer, mtp_input, rotary_posemb, record.mtp, cu_seqlens)
    mtp_output = mtp_output.detach().requires_grad_()
    record.mtp_output = mtp_output
    logits = module.forward_mtp_heads(hidden_states, mtp_output)
    nvtx.range_pop()
    return logits


def epilog_b(module: StageProtocol, loss: torch.Tensor, record: EpilogRecord) -> torch.Tensor:
    """
    Backward of the loss through the epilog; returns the gradient of the decoder layers' output.
    """
    nvtx.range_push("epilog_b")
    loss.backward()
    loss.detach_()
    hidden_states_grad = record.args.hidden_states.grad
    record.args = None
    if module.mtp_layer is not None:
        output_grads = (record.mtp_output.grad,)
        record.mtp_output = None
        input_grads = layer_backward(module.mtp_layer, output_grads, record.mtp)
        run_backward([record.mtp_input], [input_grads])
        record.mtp_input = None
    nvtx.range_pop()
    return hidden_states_grad


@dataclass(init=False, slots=True)
class LayerRecord:
    stage1: Stage1Record
    stage2: Stage2Record
    stage3: Stage3Record
    stage4: Stage4Record
    stage5: Stage5Record


@dataclass(init=False, slots=True)
class ChunkRecord:
    prolog: Optional[PrologRecord]
    epilog: Optional[EpilogRecord]
    layers: List[LayerRecord]


def create_layer_record() -> LayerRecord:
    layer = LayerRecord()
    layer.stage1 = Stage1Record()
    layer.stage2 = Stage2Record()
    layer.stage3 = Stage3Record()
    layer.stage4 = Stage4Record()
    layer.stage5 = Stage5Record()
    return layer


def create_chunk_record(module: StageProtocol) -> ChunkRecord:
    record = ChunkRecord()
    record.prolog = PrologRecord() if module.stage_index == 0 else None
    record.epilog = None
    if module.stage_index == module.stage_count - 1:
        record.epilog = EpilogRecord()
        if module.mtp_layer is not None:
            record.epilog.mtp = create_layer_record()
    record.layers = [create_layer_record() for _ in decoder_layers(module)]
    return record


def clear_layer_records(layer: LayerRecord) -> None:
    for stage_field in fields(layer):
        record = getattr(layer, stage_field.name)
        for record_field in fields(record):
            setattr(record, record_field.name, None)


def layer_forward_dispatch(dispatch_tokens: torch.Tensor, dispatch_splits: Optional[AllToAllSplits]):  # fmt: skip
    if dispatch_splits is None:
        return dispatch_tokens
    return direct_all_to_all(dispatch_tokens, dispatch_splits.output_splits, dispatch_splits.input_splits, distributed.ep_group)  # fmt: skip


def layer_forward_combine(outs: torch.Tensor, combine_splits: Optional[AllToAllSplits]):
    if combine_splits is None:
        return outs
    return direct_all_to_all(outs, combine_splits.input_splits, combine_splits.output_splits, distributed.ep_group)  # fmt: skip


def layer_forward(
    layer: LayerProtocol,
    hidden_states: torch.Tensor,
    rotary_posemb: Tuple[torch.Tensor, torch.Tensor],
    layer_record: LayerRecord,
    cu_seqlens: Optional[torch.Tensor] = None,
):
    nvtx.range_push("layer%02d.stage1_f" % layer.idx)
    record = Stage1Record()
    prev_hidden_states = hidden_states
    next_hidden_states = hidden_states.detach().requires_grad_()
    record.args = Stage1Args(prev_hidden_states, next_hidden_states)

    dispatch_tokens, residual, routing = layer.forward_stage1(next_hidden_states, rotary_posemb, cu_seqlens)  # fmt: skip

    has_experts = routing is not None

    record.outs = Stage1Outs(dispatch_tokens, residual, routing.topk_weight if has_experts else None)  # fmt: skip
    layer_record.stage1 = record
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage2_f" % layer.idx)
    record = Stage2Record()
    record.splits = routing.dispatch_splits if has_experts else None
    gathered_tokens = layer_forward_dispatch(dispatch_tokens.detach(), record.splits)
    fwd_comm_work = getattr(gathered_tokens, "comm_work", None)
    setattr(gathered_tokens, "comm_work", None)
    layer_record.stage2 = record
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage3_f" % layer.idx)
    record = Stage3Record()
    gathered_tokens = gathered_tokens.detach().requires_grad_()
    record.args = Stage3Args(gathered_tokens)

    if fwd_comm_work is not None:
        fwd_comm_work.wait()
    # The dispatch has completed, so free dispatch_tokens: the backward needs its grad_fn, not its
    # values. Only with EP; otherwise it shares storage with gathered_tokens.
    if has_experts and fwd_comm_work is not None:
        dispatch_tokens.untyped_storage().resize_(0)

    moe_outs = layer.forward_stage3(gathered_tokens, routing.expert_idxs if has_experts else None, routing.expand_idx if has_experts else None, routing.expert_counts if has_experts else None)  # fmt: skip

    record.outs = Stage3Outs(moe_outs)
    # The backward needs only the grad of gathered_tokens, so free its values: only with EP, where
    # it does not share storage with dispatch_tokens, and when stage 3 did not save it.
    if has_experts and fwd_comm_work is not None and not layer_keeps_stage3_input(layer):
        gathered_tokens.untyped_storage().resize_(0)
    layer_record.stage3 = record
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage4_f" % layer.idx)
    record = Stage4Record()
    record.splits = routing.combine_splits if has_experts else None
    moe_outs = layer_forward_combine(moe_outs.detach(), record.splits)
    fwd_comm_work = getattr(moe_outs, "comm_work", None)
    setattr(moe_outs, "comm_work", None)
    layer_record.stage4 = record
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage5_f" % layer.idx)
    record = Stage5Record()
    moe_outs = moe_outs.detach().requires_grad_()
    topk_weight = routing.topk_weight if has_experts else None
    topk_weight = topk_weight.detach().requires_grad_() if topk_weight is not None else None
    residual = residual.detach().requires_grad_()
    record.args = Stage5Args(moe_outs, topk_weight, residual)

    if fwd_comm_work is not None:
        fwd_comm_work.wait()
    # The combine has completed, so the stage 3 output is no longer read.
    if has_experts and fwd_comm_work is not None:
        layer_record.stage3.outs.moe_outs.untyped_storage().resize_(0)
    moe_local_idxs = routing.moe_local_idxs if has_experts else None
    hidden_states = layer.forward_stage5(moe_outs, moe_local_idxs, topk_weight, residual)

    record.outs = Stage5Outs(hidden_states)
    layer_record.stage5 = record
    nvtx.range_pop()

    return hidden_states


def layer_backward(
    layer: LayerProtocol,
    output_grads: Optional[List[torch.Tensor]],
    layer_record: LayerRecord,
):
    """
    A stage 1 fused with the previous layer's stage 5 (stage1.args None) leaves its gradients on
    that layer's stage5.args and returns None. A stage 5 fused that way (stage5.outs None) reads
    its gradients from its own stage5.args, which the next layer already filled.
    """
    stage1_record = layer_record.stage1
    stage5_record = layer_record.stage5
    stage5_was_merged = stage5_record.args is not None and stage5_record.outs is None
    stage1_is_merged = stage1_record.outs is not None and stage1_record.args is None

    if stage5_was_merged:
        nvtx.range_push("layer%02d.stage5_merged_skip" % layer.idx)
    else:
        nvtx.range_push("layer%02d.stage5_b" % layer.idx)
        run_backward(stage5_record.outs, output_grads)
    moe_outs_grad, topk_weight_grad, residual_grad = [arg.grad if arg is not None else None for arg in stage5_record.args]  # fmt: skip
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage4_b" % layer.idx)
    record = layer_record.stage4
    if record.splits is not None:
        moe_outs_grad = direct_all_to_all(moe_outs_grad, record.splits.output_splits, record.splits.input_splits, distributed.ep_group)  # fmt: skip
        bwd_comm_work = moe_outs_grad.comm_work
        moe_outs_grad.comm_work = None
    else:
        bwd_comm_work = None
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage3_b" % layer.idx)
    record = layer_record.stage3

    if bwd_comm_work is not None:
        bwd_comm_work.wait()

    run_backward(record.outs, (moe_outs_grad,))
    gathered_tokens_grad = record.args.gathered_tokens.grad
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage2_b" % layer.idx)
    record = layer_record.stage2
    if record.splits is not None:
        dispatch_tokens_grad = direct_all_to_all(gathered_tokens_grad, record.splits.input_splits, record.splits.output_splits, distributed.ep_group)  # fmt: skip
        bwd_comm_work = dispatch_tokens_grad.comm_work
        dispatch_tokens_grad.comm_work = None
    else:
        dispatch_tokens_grad = gathered_tokens_grad
        bwd_comm_work = None
    nvtx.range_pop()

    nvtx.range_push("layer%02d.stage1_b" % layer.idx)
    if bwd_comm_work is not None:
        bwd_comm_work.wait()

    run_backward(stage1_record.outs, (dispatch_tokens_grad, residual_grad, topk_weight_grad))
    if stage1_is_merged:
        input_grads = None
    else:
        input_grads = stage1_record.args.next_hidden_states.grad
        stage1_record.args.prev_hidden_states.grad = input_grads
    nvtx.range_pop()

    clear_layer_records(layer_record)
    return input_grads


def clear_epilog_records(record: EpilogRecord) -> None:
    record.args = None
    record.mtp_input = record.mtp_output = None
    if record.mtp is not None:
        clear_layer_records(record.mtp)


def model_forward(
    module: StageProtocol,
    hidden_states: torch.Tensor,
    chunk_record: ChunkRecord,
    cu_seqlens: Optional[torch.Tensor] = None,
    epilog_inputs: Tuple[torch.Tensor, ...] = (),
):
    """
    Without grad the records are cleared after each layer, bounding activation memory and leaving
    them empty for the next step.
    """
    forward_only = not torch.is_grad_enabled()
    if module.stage_index == 0:
        hidden_states = prolog_f(module, hidden_states, chunk_record.prolog)
        if forward_only:
            chunk_record.prolog.outs = None

    rotary_posemb = module.forward_posemb(hidden_states.shape[1], cu_seqlens)
    for layer, layer_record in zip(decoder_layers(module), chunk_record.layers):
        hidden_states = layer_forward(layer, hidden_states, rotary_posemb, layer_record, cu_seqlens)
        if forward_only:
            clear_layer_records(layer_record)

    if module.stage_index == module.stage_count - 1:
        hidden_states = epilog_f(module, hidden_states, chunk_record.epilog, epilog_inputs, rotary_posemb, cu_seqlens)  # fmt: skip
        if forward_only:
            clear_epilog_records(chunk_record.epilog)

    return hidden_states


def model_backward(
    module: StageProtocol,
    output_grads: Optional[List[torch.Tensor]],
    loss: Optional[torch.Tensor],
    chunk_record: ChunkRecord,
):
    if loss is not None:
        output_grads = (epilog_b(module, loss, chunk_record.epilog),)

    input_grads = output_grads
    for layer, layer_record in zip(reversed(decoder_layers(module)), reversed(chunk_record.layers)):
        input_grads = (layer_backward(layer, input_grads, layer_record),)

    final_grads = input_grads
    if module.stage_index == 0:
        record = chunk_record.prolog
        run_backward(record.outs, input_grads)
        record.outs = None
        final_grads = (None,)
    return final_grads
