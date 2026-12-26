"""
Training runtime state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from torch import nn
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler

    from pithtrain.operators import grouped_linear, linear
    from pithtrain.pipeline import DualPipeV

PARAM_DTYPE = torch.bfloat16
"""
Parameter compute and activation dtype.

Pipeline parallelism cuts at layer boundaries, so the tensors crossing between stages are layer
inputs and carry this dtype. DualPipeV allocates its receive buffers with it.
"""

fp8: bool
"""
Whether layers are built for FP8 compute, False for BF16.
"""

fp8_attention: bool = False
"""
Whether dense Qwen3.5 full attention uses Delta-Matching.
"""

cp_mode: Literal["ring", "head"] = "ring"
"""
How context-parallel attention exchanges data: ring passes KV blocks, head swaps heads for sequence.
"""

pp_layout: tuple[int, ...]
"""
Decoder layers per DualPipeV chunk, in execution order.
"""

Linear: type[linear.BF16Linear | linear.FP8Linear]
"""
Linear class that models build, chosen by fp8.
"""

GroupedLinear: type[grouped_linear.GroupedLinear | grouped_linear.FP8GroupedLinear]
"""
Grouped expert linear class that models build, chosen by fp8.
"""

model: DualPipeV | nn.Module
"""
The model being trained: DualPipeV over the stage modules, or the full model without pipelining.
"""

defer_gradient_sync: bool
"""
Whether the full-model FSDP layout keeps decoder weights and defers gradient sync to step end.
"""

optimizers: tuple[Optimizer, ...]
"""
One per parameter class under Muon.
"""

schedulers: tuple[LRScheduler, ...]
"""
One learning-rate scheduler per optimizer, in the same order.
"""

current_microbatch: int | None = None
"""
Index into the micro-batch list of the step in flight, or None outside a step, for code that cannot
tell the micro-batch from the layer alone: DualPipeV interleaves a rank's two chunks across
micro-batches. It is set before each forward only, which suffices because the backward replays the
saved graph without re-entering module code.
"""

defer_dispatch: bool = False
"""
Set by DualPipeV around a stage 1 whose dispatch it finishes later: an expert-parallel
prepare_dispatch then returns (PendingDispatch, None) without waiting for the routing metadata,
and the caller calls finish() once it has enqueued independent GPU work.
"""

offloaded: bool = False
"""
True between offload_training_state and reload_training_state.

Tensors keep their shapes over zero-byte device storages, so model.step, save_checkpoint,
load_checkpoint and iter_canonical_parameters reject this state.
"""
