"""
Weight-gradient accumulation into a layer-owned fp32 buffer.

BF16Linear, GroupedLinear and FP8GroupedLinear add their weight gradient straight into the fp32
main_grad buffer instead of writing a bf16 gradient per micro-batch that autograd then adds into the
fp32 .grad of FSDP2: the GEMM accumulates in fp32, so no gradient of a micro-batch is rounded to
bf16 and no bf16 temporary is allocated. setup_model enables it on FSDP parameter groups.

install_wgrad_accumulation connects these layers to FSDP2 after fully_shard by extending two methods
of each parameter group:
- pre_backward allocates and zeroes main_grad at the first backward of the step. Direct dense
  training instead allocates on the first write and uses a zero buffer for an unused weight.
- post_backward, when the group reduces, hands main_grad to FSDP2 as the gradient of the parameter
  and releases its memory once FSDP2 has copied it into the reduce-scatter input.

main_grad keeps the same tensor object across steps, so compiled graphs that take it as an input
stay valid. Without install, main_grad is None and the layer behaves like its torch.nn version.

install_raw_main_grad does the same for expert weights kept as raw parameters (gpt-oss's
gate_up_proj / down_proj), which modules list in ``fp8_raw_params``: the k-grouped FP8 wgrad (or the
BF16 CuTe experts) add their fp32 result straight into ``main_grad`` (``operators/main_grad.py``)
instead of a bf16 ``.grad`` per micro-batch next to FSDP2's fp32 sum: 2 B/param less (4.5 GiB for
gpt-oss-20b at EP8 on one node), and the per-micro-batch gradients are no longer rounded to bf16
before they are summed.

install_side_grads sums every other gradient in fp32 off the parameter during the step and hands
the sum back as .grad when the group reduces.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from pithtrain.contexts import training
from pithtrain.kernels import (
    bf16_experts_supported,
    fp8_dense_supported,
    fp8_fused_experts_supported,
    fp8_grouped_wgrad_empty,
)
from pithtrain.operators.embedding import EmbeddingWithMainGrad
from pithtrain.operators.grouped_linear import FP8GroupedLinear, GroupedLinear
from pithtrain.operators.linear import BF16Linear, FP8Linear
from pithtrain.operators.main_grad import MAIN_GRADS

__all__ = ["install_raw_main_grad", "install_side_grads", "install_wgrad_accumulation"]


def install_wgrad_accumulation(model: nn.Module, *, lazy: bool = False) -> None:
    """
    Give FSDP-managed linear weights and tied embeddings a main_grad.
    """
    linear_types = BF16Linear, GroupedLinear, FP8GroupedLinear, EmbeddingWithMainGrad
    if lazy and fp8_dense_supported():
        linear_types += (FP8Linear,)
    seen_groups = set()
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        for group in fully_shard.state(module)._fsdp_param_groups:
            assert isinstance(group, FSDPParamGroup)
            if group in seen_groups:
                continue
            seen_groups.add(group)
            pairs = []
            for fsdp_param in group.fsdp_params:
                assert isinstance(fsdp_param, FSDPParam)
                if lazy and fsdp_param.mp_policy.reduce_dtype not in (None, torch.float32):
                    raise ValueError("First-write wgrad requires FP32 gradient reduction")
                info = fsdp_param._module_info
                owner = info.module
                if info.param_name != "weight":
                    continue
                if not isinstance(owner, linear_types):
                    continue
                if lazy:
                    if isinstance(owner, BF16Linear):
                        owner.lazy_main_grad = True
                    elif not isinstance(owner, (EmbeddingWithMainGrad, FP8Linear)):
                        raise ValueError(
                            "First-write wgrad requires dense linears or tied embeddings"
                        )
                size, device = fsdp_param._orig_size, fsdp_param.device
                if isinstance(owner, FP8GroupedLinear):
                    # Laid out as the k-grouped FP8 wgrad accumulates in place (transposed where
                    # it computes the product transposed), not transposed twice per micro-batch.
                    owner.main_grad = fp8_grouped_wgrad_empty(size, device)
                else:
                    owner.main_grad = torch.empty(size, dtype=torch.float32, device=device)
                owner.main_grad.untyped_storage().resize_(0)
                if isinstance(owner, EmbeddingWithMainGrad):
                    for module, name in zip(info.shared_modules, info.shared_param_names):
                        if isinstance(module, BF16Linear) and name == "weight":
                            module.main_grad = owner.main_grad
                            module.lazy_main_grad = lazy
                pairs.append((fsdp_param, owner.main_grad))
            if pairs:
                _attach_main_grads(group, pairs, lazy=lazy)


def _attach_main_grads(
    group: FSDPParamGroup,
    pairs: List[Tuple[FSDPParam, torch.Tensor]],
    *,
    lazy: bool = False,
) -> None:
    """
    Make the group reduce main_grad in place of a .grad.
    """
    orig_pre_backward, orig_post_backward = group.pre_backward, group.post_backward

    def pre_backward(*args: Any) -> None:
        for _, main_grad in pairs:
            if main_grad.untyped_storage().size() == 0:
                main_grad.untyped_storage().resize_(main_grad.numel() * main_grad.element_size())
                main_grad.zero_()
        orig_pre_backward(*args)

    def post_backward(*args: Any) -> None:
        if not group.reduce_grads:
            orig_post_backward(*args)
            return
        # Keep any gradient the weight got outside its layer, e.g. kv_b_proj in MLA ring attention.
        for fsdp_param, main_grad in pairs:
            storage = main_grad.untyped_storage()
            if storage.nbytes() == 0:
                # FSDP may call post_backward on a group that has never been unsharded.
                if not lazy or not hasattr(fsdp_param, "_unsharded_param"):
                    continue
                if not fsdp_param.unsharded_param.requires_grad:
                    continue
                # Keep the reduce-scatter inputs consistent across ranks for unused weights.
                storage.resize_(main_grad.numel() * main_grad.element_size())
                main_grad.zero_()
            param = fsdp_param.unsharded_param
            if param.grad is not None:
                main_grad.add_(param.grad)
            # A transposed main_grad is made contiguous once per step for the reduce-scatter.
            if lazy and isinstance(fsdp_param._module_info.module, FP8Linear):
                param.grad_dtype = None
            param.grad = main_grad.contiguous()
        orig_post_backward(*args)
        # FSDP2 has copied main_grad into the reduce-scatter input on this stream.
        for _, main_grad in pairs:
            main_grad.untyped_storage().resize_(0)

    if not lazy:
        group.pre_backward = pre_backward
    group.post_backward = post_backward


def install_raw_main_grad(model: nn.Module) -> None:
    """Give every raw parameter named in a module's ``fp8_raw_params`` an fp32 main_grad, after
    fully_shard (alongside install_wgrad_accumulation). Only the fused FP8 expert path
    (operators/fp8_experts.py) and the BF16 CuTe experts (operators/bf16_experts.py) write it, so
    nothing is installed otherwise."""
    if not ((training.fp8 and fp8_fused_experts_supported()) or (not training.fp8 and bf16_experts_supported())):  # fmt: skip
        return
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        for group in fully_shard.state(module)._fsdp_param_groups:
            pairs = []
            for fsdp_param in group.fsdp_params:
                owner = fsdp_param._module_info.module
                name = fsdp_param._module_info.param_name
                if name not in getattr(owner, "fp8_raw_params", ()):
                    continue
                mg = torch.empty(fsdp_param._orig_size, dtype=torch.float32, device=fsdp_param.device)  # fmt: skip
                mg.untyped_storage().resize_(0)
                owner.__dict__.setdefault(MAIN_GRADS, {})[name] = mg
                pairs.append((fsdp_param, mg))
            if pairs:
                _attach_main_grads(group, pairs)


def install_side_grads(model: nn.Module) -> None:
    """
    Keep .grad of each FSDP2 parameter empty while the step accumulates, after the main_grad
    installs (its post_backward has to run before theirs).
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            for group in fully_shard.state(module)._fsdp_param_groups:
                attach_side_grads(group)


def attach_side_grads(group: FSDPParamGroup) -> None:
    """
    Move a .grad whose dtype differs from that of its parameter into a per-parameter sum during the
    step, and hand the sums back as .grad when the group reduces.
    """
    orig_pre_backward, orig_post_backward = group.pre_backward, group.post_backward
    sums: Dict[int, torch.Tensor] = {}
    hooked: Dict[int, torch.Tensor] = {}

    def make_hook(index: int):
        def hook(param: torch.Tensor) -> None:
            grad = param.grad
            if grad is None or grad.dtype == param.dtype:
                return
            if index in sums:
                sums[index].add_(grad)
            else:
                sums[index] = grad
            param.grad = None

        return hook

    def pre_backward(*args: Any) -> None:
        # The unsharded parameters exist once the group has been all-gathered; FSDP2 keeps the
        # same objects across steps, so each is hooked once (again if FSDP2 ever replaces it).
        for index, fsdp_param in enumerate(group.fsdp_params):
            param = fsdp_param.unsharded_param
            if hooked.get(index) is not param:
                param.register_post_accumulate_grad_hook(make_hook(index))
                hooked[index] = param
        orig_pre_backward(*args)

    def post_backward(*args: Any) -> None:
        if group.reduce_grads:
            for index, fsdp_param in enumerate(group.fsdp_params):
                grad = sums.pop(index, None)
                if grad is not None:
                    param = fsdp_param.unsharded_param
                    param.grad = grad if param.grad is None else grad.add_(param.grad)
        orig_post_backward(*args)

    group.pre_backward = pre_backward
    group.post_backward = post_backward
