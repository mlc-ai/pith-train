"""
Configure FSDP2 for full-model training and register DualPipeV stage forwards.
"""

import functools
from typing import Any

import torch
from torch import nn
from torch.distributed import _spmd_no_typecheck
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    TrainingState,
    _dynamo_disable,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup,
    RegisterPostBackwardFunction,
)
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

from pithtrain.contexts import training
from pithtrain.modules.fp8_param_gather import (
    install_fp8_param_gather,
    install_raw_fp8_param_gather,
)
from pithtrain.modules.wgrad_accumulation import (
    install_raw_main_grad,
    install_side_grads,
    install_wgrad_accumulation,
)
from pithtrain.operators.grouped_linear import FP8GroupedLinear
from pithtrain.operators.linear import FP8Linear


def is_sequence(x: Any) -> bool:
    return type(x) in (tuple, list) or (isinstance(x, tuple) and hasattr(type(x), "_fields"))


def rebuild_sequence(x: Any, elems) -> Any:
    return type(x)(*elems) if hasattr(type(x), "_fields") else type(x)(elems)


SCALAR_TYPES = (bool, int, float, str, type(None))
NOT_PLAIN, NEEDS_CAST = 1, 2


def scan_tree(x: Any, dtype: torch.dtype | None, grads: list) -> int:
    """
    Walk x once and return its flags: NOT_PLAIN unless x holds only tensors, tuples, named tuples,
    lists, None and scalars; NEEDS_CAST if casting its floating tensors to dtype (None: no cast)
    would change one. Appends its grad-requiring tensors to grads in depth-first order, the order
    of FSDP's collect_grad_tensors.
    """
    if isinstance(x, torch.Tensor):
        if x.requires_grad:
            grads.append(x)
        if dtype is not None and x.dtype != dtype and torch.is_floating_point(x):
            return NEEDS_CAST
        return 0
    if isinstance(x, SCALAR_TYPES):
        return 0
    if not is_sequence(x):
        return NOT_PLAIN
    flags = 0
    for elem in x:
        if not isinstance(elem, SCALAR_TYPES):
            flags |= scan_tree(elem, dtype, grads)
    return flags


def scan_call(args: tuple, kwargs: dict, dtype: torch.dtype | None, grads: list) -> int:
    flags = scan_tree(args, dtype, grads)
    for value in kwargs.values():
        flags |= scan_tree(value, dtype, grads)
    return flags


def cast_tree(x: Any, dtype: torch.dtype) -> Any:
    """
    Matches FSDP's _cast_fp_tensor on a plain structure.
    """
    if isinstance(x, torch.Tensor):
        return x.to(dtype) if torch.is_floating_point(x) and x.dtype != dtype else x
    if is_sequence(x):
        return rebuild_sequence(x, [cast_tree(elem, dtype) for elem in x])
    return x


def replace_grad_tensors(x: Any, replacements) -> Any:
    if isinstance(x, torch.Tensor):
        return next(replacements) if x.requires_grad else x
    if is_sequence(x):
        return rebuild_sequence(x, [replace_grad_tensors(elem, replacements) for elem in x])
    return x


def backward_state_call_ok(state: Any) -> bool:
    """
    Whether a call to a module in PRE_BACKWARD needs only the input cast.
    """
    if torch.compiler.is_compiling() or state._mp_policy.output_dtype is not None:
        return False
    return all(group.is_unsharded for group in state._fsdp_param_groups)


def cast_call_inputs(state: Any, args: tuple, kwargs: dict, flags: int) -> tuple[tuple, dict]:
    """
    FSDP's _cast_forward_inputs, given the scan_call flags of the arguments.
    """
    if flags & NOT_PLAIN:
        return state._cast_forward_inputs(args, kwargs)
    if flags & NEEDS_CAST:
        dtype = state._mp_policy.param_dtype
        return cast_tree(args, dtype), {
            name: cast_tree(value, dtype) for name, value in kwargs.items()
        }
    return args, kwargs


def repeat_call_ok(state: Any) -> bool:
    """
    Check whether already-gathered weights let this call skip the full FSDP forward hooks.
    """
    if not torch.is_grad_enabled() or torch.compiler.is_compiling() or is_bw():
        return False
    if torch._C._are_functorch_transforms_active():
        return False
    if state._training_state != TrainingState.IDLE or state._states_to_forward_prefetch:
        return False
    if state._mp_policy.output_dtype is not None:
        return False

    root = state._state_ctx.iter_forward_root
    if root is state:
        return False
    for group in state._fsdp_param_groups:
        if root is None and group.comm_ctx.all_gather_state is not None:
            return False
        if group._training_state != TrainingState.IDLE or group._all_gather_result is not None:
            return False
        if not group.is_unsharded or group._reshard_after_forward:
            return False
    return True


def register_fsdp_forward_method(module: nn.Module, method_name: str) -> None:
    """
    Register a staged call with a fast path for already-gathered layers. Use full FSDP hooks
    when weights need gathering, a forward root is pending, prefetch or output casting is set,
    gradients are disabled, or the call is traced. The fast path keeps FSDP's state transitions,
    input casts, backward hook registration and forward order. In PRE_BACKWARD with weights
    already gathered, only cast the inputs.
    """
    orig_method = getattr(module, method_name)

    @functools.wraps(orig_method)
    def wrapped_method(self, *args, **kwargs):
        state = self._get_fsdp_state()
        policy = state._mp_policy
        dtype = policy.param_dtype if policy.cast_forward_inputs else None
        if state._training_state == TrainingState.PRE_BACKWARD and backward_state_call_ok(state):
            if dtype is not None:
                flags = scan_call(args, kwargs, dtype, [])
                args, kwargs = cast_call_inputs(state, args, kwargs, flags)
            return orig_method(*args, **kwargs)
        if not repeat_call_ok(state):
            args, kwargs = state._pre_forward(self, args, kwargs)
            out = orig_method(*args, **kwargs)
            return state._post_forward(self, args, out)
        groups = state._fsdp_param_groups
        tensors = []
        flags = scan_call(args, kwargs, dtype, tensors)
        plain = not flags & NOT_PLAIN
        state._training_state = TrainingState.FORWARD
        args, kwargs = cast_call_inputs(state, args, kwargs, flags)
        recollect = bool(flags & NEEDS_CAST)
        for group in groups:
            group._training_state = TrainingState.FORWARD
            if not plain:
                args, kwargs = group._register_post_backward_hook(args, kwargs)
                continue

            if recollect:
                tensors = []
                scan_call(args, kwargs, None, tensors)
            recollect = True
            if tensors:
                applied = RegisterPostBackwardFunction.apply(group, *tensors)
                replacements = iter(applied)
                args = replace_grad_tensors(args, replacements)
                kwargs = {
                    name: replace_grad_tensors(value, replacements)
                    for name, value in kwargs.items()
                }
        out = orig_method(*args, **kwargs)
        for group in groups:
            group._record_post_forward()
            group._training_state = TrainingState.IDLE
        outs = []
        if not scan_tree(out, None, outs) & NOT_PLAIN:
            for tensor in outs:
                tensor.register_hook(state._pre_backward)
        else:
            out = state._register_pre_backward_hook(out)
        state._training_state = TrainingState.IDLE
        return out

    setattr(module, method_name, wrapped_method.__get__(module, type(module)))


def trim_post_backward(post_backward):
    """
    Wrap FSDPParamGroup.post_backward so that a backward that reduces nothing skips FSDP's debug log
    and profiler ranges; one that reduces runs FSDP's own.
    """

    @functools.wraps(post_backward)
    def trimmed(param_group, *unused):
        if param_group.reduce_grads:
            return post_backward(param_group, *unused)
        with _spmd_no_typecheck():
            param_group._training_state = TrainingState.POST_BACKWARD
            param_group._post_backward_pending = True
            param_group._set_unsharded_grad_dtypes(defer_upcast=False)
            if param_group.reshard_after_backward:
                param_group.reshard()

    return trimmed


def configure_fsdp(model: nn.Module) -> bool:
    """
    Sum gradients and defer sync to the last micro-batch when decoder groups retain weights.
    Use the root's forward policy when it owns the decoder. PyTorch retains the root by default.
    """
    if not isinstance(model, FSDPModule):
        raise ValueError("training.prepare must call fully_shard on the model itself")
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)
    groups = [
        group
        for layer in model.layers
        if isinstance(layer, FSDPModule)
        for group in fully_shard.state(layer)._fsdp_param_groups
    ]
    root = fully_shard.state(model)
    groups = groups or (() if root._auto_reshard_after_forward else root._fsdp_param_groups)
    return not any(group._reshard_after_forward for group in groups)


def frozen_param_dtype(param: nn.Parameter) -> torch.dtype | None:
    """
    Keep frozen parameters, such as GLM's router correction bias, in their stored dtype.
    """
    return None if param.requires_grad else param.dtype


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Build FSDP's Dynamo-disabled hook wrappers once, and skip post-backward logging when nothing is
    reduced. Shard each V-chunk on the attention mesh and routed experts on the expert mesh.
    Register staged forwards and gradient hooks, and install FP8 gather hooks under FP8 training.
    """
    bf16, fp32 = training.PARAM_DTYPE, torch.float32
    mp = MixedPrecisionPolicy(
        param_dtype=bf16,
        reduce_dtype=fp32,
        cast_forward_inputs=True,
        param_dtype_override_fn=frozen_param_dtype,
    )
    disable_code = _dynamo_disable(lambda: None).__code__
    for cls, name in (
        (FSDPState, "_pre_forward"),
        (FSDPState, "_post_forward"),
        (FSDPState, "_pre_backward"),
        (FSDPState, "_root_post_backward_final_callback"),
        (FSDPParamGroup, "pre_backward"),
        (FSDPParamGroup, "post_backward"),
    ):
        hook = cls.__dict__[name]
        if getattr(hook, "__code__", None) is disable_code:
            func = hook.__wrapped__
            if name == "post_backward":
                func = trim_post_backward(func)
            func = torch._dynamo.disable(func, recursive=True, reason="skipping FSDP hooks")
            setattr(cls, name, func)
    for chunk in model:
        for name, child in chunk.named_children():
            if name != "layers" and next(child.parameters(), None) is not None:
                fully_shard(child, mesh=attn_mesh, reshard_after_forward=True, mp_policy=mp)
        for layer in chunk.layers.values():
            if hasattr(layer.mlp, "experts"):
                experts = layer.mlp.experts
                fully_shard(experts, mesh=expt_mesh, reshard_after_forward=False, mp_policy=mp)
                if hasattr(experts, "forward_from_tokens"):
                    register_fsdp_forward_method(experts, "forward_from_tokens")
            fully_shard(layer, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)
            register_fsdp_forward_method(layer, "forward_stage1")
            register_fsdp_forward_method(layer, "forward_stage3")
            register_fsdp_forward_method(layer, "forward_stage5")
        if chunk.mtp_layer is not None:
            register_fsdp_forward_method(chunk.mtp_layer, "forward_mtp_input")
            register_fsdp_forward_method(chunk.mtp_layer, "forward_mtp_norm")
            register_fsdp_forward_method(chunk.lm_head, "forward_shared")
        fully_shard(chunk, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)

    if training.fp8:
        install_fp8_param_gather(model, (FP8Linear, FP8GroupedLinear))
        install_raw_fp8_param_gather(model)
    install_wgrad_accumulation(model)
    install_raw_main_grad(model)
    install_side_grads(model)
