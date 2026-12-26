from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from transformers import AutoConfig

from pithtrain.config import SlottedDefault
from pithtrain.contexts import distributed, training
from pithtrain.kernels import delta_matching_supported, fp8_dense_supported
from pithtrain.models.deepseek_v2 import DeepSeekV2Stage
from pithtrain.models.gpt_oss import GptOssStage
from pithtrain.models.qwen3_moe import Qwen3MoeStage
from pithtrain.models.qwen35 import Qwen35TextModel, Qwen35TextStage
from pithtrain.models.qwen35_moe import Qwen35MoeRotaryEmbedding, Qwen35MoeTextStage
from pithtrain.modules import imbalance
from pithtrain.modules.fp8_param_gather import (
    install_fp8_param_gather,
    precompute_fp8_param_scales,
)
from pithtrain.modules.fsdp import configure_fsdp, shard_pipeline
from pithtrain.modules.load_balance import make_load_balance_loss_fn
from pithtrain.modules.optimizer import Muon
from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
from pithtrain.operators.grouped_linear import FP8GroupedLinear, GroupedLinear
from pithtrain.operators.linear import BF16Linear, FP8Linear, FP8LinearWithMainGrad
from pithtrain.pipeline import DualPipeV
from pithtrain.pipeline.layout import split_layers

__all__ = [
    "Prepare",
    "TrainingCfg",
    "is_muon_param",
    "make_muon_optimizer",
    "make_adamw_optimizer",
    "make_wsd_scheduler",
    "make_constant_scheduler",
    "init_weights",
    "setup_model",
    "offload_training_state",
    "reload_training_state",
    "setup_training",
]

type Prepare = Callable[[nn.Module], None]


def is_muon_param(name: str, param: torch.Tensor) -> bool:
    """
    Return whether a parameter belongs to the Muon group. Exclude scalars, vectors, biases and
    embedding, output head and router weights.
    """
    if param.ndim < 2:
        return False
    if name.endswith(".bias") or name.endswith("_bias"):
        return False
    if name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight"):
        return False
    if ".gate.weight" in name or ".router.weight" in name:
        return False
    return True


def make_muon_optimizer(cfg: TrainingCfg, *, weight_decay: float = 0.1) -> tuple[Optimizer, ...]:
    """
    The default weight_decay of 0.1 follows "Muon is Scalable for LLM Training"; decaying the norm
    weights too bounds the output RMS.
    """
    muon_params, adamw_params = [], []
    for name, param in training.model.named_parameters():
        if not param.requires_grad:
            continue
        if is_muon_param(name, param):
            muon_params.append(param)
        else:
            adamw_params.append(param)
    kwargs = dict(lr=cfg.lr, weight_decay=weight_decay)
    return Muon(muon_params, **kwargs), AdamW(adamw_params, **kwargs)


def make_adamw_optimizer(cfg: TrainingCfg, *, weight_decay: float = 0.1) -> tuple[Optimizer, ...]:
    kwargs = dict(lr=cfg.lr, weight_decay=weight_decay)
    return (AdamW(training.model.parameters(), fused=True, **kwargs),)


def make_wsd_scheduler(
    cfg: TrainingCfg,
    *,
    start_lr: float = 0.0,
    warmup_ratio: float = 0.0,
    final_lr: float = 0.0,
    decay_ratio: float = 0.1,
    decay_shape: Literal["cosine", "linear"] = "cosine",
) -> tuple[LRScheduler, ...]:
    """
    Warmup-stable-decay: linear warmup from start_lr, hold lr, then cosine or linear decay to
    final_lr. Set decay_ratio = 1 - warmup_ratio for a pure anneal.
    """
    if decay_shape not in ("cosine", "linear"):
        raise ValueError(f"Unknown decay_shape: {decay_shape!r}")
    if warmup_ratio + decay_ratio > 1:
        raise ValueError("warmup_ratio + decay_ratio must be <= 1")

    max_steps = cfg.max_steps
    warmup_steps, decay_steps = round(warmup_ratio * max_steps), round(decay_ratio * max_steps)
    stable_steps = max_steps - warmup_steps - decay_steps
    start_factor, final_factor = start_lr / cfg.lr, final_lr / cfg.lr

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return start_factor + (1 - start_factor) * (step / warmup_steps)
        if decay_steps == 0 or step < warmup_steps + stable_steps:
            return 1.0
        t = min((step - warmup_steps - stable_steps) / decay_steps, 1.0)
        match decay_shape:
            case "cosine":
                return final_factor + (1 - final_factor) * 0.5 * (1 + math.cos(math.pi * t))
            case "linear":
                return 1.0 + (final_factor - 1.0) * t

    return tuple(LambdaLR(opt, lr_lambda) for opt in training.optimizers)


def make_constant_scheduler(cfg: TrainingCfg) -> tuple[LRScheduler, ...]:
    return tuple(LambdaLR(opt, lambda _: 1.0) for opt in training.optimizers)


@dataclass(init=False, slots=True)
class TrainingCfg(SlottedDefault):
    sequence_length: int
    """
    The number of tokens in each training sample. For packed variable-length samples it is an
    upper bound on the tokens in one micro-batch.
    """

    cp_mode: Literal["ring", "head"] = "ring"
    """
    Ring keeps zigzag sequence shards. Head exchange uses contiguous shards and requires both
    query and KV head counts to divide evenly over the CP ranks.
    """

    seed: int = 1234

    lr: float

    max_steps: int

    micro_batch_size: int

    global_batch_size: int
    """
    The number of samples in a step, across all data-parallel ranks; gradients accumulate over the
    micro-batches that make it up.
    """

    head_chunk_size: int = 0
    """
    Tokens per BF16 output projection and cross-entropy chunk in dense Qwen3.5 at PP=1.
    Zero uses the full micro-batch logits.
    """

    optimizer: Callable[[TrainingCfg], tuple[Optimizer, ...]]
    """
    Builds the optimizers from this config: make_muon_optimizer, make_adamw_optimizer or your own.
    """

    scheduler: Callable[[TrainingCfg], tuple[LRScheduler, ...]]
    """
    Builds one scheduler per optimizer from this config: make_wsd_scheduler,
    make_constant_scheduler or your own.
    """

    prepare: Prepare | None = None
    """
    Shard the model in place with fully_shard and optionally apply activation checkpointing.
    Required for full-model training. Receives the model on the meta device.
    """

    pp_layout: tuple[int, ...] | None = None
    """
    Decoder layers per DualPipeV chunk, in execution order. A pipeline rank's two chunks may
    differ by at most one layer. Defaults to the model's own partition.
    """

    model: Path
    """
    A HuggingFace model directory. Only its config.json is read; the weights come from the
    checkpoint or from init_weights.
    """

    hf_import_path: Optional[Path] = None
    """
    A HuggingFace safetensors directory to stream the initial weights from. Used only when
    save_location holds no checkpoint. Supports Qwen3, DeepSeek-V2, GPT-OSS (MXFP4) and
    Qwen3.5 dense/MoE.
    """

    save_interval: Optional[int] = None
    """
    Steps between checkpoint saves. When None, nothing is saved, but a checkpoint is still loaded
    from save_location if set.
    """

    save_location: Optional[Path] = None
    """
    The checkpoint directory; checkpoints are loaded from and saved to
    <save_location>/torch-dcp/<step>. When None, the model trains from scratch and saves nothing.
    """

    moe_load_balance_coef: float = 0.0
    """
    Coefficient of the MoE load balance loss, typically 1e-2 to 1e-1; 0 disables it.
    """

    moe_load_balance_type: Literal["micro-batch", "global-batch", "sequence"] = "micro-batch"
    """
    Scope of the MoE load balance loss.

    micro-batch: one loss per micro-batch (https://arxiv.org/abs/2101.03961).
    global-batch: expert frequencies summed over the dp x cp ranks and the step's micro-batches
    (https://arxiv.org/abs/2501.11873).
    sequence: one loss per sequence, averaged over the batch (https://arxiv.org/abs/2405.04434).
    """

    benchmark: bool = False
    """
    Benchmark mode, for throughput measurement only: trains on SyntheticDataset (cfg.dataset is
    ignored) and replays MoE routing with a realistic expert-load imbalance (imbalance.SIGMA).
    """

    fp8: bool = False
    """
    Train the linear layers in FP8 through DeepGEMM with 128-element block scaling; False is BF16.
    """

    fp8_attention: bool = False
    """
    Use causal FP8 Delta-Matching for dense Qwen3.5 full attention at CP=1.
    """

    init_std: float = 0.02

    nsys_start: Optional[int] = None
    """
    Step at whose start the CUDA profiler starts, for Nsight Systems; None disables it.
    """

    nsys_stop: Optional[int] = None
    """
    Step at whose start the CUDA profiler stops, so this step is not profiled. To profile step N
    alone, set nsys_start=N and nsys_stop=N+1.
    """

    memory_profile_start: Optional[int] = None
    """
    Step at whose start CUDA memory history recording starts, with stack traces of allocations
    and frees; None disables it.
    """

    memory_profile_stop: Optional[int] = None
    """
    Step at whose start the recorded history is dumped to memory_profile_output and recording
    stops. To profile step N alone, set memory_profile_start=N and memory_profile_stop=N+1.
    """

    memory_profile_output: Path = Path.cwd()
    """
    Directory of the CUDA memory snapshots, one snapshot-rank<rank>.pickle per rank. View them at
    https://pytorch.org/memory_viz in a browser.
    """


def init_weights(
    model: nn.Module,
    num_layers: int,
    init_std: float = 0.02,
    seed: int = 0,
    *,
    pipeline_chunks: bool = True,
) -> None:
    """
    Initialize this rank's V-chunks (an nn.Sequential of two models) in place, before FSDP shards
    them. Every parameter of 2 or more dims draws from N(0, init_std), except o_proj and down_proj,
    which use N(0, init_std / sqrt(2 * num_layers)) with num_layers of the full model. 1D parameters
    stay as they are.

    Each parameter draws from a stream keyed by its name in the full model, and each routed expert
    of a 3D stacked expert weight from one keyed also by its global expert index, so every parallel
    layout starts from the same weights. The 2D stacked expert biases of gpt-oss draw as one tensor,
    so they differ across EP sizes.
    """
    output_std = init_std / math.sqrt(2.0 * num_layers)
    for chunk_name, param in model.named_parameters():
        if param.dim() < 2:
            continue
        name = chunk_name.split(".", 1)[1] if pipeline_chunks else chunk_name
        std = output_std if "o_proj" in name or "down_proj" in name else init_std
        # Routed experts are stacked (local experts, ...), the local ones of this EP rank.
        if ".experts." in name and param.dim() == 3:
            first_expert = distributed.ep_rank * param.shape[0]
            for local_idx in range(param.shape[0]):
                generator = weight_generator(seed, name, param.device, first_expert + local_idx)
                torch.nn.init.normal_(param[local_idx], mean=0.0, std=std, generator=generator)
        else:
            generator = weight_generator(seed, name, param.device)
            torch.nn.init.normal_(param, mean=0.0, std=std, generator=generator)


def weight_generator(seed: int, name: str, device: torch.device, *index: int) -> torch.Generator:
    key = (*name.encode(), *index)
    state = np.random.SeedSequence(seed, spawn_key=key).generate_state(1, np.uint64)[0]
    return torch.Generator(device=device).manual_seed(int(state))


@torch.no_grad()
def init_dense_weights(model: Qwen35TextModel, module_config, cfg: TrainingCfg) -> None:
    """
    Copy the local slices of the original CPU initialization into the prepared model. Drawing
    the full tensors preserves the seeded values, including the constructor's 1D parameters.
    """
    initial = Qwen35TextModel(module_config)
    init_weights(
        initial, module_config.num_hidden_layers, cfg.init_std, cfg.seed, pipeline_chunks=False
    )
    weights = dict(initial.named_parameters())
    for name, param in model.named_parameters():
        weight = weights[name]
        if isinstance(param, DTensor):
            shard = distribute_tensor(
                weight, param.device_mesh, param.placements, src_data_rank=None
            )
            param.to_local().copy_(shard.to_local())
        else:
            param.copy_(weight)


def setup_model(cfg: TrainingCfg) -> None:
    """
    Prepare a full Qwen3.5 model at PP=1 or build the two local DualPipeV chunks.
    """
    module_config = AutoConfig.from_pretrained(cfg.model).get_text_config()
    model_type = module_config.model_type
    ModelClass = {
        "deepseek_v2": DeepSeekV2Stage,
        "qwen3_moe": Qwen3MoeStage,
        "gpt_oss": GptOssStage,
        "qwen3_5_moe_text": Qwen35MoeTextStage,
        "qwen3_5_text": Qwen35TextStage,
    }.get(model_type)
    if ModelClass is None:
        raise ValueError(f"training.model={cfg.model!s} has unsupported model_type={model_type!r}")

    if cfg.head_chunk_size < 0 or (
        cfg.head_chunk_size and (model_type != "qwen3_5_text" or distributed.pp_size != 1)
    ):
        raise ValueError("head_chunk_size must be nonnegative and requires dense Qwen3.5 at PP=1")

    cp_size = distributed.cp_size
    divisor = 2 * cp_size if cfg.cp_mode == "ring" else cp_size
    if cfg.sequence_length % divisor:
        raise ValueError(f"sequence_length must be divisible by {divisor} in {cfg.cp_mode} mode")
    module_config.max_position_embeddings = cfg.sequence_length

    training.cp_mode = cfg.cp_mode
    if cfg.fp8_attention and (
        model_type != "qwen3_5_text"
        or cp_size != 1
        or not delta_matching_supported(module_config.head_dim, cfg.sequence_length)
    ):
        raise ValueError("Delta-Matching requires dense Qwen3.5, CP=1 and a supported geometry")
    training.fp8_attention = cfg.fp8_attention
    num_layers, stage_count = module_config.num_hidden_layers, 2 * distributed.pp_size
    layout = cfg.pp_layout or split_layers(num_layers, stage_count)
    assert len(layout) == stage_count and sum(layout) == num_layers, layout
    assert all(abs(a - b) <= 1 for a, b in zip(layout, reversed(layout))), layout
    training.pp_layout = layout
    training.fp8 = cfg.fp8
    training.Linear = FP8Linear if cfg.fp8 else BF16Linear
    training.GroupedLinear = FP8GroupedLinear if cfg.fp8 else GroupedLinear

    if model_type == "qwen3_5_text" and distributed.pp_size == 1:
        if cfg.fp8 and fp8_dense_supported():
            training.Linear = FP8LinearWithMainGrad
        if cfg.prepare is None:
            raise ValueError(
                "training.prepare=None. Call fully_shard in the recipe's prepare(model). "
                "See the dense scripts in benchmarks/end2end."
            )
        # The HF loader fills every parameter shard when there is no resumable DCP location.
        from_hf = cfg.hf_import_path is not None and cfg.save_location is None
        with torch.device("meta"):
            model = Qwen35TextModel(module_config)
        cfg.prepare(model)
        if module_config.tie_word_embeddings:
            embed, head = model.embed_tokens, model.lm_head
            same_group = fully_shard.state(embed) is fully_shard.state(head)
            if embed.weight is not head.weight or not same_group:
                raise ValueError(
                    "training.prepare must put tied embed_tokens and lm_head in one FSDP group"
                )
        training.defer_gradient_sync = configure_fsdp(model)
        model.to_empty(device=distributed.device)
        model.rotary_emb = Qwen35MoeRotaryEmbedding(module_config).to(distributed.device)
        if not from_hf:
            init_dense_weights(model, module_config, cfg)
        if cfg.fp8:
            install_fp8_param_gather(model, (FP8Linear,))
            if not from_hf:
                precompute_fp8_param_scales()
        install_wgrad_accumulation(model, lazy=True)
        training.model = model
        return

    if getattr(module_config, "tie_word_embeddings", False):
        raise ValueError("DualPipeV cannot tie word embeddings; use pipeline_parallel_size=1")
    modules = nn.Sequential(ModelClass(module_config, phase=0), ModelClass(module_config, phase=1))
    init_weights(modules, module_config.num_hidden_layers, cfg.init_std, cfg.seed)
    attn_mesh = distributed.attn_mesh["dp", "cp"]._flatten()
    shard_pipeline(modules, attn_mesh, distributed.expt_mesh["dp"])

    # The two V-chunks build identical read-only rotary caches; share one to save memory.
    if hasattr(modules[0], "rotary_emb") and hasattr(modules[1], "rotary_emb"):
        modules[1].rotary_emb = modules[0].rotary_emb

    local_seq_len = cfg.sequence_length // cp_size

    if cfg.moe_load_balance_coef > 0:
        lb_group = attn_mesh.get_group()
        for i in range(2):
            for layer in modules[i].layers.values():
                gate = getattr(layer.mlp, "gate", None) or getattr(layer.mlp, "router", None)
                if gate is not None:
                    loss_fn = make_load_balance_loss_fn(
                        cfg.moe_load_balance_type,
                        cfg.moe_load_balance_coef,
                        lb_group,
                        sequence_length=local_seq_len,
                        cp_group=distributed.cp_group,
                    )
                    if hasattr(loss_fn, "init_buffers"):
                        loss_fn.init_buffers(gate.num_experts, gate.weight.device)
                    gate.load_balance_loss_fn = loss_fn

    if cfg.benchmark:
        for name, module in modules.named_modules():
            if hasattr(module, "router_replay"):
                layer = int(name.split("layers.")[1].split(".")[0])
                module.router_replay = imbalance.replay(module.num_experts, layer)

    training.model = DualPipeV(modules)


offloaded_state: list[tuple[torch.UntypedStorage, torch.Tensor]] = []
"""
Each evicted CUDA storage with its pinned host copy; non-empty only while offloaded.
"""

offload_buffer_pool: dict[int, list[torch.Tensor]] = {}
"""
Free pinned host buffers by byte size, kept for the life of the process, because page-locking is
the expensive part of an offload.
"""


def take_pinned_buffer(num_bytes: int) -> torch.Tensor:
    free = offload_buffer_pool.setdefault(num_bytes, [])
    if free:
        return free.pop()
    return torch.empty(num_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)


def storage_bytes(storage: torch.UntypedStorage) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)


def training_state_storages() -> list[torch.UntypedStorage]:
    """
    Deduplicated by address, because FSDP2's padded shard buffer and a parameter's local tensor
    share one allocation.
    """
    storages: dict[int, torch.UntypedStorage] = {}

    def collect(tensor: torch.Tensor) -> None:
        local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
        if local.device.type != "cuda":
            return
        storage = local.untyped_storage()
        if storage.size() > 0:
            storages.setdefault(storage.data_ptr(), storage)

    for param in training.model.parameters():
        collect(param)
    for optimizer in training.optimizers:
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    collect(value)

    return list(storages.values())


def offload_training_state() -> None:
    """
    Copy this rank's parameter shards and optimizer state to pinned host memory and free their
    GPU storages. Tensors keep their identity, so reload_training_state restores them in place.
    Gradients stay on the GPU. Nothing may read or write the state until reload_training_state
    clears training.offloaded. A no-op while already offloaded.
    """
    if training.offloaded:
        return

    # An unsharded parameter is a separate allocation that the storage walk would miss.
    for module in training.model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()

    evicted = []
    for storage in training_state_storages():
        host = take_pinned_buffer(storage.size())
        host.copy_(storage_bytes(storage), non_blocking=True)
        evicted.append((storage, host))

    # Publish and free only after all copies finish; a pinning failure must allow retry.
    torch.cuda.synchronize()
    offloaded_state.extend(evicted)
    training.offloaded = True
    for storage, _ in offloaded_state:
        storage.resize_(0)
    torch.cuda.empty_cache()


def reload_training_state() -> None:
    if not training.offloaded:
        return

    for storage, host in offloaded_state:
        storage.resize_(host.numel())
        storage_bytes(storage).copy_(host, non_blocking=True)

    # The copies are asynchronous, so no buffer may return to the pool until they land.
    torch.cuda.synchronize()
    for _, host in offloaded_state:
        offload_buffer_pool[host.numel()].append(host)
    offloaded_state.clear()
    training.offloaded = False


def setup_training(cfg: object) -> None:
    """
    Seed the training process and publish the prepared model, optimizers and schedulers.
    """
    assert hasattr(cfg, "training") and isinstance(cfg.training, TrainingCfg)
    random.seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)
    torch.cuda.manual_seed_all(cfg.training.seed)
    setup_model(cfg.training)
    training.optimizers = cfg.training.optimizer(cfg.training)
    training.schedulers = cfg.training.scheduler(cfg.training)
