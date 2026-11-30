"""
Pretrain a Qwen3-Omni Thinker on prepare_omni_data's output: text, image, audio and video samples
mixed at a fixed share per modality.

Each sample is one micro-batch of its own length, so micro_batch_size and the context-parallel size
are 1. Pipeline rank 0 reads and decodes the samples and broadcasts to the other pipeline ranks
what they need: each sample's media context and its target count. Text-only training does not
need this task: pretrain_lm reads the token shards that prepare_omni_data also writes.
"""

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.cuda
import wandb
from torch.distributed.elastic.multiprocessing.errors import record
from torch.utils.data import DataLoader
from transformers import AutoConfig

from pithtrain.config import SlottedDefault
from pithtrain.contexts import distributed, logging, training
from pithtrain.kernels import tune_kernels
from pithtrain.models.qwen3_omni_processor import Qwen3OmniBatch, Qwen3OmniCollator, processor_for
from pithtrain.modules.checkpoint import find_checkpoint, load_checkpoint, save_checkpoint
from pithtrain.modules.dataset import ManifestDataset, mixture_index
from pithtrain.modules.distributed import DistributedCfg, setup_distributed
from pithtrain.modules.fp8_param_gather import precompute_fp8_param_scales
from pithtrain.modules.hf_loader import load_hf_into_model
from pithtrain.modules.load_balance import MoELoadBalanceLossTracker
from pithtrain.modules.logging import LoggingCfg, activate_wandb, setup_logging
from pithtrain.modules.optimizer import clip_grad_norm, local_grads, scale_grads_
from pithtrain.modules.training import TrainingCfg, setup_training
from pithtrain.operators.cross_entropy import cross_entropy
from pithtrain.pipeline import Microbatch

__all__ = [
    "OmniDatasetCfg",
    "PretrainOmniCfg",
    "launch",
    "setup_dataset",
    "get_global_batch",
    "objective",
    "train_step",
]

MEDIA_INPUTS = ("pixel_values", "pixel_values_videos", "input_features")
"""
The processor outputs only the encoders read, on the first stage. The other outputs, the token ids,
attention mask, grids and timings, form the media context every stage reads.
"""


@dataclass(init=False, slots=True)
class OmniDatasetCfg(SlottedDefault):
    location: Path
    """
    The output directory of prepare_omni_data.
    """

    shares: Dict[str, float]
    """
    The relative share of the samples each modality takes, e.g. {"text": 1, "image": 1}, for this
    training stage. Modalities left out are not read.
    """

    num_workers: int = 4
    """
    DataLoader worker processes that decode and collate samples ahead of the step.
    """


@dataclass(init=False, slots=True)
class PretrainOmniCfg(SlottedDefault):
    distributed: DistributedCfg = field(default_factory=DistributedCfg)

    training: TrainingCfg = field(default_factory=TrainingCfg)

    logging: LoggingCfg = field(default_factory=LoggingCfg)

    dataset: OmniDatasetCfg = field(default_factory=OmniDatasetCfg)


def setup_dataset(cfg: PretrainOmniCfg, step: int) -> Optional[Iterator[Qwen3OmniBatch]]:
    """
    This data rank's samples from step on, collated by DataLoader workers ahead of use, on pipeline
    rank 0; None on the other pipeline ranks. The run's max_steps * global_batch_size samples follow
    the mixture index of the train manifests and step s reads positions s * global_batch_size on,
    so a resumed run reads the samples the interrupted one would have.
    """
    assert cfg.training.micro_batch_size == 1, "every Omni sample is one micro-batch"
    assert distributed.cp_size == 1, "Omni samples are not split across context-parallel ranks"
    if distributed.pp_rank != 0:
        return None
    location, shares = cfg.dataset.location, cfg.dataset.shares
    bundle = json.loads(Path(location, "bundle.json").read_text())
    recipe, train = bundle["recipe"], bundle["manifests"]["train"]
    manifests = [Path(location, name) for kind in shares for name in train[kind]]
    sizes = [bundle["statistics"]["train"][kind]["samples"] for kind in shares]
    global_batch_size, max_steps = cfg.training.global_batch_size, cfg.training.max_steps
    num_samples = max_steps * global_batch_size
    index = mixture_index(sizes, list(shares.values()), num_samples, cfg.training.seed)

    processor, thinker_config = processor_for(recipe["model_id"], recipe["revision"])
    vocab_size = AutoConfig.from_pretrained(cfg.training.model).get_text_config().vocab_size
    assert len(processor.tokenizer) <= vocab_size, "the model cannot embed the processor's tokens"
    # Preparation kept only the samples that fit the recipe's length.
    assert recipe["batch"]["max_length"] <= cfg.training.sequence_length
    batch = dict(recipe["batch"], max_length=cfg.training.sequence_length)
    collator = Qwen3OmniCollator(processor, thinker_config, **batch)

    # Sample m of step s on data rank r is at position s * global_batch_size + r + m * dp_size.
    dp_size, dp_rank = distributed.dp_size, distributed.dp_rank
    positions = np.arange(step, max_steps)[:, None] * global_batch_size + dp_rank
    positions = positions + dp_size * np.arange(global_batch_size // dp_size)
    dataset = ManifestDataset(manifests, location)
    kwargs = dict(batch_size=1, collate_fn=collator, num_workers=cfg.dataset.num_workers)
    # Forked rather than spawned: a spawned worker imports the launch script again, and with it
    # pithtrain.kernels, which initializes CUDA.
    kwargs["multiprocessing_context"] = "fork" if cfg.dataset.num_workers > 0 else None
    return iter(DataLoader(dataset, sampler=index[positions.ravel()], **kwargs))


def get_global_batch(
    cfg: PretrainOmniCfg, batches: Optional[Iterator[Qwen3OmniBatch]], device: torch.device
) -> Tuple[List[Microbatch], torch.Tensor]:
    """
    This step's micro-batches and their (target, token) counts. Pipeline rank 0 takes the samples
    from batches and sends the other pipeline ranks each sample's media context and target count
    in one broadcast; the labels and the encoder inputs stay on rank 0. A text sample has no media
    context, so a text model sees the calls of pretrain_lm.
    """
    local_batch_size = cfg.training.global_batch_size // distributed.dp_size
    samples, shared = [], [None]
    if distributed.pp_rank == 0:
        samples = [next(batches) for _ in range(local_batch_size)]
        shared[0] = []
        for sample in samples:
            inputs = sample.model_inputs
            context = {name: inputs[name] for name in inputs if name not in MEDIA_INPUTS}
            targets = int((sample.labels != -100).sum())
            shared[0].append((context, len(context) < len(inputs), targets))
    if distributed.pp_size > 1:
        torch.distributed.broadcast_object_list(shared, group=distributed.pp_group, group_src=0)

    microbatches, num_targets, num_tokens = [], 0, 0
    for i, (context, has_media, targets) in enumerate(shared[0]):
        context = {name: value.to(device, non_blocking=True) for name, value in context.items()}
        microbatch = Microbatch(
            model_inputs=(context["input_ids"],),
            cu_seqlens=None,
            objective_inputs=None,
            media_context=context if has_media else None,
        )
        if distributed.pp_rank == 0:
            inputs = samples[i].model_inputs
            microbatch.objective_inputs = (samples[i].labels.to(device, non_blocking=True),)
            media = {name: inputs[name] for name in MEDIA_INPUTS if name in inputs}
            if media:
                microbatch.media_inputs = {
                    name: value.to(device, non_blocking=True) for name, value in media.items()
                }
        microbatches.append(microbatch)
        num_targets += targets
        num_tokens += context["input_ids"].numel()
    counts = torch.tensor([num_targets, num_tokens], dtype=torch.float32, device=device)
    return microbatches, counts


def objective(
    model_outputs: Tuple[torch.Tensor, ...],
    objective_inputs: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    The loss is summed over the micro-batch's targets, not averaged: train_step divides by the
    global target count.
    """
    (logits,) = model_outputs
    (labels,) = objective_inputs
    logits = logits.view(-1, logits.size(-1))
    labels = labels.view(-1)
    num_targets = (labels != -100).sum().clamp_min(1)
    loss = cross_entropy(logits, labels, ignore_index=-100) * num_targets
    return loss, loss.detach()


def train_step(
    cfg: PretrainOmniCfg, batches: Optional[Iterator[Qwen3OmniBatch]], step: int
) -> None:
    start = cfg.training.nsys_start
    if start is not None and step == start:
        torch.cuda.cudart().cudaProfilerStart()
        # The first NVTX range in the profile window names each thread's mesh coordinates; a range,
        # not a mark, so the nsys UI shows it on the thread row.
        mesh, parts = distributed, list()
        parts.append(f"rank={mesh.rank}")
        parts.append(
            f"pp={mesh.pp_rank}/{mesh.pp_size} dp={mesh.dp_rank}/{mesh.dp_size} "
            f"cp={mesh.cp_rank}/{mesh.cp_size} ep={mesh.ep_rank}/{mesh.ep_size}"
        )
        torch.cuda.nvtx.range_push("; ".join(parts))
    start = cfg.training.memory_profile_start
    if start is not None and step == start:
        torch.cuda.memory._record_memory_history(max_entries=65536, stacks="python")

    device = torch.cuda.current_device()
    step_start_time = time.time()

    torch.cuda.memory.reset_peak_memory_stats()

    model, optimizers, schedulers = training.model, training.optimizers, training.schedulers
    model.train()

    assert cfg.training.global_batch_size % distributed.dp_size == 0

    microbatches, counts = get_global_batch(cfg, batches, device)

    # One detached loss per micro-batch on pipeline rank 0, an empty list on the other ranks.
    objective_outputs = model.step(microbatches, objective)

    # Samples differ in length and targets, so every data rank counts a different number of
    # targets: the loss and the gradients are normalized by the global count. FSDP reduces with a
    # plain sum, so this gives the target-weighted mean.
    dp_group = distributed.attn_mesh.get_group("dp")
    torch.distributed.all_reduce(counts, group=dp_group)
    num_targets, num_tokens = counts.clamp_min(1)
    if distributed.pp_rank == 0:
        loss = torch.stack(objective_outputs).sum()
        torch.distributed.all_reduce(loss, group=dp_group)
        loss = loss / num_targets
    scale_grads_(local_grads(model), 1.0 / num_targets)

    gradient_norm = clip_grad_norm(
        model, max_norm=1.0, norm_type=2, hsdp_replica=cfg.distributed.hsdp_replica
    )

    for optimizer, scheduler in zip(optimizers, schedulers):
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
    if training.fp8:
        precompute_fp8_param_scales()
    MoELoadBalanceLossTracker.reset()

    torch.cuda.synchronize()
    step_end_time = time.time()
    elapsed_tensor = torch.tensor(step_end_time - step_start_time, device=device)
    torch.distributed.all_reduce(elapsed_tensor, op=torch.distributed.ReduceOp.MAX)
    elapsed = elapsed_tensor.item()

    peak_gpu_mem = torch.cuda.max_memory_allocated() / 1024**3
    peak_gpu_mem = torch.tensor(peak_gpu_mem, device=device)
    torch.distributed.all_reduce(peak_gpu_mem, op=torch.distributed.ReduceOp.MAX)

    # The tracked values include the coefficient; dividing it out logs E * dot(f, p), where 1.0
    # is perfect balance (the Megatron-LM convention).
    moe_load_balance_coef = cfg.training.moe_load_balance_coef
    lb_total, lb_count = MoELoadBalanceLossTracker.get_total_count_and_clear()
    if moe_load_balance_coef > 0:
        lb_stats = torch.tensor([lb_total, lb_count], device=device)
        torch.distributed.all_reduce(lb_stats, op=torch.distributed.ReduceOp.SUM)
        lb_loss = (lb_stats[0] / lb_stats[1]).item() / moe_load_balance_coef
    else:
        lb_loss = 0.0

    logger = logging.stdout
    if distributed.rank == 0:
        max_steps = cfg.training.max_steps
        loss, lr = loss.item(), schedulers[0].get_last_lr()[0]
        tokens_per_second = num_tokens.item() / elapsed
        statements = []
        statements.append("step %08d/%08d" % (step + 1, max_steps))
        statements.append("step-time %.3f sec" % elapsed)
        statements.append("cross-entropy-loss %.4f" % loss)
        if moe_load_balance_coef > 0:
            statements.append("load-balance-loss %.6f" % lb_loss)
        statements.append("learning-rate %.6e" % lr)
        statements.append("gradient-norm %.4f" % gradient_norm.item())
        statements.append("tokens-per-second %s" % format(tokens_per_second, ",.0f"))
        statements.append("peak-gpu-memory %.2f GB" % peak_gpu_mem)
        logger.info(" | ".join(statements))
        activate_wandb(cfg)
        if logging.wandb is not None:
            metrics = dict()
            metrics["train/step"] = step
            metrics["train/cross-entropy-loss"] = loss
            if moe_load_balance_coef > 0:
                metrics["train/load-balance-loss"] = lb_loss
            metrics["train/learning-rate"] = lr
            metrics["train/gradient-norm"] = gradient_norm
            metrics["infra/tokens-per-second"] = tokens_per_second
            metrics["infra/peak-gpu-memory"] = peak_gpu_mem
            metrics["infra/step-time"] = elapsed
            wandb.log(metrics)

    completed = step + 1

    stop = cfg.training.nsys_stop
    if stop is not None and completed == stop:
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
    stop = cfg.training.memory_profile_stop
    if stop is not None and completed == stop:
        rank = distributed.rank
        cfg.training.memory_profile_output.mkdir(parents=True, exist_ok=True)
        path = Path(cfg.training.memory_profile_output, "snapshot-rank%05d.pickle" % rank)
        torch.cuda.memory._dump_snapshot(str(path))
        torch.cuda.memory._record_memory_history(enabled=None)

    if cfg.training.save_interval is not None:
        should_save = False
        should_save |= completed % cfg.training.save_interval == 0
        should_save |= completed == cfg.training.max_steps
        if should_save:
            assert cfg.training.save_location is not None
            save_checkpoint(cfg.training.save_location, completed)

    # Collect here so cyclic collection never fires mid-forward or mid-backward.
    gc.collect()


@record
def launch(cfg: PretrainOmniCfg) -> None:
    setup_logging(cfg)
    setup_distributed(cfg)
    step = find_checkpoint(cfg.training.save_location)
    # The workers start decoding while the model is set up.
    batches = setup_dataset(cfg, step or 0)
    setup_training(cfg)
    logger = logging.stdout
    logger.info("launch(cfg=%s)" % cfg)
    if step is not None:
        load_checkpoint(cfg.training.save_location, step)
        if training.fp8:
            precompute_fp8_param_scales()
    elif cfg.training.hf_import_path is not None:
        load_hf_into_model(cfg.training.hf_import_path, training.model)
        if training.fp8:
            precompute_fp8_param_scales()
    step = step or 0
    # Freeze the startup heap (model, datasets, compiled graphs) out of the collector, so the
    # per-step gc.collect() in train_step scans only what the step allocated.
    gc.collect()
    gc.freeze()
    gc.disable()
    # Install the cached kernel launch configs now; tune the ones the first step lacked after it.
    tune_kernels()
    first_step = step
    while step < cfg.training.max_steps:
        train_step(cfg, batches, step)
        if step == first_step:
            tune_kernels()
        step += 1
    gc.enable()
