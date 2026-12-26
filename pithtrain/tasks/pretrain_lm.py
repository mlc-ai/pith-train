import gc
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import List, Tuple

import torch
import torch.cuda
import torch.nn.functional as F
import wandb
from torch.distributed.elastic.multiprocessing.errors import record
from transformers import AutoConfig

from pithtrain.config import SlottedDefault
from pithtrain.contexts import distributed, logging, training
from pithtrain.kernels import tune_kernels
from pithtrain.modules.checkpoint import (
    find_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from pithtrain.modules.dataset import ConcatDataset, MemmapDataset, SyntheticDataset
from pithtrain.modules.distributed import DistributedCfg, setup_distributed
from pithtrain.modules.fp8_param_gather import precompute_fp8_param_scales
from pithtrain.modules.hf_loader import load_hf_into_model
from pithtrain.modules.load_balance import MoELoadBalanceLossTracker
from pithtrain.modules.logging import LoggingCfg, activate_wandb, setup_logging
from pithtrain.modules.optimizer import clip_grad_norm, local_grads, scale_grads_
from pithtrain.modules.training import TrainingCfg, setup_training
from pithtrain.operators.cp_sequence import cp_spans
from pithtrain.operators.cross_entropy import cross_entropy
from pithtrain.pipeline import DualPipeV, Microbatch

__all__ = [
    "PretrainLMCfg",
    "launch",
    "setup_dataset",
    "get_global_batch",
    "objective",
    "train_step",
]


@dataclass(init=False, slots=True)
class PretrainLMCfg(SlottedDefault):
    distributed: DistributedCfg = field(default_factory=DistributedCfg)

    training: TrainingCfg = field(default_factory=TrainingCfg)

    logging: LoggingCfg = field(default_factory=LoggingCfg)

    dataset: Path
    """
    The root directory hosting the tokenized corpus, globbed for *.bin shards.
    """

    mtp_loss_coef: float = 0.2
    """
    Weight of the multi-token-prediction loss in the training loss, for a model with an MTP layer
    (GLM-4.7-Flash). The MTP loss trains only the MTP layer.
    """


def setup_dataset(cfg: PretrainLMCfg) -> ConcatDataset:
    if cfg.training.benchmark:
        vocab_size = AutoConfig.from_pretrained(cfg.training.model).get_text_config().vocab_size
        return SyntheticDataset(vocab_size, cfg.training.sequence_length, cfg.training.seed)
    files = sorted(cfg.dataset.rglob("*.bin"))
    memmaps = [MemmapDataset(file, cfg.training.sequence_length) for file in files]
    dataset = ConcatDataset(memmaps, cfg.training.seed)
    required = cfg.training.max_steps * cfg.training.global_batch_size
    assert len(dataset) >= required, f"corpus has {len(dataset)} samples, run needs {required}"
    return dataset


def get_global_batch(
    cfg: PretrainLMCfg, dataset: ConcatDataset, step: int, device: torch.device
) -> List[Microbatch]:
    """
    Samples depend only on step and dp_rank. Each sample holds this rank's CP shard.
    Every pipeline rank builds the same list, so DualPipeV needs no broadcast of shapes; only
    pipeline rank 0 feeds the tensors to the model.
    """
    mtp = training.model.module[1].mtp_layer is not None
    return [
        Microbatch(
            model_inputs=(tokens,),
            cu_seqlens=None,
            objective_inputs=(labels, mtp_labels) if mtp else (labels,),
            epilog_inputs=(labels,) if mtp else (),
        )
        for tokens, labels, mtp_labels in get_batch_tensors(cfg, dataset, step, device, mtp=mtp)
    ]


def get_batch_tensors(
    cfg: PretrainLMCfg,
    dataset: ConcatDataset,
    step: int,
    device: torch.device,
    *,
    mtp: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """
    Return device-local micro-batches of token and label tensors for this step and data-parallel
    rank. Each row carries this context rank's contiguous shard in head mode or zigzag blocks
    in ring mode.
    """
    micro_batch_size = cfg.training.micro_batch_size
    global_batch_size = cfg.training.global_batch_size
    dp_size = distributed.dp_size
    dp_rank = distributed.dp_rank
    sequence_length = cfg.training.sequence_length

    effective_batch_size = micro_batch_size * dp_size
    local_batch_size = global_batch_size // dp_size
    start0 = step * global_batch_size + dp_rank * micro_batch_size

    cp_rank, cp_size = distributed.cp_rank, distributed.cp_size
    spans = cp_spans(cp_rank, cp_size, sequence_length)
    local_seq_len = sum(map(len, spans))

    # With an MTP layer the model also takes the next tokens (the labels) and predicts the tokens
    # after them; the last sample of a shard has no such token at its end (label -100).
    local_tokens = torch.empty((local_batch_size, local_seq_len), dtype=torch.long)
    local_labels = torch.empty((local_batch_size, local_seq_len), dtype=torch.long)
    local_mtp_labels = torch.empty_like(local_labels) if mtp else None

    for row in range(local_batch_size):
        microbatch_idx, row_in_microbatch = divmod(row, micro_batch_size)
        index = start0 + microbatch_idx * effective_batch_size + row_in_microbatch
        offset = 0
        for span in spans:
            length = len(span)
            columns = slice(offset, offset + length)
            tokens, labels = dataset.get_chunk(index, span.start, length)
            local_tokens[row, columns] = tokens
            local_labels[row, columns] = labels
            if mtp:
                _, mtp_labels = dataset.get_chunk(index, span.start + 1, length)
                local_mtp_labels[row, columns] = F.pad(mtp_labels, (0, length - len(mtp_labels)), value=-100)  # fmt: skip
            offset += length

    local_tokens = local_tokens.to(device, non_blocking=True)
    local_labels = local_labels.to(device, non_blocking=True)
    if mtp:
        local_mtp_labels = local_mtp_labels.to(device, non_blocking=True)

    return [
        (
            local_tokens[i : i + micro_batch_size],
            local_labels[i : i + micro_batch_size],
            local_mtp_labels[i : i + micro_batch_size] if mtp else None,
        )
        for i in range(0, local_batch_size, micro_batch_size)
    ]


def token_sum_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits.view(-1, logits.size(-1))
    labels = labels.view(-1)
    num_tokens = (labels != -100).sum().clamp_min(1)
    return cross_entropy(logits, labels, ignore_index=-100) * num_tokens


def objective(
    model_outputs: Tuple[torch.Tensor, ...],
    objective_inputs: Tuple[torch.Tensor, ...],
    *,
    mtp_loss_coef: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    The loss is summed over the micro-batch's tokens, not averaged: train_step divides by the
    global token count. With an MTP layer the model outputs its logits too, the loss adds
    mtp_loss_coef times their cross-entropy, and the objective output stacks both sums.
    """
    logits, *mtp_logits = model_outputs
    labels, *mtp_labels = objective_inputs
    loss = token_sum_cross_entropy(logits, labels)
    if not mtp_logits:
        return loss, loss.detach()
    mtp_loss = token_sum_cross_entropy(*mtp_logits, *mtp_labels)
    return loss + mtp_loss_coef * mtp_loss, torch.stack([loss.detach(), mtp_loss.detach()])


def train_step(cfg: PretrainLMCfg, dataset: ConcatDataset, step: int) -> None:
    """
    Train on one global batch, normalize its gradients and log its metrics.
    """
    start = cfg.training.nsys_start
    if start is not None and step == start:
        torch.cuda.cudart().cudaProfilerStart()
        # The first NVTX range in the profile window names each thread's mesh coordinates; a range,
        # not a mark, so the nsys UI shows it on the thread row.
        mesh, train_cfg, parts = distributed, cfg.training, list()
        parts.append(f"rank={mesh.rank}")
        parts.append(
            f"pp={mesh.pp_rank}/{mesh.pp_size} dp={mesh.dp_rank}/{mesh.dp_size} "
            f"cp={mesh.cp_rank}/{mesh.cp_size} ep={mesh.ep_rank}/{mesh.ep_size}"
        )
        parts.append(f"mbs={train_cfg.micro_batch_size} seq={train_cfg.sequence_length}")
        torch.cuda.nvtx.range_push("; ".join(parts))
    start = cfg.training.memory_profile_start
    if start is not None and step == start:
        torch.cuda.memory._record_memory_history(max_entries=65536, stacks="python")

    device = torch.cuda.current_device()
    step_start_time = time.time()

    torch.cuda.memory.reset_peak_memory_stats()

    model, optimizers, schedulers = training.model, training.optimizers, training.schedulers
    model.train()

    dp_size = distributed.dp_size
    micro_batch_size = cfg.training.micro_batch_size
    global_batch_size = cfg.training.global_batch_size
    assert global_batch_size % (micro_batch_size * dp_size) == 0

    if isinstance(model, DualPipeV):
        microbatches = get_global_batch(cfg, dataset, step, device)
        step_objective = partial(objective, mtp_loss_coef=cfg.mtp_loss_coef)
        objective_outputs = model.step(microbatches, step_objective)
        counted = sum((m.objective_inputs[0] != -100).sum() for m in microbatches)
        loss_sum = (
            torch.stack(objective_outputs).sum(dim=0)
            if objective_outputs
            else counted.new_zeros(())
        )
        totals = torch.cat((loss_sum.double().reshape(-1), counted.double().reshape(1)))
        group = distributed.attn_mesh.get_group("dp_cp")
    else:
        losses, counts = [], []
        batches = get_batch_tensors(cfg, dataset, step, device)
        for index, (tokens, labels, _) in enumerate(batches, start=1):
            if training.defer_gradient_sync:
                last = index == len(batches)
                model.set_reshard_after_backward(last)
                model.set_requires_gradient_sync(last)
            loss, detached = objective((model(tokens),), (labels,))
            loss.backward()
            losses.append(detached)
            counts.append((labels != -100).sum())

        totals = torch.stack((torch.stack(losses).sum(), torch.stack(counts).sum()))
        group = None

    torch.distributed.all_reduce(totals, group=group)
    num_tokens = totals[-1].float().clamp_min(1)
    loss = (totals[:-1] / num_tokens).squeeze(0)
    scale_grads_(local_grads(model), 1.0 / num_tokens)
    gradient_norm = clip_grad_norm(model, max_norm=1.0, norm_type=2)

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
        if loss.ndim == 0:
            loss, mtp_loss = loss.item(), None
        else:
            loss, mtp_loss = loss.tolist()
        lr = schedulers[0].get_last_lr()[0]
        tokens_per_second = global_batch_size * cfg.training.sequence_length / elapsed
        statements = []
        statements.append("step %08d/%08d" % (step + 1, max_steps))
        statements.append("step-time %.3f sec" % elapsed)
        statements.append("cross-entropy-loss %.4f" % loss)
        if mtp_loss is not None:
            statements.append("mtp-loss %.4f" % mtp_loss)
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
            if mtp_loss is not None:
                metrics["train/mtp-loss"] = mtp_loss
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

    if cfg.training.save_interval is not None and (
        completed % cfg.training.save_interval == 0 or completed == cfg.training.max_steps
    ):
        assert cfg.training.save_location is not None
        save_checkpoint(cfg.training.save_location, completed)

    # Collect here so cyclic collection never fires mid-forward or mid-backward.
    gc.collect()


@record
def launch(cfg: PretrainLMCfg) -> None:
    """
    Validate and set up the model before building corpus indices, then run or resume training.
    """
    setup_logging(cfg)
    setup_distributed(cfg)
    setup_training(cfg)
    dataset = setup_dataset(cfg)
    logger = logging.stdout
    logger.info("launch(cfg=%s)" % cfg)
    step = find_checkpoint(cfg.training.save_location)
    if step is not None:
        load_checkpoint(cfg.training.save_location, step)
    elif cfg.training.hf_import_path is not None:
        load_hf_into_model(cfg.training.hf_import_path, training.model)
    if training.fp8 and (step is not None or cfg.training.hf_import_path is not None):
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
        train_step(cfg, dataset, step)
        if step == first_step:
            tune_kernels()
        step += 1
    gc.enable()
