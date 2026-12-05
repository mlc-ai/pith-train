# PithTrain User Guide

This guide is for **users training models with PithTrain**. The [README](../README.md) has the minimal commands to get a run going; this guide fills in the details around them: what hardware you need, the models available, how to configure and scale a run, how to read the output, and how to recover when something goes wrong.

If you want to understand *how the framework works internally* (to modify it), see [`architecture.md`](architecture.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md) instead.

## Requirements

- **GPU:** NVIDIA Hopper (SM90, e.g. H100) or Blackwell (SM100, e.g. B200). Other architectures are not supported.
- **CUDA:** >= 13.2.
- **Python:** >= 3.12, managed with [uv](https://docs.astral.sh/uv/).
- **Multiple GPUs:** the example configs assume one 8-GPU node, and the framework is designed for multi-GPU training. You can lower the parallelism degrees for fewer GPUs, but the smaller meshes are not the tested defaults.

Install:

```bash
git clone https://github.com/mlc-ai/pith-train.git && cd pith-train
uv sync
```

## Supported models

| Model | Total / active params | Example dir | Default mesh | GPUs (8×H200 nodes) |
|---|---|---|---|---|
| Qwen3-30B-A3B | ~30B / ~3B | `qwen3-30b-a3b` | `pp=2, ep=4`, micro-batch 2 | 8 (1 node) |
| Qwen3.5-35B-A3B | ~35B / ~3B | `qwen3.5-35b-a3b` | `pp=1, ep=8`, micro-batch 1 | 8 (1 node) |
| Qwen3.5-27B | ~27B dense | `qwen3.5-27b` | `pp=cp=ep=1`, ZeRO-3, micro-batch 2 | 8 |
| GPT-OSS-20B | ~21B / ~3.6B | `gpt-oss-20b` | `pp=1, ep=2`, micro-batch 2 | 8 (1 node) |
| GPT-OSS-120B | ~117B / ~5B | `gpt-oss-120b` | `pp=4, ep=8`, micro-batch 2 | 32 (4 nodes) |

Example directories live under `examples/pretrain_lm/<dir>/`. They pretrain at 4K context
(`sequence_length = 4096`, 1024 sequences per step) with no context parallelism. The recipes target
8×H200 nodes. The GPT-OSS-120B example needs four nodes. On GPUs with less memory, lower the
micro-batch size or adjust the mesh. See [Scaling](#scaling-a-run) and the
[dense benchmarks](../benchmarks/end2end/README.md).

## End-to-end workflow

Datasets and checkpoints are stored in the `workspace` folder by default. Each example dir under `examples/pretrain_lm/<model>/` is self-contained: a `script.py` (the run config) and a `config.json` (the model architecture).

**1. Prepare the dataset**

```bash
bash examples/tokenize_corpus/launch.sh dclm-<model>
```

Download and tokenize the DCLM pretraining corpus into mmap-friendly packed sequences. Each model uses its own tokenizer, so switching to a different model requires running this step again.

**2. Configure training**

Edit `examples/pretrain_lm/<model>/script.py` to adjust parallelism, batch size, learning rate, and other hyperparameters. The model architecture is defined in the accompanying `config.json`.

**3. Launch training**

```bash
bash examples/pretrain_lm/launch.sh <model>
```

The launch script auto-detects GPUs and supports both single-node and multi-node (SLURM) setups. Training resumes from the latest checkpoint automatically, and checkpoints are reshardable across different parallelism.

**4. Export checkpoint**

```bash
bash examples/convert_checkpoint/launch.sh <model>
```

Convert a training checkpoint to standard Hugging Face format for evaluation or inference. The same script downloads the released Hugging Face weights; set `training.hf_import_path` to them for continued pretraining.

## Configuring a run

A run is configured by editing `script.py` — there are no command-line flags to memorize; the file *is* the config. The knobs that matter most:

| Field | Meaning |
|---|---|
| `distributed.pipeline_parallel_size` (PP) | Pipeline stages across ranks. |
| `distributed.expert_parallel_size` (EP) | MoE experts distributed across ranks. |
| `distributed.context_parallel_size` (CP) | Shards the sequence (long context). |
| `training.cp_mode` | Softmax attention backend under CP, `"ring"` (default) or `"head_exchange"`. |
| `training.micro_batch_size` | Sequences per micro-batch (per rank). |
| `training.global_batch_size` | Total sequences per step; gradient-accumulated over micro-batches. |
| `training.sequence_length` | Tokens per sequence. |
| `training.lr` | Peak learning rate. |
| `training.optimizer` / `training.scheduler` | Builder callables (e.g. `make_muon_optimizer` / `make_wsd_scheduler`); the WSD scheduler takes `start_lr`, `warmup_ratio`, `final_lr`. |
| `training.max_steps` | Total optimizer steps. |
| `training.fp8` | `False` (BF16) or `True` (FP8). See [FP8 training](#fp8-training). |
| `training.moe_load_balance_type` / `moe_load_balance_coef` | MoE load-balance loss (`"global-batch"`, `"sequence"`, `"micro-batch"`); coefficient `0` disables. |
| `training.save_interval` / `save_location` | Checkpoint cadence and directory. |
| `logging.wandb` | Optional Weights & Biases logging (set entity/project, or comment out). |

**Data-parallel (DP) is not set directly** — it is inferred, and there are two degrees. Attention gets `dp = total_gpus / (pp × cp)`; the experts get `expt_dp = total_gpus / (pp × ep)`. Both factor the same `total_gpus / pp` ranks of one pipeline stage.

**Profiling a few steps.** To capture an Nsight Systems trace, set `training.nsys_start` and `training.nsys_stop`: the CUDA profiler runs from the start of `nsys_start` up to (but not including) `nsys_stop`, so `nsys_start=N, nsys_stop=N+1` profiles a single step `N`. Both default to `None` (disabled). Analogous `training.memory_profile_start` / `memory_profile_stop` fields drive the CUDA memory profiler.

## Scaling a run

The hard constraints: **`pp` must divide your total GPU count**, and `cp` and `ep` must each divide the stage size `total_gpus / pp`. `cp` and `ep` do not have to divide each other. Some worked examples on an 8-GPU node:

| Goal | Mesh |
|---|---|
| Single node, max expert sharding | `pp=1, ep=8` → `dp=8`, `expt_dp=1` |
| Single node, fewer experts per rank | `pp=1, ep=4` → `dp=8`, `expt_dp=2` |
| Two nodes (16 GPUs), pipeline + experts | `pp=2, ep=8` → `dp=8`, `expt_dp=1` |
| Long sequences | Raise `cp` (e.g. `cp=2`) to shard the sequence. |

Set `training.cp_mode = "head_exchange"` to exchange zigzag sequence shards for full sequences
of local attention heads before FlashAttention, then exchange the output back. Both the query
and KV head counts must be divisible by CP. KV head replication is unsupported. GPT-OSS needs
head exchange for CP and retains its sliding windows and attention sinks. Qwen3.5 linear
attention uses its own CP path. Packed inputs under head exchange require a micro-batch of one
and each document padded to a multiple of `2 * cp` tokens. Packed Qwen3.5 inputs with linear
attention layers require CP=1.

**Multi-node (SLURM).** The same launcher works under `srun` — it reads `SLURM_*` env vars to build the `torchrun` rendezvous automatically:

```bash
srun -N 4 --ntasks-per-node=1 -W 0 examples/pretrain_lm/launch.sh gpt-oss-120b
```

## FSDP recipes

PithTrain selects DualPipeV for MoE or PP greater than one. A dense Qwen3.5 model at PP=1 uses the
plain FSDP2 loop, whose recipes use BF16 and CP=EP=1.

| Trainer | Dense | MoE |
| --- | --- | --- |
| Plain FSDP2 loop (PP=1) | ZeRO-1 to start, ZeRO-3 for lower memory | Planned with EP/CP. ZeRO-1 to start, ZeRO-3 as an option. |
| DualPipeV (MoE or PP>1) | ZeRO-1 only | ZeRO-1 only |

Every plain-loop recipe defines `training.prepare` and calls PyTorch's `fully_shard` explicitly.
Start with `reshard_after_forward=False` to retain decoder weights and reduce gradients once per
step. Set `reshard_after_forward=True` on decoder groups to reshard after forward and reduce
gradients on every micro-batch in the plain loop. DualPipeV keeps decoder weights gathered for the
step and reduces gradients once at the end. Its edge modules reshard after forward.

The callback receives a meta model. Preserve parameter names, shapes, FP32 dtype, device, and ties.
Keep a tied embedding and head on the same FSDP root.

See the ZeRO-1 [4B](../benchmarks/end2end/qwen3.5-4b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py)
and [9B](../benchmarks/end2end/qwen3.5-9b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py) recipes,
the ZeRO-3 [27B recipe](../benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py)
with selective checkpointing, and the [Qwen3-30B-A3B DualPipeV example](../examples/pretrain_lm/qwen3-30b-a3b/script.py).

## Reading the training output

Rank 0 prints one line per step:

```
step 00000123/00004096 | step-time 1.234 sec | cross-entropy-loss 7.8901 | load-balance-loss 1.012345 | learning-rate 3.000000e-04 | gradient-norm 0.9876 | tokens-per-second 1,234,567 | peak-gpu-memory 62.34 GB
```

- **cross-entropy-loss** — the training loss; should trend down.
- **load-balance-loss** — MoE expert balance; **1.0 is perfect balance** (this is the metric with the coefficient divided out, matching Megatron's convention). Much larger than 1.0 means experts are imbalanced.
- **tokens-per-second** — throughput (`global_batch_size × sequence_length / step-time`).
- **peak-gpu-memory** — max allocated this step; watch this when tuning the mesh.

If `logging.wandb` is configured, the same metrics are logged to Weights & Biases.

## Checkpoints

- **Resuming** is automatic: a run loads the latest `<save_location>/torch-dcp/XXXXXXXX` on startup.
- **Reshardable:** checkpoints are stored in a parallelism-independent format, so you can resume the same run under a *different* PP/EP/DP layout (e.g. start on one node, continue on two).
- **Export to HuggingFace** with `convert_checkpoint` for downstream evaluation/inference with standard tooling.
- **Import from HuggingFace** by setting `training.hf_import_path` to a HuggingFace snapshot to start from released weights (continued pretraining). Each rank streams only its own shard of the weights; it is used only when `save_location` holds no checkpoint yet.

## FP8 training

Set `training.fp8 = True` to train in FP8 (128-element block scaling via DeepGEMM; Hopper and Blackwell). This requires the `deep_gemm` package. Leave it `False` for BF16, which has no extra dependency. FP8 reduces memory and can improve throughput; validate loss parity against BF16 for your setup before committing to a long run.

## Troubleshooting / FAQ

**"Dataset is too small for this run."** Your run needs `max_steps × global_batch_size` samples but the tokenized corpus has fewer. Tokenize more DCLM shards, or lower `max_steps` / `global_batch_size`.

**`world_size not divisible by pp_size`**, or **`stage_size (world_size // pp_size) not divisible by cp_size`/`ep_size`.** Adjust the mesh so `pp` divides your GPU count and `cp` and `ep` each divide the stage size (see [Scaling](#scaling-a-run)).

**Out of memory.** Lower `micro_batch_size` first (several examples use 2 or 4); from 1, increase `ep` (or `pp`, or add nodes for more DP), shorten `sequence_length`, or enable FP8.

**`deep_gemm` import error.** The FP8 path needs DeepGEMM installed. Either install it or set `training.fp8 = False`.

**A run hangs after one rank fails.** PithTrain installs a fail-fast excepthook and an NCCL heartbeat (driven by `distributed.timeout`, default 15 min) so a crashed rank brings the job down instead of leaving peers to hang. On multi-node runs, raise `distributed.timeout` if legitimate collectives are slower than the heartbeat.

**I switched models and tokenization looks wrong.** Re-run the tokenization step — it is per-tokenizer, and each model reads from its own `workspace/datasets/dclm-baseline/toktxt/<model>/` directory.
