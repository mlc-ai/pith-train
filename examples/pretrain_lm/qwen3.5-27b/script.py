"""
Pretrain dense Qwen3.5-27B at 4K context on one 8-GPU H200 node.

Use the layout, prepare callback and micro-batch size from
benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py.
"""

import runpy
from functools import partial
from pathlib import Path

from pithtrain.modules.training import make_wsd_scheduler
from pithtrain.tasks.pretrain_lm import launch

repo_root = Path(__file__).resolve().parents[3]
benchmark = (
    repo_root / "benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py"
)
cfg = runpy.run_path(str(benchmark))["cfg"]

cfg.dataset = Path("workspace/datasets/dclm-baseline/toktxt/qwen3.5")

training = cfg.training
training.benchmark = False
kwargs = dict(start_lr=1.0e-6, warmup_ratio=0.03, final_lr=1.0e-6)
training.scheduler = partial(make_wsd_scheduler, **kwargs)
training.max_steps = 4096
training.global_batch_size = 1024
training.save_interval = 256
training.save_location = Path("workspace/checkpoints/qwen3.5-27b")

if __name__ == "__main__":
    launch(cfg)
