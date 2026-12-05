"""
Benchmark DeepSeek-V2-Lite at 32K tokens on two 8-GPU H200 nodes: pp 2, cp 2, ep 2.
"""

from pathlib import Path

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 2
distributed.context_parallel_size = 2
distributed.expert_parallel_size = 2

training = cfg.training
training.model = Path("examples/pretrain_lm/deepseek-v2-lite")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 3.0e-4
training.max_steps = 12
training.micro_batch_size = 1
training.global_batch_size = 128
training.sequence_length = 32768
training.cp_mode = "head"
training.moe_load_balance_type = "micro-batch"
training.moe_load_balance_coef = 3e-3
training.fp8 = False
training.benchmark = True

if __name__ == "__main__":
    launch(cfg)
