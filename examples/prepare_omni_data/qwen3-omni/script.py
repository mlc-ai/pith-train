"""Prepare 16 train and 4 validation samples per modality for Qwen3-Omni training."""

from pathlib import Path

from pithtrain.tasks.prepare_omni_data import PrepareOmniDataCfg, launch

cfg = PrepareOmniDataCfg()
cfg.recipe = Path("examples/prepare_omni_data/qwen3-omni/recipe.json")
cfg.output = Path("workspace/datasets/omni/qwen3-omni")
cfg.cache = Path("workspace/datasets/omni/source-cache")
cfg.stage = "video"

if __name__ == "__main__":
    launch(cfg)
