from pathlib import Path

from huggingface_hub import snapshot_download

from pithtrain.modules.checkpoint import find_checkpoint
from pithtrain.tasks.convert_checkpoint import ConvertCheckpointCfg, launch

root = Path("workspace/checkpoints/glm-4.7-flash")

cfg = ConvertCheckpointCfg()
cfg.save_path = Path(root, "hf-export")

if __name__ == "__main__":
    snapshot_download(repo_id="zai-org/GLM-4.7-Flash", local_dir=Path(root, "hf-import"))
    if (step := find_checkpoint(root)) is not None:
        cfg.load_path = Path(root, "torch-dcp", "%08d" % step)
        launch(cfg)
