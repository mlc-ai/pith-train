"""Test DualPipeV layer assignments on meta tensors, without a process group or GPU."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import AutoConfig

from pithtrain.contexts import distributed

RECIPES = Path(__file__).resolve().parents[1] / "examples" / "pretrain_lm"


@pytest.fixture(scope="module")
def training_module():
    if torch.cuda.is_available():
        from pithtrain.modules import training
    else:
        # The kernel package probes CUDA at import. None of these tests launches a kernel.
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=132),
            ),
        ):
            from pithtrain.modules import training
    return training


@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ((0, 24, 24, 0), "positive integer"),
        ((-1, 25, 25, -1), "positive integer"),
        ((True, 23, 23, 1), "positive integer"),
        ((12.0, 12, 12, 12), "positive integer"),
        (48, "positive integer"),
        ((), "4 entries"),
        ((24, 24), "4 entries"),
        ((11, 12, 12, 12), "sum to num_hidden_layers"),
        ((10, 13, 13, 12), "pipeline rank 0 must differ by at most one"),
        ((12, 11, 13, 12), "pipeline rank 1 must differ by at most one"),
    ],
)
def test_invalid_layout_fails_before_model_construction(training_module, monkeypatch, sizes, error):
    monkeypatch.setattr(distributed, "pp_size", 2, raising=False)
    cfg = training_module.TrainingCfg()
    cfg.model = RECIPES / "qwen3-30b-a3b"
    cfg.pp_layout = sizes
    with pytest.raises(ValueError, match=rf"training\.pp_layout.*{error}"):
        training_module.setup_model(cfg)


@pytest.mark.parametrize(
    ("recipe", "fp8", "default", "override"),
    [
        ("deepseek-v2-lite", False, (7, 7, 7, 6), (5, 8, 8, 6)),
        ("deepseek-v2-lite", False, (14, 13), (13, 14)),
        ("qwen3-30b-a3b", False, (12, 12, 12, 12), (11, 13, 13, 11)),
        ("qwen3.5-35b-a3b", False, (10, 10, 11, 9), (9, 11, 11, 9)),
        ("qwen3.5-27b", False, (16, 16, 17, 15), (15, 17, 17, 15)),
        ("gpt-oss-20b", False, (6, 6, 6, 6), (7, 5, 5, 7)),
        ("gpt-oss-20b", True, (5, 7, 7, 5), (7, 5, 5, 7)),
    ],
)
@pytest.mark.parametrize("custom", [False, True], ids=["default", "custom"])
def test_pipeline_partition(training_module, monkeypatch, recipe, fp8, default, override, custom):
    class ChunksBuilt(Exception):
        """Stop setup before materializing weights or using distributed collectives."""

    def capture_chunks(chunks, *_args):
        raise ChunksBuilt(chunks)

    monkeypatch.setattr(training_module, "init_weights", capture_chunks)
    pp_size = len(default) // 2
    monkeypatch.setattr(distributed, "pp_size", pp_size, raising=False)
    monkeypatch.setattr(distributed, "pp_rank", 0, raising=False)
    monkeypatch.setattr(distributed, "cp_size", 1, raising=False)
    monkeypatch.setattr(distributed, "ep_size", 1, raising=False)
    for name in ("fp8", "Linear", "GroupedLinear"):
        monkeypatch.setattr(training_module.training, name, None, raising=False)
    cfg = training_module.TrainingCfg()
    cfg.model = RECIPES / recipe
    cfg.sequence_length = 128
    cfg.fp8 = fp8
    if custom:
        cfg.pp_layout = override
    expected = override if custom else default

    with torch.device("meta"):
        for rank in range(pp_size):
            distributed.pp_rank = rank
            with pytest.raises(ChunksBuilt) as built:
                training_module.setup_model(cfg)
            chunks = built.value.args[0]
            for chunk, index in zip(chunks, (rank, 2 * pp_size - 1 - rank), strict=True):
                start = sum(expected[:index])
                assert list(chunk.layers) == [str(i) for i in range(start, start + expected[index])]

        config = AutoConfig.from_pretrained(cfg.model).get_text_config()
        config.pp_layout = override
        config.max_position_embeddings = cfg.sequence_length
        reference = type(chunks[0])(config, phase=-1)
        assert list(reference.layers) == [str(i) for i in range(sum(expected))]


def test_dense_full_model_rejects_layout(training_module, monkeypatch):
    monkeypatch.setattr(distributed, "pp_size", 1, raising=False)
    cfg = training_module.TrainingCfg()
    cfg.model = RECIPES / "qwen3.5-27b"
    cfg.pp_layout = (32, 32)
    with pytest.raises(ValueError, match=r"training\.pp_layout requires DualPipeV"):
        training_module.setup_model(cfg)
