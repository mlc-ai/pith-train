"""
Load the pretraining recipes on CPU without starting training.
"""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "examples/pretrain_lm"


@pytest.mark.parametrize("script", sorted(RECIPES.glob("*/script.py")), ids=lambda p: p.parent.name)
def test_pretrain_recipe_loads(script, monkeypatch):
    """
    Load a recipe from the repository root and check that it selects real pretraining data.
    """
    monkeypatch.chdir(ROOT)
    with (
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        patch("torch.cuda.current_device", return_value=0),
        patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
    ):
        cfg = runpy.run_path(str(script))["cfg"]
    assert not cfg.training.benchmark
