"""
StreamingSavePlanner against DCP's default planner, on CPU: same checkpoint, one host buffer.

    pytest tests/test_checkpoint_streaming.py -v
"""

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemWriter

from pithtrain.modules.checkpoint import StreamingSavePlanner


class RecordingPlanner(StreamingSavePlanner):
    """
    Record how many host buffers hold memory each time the writer asks for a tensor.
    """

    def __init__(self):
        super().__init__()
        self.stages, self.held, self.sizes = [], [], []

    def resolve_data(self, write_item):
        data = super().resolve_data(write_item)
        if isinstance(data, torch.Tensor):
            self.stages.append(data)
            self.sizes.append(data.nbytes)
            storages = [t.untyped_storage() for t in self.stages]
            self.held.append(len({s.data_ptr() for s in storages if s.nbytes() > 0}))
        return data


def make_state() -> dict:
    torch.manual_seed(0)
    experts, padded = torch.randn(3, 40, 7), torch.randn(9, 16)
    return {
        "model": {
            "large": torch.randn(300, 40),
            "small": torch.randn(5),
            "half": torch.randn(64, 8).to(torch.bfloat16),
            "shard": padded[:6],
            "transposed": torch.randn(12, 10).t(),
            "empty": torch.empty(0, 16),
            **{f"experts.{i}": experts[i] for i in range(3)},
        },
        "optimizer": {"step": torch.tensor(7.0), "param_groups": [{"lr": 0.1, "params": ["a"]}]},
    }


def flat(state: dict) -> dict:
    return {**state["model"], "step": state["optimizer"]["step"]}


def test_streaming_save_matches_default(tmp_path):
    state, original = make_state(), make_state()
    planner = RecordingPlanner()
    writer = FileSystemWriter(tmp_path / "stream", per_thread_copy_ahead=0)
    dcp.save(state, storage_writer=writer, planner=planner, no_dist=True)
    dcp.save(state, checkpoint_id=tmp_path / "default", no_dist=True)

    assert len(planner.held) == len(flat(state)) and max(planner.held) == 1
    assert planner.sizes == sorted(planner.sizes)
    for name, tensor in flat(original).items():
        assert torch.equal(flat(state)[name], tensor), f"the save changed {name}"

    size = {
        kind: sum(f.stat().st_size for f in (tmp_path / kind).glob("*.distcp"))
        for kind in ("stream", "default")
    }
    assert size["stream"] == size["default"]
    for kind in ("stream", "default"):
        loaded = make_state()
        for tensor in flat(loaded).values():
            tensor.zero_()
        loaded["optimizer"]["param_groups"][0]["lr"] = 0.0
        dcp.load(loaded, checkpoint_id=tmp_path / kind, no_dist=True)
        assert loaded["optimizer"]["param_groups"] == original["optimizer"]["param_groups"]
        for name, tensor in flat(original).items():
            assert torch.equal(flat(loaded)[name], tensor), (kind, name)
