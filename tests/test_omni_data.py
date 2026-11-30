"""
CPU tests of the Omni data path: preparation, the manifest and mixture readers, the Qwen3-Omni
collator and the media hand-off to the pipeline. They need the Qwen3-Omni processor files in the
Hugging Face cache, which examples/prepare_omni_data downloads.
"""

import hashlib
import io
import json
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from pithtrain.models.qwen3_omni_processor import Qwen3OmniCollator, processor_for
from pithtrain.modules.dataset import ManifestDataset, mixture_index
from pithtrain.pipeline import Microbatch
from pithtrain.tasks import prepare_omni_data

RECIPE = Path(__file__).parents[1] / "examples/prepare_omni_data/qwen3-omni/recipe.json"


@pytest.fixture(scope="module")
def omni():
    recipe = json.loads(RECIPE.read_text())
    try:
        return processor_for(recipe["model_id"], recipe["revision"], offline=True)
    except OSError:
        pytest.skip("the Qwen3-Omni processor files are not in the Hugging Face cache")


@pytest.fixture
def samples(tmp_path):
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(tmp_path / "image.png")
    tone = np.sin(2 * np.pi * 440 * np.arange(9600) / 8000).astype(np.float32) * 0.1
    sf.write(tmp_path / "audio.wav", tone, 8000)
    with av.open(str(tmp_path / "video.mp4"), "w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for color in [(0, 255, 0), (0, 0, 255)]:
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), color=color))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    def media(kind, name):
        return [dict(type=kind, path=tmp_path / name)]

    return [
        dict(id="text", text="A text example.", media=[]),
        dict(id="image", text="A red square.", media=media("image", "image.png")),
        dict(id="audio", text="A short tone.", media=media("audio", "audio.wav")),
        dict(id="video", text="Green turns blue.", media=media("video", "video.mp4")),
    ]


def test_collator_predicts_only_the_paired_text(omni, samples):
    processor, config = omni
    tokenizer = processor.tokenizer
    collator = Qwen3OmniCollator(processor, config)
    for sample in samples:
        batch = collator([sample])
        ids, labels = batch.model_inputs["input_ids"], batch.labels
        assert ids.shape == labels.shape and ids.shape[1] % 2 == 0, sample["id"]
        # The labels are the next tokens; media tokens and the padding are no targets.
        real = batch.model_inputs["attention_mask"][0].bool()
        ids, labels = ids[0][real], labels[0][real]
        targets = labels[:-1] != -100
        assert torch.equal(labels[:-1][targets], ids[1:][targets])
        expected = tokenizer.encode(sample["text"] + tokenizer.eos_token, add_special_tokens=False)
        assert labels[labels != -100].tolist() == expected, sample["id"]
    inputs = collator([samples[1]]).model_inputs
    assert inputs["pixel_values"].shape[0] == inputs["image_grid_thw"].prod()
    inputs = collator([samples[3]]).model_inputs
    assert inputs["video_second_per_grid"].tolist() == [1.0]
    with pytest.raises(ValueError, match="exceeds"):
        Qwen3OmniCollator(processor, config, max_length=8)([samples[1]])


def test_mixture_index_takes_fixed_shares_without_replacement():
    index = mixture_index([5, 3], [3, 1], num_samples=16, seed=7)
    assert np.array_equal(index, mixture_index([5, 3], [3, 1], num_samples=16, seed=7))
    assert not np.array_equal(index, mixture_index([5, 3], [3, 1], num_samples=16, seed=8))
    # 12 samples of the first dataset are two passes over its 5 records and 2 more, and 4 of the
    # second are one pass over its 3 records and 1 more.
    assert sorted(np.bincount(index[index < 5], minlength=5)) == [2, 2, 2, 3, 3]
    assert sorted(np.bincount(index[index >= 5] - 5, minlength=3)) == [1, 1, 2]
    # Largest remainders round the shares to whole samples.
    counts = np.bincount(mixture_index([4, 4, 4], [1, 1, 1], num_samples=10, seed=0) // 4)
    assert counts.tolist() == [4, 3, 3]


def test_prepare_writes_manifests_media_and_tokens(omni, tmp_path, monkeypatch):
    recipe = json.loads(RECIPE.read_text())
    recipe["stages"] = {"text": ["text"], "audio": ["text", "audio"]}
    recipe["samples_per_modality"] = {"train": 2, "validation": 1}
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    frequencies = dict(one=220, two=330, three=440, leak=550)

    def records(modality, split, source, cache, max_scan):
        # A repeated id and a group already in train are rejected.
        rows = [("one", "a"), ("one", "a"), ("two", "b")]
        rows = rows if split == "train" else [("leak", "a"), ("three", "c")]
        for name, group in rows:
            record = dict(id=f"{modality}-{name}", group=f"{modality}-{group}", text=f"Say {name}.")
            if modality == "audio":
                tone = np.sin(2 * np.pi * frequencies[name] * np.arange(8000) / 16000)
                stream = io.BytesIO()
                sf.write(stream, tone.astype(np.float32), 16000, format="FLAC")
                record["audio"] = stream.getvalue()
            yield record

    monkeypatch.setattr(prepare_omni_data, "records", records)
    monkeypatch.setattr(prepare_omni_data, "processor_for", lambda *args: omni)
    cfg = prepare_omni_data.PrepareOmniDataCfg()
    cfg.recipe, cfg.output, cfg.cache = (
        tmp_path / "recipe.json",
        tmp_path / "out",
        tmp_path / "cache",
    )
    cfg.stage = "audio"
    bundle = prepare_omni_data.launch(cfg)

    out = cfg.output
    assert json.loads((out / "bundle.json").read_text()) == bundle
    train, validation = bundle["statistics"]["train"], bundle["statistics"]["validation"]
    assert train["audio"] == dict(samples=2, scanned=3, rejected={"duplicate sample": 1})
    assert validation["text"]["rejected"] == {"source group overlaps train/validation": 1}
    rows = (out / bundle["manifests"]["train"]["audio"][0]).read_text().splitlines()
    rows = [json.loads(row) for row in rows]
    assert [row["id"] for row in rows] == ["audio-one", "audio-two"]
    for row in rows:
        (item,) = row["media"]
        digest = hashlib.sha256((out / item["path"]).read_bytes()).hexdigest()
        assert item["path"] == f"media/audio/{digest}.flac"
    # The text samples are also tokenized for pretrain_lm, each document ending in EOS.
    tokenizer = omni[0].tokenizer
    with (out / "tokens/train/00000.bin").open("rb") as stream:
        tokens = np.load(stream)
    documents = [tokenizer.encode(f"Say {name}.") for name in ("one", "two")]
    eos = tokenizer.eos_token_id
    assert tokens.tolist() == documents[0] + [eos] + documents[1] + [eos]
    # A finished output is returned as it is, and refused for another stage.
    assert prepare_omni_data.launch(cfg) == bundle
    cfg.stage = "text"
    with pytest.raises(ValueError, match="another recipe or stage"):
        prepare_omni_data.launch(cfg)

    # The read path of pretrain_omni: the train manifests in mixture order through the collator.
    manifests = bundle["manifests"]["train"]
    dataset = ManifestDataset(
        [out / name for kind in ("text", "audio") for name in manifests[kind]], out
    )
    collator = Qwen3OmniCollator(*omni, **recipe["batch"])
    batches = [collator([dataset[i]]) for i in mixture_index([2, 2], [1, 1], 4, seed=0)]
    has_audio = sorted("input_features" in batch.model_inputs for batch in batches)
    assert has_audio == [False, False, True, True]


def test_media_inputs_reach_only_the_first_stage():
    context = dict(input_ids=torch.zeros(1, 4, dtype=torch.long))
    kwargs = dict(model_inputs=(context["input_ids"],), cu_seqlens=None, objective_inputs=None)
    pixels = dict(pixel_values=torch.zeros(4, 8))
    media = Microbatch(**kwargs, media_context=context, media_inputs=pixels)
    assert media.context_for_stage(0).keys() == {"input_ids", "pixel_values"}
    assert media.context_for_stage(1) is context
    assert Microbatch(**kwargs).context_for_stage(0) is None
