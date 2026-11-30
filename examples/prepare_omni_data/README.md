# Prepare Omni Data

Prepare paired text, image, audio and video samples for Qwen3-Omni training, split into train and validation. This needs no GPU and no model weights.

## Quick Start

```bash
bash examples/prepare_omni_data/launch.sh qwen3-omni
```

The recipe, `qwen3-omni/recipe.json`, pins the Qwen3-Omni processor and every source revision, and asks for 16 train and 4 validation samples per modality:

| Modality | Source | Train / validation |
| --- | --- | --- |
| Text | [DCLM Baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | 10% held out by a hash of the normalized document |
| Image | [COCO Karpathy](https://huggingface.co/datasets/yerevann/coco-karpathy) | the published splits, first caption of each image |
| Audio | [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) | train-clean-100 and dev-clean, with their transcripts |
| Video | [MSVD](https://huggingface.co/datasets/VLM2Vec/MSVD) | the published splits, first caption of each clip without an audio track |

Samples that share an image, a speaker or a source video stay in one split, and a repeated sample or media file is rejected. Every accepted sample has passed through the Qwen3-Omni collator, so it decodes and its expanded sequence fits `batch.max_length`. Rejected samples are counted by reason in `bundle.json`.

## Stages and Scale

`stages` in the recipe names the modalities each stage prepares, `text`, `image`, `audio` and `video`, each adding one; `cfg.stage` in the script picks the stage. For more data, raise `samples_per_modality` (or one modality's counts in `modality_sample_limits`) together with `max_scan_per_modality`, add source files, and write to a new output directory: an output that already holds another recipe or stage is refused. Downloads are cached under `cfg.cache` and reused by later runs.

## Output

```text
bundle.json                     # the recipe and stage, the manifests and sample counts
train/<modality>-*.jsonl        # one sample per line: {"id", "text", "media": [{"type", "path"}]}
validation/<modality>-*.jsonl
media/<modality>/<sha256>.*     # media files named by their content
tokens/train/*.bin              # the text samples in the pretrain_lm corpus format
tokens/validation/*.bin
```

`bundle.json` is written last, so its presence marks a complete output. `pretrain_omni` reads the train manifests with a fixed share per modality (`cfg.dataset.shares`). Text-only training can run `pretrain_lm` instead, with `cfg.dataset` set to `<output>/tokens/train`.
