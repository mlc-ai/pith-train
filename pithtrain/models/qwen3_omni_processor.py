"""
Input preprocessing for the Qwen3-Omni Thinker: the released processor, and a collator that turns
paired media and text into next-token training inputs.
"""

from dataclasses import dataclass
from typing import List

import av
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import is_offline_mode, snapshot_download
from PIL import Image
from transformers import AutoConfig, Qwen3OmniMoeProcessor

__all__ = ["processor_for", "Qwen3OmniBatch", "Qwen3OmniCollator"]


def processor_for(model_id: str, revision: str, offline: bool = False):
    """
    The processor and Thinker config of a released Qwen3-Omni checkpoint. Only the configuration
    and tokenizer files are downloaded, not the weights. Offline, or with HF_HUB_OFFLINE set, they
    are read from the cache alone.
    """
    patterns = ["config.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
    patterns += ["preprocessor_config.json", "processor_config.json"]
    patterns += ["video_preprocessor_config.json"]
    # Under HF_HUB_OFFLINE alone, snapshot_download given a commit hash still asks the Hub for the
    # file list when the cache holds the files but not the list.
    offline = offline or is_offline_mode()
    kwargs = dict(revision=revision, local_files_only=offline, allow_patterns=patterns)
    snapshot = snapshot_download(model_id, **kwargs)
    processor = Qwen3OmniMoeProcessor.from_pretrained(snapshot, local_files_only=True)
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).thinker_config
    return processor, config


@dataclass
class Qwen3OmniBatch:
    """
    model_inputs keeps the processor's field names. labels are already shifted one token ahead for
    PithTrain's cross entropy; a Hugging Face model given them as labels would shift them again.
    """

    model_inputs: dict[str, torch.Tensor]
    labels: torch.Tensor


class Qwen3OmniCollator:
    """
    Media-prefix text prediction, without a chat template. Each sample becomes the tokenizer's EOS
    as a document boundary, the wrapped placeholder of each media item, the paired text and a final
    EOS. The paired text and the final EOS are the targets; media tokens and padding get -100.

    Video means visual frames only: a clip with an audio track is rejected rather than silently
    losing its sound. A sequence longer than max_length is rejected rather than truncated, since
    cutting media tokens would break their alignment with the encoder outputs.
    """

    def __init__(
        self,
        processor,
        thinker_config,
        *,
        max_length: int = 2048,
        min_pixels: int = 4096,
        max_pixels: int = 65536,
        video_fps: float = 2.0,
        max_video_frames: int = 32,
        max_audio_seconds: float = 30.0,
    ):
        self.processor = processor
        self.config = thinker_config
        self.max_length = max_length
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.video_fps, self.max_video_frames = video_fps, max_video_frames
        self.max_audio_seconds = max_audio_seconds
        self.sampling_rate = processor.feature_extractor.sampling_rate
        vision = processor.vision_bos_token, processor.vision_eos_token
        audio = processor.audio_bos_token, processor.audio_eos_token
        self.placeholders = dict(
            image=vision[0] + processor.image_token + vision[1],
            audio=audio[0] + processor.audio_token + audio[1],
            video=vision[0] + processor.video_token + vision[1],
        )
        self.media_tokens = [*vision, *audio]
        self.media_tokens += [processor.image_token, processor.audio_token, processor.video_token]
        self.media_token_ids = processor.tokenizer.convert_tokens_to_ids(self.media_tokens)

    def audio(self, path):
        with sf.SoundFile(path) as stream:
            rate = stream.samplerate
            if len(stream) / rate > self.max_audio_seconds:
                raise ValueError(f"Audio exceeds {self.max_audio_seconds}s: {path}")
            audio = stream.read(dtype="float32", always_2d=True).mean(axis=1)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Empty or nonfinite audio: {path}")
        if rate != self.sampling_rate:
            audio = librosa.resample(audio, orig_sr=rate, target_sr=self.sampling_rate)
        return audio

    def video(self, path):
        """
        Frames sampled at video_fps on a uniform timeline, each holding the latest source frame, so
        a source slower than video_fps repeats frames.
        """
        frames = []

        def append(frame):
            if len(frames) == self.max_video_frames:
                raise ValueError(f"Video exceeds {self.max_video_frames} sampled frames: {path}")
            frames.append(frame.to_ndarray(format="rgb24"))

        with av.open(str(path)) as container:
            if container.streams.audio:
                raise ValueError(f"Video has an audio track: {path}")
            start, previous, previous_time = None, None, None
            for frame in container.decode(video=0):
                if frame.time is None:
                    raise ValueError(f"Video frame has no timestamp: {path}")
                if start is None:
                    start = float(frame.time)
                timestamp = float(frame.time) - start
                if previous is not None:
                    if timestamp <= previous_time:
                        raise ValueError(f"Video timestamps are not increasing: {path}")
                    while len(frames) / self.video_fps < timestamp - 1e-6:
                        append(previous)
                previous, previous_time = frame, timestamp
            if previous is not None:
                duration = float(previous.duration * previous.time_base)
                if duration <= 0:
                    rate = container.streams.video[0].average_rate
                    if rate is None or rate <= 0:
                        raise ValueError(f"Video's last frame has no duration: {path}")
                    duration = 1 / float(rate)
                while len(frames) / self.video_fps < previous_time + duration - 1e-6:
                    append(previous)
        if len(frames) < 2:
            raise ValueError(f"Video needs at least two sampled frames: {path}")
        return np.stack(frames)

    def __call__(self, samples: List[dict]) -> Qwen3OmniBatch:
        """
        samples are manifest records: {"id", "text", "media"}, media a list of {"type", "path"}.
        """
        processor = self.processor
        texts, images, audio, videos = [], [], [], []
        for sample in samples:
            if any(token in sample["text"] for token in self.media_tokens):
                raise ValueError(f"{sample['id']}: paired text contains reserved media tokens")
            prefix = [processor.tokenizer.eos_token]
            for item in sample["media"]:
                kind, path = item["type"], item["path"]
                if kind == "image":
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                elif kind == "audio":
                    audio.append(self.audio(path))
                else:
                    videos.append(self.video(path))
                prefix.append(self.placeholders[kind])
            texts.append("".join(prefix) + sample["text"] + processor.tokenizer.eos_token)

        kwargs = dict(text=texts, images=images or None, audio=audio or None, videos=videos or None)
        kwargs["text_kwargs"] = dict(padding=True, padding_side="right", add_special_tokens=False)
        kwargs["images_kwargs"] = dict(min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        n_window = self.config.audio_config.n_window
        kwargs["audio_kwargs"] = dict(sampling_rate=self.sampling_rate, n_window=n_window)
        kwargs["videos_kwargs"] = dict(
            fps=self.video_fps,
            do_sample_frames=False,
            cap_pixels_per_frame=True,
            size=dict(shortest_edge=self.min_pixels, longest_edge=self.max_pixels),
            position_id_per_seconds=self.config.position_id_per_seconds,
            use_audio_in_video=False,
        )
        inputs = dict(processor(**kwargs, return_tensors="pt"))

        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if ids.shape[1] - 1 > self.max_length:
            raise ValueError(f"Expanded length {ids.shape[1] - 1} exceeds {self.max_length}")
        labels = ids[:, 1:].clone()
        valid = mask[:, 1:].bool() & mask[:, :-1].bool()
        for token_id in self.media_token_ids:
            valid &= labels != token_id
        labels.masked_fill_(~valid, -100)
        ids, mask = ids[:, :-1], mask[:, :-1]
        # zigzag_spans splits a sequence into two blocks of equal length even at CP 1, so an odd
        # length takes one padding token at the end.
        if ids.shape[1] % 2:
            ids = F.pad(ids, (0, 1), value=processor.tokenizer.pad_token_id)
            mask = F.pad(mask, (0, 1), value=0)
            labels = F.pad(labels, (0, 1), value=-100)
        inputs["input_ids"], inputs["attention_mask"] = ids.contiguous(), mask.contiguous()
        return Qwen3OmniBatch(inputs, labels.contiguous())
