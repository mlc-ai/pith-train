"""
Memory-mapped token datasets for distributed training.

Only the pages a sample touches are read. Global rank 0 writes the sequence offsets and the
shuffled indices to offsets.npy and indices.npy in the corpus directory at startup, and every rank
maps them after a barrier. The shuffle runs on the GPU, so the index array must fit in GPU memory.

SyntheticDataset reads nothing: it draws seeded token ids, for benchmarks.

ManifestDataset reads paired media and text samples from JSONL manifests, and mixture_index orders
the samples of several such datasets at a fixed share each.
"""

import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

__all__ = ["MemmapDataset", "ConcatDataset", "SyntheticDataset", "ManifestDataset", "mixture_index"]


class MemmapDataset:
    def __init__(self, path: Path, sequence_length: int):
        self.root = path.parent
        self.sequence_length = sequence_length
        self.tokens = np.load(path, mmap_mode="r")

    def __len__(self):
        return max(0, (len(self.tokens) - 1) // self.sequence_length)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.sequence_length
        end = start + self.sequence_length
        tokens = torch.tensor(self.tokens[start:end])
        labels = torch.tensor(self.tokens[start + 1 : end + 1])
        return tokens, labels

    def get_chunk(
        self, idx: int, seq_offset: int, seq_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.sequence_length + seq_offset
        tokens = torch.tensor(self.tokens[start : start + seq_length])
        labels = torch.tensor(self.tokens[start + 1 : start + seq_length + 1])
        return tokens, labels


class ConcatDataset:
    def __init__(self, memmap_datasets: List[MemmapDataset], seed: int):
        self.memmap_datasets = memmap_datasets
        root = os.path.commonpath([str(d.root) for d in memmap_datasets])
        offsets_path = Path(root, "offsets.npy")
        indices_path = Path(root, "indices.npy")
        if torch.distributed.get_rank() == 0:
            offsets = np.cumsum([len(ds) for ds in memmap_datasets])
            np.save(offsets_path, offsets)
            kwargs = dict()
            kwargs["device"] = torch.cuda.current_device()
            generator = torch.Generator(kwargs["device"])
            generator = generator.manual_seed(seed)
            kwargs["generator"] = generator
            indices = torch.randperm(offsets[-1], **kwargs)
            np.save(indices_path, indices.cpu().numpy())
        torch.distributed.barrier()
        self.offsets = np.load(offsets_path, mmap_mode="r")
        self.indices = np.load(indices_path, mmap_mode="r")

    def __len__(self):
        return self.offsets[-1]

    def resolve_index(self, idx: int) -> Tuple[MemmapDataset, int]:
        p = self.indices[idx]
        x = np.searchsorted(self.offsets, p, side="right")
        y = p if x == 0 else p - self.offsets[x - 1]
        return self.memmap_datasets[x], y

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ds, local_idx = self.resolve_index(idx)
        return ds[local_idx]

    def get_chunk(
        self, idx: int, seq_offset: int, seq_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ds, local_idx = self.resolve_index(idx)
        return ds.get_chunk(local_idx, seq_offset, seq_length)


class SyntheticDataset(ConcatDataset):
    """
    Synthetic token ids for benchmarks, in place of a corpus. Ids follow a Zipf distribution over
    the vocabulary, and sample idx is a pure function of (seed, idx).
    """

    def __init__(self, vocab_size: int, sequence_length: int, seed: int):
        self.sequence_length = sequence_length
        self.seed = seed
        cdf = torch.cumsum(1.0 / torch.arange(1, vocab_size + 1, dtype=torch.float64), 0)
        self.cdf = cdf / cdf[-1]

    def get_chunk(
        self, idx: int, seq_offset: int, seq_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stream = np.random.PCG64([self.seed, idx]).advance(seq_offset)
        uniform = torch.from_numpy(np.random.Generator(stream).random(seq_length + 1))
        ids = torch.searchsorted(self.cdf, uniform, right=True).clamp_(max=len(self.cdf) - 1)
        return ids[:-1], ids[1:]


class ManifestDataset:
    """
    The records of JSONL manifests, concatenated in the order given. A record holds a sample's
    paired text and its media, {"id": ..., "text": ..., "media": [{"type": ..., "path": ...}]},
    with media paths relative to root. Only the byte offset of each record stays in memory; a
    record is read when indexed, its media paths resolved against root.
    """

    def __init__(self, manifests: List[Path], root: Path):
        self.manifests, self.root = manifests, root
        files, offsets = [], []
        for i, manifest in enumerate(manifests):
            with open(manifest, "rb") as stream:
                offset = 0
                for line in stream:
                    if line.strip():
                        files.append(i)
                        offsets.append(offset)
                    offset += len(line)
        self.files = np.array(files, dtype=np.int32)
        self.offsets = np.array(offsets, dtype=np.int64)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict:
        with open(self.manifests[self.files[idx]], "rb") as stream:
            stream.seek(int(self.offsets[idx]))
            record = json.loads(stream.readline())
        for item in record["media"]:
            item["path"] = self.root / item["path"]
        return record


def mixture_index(sizes: List[int], shares: List[float], num_samples: int, seed: int) -> np.ndarray:
    """
    The sample order of a fixed-share mixture: num_samples indices into the concatenation of
    datasets of the given sizes. Dataset d takes num_samples * shares[d] / sum(shares) samples,
    rounded to whole samples by largest remainder. Its records are drawn without replacement and
    reshuffled each time they run out, and the samples of all datasets are then shuffled together.
    The order is a pure function of the arguments: the same arguments give the same samples, and
    changing any of them reorders all of them.
    """
    rng = np.random.default_rng(seed)
    quotas = np.asarray(shares, dtype=np.float64) * num_samples / sum(shares)
    counts = np.floor(quotas).astype(np.int64)
    counts[np.argsort(counts - quotas, kind="stable")[: num_samples - counts.sum()]] += 1
    parts, start = [], 0
    for size, count in zip(sizes, counts):
        draws = [rng.permutation(size) for _ in range(-(-count // size))]
        parts.append(start + np.concatenate(draws or [np.empty(0, np.int64)])[:count])
        start += size
    return rng.permutation(np.concatenate(parts))
