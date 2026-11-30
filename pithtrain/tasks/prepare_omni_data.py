"""
Prepare Omni training data: paired text, image, audio and video samples from pinned public
sources, split into train and validation.

The output directory holds one JSONL manifest per split and modality, train/<modality>-*.jsonl and
validation/<modality>-*.jsonl, whose records name their media files under media/<modality>/ by
content hash, and bundle.json, which lists the manifests and is written last. The text samples
are also tokenized into tokens/<split>/*.bin, the corpus format of pretrain_lm. Every accepted
sample has passed through the Qwen3-Omni collator, so it decodes and fits the recipe's length.
"""

import fnmatch
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import av
import pyarrow.parquet as pq
import soundfile as sf
import zstandard as zstd
from huggingface_hub import HfApi, HfFileSystem
from PIL import UnidentifiedImageError

from pithtrain.config import SlottedDefault
from pithtrain.models.qwen3_omni_processor import Qwen3OmniCollator, processor_for
from pithtrain.tasks.tokenize_corpus import Worker, Writer

__all__ = ["PrepareOmniDataCfg", "launch"]


@dataclass(init=False, slots=True)
class PrepareOmniDataCfg(SlottedDefault):
    recipe: Path
    """
    The recipe JSON: the processor, the sources and their sample counts, and the length limits.
    """

    output: Path
    """
    The directory the manifests, media and token shards are written to.
    """

    cache: Path
    """
    The directory caching the downloaded source files, reused across runs.
    """

    stage: str = "video"
    """
    The recipe stage whose modalities are prepared.
    """

    offline: bool = False
    """
    Read sources from the cache only, without network access.
    """


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path: Path, data):
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


class SourceCache:
    """
    Downloads only the requested source files and Parquet row groups, each under the hash of its
    source key, and reuses them on later runs.
    """

    def __init__(self, root: Path, offline: bool = False):
        self.root, self.offline = root, offline
        self.fs = None

    def cached(self, key, suffix, create):
        path = self.root / (hashlib.sha256(key.encode()).hexdigest() + suffix)
        if path.exists():
            return path
        if self.offline:
            raise FileNotFoundError(f"Offline source cache miss: {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial")
        create(temporary)
        temporary.replace(path)
        return path

    def hf_path(self, source, filename):
        return f"datasets/{source['repo_id']}@{source['revision']}/{filename}"

    def open_hf(self, source, filename):
        if self.offline:
            raise RuntimeError("Network access requested in offline mode")
        if self.fs is None:
            self.fs = HfFileSystem()
        return self.fs.open(self.hf_path(source, filename), "rb", block_size=65536)

    def files(self, source, patterns):
        if not any(any(char in pattern for char in "*?[") for pattern in patterns):
            return patterns
        key = f"inventory:{source['repo_id']}@{source['revision']}"

        def create(dest):
            kwargs = dict(repo_type="dataset", revision=source["revision"])
            write_json(dest, HfApi().list_repo_files(source["repo_id"], **kwargs))

        files = json.loads(self.cached(key, ".json", create).read_text())
        selected = sorted(name for name in files if any(fnmatch.fnmatch(name, p) for p in patterns))
        if not selected:
            raise ValueError(f"No source files match {patterns}")
        return selected

    def file(self, source, filename):
        def create(dest):
            with self.open_hf(source, filename) as stream, dest.open("wb") as output:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    output.write(chunk)

        return self.cached(self.hf_path(source, filename), Path(filename).suffix, create)

    def http_file(self, url):
        def create(dest):
            with urlopen(url, timeout=45) as stream, dest.open("wb") as output:
                for chunk in iter(lambda: stream.read(65536), b""):
                    output.write(chunk)

        return self.cached(url, ".jpg", create)

    def parquet(self, source, patterns):
        for filename in self.files(source, patterns):
            key = self.hf_path(source, filename)

            def metadata(dest):
                with self.open_hf(source, filename) as stream:
                    write_json(dest, {"groups": pq.ParquetFile(stream).metadata.num_row_groups})

            count = json.loads(self.cached(key + ":metadata", ".json", metadata).read_text())
            for group in range(count["groups"]):

                def create(dest):
                    with self.open_hf(source, filename) as stream:
                        pq.write_table(pq.ParquetFile(stream).read_row_group(group), dest)

                path = self.cached(f"{key}:row-group:{group}", ".parquet", create)
                for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
                    yield from batch.to_pylist()

    def text(self, source, max_scan):
        for filename in self.files(source, source["files"]):

            def create(dest):
                with self.open_hf(source, filename) as stream:
                    with zstd.ZstdDecompressor().stream_reader(stream) as decoded:
                        lines = io.TextIOWrapper(decoded, encoding="utf-8")
                        with lines, dest.open("w") as output:
                            for index, line in enumerate(lines):
                                if index == max_scan:
                                    break
                                output.write(json.dumps({"text": json.loads(line)["text"]}) + "\n")

            key = f"{self.hf_path(source, filename)}:documents:{max_scan}"
            with self.cached(key, ".jsonl", create).open() as stream:
                for line in stream:
                    yield json.loads(line)["text"]


def records(modality, split, source, cache, max_scan):
    """
    Yield the source samples of one split with their original captions or transcripts. group
    names what must not cross the train/validation boundary: an image, a speaker or a source video.
    """
    if modality == "text":
        for text in cache.text(source, max_scan):
            digest = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
            is_validation = int(digest[:16], 16) / 2**64 < source["validation_fraction"]
            if is_validation == (split == "validation"):
                yield dict(id="dclm-" + digest, group="dclm-" + digest, text=text)
    elif modality == "image":
        for row in cache.parquet(source, source["files"][split]):
            url = source["image_base_url"] + row["filepath"] + "/" + row["filename"]
            group = f"coco-{row['cocoid']}"
            yield dict(id=group, group=group, text=row["sentences"][0], url=url)
    elif modality == "audio":
        for row in cache.parquet(source, source["files"][split]):
            group = f"librispeech-speaker-{row['speaker_id']}"
            sample_id = "librispeech-" + row["id"]
            yield dict(id=sample_id, group=group, text=row["text"], audio=row["audio"]["bytes"])
    else:
        for filename in cache.files(source, source["files"][split]):
            for row in json.loads(cache.file(source, filename).read_text()):
                video_id = row["video_id"]
                group = "msvd-" + video_id.rsplit("_", 2)[0]
                path = source["video_prefix"] + "/" + row["video"]
                yield dict(id="msvd-" + video_id, group=group, text=row["caption"][0], path=path)


def launch(cfg: PrepareOmniDataCfg) -> dict:
    recipe = json.loads(cfg.recipe.read_text())
    root = cfg.output
    if (root / "bundle.json").exists():
        bundle = json.loads((root / "bundle.json").read_text())
        if bundle["recipe"] != recipe or bundle["stage"] != cfg.stage:
            raise ValueError(f"{root} holds another recipe or stage; choose another output")
        return bundle
    modalities = recipe["stages"][cfg.stage]
    overrides = recipe.get("modality_sample_limits", {})
    limits = dict()
    for kind in modalities:
        limits[kind] = dict(recipe["samples_per_modality"], **overrides.get(kind, {}))
    max_scan, max_text_chars = recipe["max_scan_per_modality"], recipe.get("max_text_chars", 20000)
    processor, config = processor_for(recipe["model_id"], recipe["revision"], cfg.offline)
    collator = Qwen3OmniCollator(processor, config, **recipe["batch"])
    Worker(processor.tokenizer.name_or_path)
    cache = SourceCache(cfg.cache, cfg.offline)
    groups, media_splits, ids = {}, {}, set()
    manifests, statistics = {}, {}
    for split in ("train", "validation"):
        manifests[split], statistics[split] = {}, {}
        for modality in modalities:
            source = recipe["sources"][modality]
            accepted, scanned, reasons, rows, names = 0, 0, Counter(), [], []

            def flush():
                if not rows:
                    return
                name = f"{split}/{modality}-{len(names):05d}.jsonl"
                lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
                atomic_write(root / name, lines.encode())
                if modality == "text":
                    path = root / f"tokens/{split}/{len(names):05d}.bin"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    writer = Writer(path)
                    for row in rows:
                        writer.append(Worker.encode(row["text"])[0])
                    writer.flush()
                names.append(name)
                rows.clear()

            for record in records(modality, split, source, cache, max_scan):
                scanned += 1
                if scanned > max_scan:
                    break
                try:
                    if record["id"] in ids:
                        raise ValueError("duplicate sample")
                    if groups.get(record["group"], split) != split:
                        raise ValueError("source group overlaps train/validation")
                    if not record["text"].strip():
                        raise ValueError("empty paired text")
                    if len(record["text"]) > max_text_chars:
                        raise ValueError(f"text exceeds {max_text_chars} characters")
                    media, digest = [], None
                    if modality != "text":
                        if modality == "image":
                            content, suffix = cache.http_file(record["url"]).read_bytes(), ".jpg"
                        elif modality == "audio":
                            content, suffix = record["audio"], ".flac"
                        else:
                            content = cache.file(source, record["path"]).read_bytes()
                            suffix = Path(record["path"]).suffix
                        digest = hashlib.sha256(content).hexdigest()
                        if digest in media_splits:
                            raise ValueError("duplicate media content")
                        name = f"media/{modality}/{digest}{suffix}"
                        if not (root / name).exists():
                            atomic_write(root / name, content)
                        media = [dict(type=modality, path=name)]
                    sample = dict(id=record["id"], text=record["text"].strip(), media=media)
                    items = [dict(item, path=root / item["path"]) for item in media]
                    collator([dict(sample, media=items)])
                except (
                    ValueError,
                    UnidentifiedImageError,
                    sf.LibsndfileError,
                    av.error.FFmpegError,
                ) as error:
                    reasons[str(error).replace(f"{root}/", "")] += 1
                    continue
                rows.append(sample)
                ids.add(record["id"])
                groups[record["group"]] = split
                if digest is not None:
                    media_splits[digest] = split
                accepted += 1
                if len(rows) == recipe["records_per_shard"]:
                    flush()
                if accepted == limits[modality][split]:
                    break
            flush()
            if accepted != limits[modality][split]:
                raise ValueError(
                    f"{split}/{modality}: only {accepted}/{limits[modality][split]} usable samples "
                    f"after scanning {scanned}; raise max_scan_per_modality or add source files. "
                    f"Rejections: {dict(reasons)}"
                )
            manifests[split][modality] = names
            rejected = dict(reasons)
            statistics[split][modality] = dict(samples=accepted, scanned=scanned, rejected=rejected)
            print(f"Prepared {split}/{modality}: {accepted} samples", flush=True)
    bundle = dict(recipe=recipe, stage=cfg.stage, manifests=manifests, statistics=statistics)
    write_json(root / "bundle.json", bundle)
    return bundle
