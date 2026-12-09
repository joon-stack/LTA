import json
import os
from collections import OrderedDict
from logging import getLogger

import torch

from src.data.scene_index.base import BaseSceneIndex
from src.data.scene_index.frame_dict import load_frame_dict, unique_sorted_frame_names

logger = getLogger(__name__)


class RE10KTorchSceneIndex(BaseSceneIndex):
    """Scene index for lhmd/re10k_torch Hugging Face shards.

    Expected layout::

        {source_dir}/{split}/index.json
        {source_dir}/{split}/{shard_id}.torch

    Each shard is a torch-serialized list of scene dictionaries with keys
    ``url``, ``timestamps``, ``cameras``, ``images``, and ``key``.
    """

    def __init__(self) -> None:
        self._source_dir: str = ""
        self._split: str = ""
        self._scenes: list[str] = []
        self._frame_names: list[list[str]] = []
        self._shards: list[str] = []
        self._scene_to_idx: dict[str, int] = {}
        self._shard_cache: OrderedDict[str, list[dict]] = OrderedDict()
        self._shard_cache_size = 2

    @property
    def n_scenes(self) -> int:
        return len(self._scenes)

    def n_frames(self, scene_idx: int) -> int:
        return len(self._frame_names[scene_idx])

    def scene_name(self, scene_idx: int) -> str:
        return self._scenes[scene_idx]

    def frame_path(self, scene_idx: int, frame_idx: int) -> str:
        scene = self._scenes[scene_idx]
        return f"re10k_torch://{self._split}/{self._shards[scene_idx]}#{scene}/{frame_idx:05d}"

    def load_frame_dict(
        self,
        source_dir: str,
        frame_dict_path: str | os.PathLike,
        *,
        split: str = "train",
        min_frames: int = 0,
    ) -> None:
        index_path = os.path.join(source_dir, split, "index.json")
        with open(index_path, "r") as fp:
            shard_index = json.load(fp)
        if not isinstance(shard_index, dict):
            raise ValueError(f"expected re10k_torch index JSON object: {index_path}")

        data = load_frame_dict(frame_dict_path)
        scenes: list[str] = []
        frame_names: list[list[str]] = []
        shards: list[str] = []
        skipped = 0
        missing = 0
        for scene_id, frame_paths in data.items():
            shard = shard_index.get(scene_id)
            if shard is None:
                missing += 1
                continue
            frames = unique_sorted_frame_names(frame_paths)
            if len(frames) < min_frames:
                skipped += 1
                continue
            scenes.append(scene_id)
            frame_names.append(frames)
            shards.append(str(shard))

        self._source_dir = source_dir
        self._split = split
        self._scenes = scenes
        self._frame_names = frame_names
        self._shards = shards
        self._scene_to_idx = {scene: idx for idx, scene in enumerate(scenes)}
        self._shard_cache.clear()
        logger.info(
            "RE10KTorchSceneIndex.load_frame_dict: %d scenes, %d skipped, "
            "%d missing from shard index (split=%s, source_dir=%s)",
            len(scenes),
            skipped,
            missing,
            split,
            source_dir,
        )

    def _load_shard(self, shard_name: str) -> list[dict]:
        shard_path = os.path.join(self._source_dir, self._split, shard_name)
        cached = self._shard_cache.get(shard_path)
        if cached is not None:
            self._shard_cache.move_to_end(shard_path)
            return cached

        # Shards contain many scenes; touch only the sampled JPEG tensors instead
        # of copying every scene's image storage into each loader worker.
        try:
            shard = torch.load(shard_path, map_location="cpu", mmap=True, weights_only=True)
        except RuntimeError as error:
            if "mmap can only be used with files saved with" not in str(error):
                raise
            shard = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(shard, list):
            raise ValueError(f"expected list in re10k_torch shard: {shard_path}")
        self._shard_cache[shard_path] = shard
        self._shard_cache.move_to_end(shard_path)
        while len(self._shard_cache) > self._shard_cache_size:
            self._shard_cache.popitem(last=False)
        return shard

    def scene_record(self, scene_idx: int) -> dict:
        scene = self._scenes[scene_idx]
        shard = self._load_shard(self._shards[scene_idx])
        for record in shard:
            if record.get("key") == scene:
                return record
        raise KeyError(
            f"scene {scene!r} not found in shard {self._shards[scene_idx]!r}"
        )

    def save_cache(self, cache_path: str) -> None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        data = {
            "source_dir": self._source_dir,
            "split": self._split,
            "scenes": [
                {"name": scene, "frames": frames, "shard": shard}
                for scene, frames, shard in zip(
                    self._scenes, self._frame_names, self._shards
                )
            ],
        }
        with open(cache_path, "w") as fp:
            json.dump(data, fp)

    def load_cache(self, cache_path: str) -> bool:
        if not os.path.exists(cache_path):
            logger.info("RE10KTorchSceneIndex: cache miss (%s)", cache_path)
            return False
        with open(cache_path, "r") as fp:
            data = json.load(fp)
        self._source_dir = data["source_dir"]
        self._split = data["split"]
        self._scenes = [s["name"] for s in data["scenes"]]
        self._frame_names = [s["frames"] for s in data["scenes"]]
        self._shards = [s["shard"] for s in data["scenes"]]
        self._scene_to_idx = {scene: idx for idx, scene in enumerate(self._scenes)}
        self._shard_cache.clear()
        logger.info(
            "RE10KTorchSceneIndex: loaded %d scenes from %s",
            len(self._scenes),
            cache_path,
        )
        return True

    def filter_by_min_frames(self, min_frames: int) -> None:
        keep = [
            (scene, frames, shard)
            for scene, frames, shard in zip(
                self._scenes, self._frame_names, self._shards
            )
            if len(frames) >= min_frames
        ]
        removed = len(self._scenes) - len(keep)
        if keep:
            self._scenes, self._frame_names, self._shards = map(list, zip(*keep))
        else:
            self._scenes, self._frame_names, self._shards = [], [], []
        self._scene_to_idx = {scene: idx for idx, scene in enumerate(self._scenes)}
        if removed:
            logger.info(
                "RE10KTorchSceneIndex.filter_by_min_frames(%d): removed %d, kept %d",
                min_frames,
                removed,
                len(self._scenes),
            )
