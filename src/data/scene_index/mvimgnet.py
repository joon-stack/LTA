import json
import os
from logging import getLogger
from pathlib import Path


from src.data.scene_index.base import BaseSceneIndex
from src.data.scene_index.frame_dict import find_last, load_frame_dict, path_parts, unique_sorted_frame_names

logger = getLogger(__name__)


class MvImgNetSceneIndex(BaseSceneIndex):
    """Scene index for MVImgNet.

    Directory layout::

        {source_dir}/{category}/{scene}/images/{NNN}.jpg

    Frame filenames are 7-character strings (e.g. ``001.jpg``) sorted by
    ``int(name[:3])``.  Train/test split is 90/10 per category (by sorted
    scene directory order).

    We store ``category/scene`` as the per-scene relative path.
    """

    def __init__(self) -> None:
        self._source_dir: str = ""
        self._rel_paths: list[str] = []   # category/scene
        self._frame_names: list[list[str]] = []   # sorted basenames per scene

    @property
    def n_scenes(self) -> int:
        return len(self._rel_paths)

    def n_frames(self, scene_idx: int) -> int:
        return len(self._frame_names[scene_idx])

    def frame_path(self, scene_idx: int, frame_idx: int) -> str:
        return os.path.join(
            self._source_dir,
            self._rel_paths[scene_idx],
            "images",
            self._frame_names[scene_idx][frame_idx],
        )

    def scene_name(self, scene_idx: int) -> str:
        return self._rel_paths[scene_idx]

    def build(
        self, source_dir: str, split: str = "train", min_frames: int = 0
    ) -> None:
        assert split in ("train", "test")
        self._source_dir = source_dir
        src = Path(source_dir)

        rel_paths: list[str] = []
        frame_names_list: list[list[str]] = []
        skipped = 0

        try:
            category_dirs = sorted(p for p in src.iterdir() if p.is_dir())
        except Exception as e:
            raise RuntimeError(f"Failed to list categories in {source_dir}: {e}")

        for cat_path in category_dirs:
            try:
                scene_dirs = sorted(p for p in cat_path.iterdir() if p.is_dir())
            except Exception:
                continue

            # 90/10 train/test split
            n = len(scene_dirs)
            cutoff = int(0.9 * n)
            if split == "train":
                scene_dirs = scene_dirs[:cutoff]
            else:
                scene_dirs = scene_dirs[cutoff:]

            for scene_path in scene_dirs:
                frames_dir = scene_path / "images"
                if not frames_dir.is_dir():
                    skipped += 1
                    continue

                # 7-char filenames like "001.jpg"
                names = sorted(
                    (f for f in os.listdir(frames_dir) if len(f) == 7),
                    key=lambda x: int(x[:3]),
                )
                if len(names) < min_frames:
                    skipped += 1
                    continue

                rel_paths.append(f"{cat_path.name}/{scene_path.name}")
                frame_names_list.append(names)

        self._rel_paths = rel_paths
        self._frame_names = frame_names_list
        logger.info(
            f"MvImgNetSceneIndex.build: {len(rel_paths)} scenes, {skipped} skipped"
        )


    def load_frame_dict(
        self,
        source_dir: str,
        frame_dict_path: str | os.PathLike,
        *,
        split: str = "train",
        min_frames: int = 0,
    ) -> None:
        """Populate the index directly from a paper split frame_dict JSON."""
        data = load_frame_dict(frame_dict_path)
        self._source_dir = source_dir

        rel_paths: list[str] = []
        frame_names_list: list[list[str]] = []
        skipped = 0
        for scene_id, frame_paths in data.items():
            if not frame_paths:
                skipped += 1
                continue
            first_parts = path_parts(frame_paths[0])
            images_idx = find_last(first_parts, {"images"})
            if images_idx < 2:
                raise ValueError(f"MVImgNet frame path cannot infer category/scene: {frame_paths[0]}")
            rel_path = f"{first_parts[images_idx - 2]}/{first_parts[images_idx - 1]}"
            frames = unique_sorted_frame_names(frame_paths)
            if len(frames) < min_frames:
                skipped += 1
                continue
            rel_paths.append(rel_path)
            frame_names_list.append(frames)

        self._rel_paths = rel_paths
        self._frame_names = frame_names_list
        logger.info(
            f"MvImgNetSceneIndex.load_frame_dict: {len(rel_paths)} scenes, {skipped} skipped "
            f"(split={split}, source_dir={source_dir})"
        )

    def save_cache(self, cache_path: str) -> None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        data = {
            "source_dir": self._source_dir,
            "scenes": [
                {"rel_path": r, "frame_names": f}
                for r, f in zip(self._rel_paths, self._frame_names)
            ],
        }
        with open(cache_path, "w") as fp:
            json.dump(data, fp)
        logger.info(f"MvImgNetSceneIndex: saved cache to {cache_path}")

    def load_cache(self, cache_path: str) -> bool:
        if not os.path.exists(cache_path):
            return False
        with open(cache_path, "r") as fp:
            data = json.load(fp)
        self._source_dir = data["source_dir"]
        self._rel_paths = [s["rel_path"] for s in data["scenes"]]
        self._frame_names = [s["frame_names"] for s in data["scenes"]]
        logger.info(
            f"MvImgNetSceneIndex: loaded {len(self._rel_paths)} scenes from {cache_path}"
        )
        return True

    def filter_by_min_frames(self, min_frames: int) -> None:
        keep = [
            (r, f)
            for r, f in zip(self._rel_paths, self._frame_names)
            if len(f) >= min_frames
        ]
        removed = len(self._rel_paths) - len(keep)
        if keep:
            self._rel_paths, self._frame_names = map(list, zip(*keep))
        else:
            self._rel_paths, self._frame_names = [], []
        if removed:
            logger.info(
                f"MvImgNetSceneIndex.filter({min_frames}): removed {removed}, kept {len(self._rel_paths)}"
            )
