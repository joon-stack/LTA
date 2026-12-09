import json
import os
import re
from logging import getLogger


from src.data.scene_index.base import BaseSceneIndex
from src.data.scene_index.frame_dict import load_frame_dict, path_parts

logger = getLogger(__name__)


class DL3DVSceneIndex(BaseSceneIndex):
    """Scene index for DL3DV.

    Expected root layout::

        {source_dir}/training_256/{part}/{vid_id}/{images_8|images}/{frame}.(png|jpg|jpeg)

    ``training_256`` can contain symlinks to official DL3DV subset folders,
    for example ``training_256/1K -> ${DATA_ROOT}/dl3dv/1K``. Test split is
    determined by membership in ``test_256/benchmark_960p/`` when present.
    """

    _IMAGE_DIR_CANDIDATES = ("images_8", "images", "rgb")
    _IMAGE_EXTS = (".png", ".jpg", ".jpeg")
    _FRAME_RE = re.compile(r"(?:frame_)?0*(\d+)\.(?:png|jpg|jpeg)$", re.IGNORECASE)

    def __init__(self) -> None:
        self._source_dir: str = ""
        self._rel_paths: list[str] = []  # part/vid_id
        self._image_dirs: list[str] = []
        self._frame_names: list[list[str]] = []

    @property
    def n_scenes(self) -> int:
        return len(self._rel_paths)

    def n_frames(self, scene_idx: int) -> int:
        return len(self._frame_names[scene_idx])

    def frame_path(self, scene_idx: int, frame_idx: int) -> str:
        return os.path.join(
            self._source_dir,
            "training_256",
            self._rel_paths[scene_idx],
            self._image_dirs[scene_idx],
            self._frame_names[scene_idx][frame_idx],
        )

    def scene_name(self, scene_idx: int) -> str:
        return self._rel_paths[scene_idx]

    @classmethod
    def _frame_sort_key(cls, name: str) -> tuple[int, int | str, str]:
        m = cls._FRAME_RE.search(name)
        if m:
            return (0, int(m.group(1)), name)
        return (1, name, name)

    @classmethod
    def _list_frames(cls, image_dir: str) -> list[str]:
        names = [
            f
            for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in cls._IMAGE_EXTS
        ]
        return sorted(names, key=cls._frame_sort_key)

    def build(self, source_dir: str, split: str = "train", min_frames: int = 0) -> None:
        if split not in {"train", "test", "all"}:
            raise ValueError(f"Unsupported DL3DV split: {split}")

        self._source_dir = source_dir
        split_path = os.path.join(source_dir, "training_256")
        bsplit_path = os.path.join(source_dir, "test_256", "benchmark_960p")

        if not os.path.isdir(split_path):
            raise FileNotFoundError(
                f"DL3DV source is missing {split_path}. Expected "
                f"{source_dir}/training_256/<subset>/<scene>/..."
            )

        benchmark_set = (
            set(os.listdir(bsplit_path)) if os.path.isdir(bsplit_path) else set()
        )

        rel_paths: list[str] = []
        image_dirs: list[str] = []
        frame_names: list[list[str]] = []
        skipped = 0

        for part in sorted(os.listdir(split_path)):
            part_path = os.path.join(split_path, part)
            if not os.path.isdir(part_path):
                continue

            for vid_id in sorted(os.listdir(part_path)):
                if split == "test" and vid_id not in benchmark_set:
                    skipped += 1
                    continue
                elif split == "train" and vid_id in benchmark_set:
                    skipped += 1
                    continue

                scene_path = os.path.join(part_path, vid_id)
                if not os.path.isdir(scene_path):
                    skipped += 1
                    continue

                if not os.path.isfile(os.path.join(scene_path, "transforms.json")):
                    skipped += 1
                    continue

                image_dir_name = next(
                    (
                        d
                        for d in self._IMAGE_DIR_CANDIDATES
                        if os.path.isdir(os.path.join(scene_path, d))
                    ),
                    None,
                )
                if image_dir_name is None:
                    skipped += 1
                    continue

                frames = self._list_frames(os.path.join(scene_path, image_dir_name))
                if len(frames) < min_frames:
                    skipped += 1
                    continue

                rel_paths.append(f"{part}/{vid_id}")
                image_dirs.append(image_dir_name)
                frame_names.append(frames)

        self._rel_paths = rel_paths
        self._image_dirs = image_dirs
        self._frame_names = frame_names
        logger.info(
            f"DL3DVSceneIndex.build: {len(rel_paths)} scenes, {skipped} skipped"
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

        rel_paths: list[str] = []
        image_dirs: list[str] = []
        frame_names: list[list[str]] = []
        skipped = 0

        for scene_id, frame_paths in data.items():
            rel_path: str | None = None
            image_dir: str | None = None
            frames: list[str] = []
            for frame_path in frame_paths:
                parts = path_parts(frame_path)
                try:
                    idx = parts.index("training_256")
                except ValueError as exc:
                    raise ValueError(
                        f"DL3DV frame path does not contain training_256: {frame_path}"
                    ) from exc
                tail = parts[idx + 1 :]
                if len(tail) < 4:
                    raise ValueError(
                        f"expected training_256/<part>/<scene>/<image_dir>/<frame>, got: {frame_path}"
                    )
                frame_rel_path = f"{tail[0]}/{tail[1]}"
                frame_image_dir = tail[2]
                if rel_path is None:
                    rel_path = frame_rel_path
                    image_dir = frame_image_dir
                elif rel_path != frame_rel_path or image_dir != frame_image_dir:
                    raise ValueError(
                        f"scene {scene_id} mixes frame dirs: {rel_path}/{image_dir} vs "
                        f"{frame_rel_path}/{frame_image_dir}"
                    )
                frames.append(tail[-1])

            unique_frames = sorted(set(frames), key=self._frame_sort_key)
            if rel_path is None or image_dir is None or len(unique_frames) < min_frames:
                skipped += 1
                continue
            rel_paths.append(rel_path)
            image_dirs.append(image_dir)
            frame_names.append(unique_frames)

        self._source_dir = source_dir
        self._rel_paths = rel_paths
        self._image_dirs = image_dirs
        self._frame_names = frame_names
        logger.info(
            f"DL3DVSceneIndex.load_frame_dict: {len(rel_paths)} scenes, {skipped} skipped "
            f"(split={split}, source_dir={source_dir})"
        )

    def save_cache(self, cache_path: str) -> None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        data = {
            "source_dir": self._source_dir,
            "scenes": [
                {"rel_path": r, "image_dir": d, "frames": f}
                for r, d, f in zip(self._rel_paths, self._image_dirs, self._frame_names)
            ],
        }
        with open(cache_path, "w") as fp:
            json.dump(data, fp)
        logger.info(f"DL3DVSceneIndex: saved cache to {cache_path}")

    def load_cache(self, cache_path: str) -> bool:
        if not os.path.exists(cache_path):
            return False
        with open(cache_path, "r") as fp:
            data = json.load(fp)
        self._source_dir = data["source_dir"]
        self._rel_paths = [s["rel_path"] for s in data["scenes"]]
        self._image_dirs = [s.get("image_dir", "images_8") for s in data["scenes"]]
        self._frame_names = []
        for s in data["scenes"]:
            frames = s["frames"]
            if frames and isinstance(frames[0], int):
                frames = [f"frame_{n:05d}.png" for n in frames]
            self._frame_names.append(frames)
        logger.info(
            f"DL3DVSceneIndex: loaded {len(self._rel_paths)} scenes from {cache_path}"
        )
        return True

    def filter_by_min_frames(self, min_frames: int) -> None:
        keep = [
            (r, d, f)
            for r, d, f in zip(self._rel_paths, self._image_dirs, self._frame_names)
            if len(f) >= min_frames
        ]
        removed = len(self._rel_paths) - len(keep)
        if keep:
            self._rel_paths, self._image_dirs, self._frame_names = map(list, zip(*keep))
        else:
            self._rel_paths, self._image_dirs, self._frame_names = [], [], []
        if removed:
            logger.info(
                f"DL3DVSceneIndex.filter({min_frames}): removed {removed}, kept {len(self._rel_paths)}"
            )
