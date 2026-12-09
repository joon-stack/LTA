import json
import os
from logging import getLogger


from src.data.scene_index.base import BaseSceneIndex
from src.data.scene_index.frame_dict import find_last, load_frame_dict, path_parts, unique_sorted_frame_names

logger = getLogger(__name__)

CO3DV2_CATEGORIES = [
    "apple", "tv", "microwave", "parkingmeter", "baseballglove",
    "baseballbat", "hotdog", "frisbee", "pizza", "kite",
    "toybus", "sandwich", "toyplane", "car", "skateboard",
    "cup", "donut", "stopsign", "bicycle", "banana",
    "handbag", "motorcycle", "cake", "toytrain", "couch",
    "broccoli", "bottle", "toaster", "wineglass", "hairdryer",
    "bowl", "carrot", "laptop", "hydrant", "umbrella",
    "bench", "suitcase", "toytruck", "ball", "orange",
    "keyboard", "cellphone", "toilet", "vase", "backpack",
    "mouse", "chair", "plant", "teddybear", "remote", "book",
]


class CO3DV2SceneIndex(BaseSceneIndex):
    """Scene index for CO3D v2.

    Directory layout::

        {source_dir}/{category}/{seq_id}/images/frame{NNNNNN}.jpg

    Sequences are directories whose names start with a digit.
    Train/test split is 90/10 per category (sorted sequence order).
    """

    def __init__(self) -> None:
        self._source_dir: str = ""
        self._rel_paths: list[str] = []       # category/seq_id
        self._frame_numbers: list[list[int]] = []
        self._frame_names: list[list[str]] = []

    @property
    def n_scenes(self) -> int:
        return len(self._rel_paths)

    def n_frames(self, scene_idx: int) -> int:
        if self._frame_names:
            return len(self._frame_names[scene_idx])
        return len(self._frame_numbers[scene_idx])

    def frame_path(self, scene_idx: int, frame_idx: int) -> str:
        if self._frame_names:
            frame_name = self._frame_names[scene_idx][frame_idx]
        else:
            num = self._frame_numbers[scene_idx][frame_idx]
            frame_name = f"frame{num:06d}.jpg"
        return os.path.join(
            self._source_dir, self._rel_paths[scene_idx],
            "images", frame_name,
        )

    def scene_name(self, scene_idx: int) -> str:
        return self._rel_paths[scene_idx]

    def build(
        self, source_dir: str, split: str = "train", min_frames: int = 0
    ) -> None:
        assert split in ("train", "test")
        self._source_dir = source_dir

        rel_paths: list[str] = []
        frame_numbers: list[list[int]] = []
        skipped = 0

        for category in CO3DV2_CATEGORIES:
            cat_path = os.path.join(source_dir, category)
            if not os.path.isdir(cat_path):
                continue

            seqs = sorted(
                s for s in os.listdir(cat_path)
                if s and s[0].isdigit() and os.path.isdir(os.path.join(cat_path, s))
            )

            # 90/10 train/test split per category
            cutoff = int(0.9 * len(seqs))
            if split == "train":
                seqs = seqs[:cutoff]
            else:
                seqs = seqs[cutoff:]

            for seq_id in seqs:
                image_dir = os.path.join(cat_path, seq_id, "images")
                if not os.path.isdir(image_dir):
                    skipped += 1
                    continue

                nums = sorted(
                    int(f[5:11])
                    for f in os.listdir(image_dir)
                    if f.startswith("frame") and f.endswith(".jpg")
                )
                if len(nums) < min_frames:
                    skipped += 1
                    continue

                rel_paths.append(f"{category}/{seq_id}")
                frame_numbers.append(nums)

        self._rel_paths = rel_paths
        self._frame_numbers = frame_numbers
        self._frame_names = []
        logger.info(
            f"CO3DV2SceneIndex.build: {len(rel_paths)} scenes, {skipped} skipped"
        )


    def load_frame_dict(
        self,
        source_dir: str,
        frame_dict_path: str | os.PathLike,
        *,
        split: str = "train",
        min_frames: int = 0,
    ) -> None:
        """Populate the index directly from a paper split frame_dict JSON.

        XFactor paper splits use a processed CO3D layout like
        ``processed/256/train/<scene>/images/0.jpg``. Set ``source_dir`` to
        the local root corresponding to ``processed/256`` for those splits.
        """
        data = load_frame_dict(frame_dict_path)
        self._source_dir = source_dir

        rel_paths: list[str] = []
        frame_names: list[list[str]] = []
        skipped = 0
        for scene_id, frame_paths in data.items():
            if not frame_paths:
                skipped += 1
                continue
            first_parts = path_parts(frame_paths[0])
            images_idx = find_last(first_parts, {"images"})
            if images_idx < 2:
                raise ValueError(f"CO3Dv2 frame path cannot infer scene path: {frame_paths[0]}")
            rel_path = f"{first_parts[images_idx - 2]}/{first_parts[images_idx - 1]}"
            frames = unique_sorted_frame_names(frame_paths)
            if len(frames) < min_frames:
                skipped += 1
                continue
            rel_paths.append(rel_path)
            frame_names.append(frames)

        self._rel_paths = rel_paths
        self._frame_numbers = []
        self._frame_names = frame_names
        logger.info(
            f"CO3DV2SceneIndex.load_frame_dict: {len(rel_paths)} scenes, {skipped} skipped "
            f"(split={split}, source_dir={source_dir})"
        )

    def save_cache(self, cache_path: str) -> None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        data = {
            "source_dir": self._source_dir,
            "scenes": [
                {"rel_path": r, "frames": f, "frame_names": n}
                for r, f, n in zip(self._rel_paths, self._frame_numbers or [[] for _ in self._rel_paths], self._frame_names or [[] for _ in self._rel_paths])
            ],
        }
        with open(cache_path, "w") as fp:
            json.dump(data, fp)
        logger.info(f"CO3DV2SceneIndex: saved cache to {cache_path}")

    def load_cache(self, cache_path: str) -> bool:
        if not os.path.exists(cache_path):
            return False
        with open(cache_path, "r") as fp:
            data = json.load(fp)
        self._source_dir = data["source_dir"]
        self._rel_paths = [s["rel_path"] for s in data["scenes"]]
        self._frame_numbers = [s.get("frames", []) for s in data["scenes"]]
        self._frame_names = [s.get("frame_names", []) for s in data["scenes"]]
        if not any(self._frame_names):
            self._frame_names = []
        logger.info(
            f"CO3DV2SceneIndex: loaded {len(self._rel_paths)} scenes from {cache_path}"
        )
        return True

    def filter_by_min_frames(self, min_frames: int) -> None:
        if self._frame_names:
            keep_named = [
                (r, f)
                for r, f in zip(self._rel_paths, self._frame_names)
                if len(f) >= min_frames
            ]
            removed = len(self._rel_paths) - len(keep_named)
            if keep_named:
                self._rel_paths, self._frame_names = map(list, zip(*keep_named))
            else:
                self._rel_paths, self._frame_names = [], []
            self._frame_numbers = []
        else:
            keep_numbered = [
                (r, f)
                for r, f in zip(self._rel_paths, self._frame_numbers)
                if len(f) >= min_frames
            ]
            removed = len(self._rel_paths) - len(keep_numbered)
            if keep_numbered:
                self._rel_paths, self._frame_numbers = map(list, zip(*keep_numbered))
            else:
                self._rel_paths, self._frame_numbers = [], []
        if removed:
            logger.info(
                f"CO3DV2SceneIndex.filter({min_frames}): removed {removed}, kept {len(self._rel_paths)}"
            )
