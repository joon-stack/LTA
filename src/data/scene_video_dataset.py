import io
import os
from functools import partial
from logging import getLogger

import numpy as np
from PIL import Image
import torch

from src.data.core.base import BaseDataset
from src.data.core.mixins import ConcurrencyMixin
from src.data.frame_samplers.base import BaseFrameSampler
from src.data.scene_index.base import BaseSceneIndex
from src.data.types import BadSample, SceneData

logger = getLogger(__name__)


class SceneVideoDataset(BaseDataset, ConcurrencyMixin):
    """Base for datasets whose scenes contain varying numbers of images.

    Composes three dependency-injected parts:

    1. ``scene_index`` (:class:`BaseSceneIndex`) -- cached filesystem info.
    2. ``frame_sampler`` (:class:`BaseFrameSampler`) -- decides which frames to pick.
    3. Inherited mixins -- concurrent I/O (:class:`ConcurrencyMixin`) and
       deterministic seeding (:class:`RandomSeedMixin`).

    For image-only datasets the default :meth:`load_scene_sample` works
    out-of-the-box; subclass only when custom behaviour is needed.
    """

    def __init__(
        self,
        *,
        scene_index: BaseSceneIndex,
        frame_sampler: BaseFrameSampler,
        img_size: tuple[int, int] | int = 256,
        max_retries: int = 100,
        max_io_workers: int = 8,
        base_seed: int = 0,
    ):
        super().__init__(base_seed=base_seed)
        self.scene_index = scene_index
        self.frame_sampler = frame_sampler
        if isinstance(img_size, int):
            self.H = self.W = img_size
        else:
            self.H, self.W = img_size
        self.max_retries = max_retries
        self.init_concurrent(max_workers=max_io_workers)

    # ------------------------------------------------------------------
    # BaseDataset interface
    # ------------------------------------------------------------------

    def get_sample(self, data_id: int, rng: np.random.Generator) -> SceneData:
        """Retry loop: randomly picks a scene, calls :meth:`load_scene_sample`."""
        for tries in range(self.max_retries):
            if tries > 5:
                logger.warning(
                    f"(data_id: {data_id}) Trying to sample for the {tries}th time. "
                    f"This may indicate an issue with the dataset or sampling process."
                )
            scene_idx = int(rng.integers(0, self.scene_index.n_scenes))
            try:
                return self.load_scene_sample(scene_idx, data_id, rng)
            except BadSample:
                continue
        raise RuntimeError(
            f"(data_id: {data_id}) Failed to sample a valid scene "
            f"after {self.max_retries} tries."
        )

    # ------------------------------------------------------------------
    # Overridable loading logic
    # ------------------------------------------------------------------

    def load_scene_sample(self, scene_idx: int, data_id: int, rng: np.random.Generator) -> SceneData:
        """Default: frame_sampler -> scene_index paths -> concurrent image load.

        Override for custom behaviour (camera data, extra transforms, etc.).
        """
        n_frames = self.scene_index.n_frames(scene_idx)
        result = self.frame_sampler(data_id, n_frames, rng)  # may raise BadSample

        all_tids = [result.ref_frame_tid] + result.ctx_frame_tids + result.tgt_frame_tids
        image_paths = [
            self.scene_index.frame_path(scene_idx, tid) for tid in all_tids
        ]
        images = self.get_images(image_paths)

        n_ctx = len(result.ctx_frame_tids)
        return SceneData(
            scene_id=torch.tensor(scene_idx, dtype=torch.long),
            data_id=torch.tensor(data_id, dtype=torch.long),
            ref_frame_tid=torch.tensor(result.ref_frame_tid, dtype=torch.long),
            ctx_frame_tids=torch.tensor(result.ctx_frame_tids, dtype=torch.long),
            tgt_frame_tids=torch.tensor(result.tgt_frame_tids, dtype=torch.long),
            tid_window=torch.tensor(result.window, dtype=torch.long),
            ref_image=torch.from_numpy(images[0]),
            ctx_images=torch.from_numpy(images[1 : 1 + n_ctx]),
            tgt_images=torch.from_numpy(images[1 + n_ctx :]),
        )

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def get_images(self, image_paths: list[str | os.PathLike]) -> np.ndarray:
        """Concurrent IO + decode + crop + resize in thread workers.

        PIL releases the GIL during JPEG decode and resize, so threading
        gives near-linear speedup.  For large JPEGs, draft mode decodes
        at reduced resolution via the DCT scaler.
        """
        H, W = self.H, self.W

        def load_and_process(path: str) -> np.ndarray:
            with open(path, "rb") as f:
                raw = f.read()
            buf = io.BytesIO(raw)
            img = Image.open(buf)
            w, h = img.size
            if w == W and h == H:
                return np.array(img)
            # JPEG draft: decode at reduced resolution if source is much larger
            if min(w, h) > max(W, H) * 2 and img.format == "JPEG":
                img.draft("RGB", (W, H))
                img.load()
                w, h = img.size
            # Center crop to target aspect ratio W:H
            if w * H > h * W:
                # Source wider than target: crop width
                crop_w = h * W // H
                left = (w - crop_w) // 2
                img = img.crop((left, 0, left + crop_w, h))
            elif w * H < h * W:
                # Source taller than target: crop height
                crop_h = w * H // W
                top = (h - crop_h) // 2
                img = img.crop((0, top, w, top + crop_h))
            img = img.resize((W, H), resample=Image.BILINEAR)
            return np.array(img)

        # Reference and context can name the same image. Decode each unique
        # path once, then restore every requested slot in its original order.
        paths = [os.fspath(path) for path in image_paths]
        unique_paths = list(dict.fromkeys(paths))
        images = [None] * len(unique_paths)
        tasks = [partial(load_and_process, p) for p in unique_paths]
        try:
            for idx, arr in self.iter_concurrent(tasks):
                images[idx] = arr
        except OSError as e:
            raise BadSample(f"Corrupt or truncated image: {e}")
        positions = {path: i for i, path in enumerate(unique_paths)}
        return np.stack([images[positions[path]] for path in paths], axis=0)


def make_scene_video_dataset(
    scene_index: BaseSceneIndex,
    cache_name: str,
    source_dir: str,
    split: str = "train",
    *,
    frame_sampler: BaseFrameSampler,
    cache_dir: str | os.PathLike | None = None,
    min_frames: int = 0,
    img_size: tuple[int, int] | int = 256,
    max_io_workers: int = 8,
    base_seed: int = 0,
) -> "SceneVideoDataset":
    """Build a SceneVideoDataset around any BaseSceneIndex.

    `cache_name` is the filename prefix used for the on-disk JSON cache
    (e.g. ``"re10k"`` -> ``{cache_dir}/re10k_{split}.json``).
    """
    loaded = False
    if cache_dir is not None:
        cache_path = os.path.join(cache_dir, f"{cache_name}_{split}.json")
        loaded = scene_index.load_cache(cache_path)
        cached_source_dir = getattr(scene_index, "_source_dir", None)
        if loaded and cached_source_dir is not None:
            if os.path.realpath(cached_source_dir) != os.path.realpath(source_dir):
                logger.warning(
                    "Ignoring stale %s cache %s: source_dir mismatch "
                    "(cache=%s, requested=%s)",
                    cache_name,
                    cache_path,
                    cached_source_dir,
                    source_dir,
                )
                loaded = False

    if not loaded:
        scene_index.build(source_dir, split=split, min_frames=min_frames)
        if cache_dir is not None:
            scene_index.save_cache(cache_path)

    if min_frames > 0 and loaded:
        scene_index.filter_by_min_frames(min_frames)

    return SceneVideoDataset(
        scene_index=scene_index,
        frame_sampler=frame_sampler,
        img_size=img_size,
        max_io_workers=max_io_workers,
        base_seed=base_seed,
    )
