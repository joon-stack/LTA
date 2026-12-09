"""Contiguous 77-frame RGB clips from the NVS training splits for the Wan stages."""

import numpy as np

from src.data import (
    CO3DV2SceneIndex,
    DL3DVSceneIndex,
    DatasetComposer,
    MvImgNetSceneIndex,
    RE10KTorchDataset,
    RE10KTorchSceneIndex,
    SceneVideoDataset,
)
from src.data.frame_samplers.base import BaseFrameSampler
from src.data.types import BadSample, FrameSamplerResult

RGB_FRAMES = 77
ACTION_OFFSETS = tuple(range(0, RGB_FRAMES, 4))
DATASET_WEIGHTS = dict(re10k=3.0, co3dv2=2.0, dl3dv=5.0, mvimgnet=2.0)
NATIVE_IMAGE_SIZE = (480, 832)


def video_image_size(value):
    size = tuple(value)
    if size not in (NATIVE_IMAGE_SIZE, (256, 256)):
        raise ValueError("Native video size must be 480x832 or 256x256 (height, width)")
    return size


class ContiguousVideoSampler(BaseFrameSampler):
    """Choose one forward, stride-one 77-frame interval, without image context.

    ``tgt_frame_tids`` carries the complete RGB clip to the existing I/O layer.
    It is not the AR target partition: AR masks are applied after video VAE
    encoding. ``ref_frame_tid`` identifies the action-label reference only.
    """

    def __init__(self, rgb_frames=RGB_FRAMES):
        if rgb_frames < 1 or (rgb_frames - 1) % 4:
            raise ValueError("Native clips require 1 + 4n RGB frames")
        self.rgb_frames = rgb_frames

    def __call__(
        self, data_id: int, n_frames: int, rng: np.random.Generator
    ) -> FrameSamplerResult:
        if n_frames < self.rgb_frames:
            raise BadSample(
                f"Native video clips need {self.rgb_frames} distinct frames"
            )
        start = int(rng.integers(n_frames - self.rgb_frames + 1))
        frames = list(range(start, start + self.rgb_frames))
        return FrameSamplerResult(
            ref_frame_tid=start,
            ctx_frame_tids=[],
            tgt_frame_tids=frames,
            window=(start, start + self.rgb_frames - 1),
        )


def native_mix_weights(eligible_scene_counts: dict[str, int]) -> dict[str, float]:
    """Require the three selected datasets; include MVImgNet only if eligible."""
    for name in ("re10k", "co3dv2", "dl3dv"):
        if eligible_scene_counts.get(name, 0) <= 0:
            raise ValueError(f"Selected dataset {name} has no eligible 77-frame scenes")
    return {
        name: weight
        for name, weight in DATASET_WEIGHTS.items()
        if eligible_scene_counts.get(name, 0) > 0
    }


def build_native_rgb_data(
    config: dict,
    *,
    image_size: tuple[int, int] = NATIVE_IMAGE_SIZE,
    rgb_frames=RGB_FRAMES,
):
    """Reuse frozen train manifests and image readers with a new clip sampler.

    Returns an RGB ``DatasetComposer`` and eligibility counts. The caller must
    still encode each complete video with the native VAE and attach frozen
    LTA labels before invoking a native minWM recipe.
    """
    image_size = video_image_size(image_size)
    sampler = ContiguousVideoSampler(rgb_frames)
    classes = dict(
        re10k=RE10KTorchSceneIndex,
        co3dv2=CO3DV2SceneIndex,
        dl3dv=DL3DVSceneIndex,
        mvimgnet=MvImgNetSceneIndex,
    )
    datasets, counts = {}, {}
    for offset, (name, index_class) in enumerate(classes.items()):
        manifest = config.get(name + "_train_frame_dict")
        if not manifest and name == "mvimgnet":
            counts[name] = 0
            continue
        if not manifest:
            raise ValueError(f"Missing frozen train manifest for {name}")
        index = index_class()
        root = config["re10k_torch_path" if name == "re10k" else name + "_path"]
        index.load_frame_dict(root, manifest, split="train", min_frames=rgb_frames)
        counts[name] = index.n_scenes
        if index.n_scenes == 0:
            continue
        options = dict(
            scene_index=index,
            frame_sampler=sampler,
            img_size=image_size,
            base_seed=config.get("base_seed", 1) + offset,
            max_io_workers=4,
            max_retries=1,
        )
        datasets[name] = (
            RE10KTorchDataset(**options)
            if name == "re10k"
            else SceneVideoDataset(**options)
        )
    weights = native_mix_weights(counts)
    return (
        DatasetComposer(
            datasets, weights=weights, base_seed=config.get("base_seed", 1)
        ),
        counts,
    )
