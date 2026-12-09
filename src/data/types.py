from dataclasses import dataclass
from typing import TypedDict

from torch import LongTensor, ByteTensor


class BadSample(Exception):
    """Raised when a scene cannot produce a valid sample. Triggers retry in the dataset."""
    pass


@dataclass
class FrameSamplerResult:
    ref_frame_tid: int
    ctx_frame_tids: list[int]
    tgt_frame_tids: list[int]
    window: tuple[int, int]


class SceneData(TypedDict):
    scene_id: LongTensor
    data_id: LongTensor

    ref_frame_tid: LongTensor
    ctx_frame_tids: LongTensor
    tgt_frame_tids: LongTensor
    tid_window: LongTensor

    ref_image: ByteTensor       # [H, W, 3]
    ctx_images: ByteTensor      # [n_ctx, H, W, 3]
    tgt_images: ByteTensor      # [n_tgt, H, W, 3]
