import io
from functools import partial

import numpy as np
from PIL import Image
import torch

from src.data.scene_index.re10k_torch import RE10KTorchSceneIndex
from src.data.scene_video_dataset import SceneVideoDataset
from src.data.types import BadSample, SceneData


class RE10KTorchDataset(SceneVideoDataset):
    """SceneVideoDataset variant that decodes JPEG bytes from re10k_torch shards."""

    scene_index: RE10KTorchSceneIndex

    def load_scene_sample(self, scene_idx: int, data_id: int, rng: np.random.Generator) -> SceneData:
        n_frames = self.scene_index.n_frames(scene_idx)
        result = self.frame_sampler(data_id, n_frames, rng)
        all_tids = [result.ref_frame_tid] + result.ctx_frame_tids + result.tgt_frame_tids

        record = self.scene_index.scene_record(scene_idx)
        unique_tids = list(dict.fromkeys(all_tids))
        try:
            image_bytes = [record["images"][tid] for tid in unique_tids]
        except IndexError as e:
            raise BadSample(f"re10k_torch frame index out of range: {e}") from e

        unique_images = self.get_images_from_bytes(image_bytes)
        positions = {tid: i for i, tid in enumerate(unique_tids)}
        images = unique_images[[positions[tid] for tid in all_tids]]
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

    def get_images_from_bytes(self, image_bytes: list[torch.Tensor]) -> np.ndarray:
        H, W = self.H, self.W

        def load_and_process(raw_tensor: torch.Tensor) -> np.ndarray:
            raw = raw_tensor.numpy().tobytes()
            img = Image.open(io.BytesIO(raw))
            w, h = img.size
            if w == W and h == H:
                return np.array(img)
            if min(w, h) > max(W, H) * 2 and img.format == "JPEG":
                img.draft("RGB", (W, H))
                img.load()
                w, h = img.size
            if w * H > h * W:
                crop_w = h * W // H
                left = (w - crop_w) // 2
                img = img.crop((left, 0, left + crop_w, h))
            elif w * H < h * W:
                crop_h = w * H // W
                top = (h - crop_h) // 2
                img = img.crop((0, top, w, top + crop_h))
            img = img.resize((W, H), resample=Image.BILINEAR)
            return np.array(img)

        images = [None] * len(image_bytes)
        tasks = [partial(load_and_process, raw) for raw in image_bytes]
        try:
            for idx, arr in self.iter_concurrent(tasks):
                images[idx] = arr
        except OSError as e:
            raise BadSample(f"Corrupt or truncated re10k_torch image: {e}") from e
        return np.stack(images, axis=0)
