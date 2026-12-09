import os
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

def center_crop_resize(im: Image.Image, HW: int = 518) -> Image.Image:
    if isinstance(im, np.ndarray):
        im = Image.fromarray(im)
    W, H = im.size
    
    if H == HW and W == HW:
        return im
    else:
        N = min(H, W)
        
        dH = (H - N) // 2
        dW = (W - N) // 2
        
        h0 = dH
        h1 = dH + N
        w0 = dW
        w1 = dW + N
        
        im = im.crop((w0, h0, w1, h1))
        im = im.resize((HW, HW), Image.Resampling.BILINEAR)
        
        return im

def load_videos(scene_path, HW=256, return_filenames=False, frame_ids=None, pbar=False):
    scene_path = Path(scene_path)
    frames = sorted(os.listdir(scene_path))
    if frame_ids is not None:
        frames = [frames[i] for i in frame_ids]
    frames = [frame for frame in frames if frame.lower().endswith(".png") or frame.lower().endswith(".jpg")]
    if not frames:
        raise ValueError(f"No frames found in {scene_path}")

    video = []
    if pbar:
        _pbar = tqdm(enumerate(frames), desc="Loading videos")
    else:
        _pbar = enumerate(frames)
    for i, frame in _pbar:
        im = Image.open(scene_path/frame)
        video.append(
            center_crop_resize(im, HW)
        )
        if pbar:
            _pbar.set_postfix({
                "video": frame, 
                "progress": f"{i}/{len(frames)}", 
                "size": f"{im.size}"
            })

    video = np.stack([np.array(v) for v in video])
    if return_filenames:
        return video, frames
    else:
        return video