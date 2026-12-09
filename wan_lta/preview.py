"""Fixed training-set comparisons; all ranks participate in FSDP inference."""

from contextlib import contextmanager
import random

import numpy as np
from PIL import Image, ImageDraw
import torch



@contextmanager
def preserve_random_state(device):
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def labeled_grid(rows):
    h, w = rows[0][1].shape[1:3]
    label_height = 22
    columns = max(5, max(len(images) for _, images in rows))
    canvas = Image.new(
        "RGB", (columns * w, len(rows) * (h + label_height)), (24, 24, 24)
    )
    draw = ImageDraw.Draw(canvas)
    for row, (label, images) in enumerate(rows):
        y = row * (h + label_height)
        draw.text((4, y + 4), label, fill="white")
        pixels = (
            (images.detach().float().cpu().clamp(0, 1) * 255).round().byte().numpy()
        )
        for column, pixels_view in enumerate(pixels):
            canvas.paste(Image.fromarray(pixels_view), (column * w, y + label_height))
    return canvas


