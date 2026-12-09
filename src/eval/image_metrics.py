from __future__ import annotations

import torch
from torch import Tensor


def unit_float(images: Tensor) -> Tensor:
    images = images.float()
    if images.numel() and images.detach().max() > 1.0:
        images = images / 255.0
    return images.clamp(0, 1)


def _validate_pair(prediction: Tensor, target: Tensor) -> None:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must match [B,H,W,C]")


def image_psnr(prediction: Tensor, target: Tensor) -> Tensor:
    _validate_pair(prediction, target)
    mse = (unit_float(prediction) - unit_float(target)).flatten(1).square().mean(1)
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def image_lpips(module, prediction: Tensor, target: Tensor) -> Tensor:
    _validate_pair(prediction, target)
    first = unit_float(prediction).permute(0, 3, 1, 2).mul(2).sub(1)
    second = unit_float(target).permute(0, 3, 1, 2).mul(2).sub(1)
    with torch.no_grad():
        return module(first, second, normalize=False).flatten().float()
