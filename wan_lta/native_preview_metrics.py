"""RGB metrics for generated Self targets; never score supplied context."""

import torch

from src.eval.image_metrics import image_lpips, image_psnr


@torch.no_grad()
def self_target_metrics(
    prediction, reference, prefix_rgb, lpips_model, *, batch_size=8
):
    if prediction.shape != reference.shape or not 0 <= prefix_rgb < prediction.shape[0]:
        raise ValueError(
            "Self metrics need aligned RGB videos and at least one target frame"
        )
    prediction = prediction[prefix_rgb:].float().clamp(0, 1)
    reference = reference[prefix_rgb:].to(prediction.device).float().clamp(0, 1)
    with torch.autocast(prediction.device.type, enabled=False):
        psnr = image_psnr(prediction, reference).cpu()
        perceptual = torch.cat(
            [
                image_lpips(
                    lpips_model,
                    prediction[start : start + batch_size],
                    reference[start : start + batch_size],
                ).cpu()
                for start in range(0, len(prediction), batch_size)
            ]
        )
    if not torch.isfinite(psnr).all() or not torch.isfinite(perceptual).all():
        raise FloatingPointError("Nonfinite Self image metrics")
    return dict(
        psnr=float(psnr.mean()),
        lpips=float(perceptual.mean()),
        target_rgb_frames=len(prediction),
        prefix_rgb_frames=prefix_rgb,
        image_size=list(prediction.shape[1:3]),
        lpips_backbone="alex",
        reduction="mean per frame, then mean per sample",
        per_frame=dict(psnr=psnr.tolist(), lpips=perceptual.tolist()),
    )
