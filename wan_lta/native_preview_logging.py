"""Publish native previews as directly browsable W&B media."""

import json
from pathlib import Path

from .native_preview_video import ensure_comparison_videos


def log_native_preview(run, directory: Path, *, stage: str, step: int, count: int):
    """Keep every sample visible without requiring a W&B Table viewer."""
    import wandb

    if stage not in ("sft", "ar", "cd", "dmd"):
        raise ValueError(f"Unsupported preview stage: {stage}")
    examples = []
    for index in range(count):
        info = json.loads((directory / f"{index:02d}.json").read_text())
        if info["stage"] != stage or info["step"] != step:
            raise ValueError(f"Preview metadata does not match {stage} step {step}")
        examples.append(info)
    if any(row.get("conditioning") != "prefix" for row in examples):
        raise ValueError("Previews must use clean-prefix conditioning")
    collections = [("Self", "self", "self"), ("Transfer", "transfer", "transfer")]
    for index, info in enumerate(examples):
        for _, video_suffix, image_suffix in collections:
            for suffix in (f"{video_suffix}.mp4", f"{image_suffix}.jpg"):
                path = directory / f"{index:02d}_{suffix}"
                if not path.is_file():
                    raise FileNotFoundError(path)

    ensure_comparison_videos(directory, stage=stage, step=step, count=count)
    payload = {"preview/checkpoint_step": step}
    for label, video_suffix, image_suffix in collections:
        videos, comparisons = [], []
        for index, info in enumerate(examples):
            recipient = info["recipient"]
            caption = (
                f"{stage.upper()} {label} | step {step} | sample {index:02d} | "
                f"{recipient['dataset']}: {recipient['scene']}"
            )
            if label == "Transfer":
                donor = info["donor"]
                caption += f" | donor {donor['dataset']}: {donor['scene']}"
            reference_label = "source query" if label == "Transfer" else "ground truth"
            caption += f" | left: {reference_label}; right: prediction"
            caption += f" | clean prefix: {info['fixed_prefix_rgb']} RGB frames"
            if label == "Self" and info.get("self_metrics"):
                scores = info["self_metrics"]
                caption += (
                    f" | targets: {scores['target_rgb_frames']} RGB"
                    f" | PSNR {scores['psnr']:.2f} dB | LPIPS {scores['lpips']:.4f}"
                )
            videos.append(
                wandb.Video(
                    str(directory / f"{index:02d}_{video_suffix}_paired.mp4"),
                    caption=caption,
                )
            )
            comparisons.append(
                wandb.Image(
                    str(directory / f"{index:02d}_{image_suffix}.jpg"),
                    caption=caption,
                )
            )
        payload[f"{label}/videos"] = videos
        payload[f"{label}/comparison"] = comparisons

    scored = [info for info in examples if info.get("self_metrics")]
    if scored:
        if len(scored) != count:
            raise ValueError("Self metrics are incomplete; refusing a partial average")
        groups = {"Self": scored}
        for info in scored:
            groups.setdefault(f"Self/{info['recipient']['dataset']}", []).append(info)
        for label, rows in groups.items():
            for metric in ("psnr", "lpips"):
                payload[f"{label}/{metric}"] = sum(
                    row["self_metrics"][metric] for row in rows
                ) / len(rows)
            payload[f"{label}/metric_samples"] = len(rows)

    # A preview re-rendered on resume must not rewind W&B history.
    # Captions and checkpoint_step still identify the weights used to render it.
    run.log(payload, step=max(step, run.step))
    run.summary.update(
        {
            "preview/media_checkpoint_step": step,
            "preview/current_collection": ", ".join(
                f"{label}/videos" for label, _, _ in collections
            ),
            "preview/media_count_per_collection": count,
            **{
                key: value
                for key, value in payload.items()
                if isinstance(value, (float, int))
            },
        }
    )
