"""Synchronize saved native predictions with their GT or source-query video."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess

VIDEO_LAYOUT_VERSION = "native-paired-video-v1"


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def video_info(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    info = dict(
        width=int(stream["width"]),
        height=int(stream["height"]),
        frames=int(stream["nb_read_frames"]),
        fps=str(Fraction(stream["avg_frame_rate"])),
    )
    if (
        min(info["width"], info["height"], info["frames"]) < 1
        or Fraction(info["fps"]) <= 0
    ):
        raise ValueError(f"Invalid preview video: {path}")
    return info


def pair_preview_video(directory: Path, index: int, mode: str, info: dict) -> Path:
    directory = Path(directory)
    labels = {
        "self": ("reference", "Ground truth", "Self prediction"),
        "transfer": ("donor", "Source query", "Transfer prediction"),
    }
    if mode not in labels:
        raise ValueError(f"Unknown preview video mode: {mode}")
    suffix, left_label, right_label = labels[mode]
    reference = directory / f"{index:02d}_{suffix}.mp4"
    prediction = directory / f"{index:02d}_{mode}.mp4"
    output = directory / f"{index:02d}_{mode}_paired.mp4"
    marker = output.with_suffix(".json")
    contract = dict(
        version=VIDEO_LAYOUT_VERSION,
        mode=mode,
        reference=reference.name,
        prediction=prediction.name,
        reference_sha256=file_digest(reference),
        prediction_sha256=file_digest(prediction),
        fixed_prefix_rgb=int(info["fixed_prefix_rgb"]),
        left_label=left_label,
        right_label=right_label,
    )
    if output.is_file() and marker.is_file():
        saved = json.loads(marker.read_text())
        if saved.get("contract") == contract and saved.get(
            "output_sha256"
        ) == file_digest(output):
            return output
    reference_info, prediction_info = video_info(reference), video_info(prediction)
    if reference_info != prediction_info:
        raise ValueError(
            f"Preview videos must match frames, FPS and size: {reference_info} != {prediction_info}"
        )
    prefix = contract["fixed_prefix_rgb"]
    if not 0 <= prefix < prediction_info["frames"]:
        raise ValueError("Preview context must leave generated frames")
    # Preserve every original frame. Labels occupy new margins, not image pixels.
    text_style = "font=sans:fontsize=16:fontcolor=white"
    filters = (
        f"[0:v]setpts=PTS-STARTPTS,pad=iw:ih+64:0:32:color=0x16181d,"
        f"drawtext={text_style}:text='{left_label}':x=8:y=8[left];"
        f"[1:v]setpts=PTS-STARTPTS,pad=iw:ih+64:0:32:color=0x16181d,"
        f"drawtext={text_style}:text='{right_label}':x=8:y=8,"
        f"drawtext={text_style}:text='Observed context':x=8:y=h-24:enable='lt(n,{prefix})',"
        f"drawtext={text_style}:text='Generated':x=8:y=h-24:enable='gte(n,{prefix})'[right];"
        f"[left][right]hstack=inputs=2,drawtext={text_style}:"
        f"text='Frame %{{n}} / {prediction_info['frames']-1}':x=8:y=h-24[out]"
    )
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-threads",
                "1",
                "-i",
                str(reference),
                "-threads",
                "1",
                "-i",
                str(prediction),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                filters,
                "-map",
                "[out]",
                "-an",
                "-frames:v",
                str(prediction_info["frames"]),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rendered = video_info(temporary)
        expected = {
            **prediction_info,
            "width": 2 * prediction_info["width"],
            "height": prediction_info["height"] + 64,
        }
        if rendered != expected:
            raise ValueError(
                f"Comparison video changed frame alignment: {rendered} != {expected}"
            )
        temporary.replace(output)
        saved = dict(
            contract=contract, video=rendered, output_sha256=file_digest(output)
        )
        temporary_marker = marker.with_suffix(".tmp")
        temporary_marker.write_text(json.dumps(saved, indent=2) + "\n")
        temporary_marker.replace(marker)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def ensure_comparison_videos(directory: Path, *, stage: str, step: int, count: int):
    """Build an entire collection before publishing any of its media."""
    directory = Path(directory)
    examples = [
        json.loads((directory / f"{i:02d}.json").read_text()) for i in range(count)
    ]
    if any(
        info["stage"] != stage
        or info["step"] != step
        or info.get("conditioning") != "prefix"
        for info in examples
    ):
        raise ValueError("Mixed preview contracts in comparison collection")
    modes = ("self", "transfer")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(pair_preview_video, directory, i, mode, info)
            for i, info in enumerate(examples)
            for mode in modes
        ]
        return [future.result() for future in futures]
