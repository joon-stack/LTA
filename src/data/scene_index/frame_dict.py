import json
import os
import re
from pathlib import Path

_FRAME_RE = re.compile(r"(?:frame_)?0*(\d+)\.(?:png|jpg|jpeg)$", re.IGNORECASE)


def load_frame_dict(path: str | os.PathLike) -> dict[str, list[str]]:
    with open(path, "r") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise ValueError(f"expected frame_dict JSON object: {path}")
    out: dict[str, list[str]] = {}
    for scene_id, frame_paths in data.items():
        if not isinstance(frame_paths, list):
            raise ValueError(f"frame_dict scene {scene_id!r} is not a list")
        out[str(scene_id)] = [str(frame_path) for frame_path in frame_paths]
    return out


def frame_sort_key(name: str) -> tuple[int, int | str, str]:
    match = _FRAME_RE.search(name)
    if match is not None:
        return (0, int(match.group(1)), name)
    stem = os.path.splitext(os.path.basename(name))[0]
    if stem.isdigit():
        return (0, int(stem), name)
    return (1, stem, name)


def unique_sorted_frame_names(paths: list[str]) -> list[str]:
    return sorted({Path(path).name for path in paths}, key=frame_sort_key)


def path_parts(path: str) -> tuple[str, ...]:
    return Path(path.replace("\\", "/")).parts


def find_last(parts: tuple[str, ...], candidates: set[str]) -> int:
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] in candidates:
            return idx
    raise ValueError(f"path does not contain any of {sorted(candidates)}: {'/'.join(parts)}")
