"""Validate durable stage outputs before advancing after worker shutdown failure."""

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_completed_stage(directory: Path, *, stage: str, steps: int, world: int):
    """Check the export and checkpoint extents on CPU only.

    COMPLETE is written after the final checkpoint and preview, before trainer
    shutdown. A nonzero exit alone therefore does not establish lost work.
    """
    complete = read(directory / "COMPLETE.json")
    world = int(complete.get("world_size", world))
    if world not in (2, 4):
        raise ValueError("Unsupported checkpoint world size")
    config = read(directory / "config.json")
    for record in (complete, config):
        if record["mode"] != "minwm_native_action" or record["stage"] != stage:
            raise ValueError("Completed stage identity mismatch")
    if complete["step"] != steps or config["config"]["training"]["max_steps"] != steps:
        raise ValueError("Completed stage budget mismatch")
    for field in ("global_batch", "clip_manifest_sha256"):
        if complete[field] != config[field]:
            raise ValueError(f"Completed stage {field} mismatch")
    if complete["model"] != ("ema" if stage == "cd" else "live"):
        raise ValueError("Completed stage exported the wrong model")
    if sha256(directory / "model.pt") != complete["model_sha256"]:
        raise ValueError("Completed model checksum mismatch")

    checkpoint_name = f"checkpoint_{steps}"
    if (directory / "ckpts/latest.txt").read_text().strip() != checkpoint_name:
        raise ValueError("Final optimizer checkpoint is not latest")
    checkpoint = directory / "ckpts" / checkpoint_name
    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(checkpoint).read_metadata()
    if not metadata.storage_data:
        raise ValueError("Empty optimizer checkpoint metadata")
    shards = set()
    for entry in metadata.storage_data.values():
        path = checkpoint / entry.relative_path
        if (
            path.parent != checkpoint
            or path.stat().st_size < entry.offset + entry.length
        ):
            raise ValueError("Missing or truncated optimizer checkpoint shard")
        shards.add(entry.relative_path)
    for rank in range(world):
        if not any(name.startswith(f"__{rank}_") for name in shards):
            raise ValueError(f"Optimizer checkpoint lacks rank {rank}")

    return dict(
        stage=stage,
        step=steps,
        model_sha256=complete["model_sha256"],
        checkpoint=checkpoint_name,
        checkpoint_shards=len(shards),
    )
