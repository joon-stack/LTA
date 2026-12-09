"""Seed an AR continuation (README Wan step 3) from a finished AR optimizer checkpoint."""

import io
import json
import os
from pathlib import Path
import shutil


def seed_resume_checkpoint(source, *, root, step, budget):
    """Hard-link source (ckpts/checkpoint_<step>, with optimizer and RNG state) as root/ar's latest checkpoint."""
    latest = Path(root) / "ar" / "ckpts/latest.txt"
    if latest.exists():
        if not (latest.parent / latest.read_text().strip() / ".metadata").is_file():
            raise ValueError("Existing resume checkpoint is incomplete")
        return
    import torch
    from torch.distributed.checkpoint import FileSystemReader

    source = Path(source)
    metadata = FileSystemReader(source).read_metadata()
    keys = metadata.state_dict_metadata
    if not any("opt/main" in key and "exp_avg" in key for key in keys) or not any("rng" in key for key in keys):
        raise ValueError("Continuation requires optimizer moments and RNG")
    shards, saved_step = set(), None
    for key, entry in metadata.storage_data.items():
        path = source / entry.relative_path
        if path.parent != source or path.stat().st_size < entry.offset + entry.length:
            raise ValueError("Missing or truncated resume checkpoint shard")
        shards.add(entry.relative_path)
        if key.fqn == "app.step":
            with path.open("rb") as stream:
                stream.seek(entry.offset)
                saved_step = int(torch.load(io.BytesIO(stream.read(entry.length)), weights_only=True).item())
    if saved_step != step or not 0 < step < budget:
        raise ValueError("The checkpoint step must equal --seed-ar-step and lie below the AR step budget")
    marker = source.parents[1] / "COMPLETE.json"
    world = json.loads(marker.read_text()).get("world_size", 4) if marker.exists() else 4
    if world not in (2, 4) or not all(
        any(name.startswith(f"__{rank}_") for name in shards) for rank in range(world)
    ):
        raise ValueError("Resume checkpoint must cover every source rank")
    latest.parent.mkdir(parents=True, exist_ok=True)
    destination = latest.parent / f"checkpoint_{step}"
    if not destination.exists():
        temporary = latest.parent / f".seed_{os.getpid()}"
        shutil.copytree(source, temporary, copy_function=os.link)
        temporary.rename(destination)
    temporary = latest.with_suffix(".tmp")
    temporary.write_text(destination.name + "\n")
    temporary.replace(latest)
