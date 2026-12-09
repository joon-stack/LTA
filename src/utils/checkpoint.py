import os
import tempfile
from pathlib import Path

import torch


def save_checkpoint(
    state: dict,
    checkpoint_dir: str | Path,
    step: int,
    permanent: bool = True,
) -> Path:
    """Atomically save a checkpoint and update ``latest.pt``.

    Args:
        permanent: If True, save as ``step_XXXXXX.pt`` and point
            ``latest.pt`` symlink to it.  If False, save directly
            to ``latest.pt`` (overwrites previous; no numbered file).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if permanent:
        target = checkpoint_dir / f"step_{step:06d}.pt"
    else:
        target = checkpoint_dir / "latest.pt"

    # Atomic write: save to a temp file in the same directory, then replace.
    fd, tmp_path = tempfile.mkstemp(dir=checkpoint_dir, suffix=".tmp")
    try:
        os.close(fd)
        torch.save(state, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    # For permanent checkpoints, update latest.pt symlink.
    if permanent:
        link = checkpoint_dir / "latest.pt"
        tmp_link = checkpoint_dir / "latest.pt.tmp"
        try:
            tmp_link.unlink(missing_ok=True)
            tmp_link.symlink_to(target.name)
            tmp_link.rename(link)
        except OSError:
            pass

    return target


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    """Return the path to the latest checkpoint, or ``None``."""
    ckpt_dir = Path(output_dir) / "checkpoint"
    if not ckpt_dir.exists():
        return None

    # Prefer the symlink.
    link = ckpt_dir / "latest.pt"
    if link.exists():
        return link.resolve()

    # Fallback: sorted glob.
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


def load_checkpoint(path: str | Path) -> dict:
    """Load a checkpoint from *path*."""
    return torch.load(path, map_location="cpu", weights_only=True)
