import os
from pathlib import Path


def init_wandb(output_dir: os.PathLike, project: str, exp_name: str) -> None:
    """Start a W&B run that writes its files to ``output_dir/wandb``.

    The run id is stored in ``output_dir/wandb_id.txt``, so a restarted job
    continues the same W&B run.
    """
    import wandb

    if os.environ.get("WANDB_MODE") != "offline" and "WANDB_API_KEY" not in os.environ:
        raise RuntimeError("Set WANDB_API_KEY, or set WANDB_MODE=offline to keep the logs local.")

    output_dir = Path(output_dir)
    id_file = output_dir / "wandb_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else None
    run = wandb.init(
        project=project,
        name=exp_name,
        dir=str(output_dir / "wandb"),
        id=run_id,
        resume="allow",
    )
    if run_id is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        id_file.write_text(run.id)
