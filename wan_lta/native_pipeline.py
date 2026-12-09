"""Ordered native SFT/AR/CD/DMD stages; each stage starts from the previous stage's weights."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import socket
import argparse
import time

from .native_completion import validate_completed_stage
from .native_resume_seed import seed_resume_checkpoint


def main():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the two or four GPUs to train on")
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    world = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if world not in (2, 4):
        raise ValueError("Native training requires two or four GPUs")
    # Exact names only: trainer options such as --seed pass through parse_known_args.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("sft", "ar", "cd", "dmd"),
        default=["sft", "ar", "cd", "dmd"],
    )
    for stage in ("sft", "ar", "cd", "dmd"):
        parser.add_argument(f"--{stage}-steps", type=int)
        parser.add_argument(f"--{stage}-preview-every", type=int)
    for stage in ("sft", "ar"):
        parser.add_argument(f"--{stage}-init-sft-export")
        parser.add_argument(f"--{stage}-context13-mode", choices=("full",))
    parser.add_argument("--ar-first-block-context", action="store_true")
    parser.add_argument("--ar-self-preview-metrics", action="store_true")
    parser.add_argument("--seed-ar-checkpoint", type=Path, help="Finished AR ckpts/checkpoint_<step> to continue")
    parser.add_argument("--seed-ar-step", type=int, default=4000)
    parser.add_argument("--link-sft", type=Path, help="Existing SFT export to expose as RUN_ROOT/sft")
    options, forwarded = parser.parse_known_args(sys.argv[2:])
    for stage in ("sft", "ar"):
        if stage not in options.stages and (
            getattr(options, f"{stage}_init_sft_export")
            or getattr(options, f"{stage}_context13_mode")
        ):
            raise ValueError(f"{stage.upper()} initialization options require --stages {stage}")
    if options.link_sft is not None:
        link = root / "sft"
        if not link.exists():
            link.symlink_to(options.link_sft.resolve(), target_is_directory=True)
        elif link.resolve() != options.link_sft.resolve():
            raise ValueError("RUN_ROOT/sft points at another export")
    for stage in options.stages:
        directory = root / stage
        directory.mkdir(parents=True, exist_ok=True)
        steps = (
            getattr(options, f"{stage}_steps")
            or dict(sft=5000, ar=4000, cd=2000, dmd=200)[stage]
        )
        if (directory / "COMPLETE.json").exists():
            validate_completed_stage(directory, stage=stage, steps=steps, world=world)
            continue
        if stage == "ar" and options.seed_ar_checkpoint is not None:
            seed_resume_checkpoint(
                options.seed_ar_checkpoint, root=root, step=options.seed_ar_step, budget=steps
            )
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            f"--nproc-per-node={world}",
            "-m",
            "wan_lta.native_train",
            "--stage",
            stage,
            "--output",
            str(directory),
            "--run-root",
            str(root),
            *forwarded,
        ]
        # Append stage overrides after common options so argparse selects them.
        if stage in ("sft", "ar"):
            for flag in ("init-sft-export", "context13-mode"):
                value = getattr(options, f"{stage}_{flag.replace('-', '_')}")
                if value is not None:
                    command.extend([f"--{stage}-{flag}", value])
        for flag in ("steps", "preview-every"):
            value = getattr(options, f"{stage}_{flag.replace('-', '_')}")
            if value is not None:
                if value < 1:
                    raise ValueError(f"Stage {flag} must be positive")
                command.extend([f"--{flag}", str(value)])
        if stage in ("ar", "cd", "dmd"):
            if options.ar_first_block_context:
                command.append("--ar-first-block-context")
            if options.ar_self_preview_metrics:
                command.append("--self-preview-metrics")
        if (directory / "ckpts/latest.txt").exists():
            command.append("--resume")
        env = dict(os.environ)
        # The paper runs used four CPU threads per rank (torchrun's default is one).
        env.setdefault("OMP_NUM_THREADS", "4")
        # Runtime settings change only speed and memory use (README "Wan training").
        runtime_path = root / "performance" / "runtime.json"
        runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        settings = runtime.get("stages", {}).get(stage, {})
        env.update(
            NATIVE_COMPILE=settings.get("compile", "kernels"),
            NATIVE_CHECKPOINT_STRIDE=str(settings.get("checkpoint_stride", 1)),
            NATIVE_REUSE_EMPTY_TEACHER="1" if settings.get("reuse_empty_teacher", False) else "0",
            NATIVE_ACTIVATION_OFFLOAD="0" if settings.get("activation_offload", True) is False else "auto",
            NATIVE_ACTION_TRANSPORT=settings.get("action_transport", "original"),
            NATIVE_FSDP_MODE=settings.get("fsdp_mode", "full_shard"),
            NATIVE_GEOMETRY_BATCH_SIZE=str(settings.get("geometry_batch_size", 4)),
            NATIVE_VAE_BATCH_SIZE=str(settings.get("vae_batch_size", 1)),
            NATIVE_VAE_CUDA_GRAPHS="1" if settings.get("vae_cuda_graphs", False) else "0",
            NATIVE_VAE_MEMORY_FORMAT=settings.get("vae_memory_format", "contiguous"),
        )
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
        env["WANDB_RUN_ID"] = hashlib.sha256(f"{root}/{stage}".encode()).hexdigest()[
            :12
        ]
        env["WANDB_RESUME"] = "allow"
        with open(directory / "train.log", "a", buffering=1) as log:
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        validation = None
        validation_error = None
        if (directory / "COMPLETE.json").exists():
            try:
                validation = validate_completed_stage(
                    directory, stage=stage, steps=steps, world=world
                )
            except Exception as error:
                validation_error = f"{type(error).__name__}: {error}"
        if result.returncode and validation is not None:
            # Preserve the abnormal exit instead of silently calling it clean.
            # The durable results, including final previews, determine handoff.
            (directory / "COMPLETED_WITH_EXIT_ERROR.json").write_text(
                json.dumps(
                    dict(
                        returncode=result.returncode,
                        timestamp=time.time(),
                        log=str(directory / "train.log"),
                        validation=validation,
                    ),
                    indent=2,
                )
            )
        elif result.returncode or validation_error:
            (root / "FAILED.json").write_text(
                json.dumps(
                    dict(
                        stage=stage,
                        returncode=result.returncode or 1,
                        log=str(directory / "train.log"),
                        validation_error=validation_error,
                    ),
                    indent=2,
                )
            )
            raise SystemExit(result.returncode or 1)
        if not (directory / "COMPLETE.json").exists():
            return
    (root / "COMPLETE").touch()


if __name__ == "__main__":
    main()
