"""Native SFT/AR/CD/DMD training of one stage; native_pipeline runs the stages in order."""

import argparse
import json
import os
from pathlib import Path
import shutil

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .native_actions import ACTION_LABEL_MODES, parse_action_stride, validate_action_stride_rgb
from .native_data import (
    NativeClipDataset,
    NativeVideoEncoder,
    SampleStream,
    sha256_file,
    single_sample,
    save_atomic,
    reset_reader_workers,
)
from .native_preview import (
    fixed_preview_examples,
    render_native_previews,
    rank_world,
    barrier,
    preview_complete,
    preview_version,
)
from .native_conditioning import ar_prefix_latents, context13_policy, validate_context_options
from .native_performance import configure_fsdp_runtime
from .native_preview_logging import log_native_preview
from .native_sampling import NATIVE_IMAGE_SIZE, video_image_size
from .upstream import enable_minwm, REVISION

UPSTREAM = enable_minwm()
from minwm.config.loader import load  # noqa: E402
from minwm.engine.trainer import BaseTrainer  # noqa: E402

BUDGETS = dict(sft=5000, ar=4000, cd=2000, dmd=200)
STAGES = dict(
    sft="stage0_bi_sft", ar="stage1_ar_tf", cd="stage2_ar_cd", dmd="stage3_ar_dmd"
)
RECIPE_CLASSES = dict(
    sft="NativeSFTRecipe",
    ar="NativeARRecipe",
    cd="NativeCDRecipe",
    dmd="NativeDMDRecipe",
)
MODE = "minwm_native_action"
# Every preview collection renders 16 fixed Self/Transfer examples.
PREVIEW_COUNT = 16


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=BUDGETS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--source-checkpoint", default="step_200000.pt")
    p.add_argument(
        "--action-label-mode", choices=ACTION_LABEL_MODES, required=True
    )
    p.add_argument(
        "--action-stride-rgb",
        type=parse_action_stride,
        default=8,
        help="Anchor spacing in RGB frames (multiple of 4)",
    )
    p.add_argument("--wan-base", type=Path, required=True)
    p.add_argument("--empty-prompt", type=Path, required=True)
    p.add_argument("--vae", type=Path)
    p.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[256, 256],
        metavar=("HEIGHT", "WIDTH"),
    )
    p.add_argument("--single-image-65", action="store_true", help="One observed latent + 16 generated latents; first 65 RGB of the native clip")
    p.add_argument("--steps", type=int)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--preview-every", type=int)
    p.add_argument("--preview-steps", type=int, default=50)
    p.add_argument(
        "--temporal-rope",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve pretrained Wan temporal RoPE in every model, teacher and preview",
    )
    p.add_argument("--context-min-latents", type=int, default=4)
    p.add_argument("--context-max-latents", type=int, default=4)
    p.add_argument(
        "--self-preview-metrics",
        action="store_true",
        help="Report target-only RGB PSNR and AlexNet LPIPS for Self generation",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--ar-first-block-context",
        action="store_true",
        help="AR/CD/DMD: supply the first four latents (13 RGB) as observations; supervise only future latents",
    )
    p.add_argument(
        "--ar-init-sft-export",
        type=Path,
        help="Start AR from an exported SFT model (model.pt with COMPLETE.json and config.json)",
    )
    p.add_argument("--sft-init-sft-export", type=Path,
                   help="Adapt exported SO SFT weights to context13 with a fresh SFT optimizer")
    p.add_argument("--sft-context13-mode", choices=("full",))
    p.add_argument(
        "--stop-after",
        type=int,
        help="Save and stop after this many total updates; keep the stage budget",
    )
    p.add_argument("--ar-context13-mode", choices=("full",),
                   help="Explicit SO SFT to native 13-RGB AR adaptation")
    return p


def validate_ar_init_export(args):
    """Validate an explicit SFT snapshot without pretending its stage completed."""
    directory = getattr(args, "ar_init_sft_export", None)
    if directory is None:
        return None
    if args.stage != "ar":
        raise ValueError("--ar-init-sft-export is only supported for AR")
    return _validate_sft_export(args, directory)


def validate_sft_init_export(args):
    directory = getattr(args, "sft_init_sft_export", None)
    if directory is None:
        return None
    if args.stage != "sft" or context13_policy(args) is None:
        raise ValueError("--sft-init-sft-export requires context13 SFT adaptation")
    return _validate_sft_export(args, directory)


def _validate_sft_export(args, directory):
    """Shared architecture, conditioning and checksum checks for SFT parents."""
    directory = directory.resolve()
    manifest = json.loads((directory / "COMPLETE.json").read_text())
    saved = json.loads((directory / "config.json").read_text())
    if (
        manifest["stage"] != "sft"
        or manifest["step"] < 1
        or saved["mode"] != MODE
        or saved["stage"] != "sft"
    ):
        raise ValueError("AR initialization requires an exported native SFT checkpoint")
    source_config = saved["config"]
    source_type = source_config["model"].get("type", "").split(":")[-1]
    if source_type not in ("NativeActionModel", "SingleImageSOModel"):
        raise ValueError("AR initialization requires an LTA SFT checkpoint")
    source_data = source_config["data"]["dataset"]
    source_action = dict(
        action_label_mode=source_data.get("action_label_mode"),
        action_stride_rgb=source_data.get("action_stride_rgb", 4),
    )
    target_action = dict(
        action_label_mode=args.action_label_mode,
        action_stride_rgb=args.action_stride_rgb,
    )
    action_changed = source_action != target_action
    adaptation = context13_policy(args)
    # Context13 SFT may explicitly restart the existing stride chain at RGB12.
    # Its AR child must still use exactly the adapted SFT action contract.
    sft_reanchor = (
        adaptation is not None
        and args.stage == "sft"
        and (source_action["action_label_mode"], target_action["action_label_mode"])
        in (("local_chain", "local_chain_ref12"),)
        and source_action["action_stride_rgb"] == target_action["action_stride_rgb"]
    )
    source_prefix = source_data.get("prefix_conditioning")
    if adaptation:
        one_image = (
            source_type == "SingleImageSOModel"
            and source_data.get("single_image_65", False)
            and source_prefix == dict(min_latents=1, max_latents=1, reverse_probability=0.0)
        )
        full_context = (
            source_type == "NativeActionModel"
            and not source_data.get("single_image_65", False)
            and source_prefix == dict(min_latents=4, max_latents=4, reverse_probability=0.0)
            and source_config["model"].get("framewise_timestep", False)
        )
        if not (one_image or full_context) or source_config["model"].get("causal", False):
            raise ValueError("Context13 adaptation requires an exported one-image SFT or native context13 SFT")
    if (
        source_config["model"].get("temporal_rope", False) != args.temporal_rope
        or (action_changed and not sft_reanchor)
        or list(source_data.get("image_size", NATIVE_IMAGE_SIZE))
        != list(args.image_size)
        or (not adaptation and source_prefix != context_options(args))
    ):
        raise ValueError(
            "AR initialization must preserve SFT Action, RoPE, resolution and conditioning policy"
        )
    weights = directory / "model.pt"
    if sha256_file(weights) != manifest["model_sha256"]:
        raise ValueError("Exported SFT model checksum changed")
    result = dict(export=str(directory), **manifest)
    if adaptation:
        result["context_adaptation"] = dict(
            source=source_prefix, target=context_options(args),
            policy=adaptation, optimizer=f"fresh {args.stage.upper()} optimizer",
        )
    if action_changed:
        result["action_label_adaptation"] = dict(
            source=source_action, target=target_action, optimizer=f"fresh {args.stage.upper()} optimizer"
        )
    return result


def context_options(args):
    validate_context_options(args.context_min_latents, args.context_max_latents)
    return dict(
        min_latents=args.context_min_latents,
        max_latents=args.context_max_latents,
        reverse_probability=0.0,
    )


def resolved_config(args):
    adaptation = context13_policy(args)
    # Rotation stages keep minWM's fixed K/V cache; SFT has no cache.
    rebase_mode = "fixed_kv" if args.stage != "sft" else None
    observed_first_block = args.ar_first_block_context
    if observed_first_block and args.stage == "sft":
        raise ValueError(
            "--ar-first-block-context applies after SFT, to AR/CD/DMD only"
        )
    conditioning = context_options(args)
    if args.single_image_65:
        if args.stage != "sft":
            raise ValueError("--single-image-65 is an SFT-only option")
        if conditioning["min_latents"] != 1 or conditioning["max_latents"] != 1 or observed_first_block:
            raise ValueError("single-image-65 requires prefix1, without observed-block4")
    image_size = video_image_size(args.image_size)
    cfg = load(
        str(UPSTREAM / "configs/wan21/action2v/train" / f"{STAGES[args.stage]}.py")
    )
    for node in [cfg["model"], *cfg.get("auxiliary_models", {}).values()]:
        node["causal"] = node["type"] == "CausalWan21Model"
        node["type"] = "wan_lta.native_model:NativeActionModel"
        node["_from_pretrained"] = str(args.wan_base)
        node["torch_dtype"] = "float32"
        if args.temporal_rope:
            node["temporal_rope"] = True
    recipe = cfg["recipe"]
    recipe["type"] = f"wan_lta.native_recipes:{RECIPE_CLASSES[args.stage]}"
    recipe["accumulation"] = args.accumulation
    for key in ("adapter", "score_adapter"):
        if key in recipe:
            adapter = recipe[key]
            adapter.pop("text_encoder", None)
            adapter.pop("negative_prompt", None)
            adapter["type"] = "wan_lta.native_model:NativeActionAdapter"
            adapter["empty_prompt"] = str(args.empty_prompt)
            if rebase_mode == "fixed_kv":
                adapter["rebase_mode"] = rebase_mode
    if observed_first_block:
        # The clean teacher-forcing branch remains causal and unchanged. Pin the
        # matching noisy prefix as well, and supervise only future blocks.
        recipe["adapter"]["ar_first_block_context"] = True
        if args.stage in ("ar", "cd"):
            recipe.setdefault("batch_preprocessors", []).append(
                dict(type="FirstFrameConditioning", num_prefix_frames=4)
            )
        else:
            recipe["initial_context_latents"] = 4
    if args.stage == "sft":
        cfg["model"]["framewise_timestep"] = True
        recipe["adapter"]["framewise_timestep"] = True
        recipe["batch_preprocessors"].append(
            dict(
                type="wan_lta.native_conditioning:RandomPrefixConditioning",
                min_latents=conditioning["min_latents"],
                max_latents=conditioning["max_latents"],
                seed=args.seed,
            )
        )
    if args.stage == "dmd":
        # Both score networks inherit the clean-context SFT checkpoint. Keep
        # their per-frame noise embeddings and supply the same real prefix to
        # the student rollout and the score networks. AR blocks stay native.
        for name in ("real_score", "fake_score"):
            cfg["auxiliary_models"][name]["framewise_timestep"] = True
        recipe["score_adapter"]["framewise_timestep"] = True
        recipe["initial_context_latents"] = ar_prefix_latents(
            conditioning, recipe["num_frame_per_block"]
        )
    cfg["training"].update(
        max_steps=args.steps or BUDGETS[args.stage],
        output_dir=str(args.output),
        seed=args.seed,
        sp_size=1,
        tp_size=1,
        log_interval=1,
        ckpt_interval=1000,
        activation_checkpointing=True,
        activation_offload=args.stage == "dmd",
    )
    if args.stage == "dmd":
        cfg["training"]["ckpt_interval"] = 50
    cfg["data"] = dict(batch_size=1, num_workers=args.num_workers, dataset={})
    if adaptation:
        cfg["data"]["dataset"][f"{args.stage}_context13"] = adaptation
    stride = validate_action_stride_rgb(
        getattr(args, "action_stride_rgb", 4), args.action_label_mode
    )
    cfg["data"]["dataset"]["action_label_mode"] = args.action_label_mode
    if stride != 4:
        cfg["data"]["dataset"]["action_stride_rgb"] = stride
    if image_size != NATIVE_IMAGE_SIZE:
        cfg["data"]["dataset"]["image_size"] = list(image_size)
    cfg["data"]["dataset"]["prefix_conditioning"] = conditioning
    if args.single_image_65:
        from .native_single_image import configure
        configure(cfg, args.stage)
        cfg["data"]["dataset"]["single_image_65"] = True
    cfg["checkpoint"] = dict(resume=args.resume)
    sft_export = getattr(args, "sft_init_sft_export", None)
    if sft_export is not None:
        if args.stage != "sft" or adaptation is None:
            raise ValueError("--sft-init-sft-export requires context13 SFT adaptation")
        cfg["checkpoint"]["pretrained"] = str(sft_export.resolve() / "model.pt")
    parents = dict(ar="sft", cd="ar", dmd="cd")
    if args.stage in parents:
        parent = args.run_root / parents[args.stage]
        cfg["checkpoint"]["pretrained"] = str(parent / "model.pt")
        if getattr(args, "ar_init_sft_export", None) is not None:
            if args.stage != "ar":
                raise ValueError("--ar-init-sft-export is only supported for AR")
            cfg["checkpoint"]["pretrained"] = str(
                args.ar_init_sft_export.resolve() / "model.pt"
            )
        if args.stage == "dmd":
            cfg["checkpoint"]["auxiliary_pretrained"] = dict(
                real_score=str(args.run_root / "sft/model.pt"),
                fake_score=str(args.run_root / "sft/model.pt"),
                generator_ema=str(parent / "model.pt"),
            )
    cfg["monitor"] = dict(
        backends=["wandb"],
        wandb_project=os.environ.get("WANDB_PROJECT", "lta-wan"),
        wandb_run_name=f"{args.run_root.name}/{args.stage}",
    )
    return cfg


class NativeTrainer(BaseTrainer):
    def __init__(self, cfg, args):
        self.args = args
        self.conditioning = context_options(args)
        self.self_preview_metrics = getattr(args, "self_preview_metrics", False)
        self.preview_version = preview_version(
            self.conditioning,
            self.self_preview_metrics,
            action_label_mode=args.action_label_mode,
            action_stride_rgb=args.action_stride_rgb,
            temporal_rope=getattr(args, "temporal_rope", False),
            ar_first_block_context=getattr(args, "ar_first_block_context", False),
            action_rebase_mode=cfg["recipe"].get("adapter", {}).get("rebase_mode"),
        )
        self.encoder = None
        super().__init__(cfg)
        configure_fsdp_runtime(self.model, stage=args.stage)
        if args.stage == "dmd":
            configure_fsdp_runtime(self.auxiliary_models["fake_score"], stage="dmd")
        self.rank, self.world = rank_world()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.encoder = NativeVideoEncoder(
            args.vae or args.wan_base / "Wan2.1_VAE.pth",
            args.source_run,
            args.source_checkpoint,
            self.device,
            image_size=args.image_size,
            action_label_mode=args.action_label_mode,
            action_stride_rgb=args.action_stride_rgb,
        )
        self.encoder.single_image_65 = getattr(args, "single_image_65", False)
        self.freeze_contract(cfg)
        with torch.no_grad():
            fixed_preview_examples(
                self.dataset,
                self.encoder,
                args.run_root / "preview_examples",
                count=PREVIEW_COUNT,
                conditioning=self.conditioning,
            )

    def build_dataloader(self, data):
        config = json.loads((self.args.source_run / "config.json").read_text())
        self.dataset = NativeClipDataset(
            config,
            self.args.run_root / "native_cache",
            seed=self.args.seed,
            image_size=self.args.image_size,
            action_label_mode=self.args.action_label_mode,
            action_stride_rgb=self.args.action_stride_rgb,
        )
        rank, world = rank_world()
        self.stream = SampleStream(rank, world)
        return DataLoader(
            self.dataset,
            batch_size=1,
            sampler=self.stream,
            num_workers=self.args.num_workers,
            collate_fn=single_sample,
            worker_init_fn=reset_reader_workers,
            pin_memory=False,
            **(dict(prefetch_factor=2) if self.args.num_workers else {}),
        )

    def freeze_contract(self, cfg):
        payload = [None]
        if self.rank == 0:
            path = self.args.run_root / "provenance.json"
            source_files = {
                "action_checkpoint": self.encoder.source_path,
                "empty_prompt": str(self.args.empty_prompt),
                "vae": str(self.args.vae or self.args.wan_base / "Wan2.1_VAE.pth"),
                "wan_config": str(self.args.wan_base / "config.json"),
            }
            for weights in sorted(self.args.wan_base.glob("*.safetensors")):
                source_files[f"wan/{weights.name}"] = str(weights)
            for name in self.dataset.names:
                source_files[f"{name}_train_manifest"] = self.dataset.config[
                    f"{name}_train_frame_dict"
                ]
            print("Verifying pretrained assets and frozen split manifests", flush=True)
            hashes = {name: sha256_file(value) for name, value in source_files.items()}
            population = "lazy, per-sample uniform clip per scene; frame-keyed cache"
            if path.exists():
                provenance = json.loads(path.read_text())
                if (
                    provenance["paths"] != source_files
                    or provenance["minwm_revision"] != REVISION
                    or provenance["sha256"] != hashes
                    or provenance.get("cache_population") != population
                ):
                    raise ValueError("Native source provenance changed")
            else:
                print(
                    "Hashing pretrained assets and frozen split manifests", flush=True
                )
                provenance = dict(
                    mode=MODE,
                    paths=source_files,
                    sha256=hashes,
                    minwm_revision=REVISION,
                    cache_population=population,
                )
                path.write_text(json.dumps(provenance, indent=2))
            payload[0] = self.dataset.write_manifest(
                self.args.run_root / "clip_manifest.json", provenance
            )
            config_path = self.args.output / "config.json"
            contract = dict(
                mode=MODE,
                stage=self.args.stage,
                global_batch=self.world * self.args.accumulation,
                preview_count=PREVIEW_COUNT,
                seed=self.args.seed,
                clip_manifest_sha256=payload[0],
                config=cfg,
            )
            if getattr(self.args, "ar_initialization", None) is not None:
                contract["initialization"] = self.args.ar_initialization
            if getattr(self.args, "sft_initialization", None) is not None:
                contract["initialization"] = self.args.sft_initialization
            contract["preview"] = dict(
                version=self.preview_version,
                self_metrics=self.self_preview_metrics,
                steps=self.args.preview_steps,
                conditioning=self.conditioning,
            )
            if config_path.exists():
                old = json.loads(config_path.read_text())
                # Only resume and the bounded stop request differ on restoration.
                old["config"]["checkpoint"]["resume"] = cfg["checkpoint"]["resume"]
                if old != contract:
                    raise ValueError("Native training contract changed on resume")
            config_path.write_text(json.dumps(contract, indent=2))
        if dist.is_initialized():
            dist.broadcast_object_list(payload, src=0)
        self.manifest_sha256 = payload[0]

    def _next_batch(self):
        batches = []
        samples = []
        for _ in range(self.args.accumulation):
            sample = super()._next_batch()
            if self.encoder.encode_batch_size == 1:
                batches.append(self.encoder.prepare(sample))
            else:
                samples.append(sample)
        if samples:
            batches = self.encoder.prepare_many(
                samples, batch_size=self.encoder.encode_batch_size
            )
        if getattr(self.args, "single_image_65", False):
            from .native_single_image import crop_batch
            batches = [crop_batch(batch) for batch in batches]
        return batches

    def load_checkpoint(self):
        super().load_checkpoint()
        self.stream.start = self.step * self.world * self.args.accumulation
        if self.args.resume and self.args.stage == "cd":
            # Upstream lazy binding seeds auxiliaries on first call. Restored
            # teacher/EMA are already initialized and must not be overwritten.
            self.recipe.teacher = self.auxiliary_models["teacher"]
            self.recipe.ema = self.auxiliary_models["ema"]

    def preview_model(self):
        return self.auxiliary_models["ema"] if self.args.stage == "cd" else self.model

    def previews(self):
        directory = self.args.output / "previews" / f"step_{self.step:06d}"
        render_native_previews(
            self.preview_model(),
            self.recipe.adapter,
            self.encoder,
            self.args.run_root / "preview_examples",
            directory,
            stage=self.args.stage,
            step=self.step,
            count=PREVIEW_COUNT,
            steps=self.args.preview_steps,
            conditioning=self.conditioning,
            self_metrics=self.self_preview_metrics,
        )
        if self.rank == 0:
            import wandb

            (self.args.output / "latest_preview.txt").write_text(
                str(directory / "index.html") + "\n"
            )
            (directory / "COMPLETE.json").write_text(
                json.dumps(
                    dict(
                        stage=self.args.stage,
                        step=self.step,
                        generation_count=PREVIEW_COUNT,
                        self_count=PREVIEW_COUNT,
                        transfer_count=PREVIEW_COUNT,
                        preview_version=self.preview_version,
                    ),
                    indent=2,
                )
            )
            log_native_preview(
                wandb.run,
                directory,
                stage=self.args.stage,
                step=self.step,
                count=PREVIEW_COUNT,
            )
        barrier()

    def save_checkpoint(self):
        super().save_checkpoint()
        self._get_checkpointer().wait_for_saves()
        barrier()
        if self.rank == 0:
            # Keep only the latest complete optimizer state per stage; the
            # completed stage also exports its model separately.
            paths = sorted(
                (self.args.output / "ckpts").glob("checkpoint_*"),
                key=lambda p: int(p.name.split("_")[-1].split(".")[0]),
            )
            for path in paths[:-1]:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        barrier()

    def export(self):
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            StateDictOptions,
        )

        weights = get_model_state_dict(
            self.preview_model(),
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if self.rank == 0:
            output = self.args.output
            output.mkdir(parents=True, exist_ok=True)
            save_atomic({"model": weights}, output / "model.pt")
            (output / "COMPLETE.json").write_text(
                json.dumps(
                    dict(
                        mode=MODE,
                        stage=self.args.stage,
                        step=self.step,
                        model="ema" if self.args.stage == "cd" else "live",
                        model_sha256=sha256_file(output / "model.pt"),
                        clip_manifest_sha256=self.manifest_sha256,
                        global_batch=self.world * self.args.accumulation,
                        world_size=self.world,
                        temporal_rope=getattr(self.args, "temporal_rope", False),
                    ),
                    indent=2,
                )
            )
        barrier()

    def train(self):
        self.load_checkpoint()
        self.storage.iter = self.step
        self.metrics_processor.start_window(self.step)
        training = self.cfg.training
        preview_every = self.args.preview_every or (
            50 if self.args.stage == "dmd" else 1000
        )
        with self.storage:
            try:
                if (
                    self.step
                    and (
                        self.step == 1
                        or self.step % preview_every == 0
                        or self.step == training.max_steps
                    )
                    and not preview_complete(
                        self.args.output
                        / "previews"
                        / f"step_{self.step:06d}"
                        / "COMPLETE.json",
                        version=self.preview_version,
                    )
                ):
                    self.previews()
                while self.step < training.max_steps:
                    self.storage.iter = self.step
                    batches = self._next_batch()
                    if self.args.stage == "dmd":
                        self.encoder.offload()
                        # The retained-activation preset has room for reusable
                        # allocator buffers. Flushing them every update would
                        # repeatedly allocate the same rollout/critic tensors.
                        if os.environ.get("NATIVE_ACTIVATION_OFFLOAD", "auto") != "0":
                            torch.cuda.empty_cache()
                    metrics = self.recipe.train_one_step(
                        self.model,
                        batches,
                        self.optimizers,
                        self.step,
                        self.auxiliary_models,
                    )
                    self.step += 1
                    metrics.update(
                        step=self.step,
                        samples_seen=self.step * self.world * self.args.accumulation,
                    )
                    self.storage.put_scalars(**metrics)
                    self.metrics_processor.log(self.step, self.storage.latest())
                    preview_due = (
                        self.step == 1
                        or self.step % preview_every == 0
                        or self.step == training.max_steps
                    )
                    save_due = (
                        self.step == 1
                        or self.step % training.ckpt_interval == 0
                        or self.step == training.max_steps
                    )
                    if save_due:
                        self.save_checkpoint()
                    if preview_due:
                        self.previews()
                    if self.args.stop_after and self.step >= self.args.stop_after:
                        if not save_due:
                            self.save_checkpoint()
                        if self.rank == 0:
                            (self.args.output / "STOPPED.json").write_text(
                                json.dumps(dict(step=self.step))
                            )
                        return
                self.export()
            finally:
                if self._checkpointer is not None:
                    self._checkpointer.wait_for_saves()
                self.close()


def validate_stage_parent(args):
    parent_stage = dict(ar="sft", cd="ar", dmd="cd")[args.stage]
    parent_root = args.run_root
    directory = parent_root / parent_stage
    parent = json.loads((directory / "COMPLETE.json").read_text())
    expected_step = BUDGETS[parent_stage]
    if parent_stage in ("sft", "ar", "cd"):
        contract = json.loads((directory / "config.json").read_text())
        if contract["mode"] != MODE or contract["stage"] != parent_stage:
            raise ValueError("Parent must be a native training contract")
        expected_step = contract["config"]["training"]["max_steps"]
        if expected_step < BUDGETS[parent_stage]:
            raise ValueError("Parent budget is below the native baseline")
        if contract["config"]["model"].get("temporal_rope", False) != args.temporal_rope:
            raise ValueError("Parent and next stage must use the same temporal RoPE policy")
    if parent["mode"] != MODE or parent["stage"] != parent_stage or parent["step"] != expected_step:
        raise ValueError("Parent must be a completed native stage")
    if parent.get("temporal_rope", False) != args.temporal_rope:
        raise ValueError("Parent and next stage must use the same temporal RoPE policy")


def main():
    args = parser().parse_args()
    from minwm.utils.logger import setup_logger

    setup_logger(distributed_rank=int(os.environ.get("RANK", "0")), color=False)
    args.output.mkdir(parents=True, exist_ok=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    if args.accumulation * int(os.environ.get("WORLD_SIZE", "1")) != 32:
        raise ValueError(
            "Training requires an effective batch of 32 clips (GPUs x --accumulation)"
        )
    args.sft_initialization = validate_sft_init_export(args)
    args.ar_initialization = validate_ar_init_export(args)
    if args.stage != "sft" and args.ar_initialization is None:
        validate_stage_parent(args)
    cfg = resolved_config(args)
    NativeTrainer(cfg, args).train()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
