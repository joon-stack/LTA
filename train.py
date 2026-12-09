from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path

import torch
import numpy as np
import tyro
from einops import rearrange
from pprint import pprint
from torch import Tensor
from tqdm import tqdm

from src.utils.checkpoint import (
    save_checkpoint as _save_checkpoint,
    find_latest_checkpoint,
    load_checkpoint,
)
from src.utils.distributed import DistributedHandle
from src.utils.io import load_videos
from src.utils.stopwatch import Stopwatch
from src.utils.wandb import init_wandb
from src.optim import OptimPipeline, OptimPipelineConfig

from src.models.utils import JitterAndBlur

use_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = use_tf32
torch.backends.cudnn.allow_tf32 = use_tf32
torch.set_printoptions(precision=4, sci_mode=False)


@dataclass
class Config:
    output_dir: str
    base_seed: int = 0

    # ----------------------------------------------------------
    # Resume
    # ----------------------------------------------------------
    resume: str = "allow"                     # "allow" | "must" | "never"
    pretrained_weights: str | None = (
        None  # path to pretrained model weights (model-only, no optimizer/step)
    )

    # ----------------------------------------------------------
    # Logging
    # ----------------------------------------------------------
    project: str = "lta"
    exp_name: str = "test"
    use_wandb: bool = False

    log_every: int = 5
    extra_logs: list[int] = field(
        default_factory=lambda: [
            1,
        ]
    )

    visualize_every: int = 1000
    extra_visualizations: list[int] = field(
        default_factory=lambda: [
            1,
            50,
            100,
            200,
            300,
            400,
            500,
            750,
            1000,
            1500,
            2000,
            2500,
            3000,
        ]
    )

    checkpoint_every: int = 1000                  # rolling (temporary) checkpoint interval.
    permanent_checkpoint_every: int = 20000       # permanent checkpoint interval.
    extra_checkpoints: list[int] = field(default_factory=lambda: [])

    # ----------------------------------------------------------
    # Dataset
    # ----------------------------------------------------------
    re10k_torch_path: str | None = None
    co3dv2_path: str | None = None
    dl3dv_path: str | None = None
    mvimgnet_path: str | None = None
    cache_dir: str = "./_tmp"

    # Optional paper train-split JSONs from xfactor-nvs paper_splits.zip.
    # When provided, these are read directly and take precedence over the
    # default directory-based train split for that dataset.
    re10k_train_frame_dict: str | None = None
    co3dv2_train_frame_dict: str | None = None
    dl3dv_train_frame_dict: str | None = None
    mvimgnet_train_frame_dict: str | None = None

    frame_warmup_steps: int = 50_000         # curriculum ramp length in training steps.
    img_size: tuple[int, int] | int = 256
    sanity_check_path: str = "./demo"

    # Per-dataset window ranges: (start_max, end_max)
    re10k_window: tuple[int, int] = (40, 100)
    co3dv2_window: tuple[int, int] = (9, 20)
    dl3dv_window: tuple[int, int] = (5, 10)
    mvimgnet_window: tuple[int, int] = (5, 10)

    upweight: bool = False                   # Gaussian bias toward larger baselines.
    gap_sigma: float | None = (
        None  # Interior-point centrality constraint (xfactor-nvs mv uses 0.25).
    )
    self_mask_prob: float = (
        0.05  # Self-reconstruction probability (xfactor-nvs: 0.05 for 2v, 0.02 for mv).
    )

    # Per-dataset mixing weights.  Default 1.0 = equal weights.
    # xfactor-nvs mv uses re10k=3, co3dv2=2, dl3dv=5, mvimgnet=2.
    re10k_weight: float = 1.0
    co3dv2_weight: float = 1.0
    dl3dv_weight: float = 1.0
    mvimgnet_weight: float = 1.0

    # ----------------------------------------------------------
    # Train
    # ----------------------------------------------------------
    batch_size: int = 256
    total_steps: int = 100000                # total number of steps for training.

    n_ctxt_views: int = 1                                     # number of context views.
    n_trgt_views: int = 1                                     # number of target views.

    pose_aug: JitterAndBlur = field(default_factory=JitterAndBlur)

    # ----------------------------------------------------------
    # Model
    # ----------------------------------------------------------
    camera_dim: int = 256
    emb_dim: int = 1024
    n_enc_layers: int = 8
    n_dec_layers: int = 8
    action_matrix_dim: int = 16                   # SO(16) blocks, as in the paper
    raw_E_init_std: float = 0.01

    l1_loss: float = 1.0
    lpips_loss: float = 0.5

    optim: OptimPipelineConfig = field(
        default_factory=lambda: tyro.cli(
            OptimPipelineConfig,
            args=[
                "--optim.lr",
                "4e-4",
                "--optim.weight_decay",
                "5e-3",
                "--optim.betas",
                "0.9",
                "0.95",
        "sched:Cosine",
                "--sched.num_warmup_steps",
                "4_000",
                "--sched.end_lr_ratio",
                "0.25",
        "grad:Default",
                "--grad.allowed_grad_norm",
                "10.0",
                "--grad.clip_grad_norm",
                "1.0",
            ],
            use_underscores=True,
        )
    )

    # ----------------------------------------------------------
    # Performance
    # ----------------------------------------------------------
    compile: bool = False
    num_workers: int = 16
    prefetch_factor: int = 2
    tqdm: bool = False

    # ----------------------------------------------------------
    # Config Validation
    # ----------------------------------------------------------
    def __post_init__(self):
        if self.resume not in ("allow", "must", "never"):
            raise ValueError(
                f"--resume must be 'allow', 'must', or 'never', got '{self.resume}'"
            )
        if self.self_mask_prob < 0.0 or self.self_mask_prob > 1.0:
            raise ValueError(
                f"--self_mask_prob must be in [0, 1], got {self.self_mask_prob}"
            )
        if self.action_matrix_dim <= 0:
            raise ValueError(
                f"--action_matrix_dim must be positive, got {self.action_matrix_dim}"
            )
        if self.raw_E_init_std <= 0 or not np.isfinite(self.raw_E_init_std):
            raise ValueError(
                f"--raw_E_init_std must be finite and > 0, got {self.raw_E_init_std}"
            )

def make_training_aug_pattern_ids(
    local_batch_size: int,
    *,
    rank: int,
    world_size: int,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Slice the existing 16-sample augmentation cycle across the global batch."""
    if local_batch_size <= 0 or world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Expected a positive batch/world size and a valid rank")
    if local_batch_size * world_size % 16 != 0:
        raise ValueError("Global batch size must be divisible by 16.")
    pattern = torch.tensor(
        [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
        dtype=torch.long,
    )
    # ContiguousSampler assigns each rank one contiguous slice of the global batch.
    start = rank * local_batch_size
    positions = torch.arange(start, start + local_batch_size) % pattern.numel()
    return pattern[positions].to(device)  # [local_batch_size]


def validate_resume_semantics(cfg: Config, config_path: Path) -> None:
    if not config_path.is_file():
        return
    stored = json.loads(config_path.read_text())
    expected = {
        "n_ctxt_views": cfg.n_ctxt_views,
        "n_trgt_views": cfg.n_trgt_views,
    }
    mismatches = []
    for key, current in expected.items():
        previous = stored.get(key)
        if previous != current:
            mismatches.append(f"{key}: stored={previous!r}, requested={current!r}")
    if mismatches:
        raise ValueError(
            "Refusing to resume with incompatible training semantics: "
            + "; ".join(mismatches)
        )

def make_train_visualization_tensors(
    ctxt_images: Tensor,
    trgt_images: Tensor,
    xhat: Tensor,
) -> tuple[Tensor, Tensor]:
    train_trgt = torch.cat([ctxt_images, trgt_images], dim=-4)
    train_recon = torch.cat([ctxt_images, xhat.to(ctxt_images.dtype)], dim=-4)
    return train_trgt, train_recon


def main(cfg: Config):
    pprint(f"--- Starting Experiment: {cfg.exp_name} ---")

    # ================================================================================
    # Setup Distributed
    # ================================================================================
    dist = DistributedHandle()
    dist.init()
    dist.barrier()
    seed = dist.distribute_seed(cfg.base_seed)
    dist.print_all(f"seed set to {seed}")
    device = dist.device

    def log(*args, **kwargs):
        dist.print_rank0(*args, print_fn=pprint, **kwargs)

    log("================================ [Config] ================================")
    log(cfg)
    log("==========================================================================")

    # ================================================================================
    # Resolve checkpoint path (defer loading until model/optim are built)
    # ================================================================================
    resume_path = find_latest_checkpoint(cfg.output_dir)

    if cfg.resume == "must" and resume_path is None:
        raise FileNotFoundError(
            f"--resume=must but no checkpoint found in {cfg.output_dir}"
        )
    if cfg.resume == "never" and resume_path is not None:
        raise FileExistsError(
            f"--resume=never but checkpoints exist in {cfg.output_dir}"
        )

    resuming = resume_path is not None and cfg.resume in ("allow", "must")
    if resuming:
        validate_resume_semantics(
            cfg, Path(cfg.output_dir) / "config.json"
        )
        dist.print_all(f"Will resume from checkpoint: {resume_path}")
    elif cfg.pretrained_weights is not None:
        dist.print_all(f"Will load pretrained weights: {cfg.pretrained_weights}")
    else:
        dist.print_all("Starting from scratch.")

    # Prevent rank 0 from truncating config.json while another rank validates it.
    dist.barrier()
    if dist.is_main():
        from dataclasses import asdict

        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "config.json", "w") as config_file:
            json.dump(asdict(cfg), config_file, indent=4)
    dist.barrier()

    # ================================================================================
    # Model Setup
    # ================================================================================
    log("Building models and optimizers...")

    from torch.nn.parallel import DistributedDataParallel as DDP
    from src.models.lta_model import LTA
    from src.models.loss import LossComputer

    # --------------------------------------------------------------------------------
    # Build the LTA model.
    # --------------------------------------------------------------------------------
    with Stopwatch.measure_time() as elapsed:
        lta = LTA(
            camera_dim=cfg.camera_dim,
            emb_dim=cfg.emb_dim,
            n_enc_layers=cfg.n_enc_layers,
            n_dec_layers=cfg.n_dec_layers,
            img_size=256,
            patch_size=16,
            action_matrix_dim=cfg.action_matrix_dim,
            raw_E_init_std=cfg.raw_E_init_std,
            compile=cfg.compile,
        ).to(device)
    dist.print_all(f"Model built in {elapsed():.3f} seconds.")

    # --------------------------------------------------------------------------------
    # Setup Loss Function.
    # --------------------------------------------------------------------------------
    with Stopwatch.measure_time() as elapsed:
        loss_computer = LossComputer(
            l2_loss_weight=0.0,
            lpips_loss_weight=cfg.lpips_loss,
            l1_loss_weight=cfg.l1_loss,
        ).to(device)
    dist.print_all(f"Loss setup complete in {elapsed():.3f} seconds.")

    # --------------------------------------------------------------------------------
    # DDP/Optimizer Setup & Checkpoint Resume.
    # --------------------------------------------------------------------------------
    with Stopwatch.measure_time() as elapsed:
        # --------------------------------------------------------------------------------
        # Setup DDP
        # --------------------------------------------------------------------------------
        model_parallel = DDP(
            lta.to(dist.device),
            device_ids=[dist.LOCAL_RANK],
            find_unused_parameters=False,
        )
        lta: LTA = model_parallel.module # type: ignore

        # --------------------------------------------------------------------------------
        # Setup Optim
        # --------------------------------------------------------------------------------
        optim_params = model_parallel.parameters()
        decay_params = []
        lta_no_decay_params = []
        for name, param in model_parallel.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith("dec.latent_to_so.raw_E"):
                lta_no_decay_params.append(param)
            else:
                decay_params.append(param)
        if lta_no_decay_params:
            optim_params = [
                {"params": decay_params},
                {"params": lta_no_decay_params, "weight_decay": 0.0},
            ]
        optim: OptimPipeline = cfg.optim.build(
            params=optim_params, num_training_steps=cfg.total_steps
        )

        # --------------------------------------------------------------------------------
        # Load checkpoint / pretrained weights (deferred until model+optim are built)
        # --------------------------------------------------------------------------------
        checkpoint: dict = {}
        if resuming:
            checkpoint = load_checkpoint(resume_path)
            model_parallel.load_state_dict(checkpoint["model_state_dict"])
            optim.load_state_dict(checkpoint["optim_state_dict"])
            log(f"Resumed full state from checkpoint: {resume_path}")
        elif cfg.pretrained_weights is not None:
            weights = load_checkpoint(cfg.pretrained_weights)
            model_parallel.load_state_dict(weights["model_state_dict"])
            log(f"Loaded pretrained weights: {cfg.pretrained_weights}")

    if resuming:
        if "steps_taken" not in checkpoint or "samples_seen" not in checkpoint:
            raise RuntimeError(
                f"Checkpoint is missing 'steps_taken'/'samples_seen'. "
                f"Found keys: {list(checkpoint.keys())}. "
            )
        resume_step = checkpoint["steps_taken"]
        samples_seen = checkpoint["samples_seen"]
    else:
        resume_step = 0
        samples_seen = 0
    del checkpoint
    dist.print_all(f"DDP/optimizer setup complete in {elapsed():.3f} seconds.")

    # ================================================================================
    # Dataset Setup
    # ================================================================================
    from torch.utils.data import DataLoader
    from src.data import (
        RE10KTorchSceneIndex,
        CO3DV2SceneIndex,
        DL3DVSceneIndex,
        MvImgNetSceneIndex,
        SceneVideoDataset,
        RE10KTorchDataset,
        make_scene_video_dataset,
        WindowFrameSampler,
        DatasetComposer,
        ContiguousSampler,
    )

    with Stopwatch.measure_time() as elapsed:
        warmup_samples = cfg.frame_warmup_steps * cfg.batch_size

        def make_sampler(start_max: int, end_max: int):
            start_max = max(start_max, cfg.n_ctxt_views + cfg.n_trgt_views)
            return WindowFrameSampler(
                n_ctx=cfg.n_ctxt_views,
                n_tgt=cfg.n_trgt_views,
                min_window_size=None,
                max_window_size=end_max,
                warmup_samples=warmup_samples,
                start_max_window_size=start_max,
                upweight=cfg.upweight,
                gap_sigma=cfg.gap_sigma,
                self_mask_prob=cfg.self_mask_prob,
            )

        min_frames = cfg.n_ctxt_views + cfg.n_trgt_views + 1

        common = dict(
            cache_dir=cfg.cache_dir, min_frames=min_frames, img_size=cfg.img_size
        )

        dataset_specs = [
            (
                "re10k",
                cfg.re10k_torch_path,
                RE10KTorchSceneIndex,
                cfg.re10k_window,
                cfg.re10k_weight,
                cfg.base_seed,
            ),
            (
                "co3dv2",
                cfg.co3dv2_path,
                CO3DV2SceneIndex,
                cfg.co3dv2_window,
                cfg.co3dv2_weight,
                cfg.base_seed + 1,
            ),
            (
                "dl3dv",
                cfg.dl3dv_path,
                DL3DVSceneIndex,
                cfg.dl3dv_window,
                cfg.dl3dv_weight,
                cfg.base_seed + 2,
            ),
            (
                "mvimgnet",
                cfg.mvimgnet_path,
                MvImgNetSceneIndex,
                cfg.mvimgnet_window,
                cfg.mvimgnet_weight,
                cfg.base_seed + 3,
            ),
        ]
        train_frame_dicts = {
            "re10k": cfg.re10k_train_frame_dict,
            "co3dv2": cfg.co3dv2_train_frame_dict,
            "dl3dv": cfg.dl3dv_train_frame_dict,
            "mvimgnet": cfg.mvimgnet_train_frame_dict,
        }

        datasets = {}
        weights = {}
        for name, path, scene_index_cls, window, weight, base_seed in dataset_specs:
            if name == "re10k":
                if path is None:
                    continue
                frame_dict_path = train_frame_dicts[name]
                if frame_dict_path is None:
                    raise ValueError(
                        "--re10k_torch_path requires --re10k_train_frame_dict"
                    )
                scene_index = RE10KTorchSceneIndex()
                scene_index.load_frame_dict(
                    path,
                    frame_dict_path,
                    split="train",
                    min_frames=min_frames,
                )
                datasets[name] = RE10KTorchDataset(
                    scene_index=scene_index,
                    frame_sampler=make_sampler(*window),
                    img_size=cfg.img_size,
                    base_seed=base_seed,
                )
                weights[name] = weight
                log(
                    f"{name} training re10k_torch loaded: {frame_dict_path} "
                    f"root={path} scenes={scene_index.n_scenes}"
                )
                continue
            frame_dict_path = train_frame_dicts[name]
            if frame_dict_path is not None:
                if path is None:
                    raise ValueError(
                        f"--{name}_path must be set when using {name} frame_dict splits"
                    )
                scene_index = scene_index_cls()
                scene_index.load_frame_dict(
                    path, frame_dict_path, split="train", min_frames=min_frames
                )
                datasets[name] = SceneVideoDataset(
                    scene_index=scene_index,
                    frame_sampler=make_sampler(*window),
                    img_size=cfg.img_size,
                    base_seed=base_seed,
                )
                weights[name] = weight
                log(
                    f"{name} training frame_dict loaded: {frame_dict_path} root={path} scenes={scene_index.n_scenes}"
                )
                continue
            if path is None:
                continue
            scene_index = scene_index_cls()
            datasets[name] = make_scene_video_dataset(
                scene_index,
                name,
                path,
                "train",
                frame_sampler=make_sampler(*window),
                base_seed=base_seed,
                **common,
            )
            weights[name] = weight

        if not datasets:
            raise ValueError(
                "At least one dataset path must be set. "
                "Use --re10k_torch_path, --co3dv2_path, --dl3dv_path, or --mvimgnet_path."
            )

        dataset = DatasetComposer(
            datasets=datasets,
            weights=weights,
            base_seed=cfg.base_seed,
        )

        sampler = ContiguousSampler(
            rank=dist.rank,
            world_size=dist.world_size,
            local_batch_size=dist.get_local_batch_size(cfg.batch_size),
            base_id=samples_seen,
        )

        train_loader = DataLoader(
            dataset,
            batch_size=dist.get_local_batch_size(cfg.batch_size),
            sampler=sampler,
            num_workers=cfg.num_workers,
            prefetch_factor=cfg.prefetch_factor,
            persistent_workers=False,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
            in_order=True,
        )

        train_loader = iter(train_loader)
    dist.print_all(f"Dataset setup complete in {elapsed():.3f} seconds.")


    # --------------------------------------------------------------------------------
    # Samples for sanity check
    # --------------------------------------------------------------------------------
    n_frames = 15
    _sanity_trgt_ids=list(range(0, n_frames))
    if cfg.n_ctxt_views == 1:
        _sanity_ref_id = n_frames // 2
        _sanity_ctxt_ids = [_sanity_ref_id]
    else:
        _sanity_ctxt_ids = np.round(np.linspace(0, n_frames-1, cfg.n_ctxt_views)).astype(int).tolist()
        _sanity_ref_id = _sanity_ctxt_ids[(len(_sanity_ctxt_ids)-1) // 2]
        # The decoder anchors context slot 0 at the reference, so the reference goes first.
        _sanity_ctxt_ids = [_sanity_ref_id] + [i for i in _sanity_ctxt_ids if i != _sanity_ref_id]


    sanity_check_scenes = {
        "aefc27b9cbf7baf2": {"ref_id": _sanity_ref_id, "ctxt_ids": _sanity_ctxt_ids, "trgt_ids": _sanity_trgt_ids},
        "df715edce1edab4e": {"ref_id": _sanity_ref_id, "ctxt_ids": _sanity_ctxt_ids, "trgt_ids": _sanity_trgt_ids},
        "bb82a6ac6cee6f95": {"ref_id": _sanity_ref_id, "ctxt_ids": _sanity_ctxt_ids, "trgt_ids": _sanity_trgt_ids},
        "fd9ab1e2b1f8e5aa": {"ref_id": _sanity_ref_id, "ctxt_ids": _sanity_ctxt_ids, "trgt_ids": _sanity_trgt_ids},
        "2bcb26e95f5d152b": {"ref_id": _sanity_ref_id, "ctxt_ids": _sanity_ctxt_ids, "trgt_ids": _sanity_trgt_ids},
    }
    sanity_check_path = Path(cfg.sanity_check_path)
    sanity_check_videos: dict[str, list[np.ndarray]] = {
        scene: [
            load_videos(sanity_check_path / scene, HW=256, frame_ids=[frame_ids["ref_id"]], pbar=False),
            load_videos(sanity_check_path / scene, HW=256, frame_ids=frame_ids["ctxt_ids"], pbar=False),
            load_videos(sanity_check_path / scene, HW=256, frame_ids=frame_ids["trgt_ids"], pbar=False),
        ] for scene, frame_ids in sanity_check_scenes.items()
    }   # : scene_name -> [
        #     ref_video: ndarray[1, 256, 256, 3],
        #     ctxt_video: ndarray[Vc_test, 256, 256, 3],
        #     trgt_video: ndarray[Vt_test, 256, 256, 3]
        # ]

    # --------------------------------------------------------------------------------
    # Sim-to-real target videos (rendered synthetic motion targets)
    # --------------------------------------------------------------------------------
    sim_to_real_scenes = sorted(
        [d.name for d in sanity_check_path.iterdir() if d.is_dir() and "_" in d.name]
    )
    sim_to_real_videos: dict[str, list[np.ndarray]] = {
        scene: [
            load_videos(
                sanity_check_path / scene, HW=256, frame_ids=[n_frames // 2], pbar=False
            ),
            load_videos(sanity_check_path / scene, HW=256, pbar=False),
        ]
        for scene in sim_to_real_scenes
    }   # : scene_name -> [
        #     ref_video: ndarray[1, 256, 256, 3],
        #     trgt_video: ndarray[Vt, 256, 256, 3]
        # ]

    # ================================================================================
    # Logging Setup
    # ================================================================================
    def do_save_checkpoint(steps_taken: int, samples_seen: int, permanent: bool = True):
        from dataclasses import asdict
        import json

        if dist.is_main():
            output_dir = Path(cfg.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / "config.json", "w") as f:
                json.dump(asdict(cfg), f, indent=4)
            state = {
                "steps_taken": steps_taken,
                "samples_seen": samples_seen,
                "model_state_dict": model_parallel.state_dict(),
                "optim_state_dict": optim.state_dict(),
            }
            ckpt_dir = Path(cfg.output_dir) / "checkpoint"
            saved_path = _save_checkpoint(
                state, ckpt_dir, steps_taken, permanent=permanent
            )
            log(
                f"Saved {'permanent' if permanent else 'rolling'} checkpoint: {saved_path}"
            )

    use_wandb = False
    if dist.is_main() and cfg.use_wandb:
        with Stopwatch.measure_time() as elapsed:
            # --------------------------------------------------------------------------------
            # Wandb
            # --------------------------------------------------------------------------------
            import wandb

            init_wandb(
                output_dir=cfg.output_dir,
                project=cfg.project,
                exp_name=cfg.exp_name,
            )
            wandb.config.update(vars(cfg), allow_val_change=True)
        dist.print_all(f"Wandb setup complete in {elapsed():.3f} seconds.")
        use_wandb = True
    dist.barrier()

    # ================================================================================
    # Main Loop
    # ================================================================================
    log("Starting training loop...")
    stopwatch = Stopwatch()
    success = False
    curr_step = resume_step
    stop_step = cfg.total_steps
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if resume_step >= stop_step:
            log(
                f"Checkpoint already reached requested stop: resume_step={resume_step}, stop_step={stop_step}."
            )
            success = True
        for curr_step in tqdm(
            range(resume_step, stop_step),
            disable=not (cfg.tqdm and dist.is_main()),
        ):
            stopwatch.reset_timer()
            model_parallel.train()
            optim.zero_grad()

            # --------------------------------------------------------------------------------
            # Data Preparation
            # --------------------------------------------------------------------------------
            batch = next(train_loader)
            data_ids_cpu: Tensor = batch["data_id"]
            ref_image: Tensor = batch["ref_image"].to(device) / 255  # [B, H, W, 3]
            ctxt_images: Tensor = (
                batch["ctx_images"].to(device) / 255
            )  # [B, n_ctxt_views, H, W, 3]
            trgt_images: Tensor = (
                batch["tgt_images"].to(device) / 255
            )  # [B, n_trgt_views, H, W, 3]

            B, Vc, H, W, C = ctxt_images.shape
            _, Vt, _, _, _ = trgt_images.shape

            # --------------------------------------------------------------------------------
            # Augmentation
            # --------------------------------------------------------------------------------
            # Augmentation samples its RNG on CPU; reuse the original CPU ids.
            pose_aug = partial(cfg.pose_aug.augment, seeds=data_ids_cpu)

            aug_pattern_id = make_training_aug_pattern_ids(
                B, rank=dist.rank, world_size=dist.world_size, device=device
            )
            # --------------------------------------------------------------------------------
            # Forward / Backward
            # --------------------------------------------------------------------------------
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                ret_dict = model_parallel(
                    ref_image=ref_image,
                    ctxt_images=ctxt_images,
                    trgt_images=trgt_images,
                    aug_pattern_id=aug_pattern_id,
                    pose_aug=pose_aug,
                )
                xhat = ret_dict["xhat"]  # shape: [B, n_trgt_views, H, W, 3]
                total_loss, loss_metrics = loss_computer(xhat, trgt_images)
            total_loss.backward()

            total_loss_item = total_loss.detach().item()
            metrics = {**loss_metrics, "loss": total_loss_item}

            result = optim.step()
            stopwatch.click("total_iter_time")

            curr_step = curr_step + 1
            samples_seen = samples_seen + cfg.batch_size

            # --------------------------------------------------------------------------------
            # Logging
            # --------------------------------------------------------------------------------
            lta.eval()

            log_step = (curr_step % cfg.log_every == 0) or (curr_step in cfg.extra_logs)
            visualize_step = (curr_step % cfg.visualize_every == 0) or (
                curr_step in cfg.extra_visualizations
            )
            perm_ckpt = (curr_step % cfg.permanent_checkpoint_every == 0)
            temp_ckpt = (curr_step % cfg.checkpoint_every == 0)
            checkpoint_step = perm_ckpt or temp_ckpt or (curr_step in cfg.extra_checkpoints)

            if log_step:
                time_log: dict[str, float] = stopwatch.get_avg_records()
                stopwatch.purge()

            if checkpoint_step:
                do_save_checkpoint(steps_taken=curr_step, samples_seen=samples_seen,
                                   permanent=perm_ckpt or (curr_step in cfg.extra_checkpoints))

            if log_step:
                log_dict = {
                    **{f"metric/{k}": v for k, v in metrics.items()},
                    **{f"misc/{k}": v for k, v in time_log.items() if curr_step - resume_step > 50},  # only log time after 50 steps to avoid startup overhead noise.
                    **{f"misc/{k}": v for k, v in result.items()},
                }
                if use_wandb:
                    wandb.log(log_dict, step=curr_step, commit = not visualize_step)

            # --------------------------------------------------------------------------------
            # Visualization
            # --------------------------------------------------------------------------------
            if visualize_step:
                # --------------------------------------------------------------------------------
                # Visualize training results
                # --------------------------------------------------------------------------------
                train_trgt, train_recon = make_train_visualization_tensors(
                    ctxt_images,
                    trgt_images,
                    xhat,
                )
                train_viz = torch.cat(
                    [train_trgt, train_recon], dim=-3
                )  # [B, V, 2*H, W, 3]
                train_viz = rearrange(
                    train_viz[: min(4, len(train_viz))], "b v h w c -> v h (b w) c"
                )

                # Pose aug visualization from ret_dict
                aug_views = ret_dict["images_cam_enc"].detach()  # [B, V, H, W, C]
                aug_refs = ret_dict["images_ref_cam_enc"].detach()  # [B, V, H, W, C]
                all_views = torch.cat(
                    [ctxt_images, trgt_images], dim=-4
                )  # [B, V, H, W, C]

                pose_aug_viz = torch.cat(
                    [all_views, aug_views], dim=-3
                )  # [B, V, 2*H, W, 3]
                pose_aug_viz = rearrange(
                    pose_aug_viz[: min(4, len(pose_aug_viz))],
                    "b v h w c -> v h (b w) c",
                )
                aug_ref_viz = torch.cat(
                    [all_views, aug_refs], dim=-3
                )  # [B, V, 2*H, W, 3]
                aug_ref_viz = rearrange(
                    aug_ref_viz[: min(4, len(aug_ref_viz))], "b v h w c -> v h (b w) c"
                )

                # --------------------------------------------------------------------------------
                # Visualize sanity check results
                # --------------------------------------------------------------------------------
                target_scenes = list(sanity_check_scenes.keys())
                xferred_videos = []
                for target_scene in target_scenes:
                    ctxt_ref_image = (
                        torch.from_numpy(
                            np.stack(
                                [
                                    ref
                                    for k, (
                                        ref,
                                        ctx,
                                        tgt,
                                    ) in sanity_check_videos.items()
                                ]
                            )
                        )[:, 0].to(device)
                        / 255
                    )
                    ctxt_images = (
                        torch.from_numpy(
                            np.stack(
                                [
                                    ctx
                                    for k, (
                                        ref,
                                        ctx,
                                        tgt,
                                    ) in sanity_check_videos.items()
                                ]
                            )
                        ).to(device)
                        / 255
                    )
                    trgt_ref_image = (
                        torch.from_numpy(
                            np.stack(
                                [sanity_check_videos[target_scene][0]]
                                * len(ctxt_images)
                            )
                        )[:, 0].to(device)
                        / 255
                    )
                    trgt_images = (
                        torch.from_numpy(
                            np.stack(
                                [sanity_check_videos[target_scene][2]]
                                * len(ctxt_images)
                            )
                        ).to(device)
                        / 255
                    )

                    with torch.no_grad():
                        with torch.autocast(
                            device_type=device.type, dtype=torch.bfloat16
                        ):
                            xferred = lta.render(
                                ctxt_images=ctxt_images,
                                trgt_images=trgt_images,
                                ctxt_ref_image=ctxt_ref_image,
                                trgt_ref_image=trgt_ref_image,
                            )
                    xferred_videos.append(xferred)

                self_trgt_video = (
                    torch.from_numpy(
                        np.stack(
                            [tgt for k, (ref, ctx, tgt) in sanity_check_videos.items()]
                        )
                    ).to(device)
                    / 255
                )
                self_trgt_video = torch.cat(
                    [self_trgt_video, torch.ones_like(self_trgt_video[..., :16, :])],
                    dim=-2,
                )  # add 16pix whitespace

                sanity_viz = [
                    rearrange(x, "b v h w c -> v h (b w) c") for x in xferred_videos
                ]
                sanity_viz = [
                    torch.cat([ref, x], dim=-2)
                    for ref, x in zip(self_trgt_video.unbind(0), sanity_viz)
                ]
                sanity_viz = torch.cat(sanity_viz, dim=-3)

                # --------------------------------------------------------------------------------
                # Visualize sim-to-real results
                # --------------------------------------------------------------------------------
                s2r_xferred_videos = []
                for s2r_scene in sim_to_real_scenes:
                    s2r_ref, s2r_trgt = sim_to_real_videos[s2r_scene]

                    ctxt_ref_image = (
                        torch.from_numpy(
                            np.stack(
                                [
                                    ref
                                    for k, (
                                        ref,
                                        ctx,
                                        tgt,
                                    ) in sanity_check_videos.items()
                                ]
                            )
                        )[:, 0].to(device)
                        / 255
                    )
                    ctxt_images = (
                        torch.from_numpy(
                            np.stack(
                                [
                                    ctx
                                    for k, (
                                        ref,
                                        ctx,
                                        tgt,
                                    ) in sanity_check_videos.items()
                                ]
                            )
                        ).to(device)
                        / 255
                    )
                    trgt_ref_image = (
                        torch.from_numpy(
                            np.stack([s2r_ref] * len(sanity_check_videos))
                        )[:, 0].to(device)
                        / 255
                    )
                    trgt_images = (
                        torch.from_numpy(
                            np.stack([s2r_trgt] * len(sanity_check_videos))
                        ).to(device)
                        / 255
                    )

                    with torch.no_grad():
                        with torch.autocast(
                            device_type=device.type, dtype=torch.bfloat16
                        ):
                            xferred = lta.render(
                                ctxt_images=ctxt_images,
                                trgt_images=trgt_images,
                                ctxt_ref_image=ctxt_ref_image,
                                trgt_ref_image=trgt_ref_image,
                            )
                    s2r_xferred_videos.append(xferred)

                s2r_trgt_video = (
                    torch.from_numpy(
                        np.stack([sim_to_real_videos[s][1] for s in sim_to_real_scenes])
                    ).to(device)
                    / 255
                )
                s2r_trgt_video = torch.cat(
                    [s2r_trgt_video, torch.ones_like(s2r_trgt_video[..., :16, :])],
                    dim=-2,
                )

                s2r_viz = [
                    rearrange(x, "b v h w c -> v h (b w) c") for x in s2r_xferred_videos
                ]
                s2r_viz = [
                    torch.cat([ref, x], dim=-2)
                    for ref, x in zip(s2r_trgt_video.unbind(0), s2r_viz)
                ]
                s2r_viz = torch.cat(s2r_viz, dim=-3)

                # --------------------------------------------------------------------------------
                # Wandb logging
                # --------------------------------------------------------------------------------
                if use_wandb:
                    wandb.log(
                        {
                            "video/train": wandb.Video(
                                train_viz.movedim(-1, -3)
                                .mul(255)
                                .type(torch.uint8)
                                .detach()
                                .cpu()
                                .numpy(),
                                format="mp4",
                                fps=1,
                            ),
                            "video/pose_aug": wandb.Video(
                                pose_aug_viz.movedim(-1, -3)
                                .mul(255)
                                .type(torch.uint8)
                                .detach()
                                .cpu()
                                .numpy(),
                                format="mp4",
                                fps=1,
                            ),
                            "video/aug_ref": wandb.Video(
                                aug_ref_viz.movedim(-1, -3)
                                .mul(255)
                                .type(torch.uint8)
                                .detach()
                                .cpu()
                                .numpy(),
                                format="mp4",
                                fps=1,
                            ),
                        },
                        step=curr_step,
                        commit=False,
                    )

                    wandb.log(
                        {
                            "video/transfer": wandb.Video(
                                sanity_viz.movedim(-1, -3)
                                .mul(255)
                                .type(torch.uint8)
                                .detach()
                                .cpu()
                                .numpy(),
                                format="mp4",
                                fps=5,
                            )
                        },
                        step=curr_step,
                        commit=False,
                    )

                    wandb.log(
                        {
                            "video/sim_to_real": wandb.Video(
                                s2r_viz.movedim(-1, -3)
                                .mul(255)
                                .type(torch.uint8)
                                .detach()
                                .cpu()
                                .numpy(),
                                format="mp4",
                                fps=5,
                            )
                        },
                        step=curr_step,
                        commit=True,
                    )

        if curr_step >= stop_step:
            if resume_step < stop_step:
                do_save_checkpoint(
                    steps_taken=stop_step,
                    samples_seen=samples_seen,
                    permanent=True,
                )
            success = True
        else:
            log(
                f"Something went wrong, training ended at step {curr_step} before reaching requested stop {stop_step}."
            )
            do_save_checkpoint(
                steps_taken=curr_step, samples_seen=samples_seen, permanent=False
            )
            success = False
    except Exception as e:
        raise e
    finally:
        # --------------------------------------------------------------------------------
        # Cleanup
        # --------------------------------------------------------------------------------
        exit_code = 0 if success else 1
        dist.print_all(f"Cleaning up... (exit code: {exit_code})")
        if use_wandb:
            wandb.finish(exit_code = exit_code)
        dist.cleanup()


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    main(cfg)
