"""Fixed Self/Transfer galleries through each stage's native generation loop."""

import html
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .native_data import save_atomic
from .native_actions import action_label_suffix
from .native_conditioning import (
    ar_prefix_latents,
    CONTEXT_PREVIEW_VERSION,
    prefix_rgb_frames,
)
from .preview import preserve_random_state, labeled_grid
from .native_preview_runtime import generate_batch
from .upstream import enable_minwm

enable_minwm()
from minwm.engine.inference.loop import (  # noqa: E402
    ARGenerationLoop,
    BidirectionalGenerationLoop,
)
from minwm.engine.inference.samplers import CMSolver, UniPCSolver  # noqa: E402
from minwm.sampling.schedulers import FlowMatchingScheduler  # noqa: E402

def preview_version(
    conditioning,
    self_metrics=False,
    *,
    action_label_mode,
    action_stride_rgb=4,
    temporal_rope=False,
    ar_first_block_context=False,
    action_rebase_mode=None,
):
    if not conditioning:
        raise ValueError("Previews always use clean-prefix conditioning")
    return (
        CONTEXT_PREVIEW_VERSION
        + ("-self-metrics" if self_metrics else "")
        + action_label_suffix(action_label_mode, action_stride_rgb)
        + ("-temporal-rope-v1" if temporal_rope else "")
        + ("-ar-observed-block4-v1" if ar_first_block_context else "")
        + ("-fixed-kv-v1" if action_rebase_mode == "fixed_kv" else "")
    )


def join_transfer_actions(recipient, donor, *, count, action_label_mode, action_stride_rgb=4):
    """Keep the recipient's observed labels and copy the donor's future labels unchanged.

    No SO multiplication is applied. Observed RGB
    still contains motion; continuity at the recipient/donor join is not promised.
    """
    if recipient.shape != donor.shape or not 1 <= count < recipient.shape[1]:
        raise ValueError("Mismatched action sequence or invalid observation count")
    expected = {"local_chain": 5, "local_chain_ref12": 5}
    if action_label_mode not in expected or recipient.ndim != expected[action_label_mode]:
        raise ValueError("Action shape does not match explicit label mode")
    transferred = donor.float().clone()
    transferred[:, :count] = recipient[:, :count].float()
    return transferred


def generation_cases(
    stage, recipient_actions, donor_actions, recipient_latents, *, context_latents,
    action_label_mode, action_stride_rgb=4,
):
    if stage not in ("sft", "ar", "cd", "dmd"):
        raise ValueError(f"Unknown native stage: {stage}")
    count = context_latents
    if not 1 <= count < recipient_latents.shape[1]:
        raise ValueError("Generation requires observed context and at least one target")
    transfer = join_transfer_actions(recipient_actions, donor_actions, count=count,
        action_label_mode=action_label_mode, action_stride_rgb=action_stride_rgb)
    return [("self", recipient_actions, recipient_latents[:,:count]),
            ("transfer", transfer, recipient_latents[:,:count])]


def preview_complete(path, *, version):
    path = Path(path)
    return (
        path.is_file()
        and json.loads(path.read_text()).get("preview_version") == version
    )


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def preview_image_size(height, width):
    scale = min(1.0, 416 / max(height, width))
    return round(height * scale), round(width * scale)


def fixed_preview_examples(dataset, encoder, directory, *, count=16, conditioning):
    mode = encoder.action_label_mode
    stride = getattr(encoder, "action_stride_rgb", 4)
    if mode != dataset.action_label_mode:
        raise ValueError("Preview dataset and encoder Action label modes differ")
    if stride != getattr(dataset, "action_stride_rgb", 4):
        raise ValueError("Preview dataset and encoder Action RGB strides differ")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rank, world = rank_world()
    manifest_path = directory / "manifest.json"
    if rank == 0 and not manifest_path.exists():
        # Stratify the fixed train-set diagnostics across all selected datasets.
        selections, seen = [], set()
        rng = np.random.default_rng(917)
        for i in range(count):
            di = i % len(dataset.names)
            while True:
                si = int(rng.integers(dataset.readers[di].scene_index.n_scenes))
                if (di, si) not in seen:
                    break
            seen.add((di, si))
            selections.append(dict(
                dataset_index=di, scene_index=si, seed=18200 + i,
                context_latents=conditioning["min_latents"],
            ))
        manifest_path.write_text(
            json.dumps(
                dict(
                    count=count,
                    examples=selections,
                    conditioning=conditioning,
                    action_label_mode=mode,
                    **(dict(action_stride_rgb=stride) if stride != 4 else {}),
                ),
                indent=2,
            )
        )
    barrier()
    manifest = json.loads(manifest_path.read_text())
    if manifest["count"] != count:
        raise ValueError("Preview count differs from the frozen manifest")
    if manifest.get("conditioning") != conditioning:
        raise ValueError("Preview conditioning differs from the frozen manifest")
    if manifest.get("action_label_mode") != mode:
        raise ValueError("Preview Action labels differ from the frozen manifest")
    if manifest.get("action_stride_rgb", 4) != stride:
        raise ValueError("Preview Action RGB stride differs from the frozen manifest")
    for i in range(rank, count, world):
        path = directory / f"example_{i:02d}.pt"
        if not path.exists() or "action" not in torch.load(
            path, map_location="cpu", weights_only=True
        ):
            entry = manifest["examples"][i]
            sample = dataset.load_clip(
                entry["dataset_index"],
                entry["scene_index"],
                include_rgb=True,
            )
            batch = encoder.prepare(sample)
            save_atomic(
                dict(
                    **batch,
                    rgb=sample["rgb"],
                    metadata=sample["metadata"],
                    seed=entry["seed"],
                    context_latents=entry["context_latents"],
                ),
                path,
            )
    barrier()
    return manifest


def build_loop(model, adapter, stage, *, steps=50):
    sampler = UniPCSolver(num_inference_steps=steps, shift=5.0)
    if stage == "sft":
        return BidirectionalGenerationLoop(
            model, None, sampler, adapter, guidance_scale=1.0
        )
    if stage in ("cd", "dmd"):
        sampler = CMSolver(
            FlowMatchingScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True),
            [1000, 750, 500, 250],
            warp_denoising_step=True,
        )
    return ARGenerationLoop(
        model, None, adapter, sampler, guidance_scale=1.0, num_frame_per_block=4
    )


def write_video(video, path, *, writer=None, pending=None):
    import imageio.v2 as imageio

    if not torch.isfinite(video).all():
        raise FloatingPointError("Nonfinite preview video")
    video = F.interpolate(
        video.permute(0, 3, 1, 2),
        size=preview_image_size(*video.shape[1:3]),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    pixels = (video.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    options = dict(fps=12, codec="libx264", quality=8, macro_block_size=1)
    if writer is None:
        imageio.mimwrite(str(path), pixels, **options)
    else:
        if pending is None:
            raise ValueError("Async video writes require tracked completion futures")
        pending.append(writer.submit(imageio.mimwrite, str(path), pixels, **options))
    return torch.from_numpy(pixels).float() / 255


@torch.no_grad()
def render_native_previews(
    model,
    adapter,
    encoder,
    examples_dir,
    output_dir,
    *,
    stage,
    step,
    count=16,
    steps=50,
    conditioning,
    self_metrics=False,
):
    rank, world = rank_world()
    if count % world:
        raise ValueError("Each FSDP rank must render the same number of examples")
    output_dir, examples_dir = Path(output_dir), Path(examples_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training = model.training
    device = encoder.device
    loop = build_loop(model, adapter, stage, steps=steps)
    action_label_mode = encoder.action_label_mode
    action_stride_rgb = getattr(encoder, "action_stride_rgb", 4)
    version = preview_version(
        conditioning,
        self_metrics,
        action_label_mode=action_label_mode,
        action_stride_rgb=action_stride_rgb,
        temporal_rope=getattr(model, "temporal_rope", False),
        ar_first_block_context=getattr(adapter, "ar_first_block_context", False),
        action_rebase_mode=getattr(adapter, "rebase_mode", None),
    )
    lpips_model = None
    if self_metrics:
        import lpips

        lpips_model = lpips.LPIPS(net="alex").eval().requires_grad_(False).to(device)
    writer = ThreadPoolExecutor(max_workers=1)
    try:
        model.eval()
        with preserve_random_state(device), torch.autocast(
            device.type, dtype=torch.bfloat16
        ):
            for i in range(rank, count, world):
                # Resume a paused preview without repeating finished cases. All
                # FSDP ranks must skip together to keep forward collectives aligned.
                complete = torch.tensor(
                    int(
                        preview_complete(output_dir / f"{i:02d}.json", version=version)
                    ),
                    device=device,
                )
                if dist.is_initialized():
                    dist.all_reduce(complete, op=dist.ReduceOp.MIN)
                if complete.item():
                    continue
                recipient = torch.load(
                    examples_dir / f"example_{i:02d}.pt", weights_only=True
                )
                donor = torch.load(
                    examples_dir / f"example_{(i + 1) % count:02d}.pt",
                    weights_only=True,
                )
                if getattr(encoder, "single_image_65", False):
                    from .native_single_image import crop_example
                    recipient = crop_example(recipient)
                    donor = crop_example(donor)
                if any(
                    example.get("action_label_mode")
                    != action_label_mode
                    or example.get("action_stride_rgb", 4) != action_stride_rgb
                    for example in (recipient, donor)
                ):
                    raise ValueError(
                        "Self/Transfer preview inputs have incompatible Action labels"
                    )
                pending = []
                gt = recipient["rgb"].float() / 255
                donor_rgb = donor["rgb"].float() / 255
                # Encode CPU media while the next GPU denoising calls run. All
                # tensor resizing/copies stay on the main CUDA thread.
                write_video(
                    gt,
                    output_dir / f"{i:02d}_reference.mp4",
                    writer=writer,
                    pending=pending,
                )
                write_video(
                    donor_rgb,
                    output_dir / f"{i:02d}_donor.mp4",
                    writer=writer,
                    pending=pending,
                )
                clean = recipient["clean_latent"].to(
                    device=device, dtype=torch.bfloat16
                )
                native_actions = recipient["action"].to(device)
                transfer_label = "Transfer (donor actions unchanged)"
                generated = {}
                scores = None
                fixed_latents = (
                    recipient["context_latents"]
                    if stage == "sft"
                    else ar_prefix_latents(conditioning)
                )
                fixed_rgb = prefix_rgb_frames(fixed_latents)
                for mode, action, prefix in generation_cases(
                    stage,
                    native_actions,
                    donor["action"].to(device),
                    clean,
                    context_latents=fixed_latents,
                    action_label_mode=action_label_mode, action_stride_rgb=action_stride_rgb,
                ):
                    torch.manual_seed(recipient["seed"])
                    noise = torch.randn(
                        clean.shape, device=device, dtype=torch.bfloat16
                    )
                    batch = dict(noise=noise, action=action, prompts=[""], initial_latent=prefix)
                    result = generate_batch(loop, [batch])[0]
                    torch.testing.assert_close(
                        result[:, : prefix.shape[1]], prefix, rtol=0, atol=0
                    )
                    video = encoder.decode(result)
                    if mode == "self" and self_metrics:
                        from .native_preview_metrics import self_target_metrics

                        scores = self_target_metrics(video, gt, fixed_rgb, lpips_model)
                    generated[mode] = write_video(
                        video,
                        output_dir / f"{i:02d}_{mode}.mp4",
                        writer=writer,
                        pending=pending,
                    )
                context_times = (
                    np.linspace(0, fixed_rgb - 1, min(6, fixed_rgb))
                    .astype(int)
                    .tolist()
                )
                target_times = np.linspace(fixed_rgb, len(gt) - 1, 6).astype(int).tolist()
                score_label = (
                    f" | PSNR {scores['psnr']:.2f} dB | LPIPS {scores['lpips']:.4f}"
                    if scores
                    else ""
                )
                labeled_grid(
                    [
                        (
                            f"Self: observed {fixed_rgb} RGB / {fixed_latents} latents",
                            gt[context_times],
                        ),
                        ("Self: target ground truth", gt[target_times]),
                        (
                            "Self: targets generated from noise" + score_label,
                            generated["self"][target_times],
                        ),
                    ]
                ).save(output_dir / f"{i:02d}_self.jpg")
                labeled_grid(
                    [
                        (
                            f"Transfer: observed recipient ({fixed_rgb} RGB)",
                            gt[context_times],
                        ),
                        (
                            "Transfer: donor motion reference (not ground truth)",
                            donor_rgb[target_times],
                        ),
                        (
                            f"{transfer_label}: targets generated from noise",
                            generated["transfer"][target_times],
                        ),
                    ]
                ).save(output_dir / f"{i:02d}_transfer.jpg")
                case_path = output_dir / f"{i:02d}.json"
                for future in pending:
                    future.result()
                case_temporary = case_path.with_suffix(".tmp")
                case_temporary.write_text(
                    json.dumps(
                        dict(
                            recipient=recipient["metadata"],
                            donor=donor["metadata"],
                            seed=recipient["seed"],
                            stage=stage,
                            step=step,
                            fixed_prefix_rgb=fixed_rgb,
                            fixed_prefix_latents=fixed_latents,
                            action_rebase_mode=getattr(adapter, "rebase_mode", None),
                            preview_version=version,
                            conditioning="prefix",
                            **(dict(self_metrics=scores) if scores else {}),
                        ),
                        indent=2,
                    )
                )
                case_temporary.replace(case_path)
                print(
                    f"[preview rank={rank}] {i + 1}/{count}: {stage} generation complete",
                    flush=True,
                )
    finally:
        writer.shutdown(wait=True)
        model.train(training)
    barrier()
    if rank == 0:
        make_gallery(output_dir, stage, step, count)
    barrier()


def make_gallery(directory, stage, step, count):
    from .native_preview_video import ensure_comparison_videos

    directory = Path(directory)
    ensure_comparison_videos(directory, stage=stage, step=step, count=count)
    cards = []
    for collection in ("Self", "Transfer"):
        cards.append(f"<h2>{collection}: {count} samples</h2>")
        for index in range(count):
            info = json.loads((directory / f"{index:02d}.json").read_text())
            scores = info.get("self_metrics", {})
            text = (
                f"{info['recipient']['dataset']}: {info['recipient']['scene']} | "
                f"context {info['fixed_prefix_rgb']} RGB / {info['fixed_prefix_latents']} latents"
            )
            if collection == "Self" and scores:
                text += f" | PSNR {scores['psnr']:.2f} dB | LPIPS {scores['lpips']:.4f}"
            cards.append(f"<article><h3>{index + 1}. {html.escape(text)}</h3>")
            modes = [
                (
                    f"{collection.lower()}_paired",
                    (
                        "Ground truth | Self prediction"
                        if collection == "Self"
                        else "Source query | Transfer prediction"
                    ),
                )
            ]
            for mode, label in modes:
                cards.append(
                    f'<figure><figcaption>{label}</figcaption><video controls loop muted preload="none" '
                    f'src="{index:02d}_{mode}.mp4"></video></figure>'
                )
            cards.append(
                f'<a href="{index:02d}_{collection.lower()}.jpg">Frame comparison</a></article>'
            )
    generation_note = (
        "Bidirectional generation from target noise. "
        if stage == "sft"
        else "Autoregressive generation with growing history and a fixed K/V cache. "
    )
    (directory / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Clean-context previews</title>'
        "<style>body{background:#16181d;color:#ddd;font:16px sans-serif;margin:24px}"
        "article{padding:16px;margin:20px 0;background:#22252c}figure{display:inline-block;margin:8px}"
        "video{width:min(100%,832px)}a{color:#9cf}</style>"
        f"<h1>{stage.upper()} / step {step}</h1><p>{generation_note}"
        "Self PSNR and AlexNet LPIPS score only generated target RGB frames. "
        "Fixed sample, direction, context length and noise seed across checkpoints.</p>"
        + "".join(cards)
    )
