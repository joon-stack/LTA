"""Generate one video with a trained 13-frame LTA Wan run.

The first 13 frames of --video are observed. The 64 generated frames follow the
action labels that the run's frozen NVS encoder reads from --action-video (by
default --video itself), as in the Self and Transfer cases of the training
previews. Run from the repository root with the Wan environment, on one GPU.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wan_lta.native_actions import encode_endpoint_actions
from wan_lta.native_data import NativeVideoEncoder
from wan_lta.native_preview import join_transfer_actions, write_video
from wan_lta.native_preview_runtime import generate_batch, load_loop
from wan_lta.native_sampling import NATIVE_IMAGE_SIZE

CLIP_RGB = 77  # 13 observed + 64 generated RGB frames
CONTEXT_RGB = 13
CONTEXT_LATENTS = 4  # the 13 observed RGB frames in the causal Wan VAE


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="Run root written by wan_lta.native_pipeline")
    p.add_argument("--stage", choices=("ar", "cd", "dmd"), help="Default: dmd if finished, else ar")
    p.add_argument("--video", type=Path, required=True, help="Frame folder or video file; at least 77 frames")
    p.add_argument("--action-video", type=Path, help="Clip whose motion drives the generated frames")
    p.add_argument("--out", type=Path, required=True, help="Output .mp4 with the 64 generated frames")
    p.add_argument("--seed", type=int, default=0)
    # The run records absolute paths of the machine that trained it; these replace them.
    p.add_argument("--wan-base", type=Path, help="Wan2.1-T2V-1.3B folder")
    p.add_argument("--empty-prompt", type=Path, help="Encoded empty prompt (assets/empty_prompt.pt)")
    p.add_argument("--vae", type=Path, help="Wan2.1_VAE.pth")
    p.add_argument("--source-run", type=Path, help="NVS run folder with config.json and checkpoint/")
    p.add_argument("--source-checkpoint", help="Checkpoint name under SOURCE_RUN/checkpoint/")
    return p


def load_frame(image, size):
    """Centre crop to a square and resize, as the training data readers do."""
    w, h = image.size
    if (w, h) == (size, size):
        return np.array(image.convert("RGB"))
    if min(w, h) > size * 2 and image.format == "JPEG":
        image.draft("RGB", (size, size))
        image.load()
        w, h = image.size
    if w > h:
        left = (w - h) // 2
        image = image.crop((left, 0, left + h, h))
    elif h > w:
        top = (h - w) // 2
        image = image.crop((0, top, w, top + w))
    return np.array(image.resize((size, size), resample=Image.BILINEAR).convert("RGB"))


def read_clip(path, size=256):
    """The first 77 frames as uint8 [77, size, size, 3]."""
    path = Path(path)
    frames = []
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        for file in files[:CLIP_RGB]:
            frames.append(load_frame(Image.open(io.BytesIO(file.read_bytes())), size))
    else:
        import imageio.v2 as imageio

        with imageio.get_reader(str(path)) as reader:
            for frame in reader:
                frames.append(load_frame(Image.fromarray(frame), size))
                if len(frames) == CLIP_RGB:
                    break
    if len(frames) < CLIP_RGB:
        raise ValueError(f"{path} has {len(frames)} frames; 13 observed + 64 generated need {CLIP_RGB}")
    return torch.from_numpy(np.stack(frames))


def load_run(args, device):
    """The stage's generation loop and the frozen action encoder named in the run's provenance."""
    stage = args.stage or ("dmd" if (args.run / "dmd" / "COMPLETE.json").exists() else "ar")
    directory = args.run / stage
    saved = json.loads((directory / "config.json").read_text())
    complete = json.loads((directory / "COMPLETE.json").read_text())
    cfg = saved["config"]
    dataset = cfg["data"]["dataset"]
    if dataset.get("single_image_65") or not cfg["recipe"]["adapter"].get("ar_first_block_context"):
        raise ValueError("generate.py supports 13-frame runs (AR/CD/DMD with --ar-first-block-context)")
    if list(dataset.get("image_size", NATIVE_IMAGE_SIZE)) != [256, 256]:
        raise ValueError("generate.py supports runs trained with --image-size 256 256")
    if args.wan_base is not None:
        cfg["model"]["_from_pretrained"] = str(args.wan_base)
    if args.empty_prompt is not None:
        cfg["recipe"]["adapter"]["empty_prompt"] = str(args.empty_prompt)
    loop = load_loop(dict(
        checkpoint=str(directory / "model.pt"),
        checkpoint_sha256=complete["model_sha256"],
        saved=saved,
        stage=stage,
    ))
    paths = json.loads((args.run / "provenance.json").read_text())["paths"]
    action_checkpoint = Path(paths["action_checkpoint"])
    encoder = NativeVideoEncoder(
        args.vae or (args.wan_base / "Wan2.1_VAE.pth" if args.wan_base else paths["vae"]),
        args.source_run or action_checkpoint.parent.parent,
        args.source_checkpoint or action_checkpoint.name,
        device,
        image_size=(256, 256),
        action_label_mode=dataset["action_label_mode"],
        action_stride_rgb=dataset.get("action_stride_rgb", 4),
    )
    return loop, encoder, stage


@torch.no_grad()
def encode_clip(encoder, rgb):
    """Clean latents [1,20,16,h,w] and action labels [1,20,...] as the training cache stores them."""
    encoder.activate()
    video = rgb.to(encoder.device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    latent = encoder.encode_normalized_videos(video)
    endpoints = rgb[::4].to(encoder.device).float()[None] / 255
    with torch.autocast(encoder.device.type, dtype=torch.bfloat16):
        action = encode_endpoint_actions(
            encoder.geometry,
            endpoints,
            mode=encoder.action_label_mode,
            batch_size=encoder.geometry_batch_size,
            action_stride_rgb=encoder.action_stride_rgb,
        )[0].cpu()
    return latent, action[None]


@torch.no_grad()
def generate(loop, encoder, clean_latent, actions, donor_actions=None, *, seed=0):
    """Decoded RGB [77,H,W,3] in [0,1]: the training previews' Self case, or Transfer with donor actions."""
    device = encoder.device
    with torch.autocast(device.type, dtype=torch.bfloat16):
        clean = clean_latent.to(device=device, dtype=torch.bfloat16)
        action = actions.to(device)
        if donor_actions is not None:
            action = join_transfer_actions(
                action,
                donor_actions.to(device),
                count=CONTEXT_LATENTS,
                action_label_mode=encoder.action_label_mode,
                action_stride_rgb=encoder.action_stride_rgb,
            )
        torch.manual_seed(seed)
        noise = torch.randn(clean.shape, device=device, dtype=torch.bfloat16)
        batch = dict(noise=noise, action=action, prompts=[""], initial_latent=clean[:, :CONTEXT_LATENTS])
        result = generate_batch(loop, [batch])[0]
        return encoder.decode(result)


def main():
    args = parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("generate.py needs a CUDA GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    loop, encoder, stage = load_run(args, device)
    clean_latent, actions = encode_clip(encoder, read_clip(args.video))
    donor_actions = None
    if args.action_video is not None:
        _, donor_actions = encode_clip(encoder, read_clip(args.action_video))
    video = generate(loop, encoder, clean_latent, actions, donor_actions, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_video(video[CONTEXT_RGB:], args.out)
    print(f"Saved {args.out} ({stage}, {CLIP_RGB - CONTEXT_RGB} generated frames)")


if __name__ == "__main__":
    main()
