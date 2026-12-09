"""Reproducible clean-prefix SFT sampling, independent of diffusion noise RNG."""

import torch

from .upstream import enable_minwm

enable_minwm()
from minwm.processors.base import BatchPreprocessor  # noqa: E402
from minwm.sampling.schedulers import FlowMatchingScheduler  # noqa: E402

CONTEXT_PREVIEW_VERSION = "native-context-sft-v1"


class CleanContextScheduler(FlowMatchingScheduler):
    """Reserve t=0 for exact observations; retain every positive-noise lookup."""

    def sigma_for(self, timestep):
        sigma = super().sigma_for(timestep)
        return torch.where(timestep == 0, 0, sigma)


def context13_policy(args):
    """The 13-RGB observation policy of a context13 SFT or AR stage, or None."""
    modes = {stage: getattr(args, f"{stage}_context13_mode", None) for stage in ("sft", "ar")}
    if not any(modes.values()):
        return None
    mode = modes.get(args.stage)
    if (
        mode is None
        or sum(value is not None for value in modes.values()) != 1
        or getattr(args, f"{args.stage}_init_sft_export", None) is None
        or getattr(args, "single_image_65", False)
        or args.ar_first_block_context != (args.stage == "ar")
        or (args.context_min_latents, args.context_max_latents) != (4, 4)
    ):
        raise ValueError("Context13 adaptation requires SFT/AR from an explicit SFT export, fixed prefix4 and unchanged actions")
    return dict(mode=mode, observed_rgb=13, inference="full13")


def validate_context_options(min_latents, max_latents):
    if min_latents != max_latents or not 1 <= min_latents <= 19:
        raise ValueError("Context must be one fixed length of 1..19 latents")


def prefix_rgb_frames(latents):
    if not 1 <= latents <= 20:
        raise ValueError("A native prefix must contain 1..20 latents")
    return 1 + 4 * (latents - 1)


def ar_prefix_latents(conditioning, block_size=4):
    """Choose the shortest native AR prefix covered by the SFT context range."""
    if conditioning["min_latents"] == conditioning["max_latents"] == 1:
        return 1
    count = ((conditioning["min_latents"] + block_size - 1) // block_size) * block_size
    if count > conditioning["max_latents"]:
        raise ValueError("The SFT context range must include a whole AR block prefix")
    return count


class RandomPrefixConditioning(BatchPreprocessor):
    """After FlowNoise, restore observed latents and supervise only the suffix.

    The prefix length is fixed. Saved configs name this class and pass all three arguments.
    """

    def __init__(self, min_latents, max_latents, seed=1):
        validate_context_options(min_latents, max_latents)
        self.count = min_latents

    def __call__(self, batch, device):
        clean = batch["clean_latent"]
        if clean.shape[0] != 1 or clean.shape[1] not in (17, 20):
            raise ValueError("Native prefix SFT expects microbatch 1 and 17 or 20 latents")
        target = torch.arange(clean.shape[1], device=device)[None] >= self.count
        mask = target[:, :, None, None, None]
        batch["noisy"] = torch.where(mask, batch["noisy"], clean)
        batch["timestep"] = torch.where(target, batch["timestep"], 0)
        batch["loss_mask"] = mask
        batch["context_latents"] = self.count
        return batch
