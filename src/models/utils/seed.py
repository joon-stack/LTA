"""Deterministic seed splitting for data-parallel reproducibility."""

import torch


def split_seeds(seeds: torch.LongTensor, n: int) -> torch.LongTensor:
    """Derive n sub-seeds per element. [*S] -> [*S, n]."""
    # RNG is deliberately CPU-based; transfer the seed vector once instead of
    # synchronizing the GPU separately for every scalar seed.
    flat = seeds.detach().reshape(-1).cpu()
    out = torch.zeros(flat.numel(), n, dtype=torch.long)
    for i in range(flat.numel()):
        g = torch.Generator()
        g.manual_seed(flat[i].item())
        out[i] = torch.randint(0, 2**62, (n,), generator=g)
    return out.reshape(*seeds.shape, n)
