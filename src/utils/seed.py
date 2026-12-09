import random
from logging import getLogger

import numpy as np
import torch

logger = getLogger(__name__)


def generate_rng_from_seeds(*seeds) -> np.random.Generator:
    # SeedSequence handles the 'mixing' of integers
    # to ensure independent bitstreams
    ss = np.random.SeedSequence([*seeds])

    # PCG64 is the recommended high-quality bit generator for ML
    # It has better statistical properties than the old Mersenne Twister
    rng = np.random.Generator(np.random.PCG64(ss))
    return rng


def generate_seed(*seeds, max: int= 2**32-1) -> int:
    r"""
    If no seed is provided, randomly generate a seed using os random.
    Otherwise, combine the provided seeds to deterministically generate a seed.
    """
    if len(seeds) == 0:
        seed = (np.random.SeedSequence().entropy % (max+1))
    else:
        seed = generate_rng_from_seeds(*seeds).integers(0, max+1)
    seed = int(seed)
    return seed


def set_seed(*seeds) -> int:
    r"""
    If no seed is provided, randomly generate a seed using os random.
    If one seed is provieded, use that seed.
    If multiple seeds are provided, combine them to deterministically generate a seed.
    """
    if not all([isinstance(s, int) for s in seeds]):
        raise ValueError(f"All seeds must be integers, got {seeds}")

    if len(seeds) == 1:
        seed = seeds[0]
        if not (0 <= seed < 2**32):
            raise ValueError(f"Seed must be between 0 and 2**32 - 1, but {seed} given.")
    else:
        seed = generate_seed(*seeds, max=2**32-1)

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Set random seed to {seed}")
    return seed