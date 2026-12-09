from dataclasses import dataclass

import numpy as np
import torch

from .seed import split_seeds
from .aug import color_jitter, random_gaussian_blur


def proximity_permutation(x):
    """
    Args:
        x: np.ndarray of shape (B, N), each row is a set of integer indices

    Returns:
        np.ndarray of shape (B, N), where each row is a permutation of indices (0..N-1)
        such that x[b, perm[b]] reorders each row of x according to distance to its medoid.
    """
    def process_row(id_row):
        endpoint_dists = np.maximum(np.abs(id_row - np.min(id_row)), np.abs(id_row - np.max(id_row)))
        seed = int(np.sum(id_row))
        rng = np.random.RandomState(seed)
        tiebreaker = rng.random(len(id_row)) * 1e-10
        perm = np.argsort(endpoint_dists + tiebreaker)
        return perm

    return np.array([process_row(id_row) for id_row in x])



@dataclass
class JitterAndBlur:
    p_apply_jit: float = 0.9
    d_bright: float = 0.2
    d_cont: float = 0.2
    d_sat: float = 0.2
    d_hue: float = 0.05
    p_apply_blur: float = 0.3
    min_sigma: float = 0.1
    max_sigma: float = 2.0
    kernel_size: int = 7

    def augment(
        self,
        x: torch.Tensor,
        seeds: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Args:
            x: [*batch, H, W, C] in [0, 1]
            seeds: [*seed_batch], broadcasted from outside.
        Returns:
            [*batch, H, W, C] in [0, 1]
        """
        batch_shape, H, W, _ = x.shape[:-3], x.shape[-3], x.shape[-2], x.shape[-1]
        assert x.shape == (*batch_shape, H, W, 3), f"Expected x shape to be {[*batch_shape, H, W, 3]}, but got {[*x.shape]}."
        assert 0 < len(seeds.shape) <= len(batch_shape)
        assert batch_shape[:len(seeds.shape)] == seeds.shape
        for b in batch_shape[len(seeds.shape):]:
            seeds = split_seeds(seeds, b)  # [*S] -> [*S, b]
        
        jitter_seeds, blur_seeds = split_seeds(seeds, 2).unbind(dim=-1)  # each is [*batch_shape, b]

        x_aug = 2 * x - 1  # [0,1] → [-1,1]
        x_aug = color_jitter(
            jitter_seeds, x_aug,
            p_apply=self.p_apply_jit,
            d_bright=self.d_bright,
            d_cont=self.d_cont,
            d_sat=self.d_sat,
            d_hue=self.d_hue,
        )
        x_aug = random_gaussian_blur(
            blur_seeds, x_aug,
            p=self.p_apply_blur,
            min_sigma=self.min_sigma,
            max_sigma=self.max_sigma,
            kernel_size=self.kernel_size,
        )
        return (x_aug + 1) / 2
