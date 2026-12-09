from typing import Final

import torch
from torch import Tensor, nn
from einops import rearrange


class Patchify(nn.Module):
    gH: Final[int]
    gW: Final[int]
    pH: Final[int]
    pW: Final[int]
    C: Final[int]

    def __init__(self, img_size: int | tuple[int, int] = 256, patch_size: int = 16, in_channels: int = 3):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        H, W = img_size
        if H % patch_size != 0 or W % patch_size != 0:
            raise ValueError(f"img_size {img_size} not divisible by patch_size {patch_size}.")
        self.gH = H // patch_size
        self.gW = W // patch_size
        self.pH = patch_size
        self.pW = patch_size
        self.C = in_channels

        loc = torch.stack(
            torch.meshgrid(
                torch.arange(self.gH, dtype=torch.float32),
                torch.arange(self.gW, dtype=torch.float32),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)  # [P, 2]
        self._loc = nn.Buffer(loc, persistent=False)

    @property
    def flat_dim(self) -> int:
        return self.pH * self.pW * self.C

    @property
    def n_patches(self) -> int:
        return self.gH * self.gW

    def get_loc(self) -> Tensor:
        return self._loc  # [P, 2]

    def forward(self, imgs: Tensor) -> tuple[Tensor, Tensor]:
        """Patchify images and return patch locations.
        Args:
            imgs: [..., H, W, C]
        Returns:
            patches: [..., P, flat_dim]
            loc: [..., P, 2] — integer grid coordinates, same batch shape as patches
        """
        *batch_size, H, W, C = imgs.shape
        x = rearrange(
            imgs,
            "... (gH pH) (gW pW) C -> ... (gH gW) (pH pW C)",
            gH=self.gH, gW=self.gW, pH=self.pH, pW=self.pW, C=self.C,
        )
        loc = self._loc.expand(*batch_size, self.n_patches, 2)  # [..., P, 2]
        return x, loc

    def inverse(self, patches: Tensor) -> Tensor:
        """Unpatchify patches back to images.
        Args:
            patches: [..., P, flat_dim]
        Returns:
            imgs: [..., H, W, C]
        """
        return rearrange(
            patches,
            "... (gH gW) (pH pW C) -> ... (gH pH) (gW pW) C",
            gH=self.gH, gW=self.gW, pH=self.pH, pW=self.pW, C=self.C,
        )
