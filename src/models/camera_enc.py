from typing import Final

import einops
import torch
from torch import Tensor, nn

from .modules.transformer import MultiviewTransformer


class CameraEnc(nn.Module):
    emb_dim: Final[int]
    camera_dim: Final[int]

    def __init__(
        self,
        patch_dim: int,
        emb_dim: int,
        camera_dim: int,
        n_layers: int,
        *,
        n_cam_tokens: int = 32,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.camera_dim = camera_dim
        self.n_cam_tokens = n_cam_tokens

        self.input_proj = nn.Linear(patch_dim, emb_dim)
        self.mvt = MultiviewTransformer(
            dim=emb_dim,
            n_layers=n_layers,
            final_layer=nn.LayerNorm(emb_dim, bias=False),
        )
        self.cam_tokens = nn.Parameter(torch.randn(n_cam_tokens, emb_dim) * 0.02)
        self.cam_loc = nn.Buffer(torch.zeros(n_cam_tokens, 2))
        self.cam_out = nn.Sequential(
            nn.Linear(2 * emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, camera_dim),
        )

    def forward(
        self,
        x: Tensor,
        loc: Tensor,
        x_ref: Tensor,
        loc_ref: Tensor,
    ) -> Tensor:
        r"""
        Each view is paired with ref independently as a 2-view problem,
        then all pairs are batched together.

        Ordered-pair convention: reference A and view B produce z_BA, the
        latent for the A-to-B action request (destination, source indices).
        This learned vector is not a ground-truth pose. The decoder maps it
        to an attention rotation R_B; do not identify R_B with a physical
        forward transform without also specifying the attention convention.
        The canonical paper forward FEATURE action is G_BA = R_B.T.

        The output is h([f_B,f_A]) - h([f_A,f_A]), where
        both features come from this joint (A,B) pair. It is not a difference
        of independently encoded global poses. Re-encoding (B,A) therefore
        need not yield -z_BA; SO membership alone does not establish that law.

        Args:
            x: [B, V, P, patch_dim] - patchified multiview images
            loc: [B, V, P, 2] - 2D patch locations (integer-valued)
            x_ref: [B, P, patch_dim] - patchified reference view image
            loc_ref: [B, P, 2] - reference view patch locations
        Returns:
            cam: [B, V, camera_dim] - ordered z_view,reference latents.
        """
        x = self.input_proj(2 * x - 1)          # [B, V, P, D]
        x_ref = self.input_proj(2 * x_ref - 1)  # [B, P, D]

        B, V, P, D = x.shape
        R = self.n_cam_tokens

        # -----------------------------------------------------------------------
        # Create 2-view pairs: (ref, view_i) for each view.
        # Reshape into B*V batch of 2-view pairs (as in xfactor-nvs).
        # -----------------------------------------------------------------------
        x_ref_expanded = x_ref[:, None, :, :].expand(-1, V, -1, -1)  # [B, V, P, D]
        loc_ref_expanded = loc_ref[:, None, :, :].expand(-1, V, -1, -1)  # [B, V, P, 2]

        x = torch.stack([x_ref_expanded, x], dim=2)        # [B, V, 2, P, D]
        loc = torch.stack([loc_ref_expanded, loc], dim=2)   # [B, V, 2, P, 2]

        x = x.reshape(B * V, 2, P, D)      # [B*V, 2, P, D]
        loc = loc.reshape(B * V, 2, P, 2)  # [B*V, 2, P, 2]

        # -----------------------------------------------------------------------
        # Append camera tokens
        # -----------------------------------------------------------------------
        cam_tk = einops.repeat(self.cam_tokens, 'R D -> BV two R D', BV=B * V, two=2, R=R, D=D)
        cam_loc = einops.repeat(self.cam_loc, 'R d -> BV two R d', BV=B * V, two=2, R=R)
        x = torch.cat([x, cam_tk], dim=-2)     # [B*V, 2, P+R, D]
        loc = torch.cat([loc, cam_loc], dim=-2) # [B*V, 2, P+R, 2]

        # -----------------------------------------------------------------------
        # Forward through transformer (no masking)
        # -----------------------------------------------------------------------
        x = self.mvt(x, loc)  # [B*V, 2, P+R, D]

        # -----------------------------------------------------------------------
        # Extract camera features from camera tokens
        # -----------------------------------------------------------------------
        # cam token for the target view (view index 1 in the 2-view pair)
        cam = x[:, 1, P:, :].reshape(B, V, R, D)[..., 0, :]        # [B, V, D]
        cam_ref = x[:, 0, P:, :].reshape(B, V, R, D)[..., 0, :]    # [B, V, D]

        cam_forward = self.cam_out(torch.cat([cam, cam_ref], dim=-1))  # [B, V, camera_dim]
        cam_ref_out = self.cam_out(torch.cat([cam_ref, cam_ref], dim=-1))
        cam = cam_forward - cam_ref_out

        return cam  # [B, V, camera_dim]
