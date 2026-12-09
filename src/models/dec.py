from typing import Final

import einops
import torch
from torch import Tensor, nn

from .modules.lta import LatentToSO
from .modules.transformer import MultiviewTransformer
from .modules.mlp import MLP2


class Decoder(nn.Module):
    emb_dim: Final[int]
    camera_dim: Final[int]

    def __init__(
        self,
        patch_dim: int,
        emb_dim: int,
        camera_dim: int,
        n_layers: int,
        *,
        img_size: int | tuple[int, int] = 256,
        patch_size: int = 16,
        action_matrix_dim: int = 16,
        raw_E_init_std: float = 0.01,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.camera_dim = camera_dim
        self.patch_dim = patch_dim
        self.action_matrix_dim = action_matrix_dim

        self.mvt = MultiviewTransformer(
            dim=emb_dim,
            n_layers=n_layers,
            final_layer=nn.LayerNorm(emb_dim),
        )
        if self.mvt.head_dim % action_matrix_dim != 0:
            raise ValueError(
                f"Expected decoder head_dim {self.mvt.head_dim} divisible by action_matrix_dim {action_matrix_dim}."
            )
        self.action_blocks_per_head = self.mvt.head_dim // action_matrix_dim
        self.ctxt_patch_proj = MLP2(patch_dim, out_dim=emb_dim)
        self.target_query = nn.Parameter(torch.empty(1, 1, 1, emb_dim))
        nn.init.normal_(self.target_query, std=0.02)
        self.latent_to_so = LatentToSO(
            camera_dim=camera_dim,
            matrix_dim=action_matrix_dim,
            num_blocks=self.action_blocks_per_head,
            raw_E_init_std=raw_E_init_std,
        )

        self.out_proj = nn.Sequential(
            nn.Linear(emb_dim, patch_dim),
            nn.Sigmoid(),
        )

    def latent_to_action_geometry(self, cam: Tensor) -> Tensor:
        """Map an ordered-pair latent to the rotation used on Q/K/V.

        This returns the existing learned R, with no extra transpose. The
        decoder applies R to features and R.T after attention. It is not an
        API promise that R is a physical reference-to-view pose matrix.
        In paper notation z_BA = Enc(A, B) and G_BA = R(z_BA).T. All
        action_geom_* overrides also take R, never the forward G directly.
        """
        return self.latent_to_so(cam)

    def forward(
        self,
        x_ctxt: Tensor,
        loc_ctxt: Tensor,
        cam_ctxt: Tensor,
        loc_trgt: Tensor,
        cam_trgt: Tensor,
        *,
        action_geom_ctxt: Tensor | None = None,
        action_geom_trgt: Tensor | None = None,
    ) -> Tensor:
        r"""
        Args:
            x_ctxt: [B, Vc, P, patch_dim] - patchified context view images
            loc_ctxt: [B, Vc, P, 2] - context view patch 2D locations
            cam_ctxt: [B, Vc, camera_dim] - context view camera encodings (per-view)
            loc_trgt: [B, Vt, P, 2] - target view patch 2D locations
            cam_trgt: [B, Vt, camera_dim] - target view camera encodings (per-view)
            action_geom_ctxt: [B, Vc, K, d, d] - optional
                context Q/K/V rotation R override
            action_geom_trgt: [B, Vt, K, d, d] - optional
                target Q/K/V rotation R override
                (d=action_matrix_dim; K=head_dim/d).
                Overrides take precedence over the corresponding cam latents.
        Returns:
            recon: [B, Vt, P, patch_dim] - reconstructed target view patches
        """
        x_ctxt = 2 * x_ctxt - 1  # normalize to [-1, 1]
        B, Vc, P, pD = x_ctxt.shape
        D = self.emb_dim
        _, Vt, _, _ = loc_trgt.shape

        x_ctxt = self.ctxt_patch_proj(x_ctxt)  # [B, Vc, P, D]
        x_trgt = self.target_query.to(dtype=x_ctxt.dtype, device=x_ctxt.device).expand(B, Vt, P, D)

        def validate_action_geometry(name: str, geom: Tensor, views: int):
            d = self.action_matrix_dim
            expected = (B, views, self.action_blocks_per_head, d, d)
            if geom.shape != expected:
                raise ValueError(f"Expected {name} {list(expected)}, got {[*geom.shape]}.")

        if action_geom_trgt is None:
            action_geom_trgt = self.latent_to_action_geometry(cam_trgt)
        else:
            validate_action_geometry("action_geom_trgt", action_geom_trgt, Vt)

        if action_geom_ctxt is None and Vc > 1:
            d = self.action_matrix_dim
            K = self.action_blocks_per_head
            eye = torch.eye(d, device=cam_ctxt.device, dtype=cam_ctxt.dtype)
            anchor_geom = eye.view(1, 1, 1, d, d).expand(B, 1, K, d, d)
            action_geom_ctxt = torch.cat([anchor_geom, self.latent_to_action_geometry(cam_ctxt[:, 1:])], dim=1)
        elif action_geom_ctxt is not None:
            validate_action_geometry("action_geom_ctxt", action_geom_ctxt, Vc)

        d = action_geom_trgt.shape[-1]
        K = action_geom_trgt.shape[-3]
        if action_geom_ctxt is None:
            eye = torch.eye(d, device=action_geom_trgt.device, dtype=action_geom_trgt.dtype)
            action_geom_ctxt = eye.view(1, 1, 1, d, d).expand(B, Vc, K, d, d)
        action_geometry = torch.cat([
            einops.repeat(action_geom_ctxt, 'B Vc K d1 d2 -> B Vt Vc K d1 d2', B=B, Vt=Vt, Vc=Vc),
            action_geom_trgt[:, :, None],
        ], dim=-4).reshape(B * Vt, Vc + 1, K, d, d)

        # -----------------------------------------------------------------------
        # LVSM-style decoding: repeat context views for each target view
        # -----------------------------------------------------------------------
        x = torch.cat([
            einops.repeat(x_ctxt, 'B Vc P D -> B Vt Vc P D', B=B, Vt=Vt, Vc=Vc, P=P, D=D),
            einops.repeat(x_trgt, 'B Vt P D -> B Vt 1 P D', B=B, Vt=Vt, P=P, D=D),
        ], dim=-3)  # [B, Vt, Vc+1, P, D]

        loc = torch.cat([
            einops.repeat(loc_ctxt, 'B Vc P d -> B Vt Vc P d', B=B, Vt=Vt, Vc=Vc, P=P),
            einops.repeat(loc_trgt, 'B Vt P d -> B Vt 1 P d', B=B, Vt=Vt, P=P),
        ], dim=-3)  # [B, Vt, Vc+1, P, 2]

        # -----------------------------------------------------------------------
        # Forward through transformer
        # -----------------------------------------------------------------------
        x = self.mvt(
            x.view(B * Vt, Vc + 1, P, D),
            loc=loc.view(B * Vt, Vc + 1, P, 2),
            action_geometry=action_geometry,
        ).view(B, Vt, Vc + 1, P, D)

        x = x[:, :, -1, :, :]  # [B, Vt, P, D] — target view tokens
        recon = self.out_proj(x)  # [B, Vt, P, patch_dim]

        return recon
