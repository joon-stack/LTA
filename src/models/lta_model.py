from typing import Callable

import einops
import torch
from torch import Tensor, nn
from einops.layers.torch import Rearrange

from .modules.embed import Patchify
from .camera_enc import CameraEnc
from .dec import Decoder


class LTA(nn.Module):
    def __init__(
        self,
        camera_dim: int = 256,
        emb_dim: int = 1024,
        n_enc_layers: int = 8,
        n_dec_layers: int = 8,
        *,
        img_size: int | tuple[int, int] = 256,
        patch_size: int = 16,
        action_matrix_dim: int = 16,
        raw_E_init_std: float = 0.01,
        compile: bool = False,
    ):
        super().__init__()

        self.camera_dim = camera_dim
        self.emb_dim = emb_dim

        self.patchify = Patchify(img_size=img_size, patch_size=patch_size, in_channels=3)
        self.unpatchify = Rearrange(
            "... (gH gW) (pH pW C) -> ... (gH pH) (gW pW) C",
            gH=self.patchify.gH, gW=self.patchify.gW,
            pH=self.patchify.pH, pW=self.patchify.pW, C=self.patchify.C,
        )

        self.camera_enc = CameraEnc(
            patch_dim=self.patchify.flat_dim,
            emb_dim=emb_dim,
            camera_dim=camera_dim,
            n_layers=n_enc_layers,
        )

        self.dec = Decoder(
            patch_dim=self.patchify.flat_dim,
            emb_dim=emb_dim,
            camera_dim=camera_dim,
            n_layers=n_dec_layers,
            action_matrix_dim=action_matrix_dim,
            raw_E_init_std=raw_E_init_std,
            img_size=img_size,
            patch_size=patch_size,
        )

        if compile:
            self._encode_train = torch.compile(self._encode_train, fullgraph=True, dynamic=False)
            self._decode_train_view_with_geometry = torch.compile(
                self._decode_train_view_with_geometry, fullgraph=True, dynamic=False,
            )

        # ---------------------------------------------------------------------------------
        # Augmentation Group IDs
        # ---------------------------------------------------------------------------------
        gH, gW = self.patchify.gH, self.patchify.gW
        if gH % 2 != 0 or gW % 2 != 0:
            raise ValueError(f"Expected gH and gW to be even, but got gH={gH} and gW={gW}.")
        aug_group_id = torch.zeros((4, gH, gW), dtype=torch.long)
        aug_group_id[1, :gH // 2] = 1
        aug_group_id[1, gH // 2:] = 2
        aug_group_id[2, :, :gW // 2] = 1
        aug_group_id[2, :, gW // 2:] = 2
        aug_group_id[3, :gH // 2, :gW // 2] = 1
        aug_group_id[3, gH // 2:, gW // 2:] = 1
        aug_group_id[3, :gH // 2, gW // 2:] = 2
        aug_group_id[3, gH // 2:, :gW // 2] = 2
        self.aug_group_id = nn.Buffer(aug_group_id.reshape(4, gH * gW), persistent=False)

    @property
    def patch_dim(self) -> int:
        return self.patchify.flat_dim

    # ================================================================================
    # Train Methods
    # ================================================================================
    def forward(
        self,
        ref_image: Tensor,
        ctxt_images: Tensor,
        trgt_images: Tensor,
        aug_pattern_id: Tensor,
        *,
        pose_aug: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, Tensor]:
        B, Vc, H, W, C = ctxt_images.shape
        _, Vt, _, _, _ = trgt_images.shape
        assert trgt_images.shape == (B, Vt, H, W, C)
        assert ref_image.shape == (B, H, W, C)
        if aug_pattern_id.dtype != torch.long:
            raise ValueError(f"Expected aug_pattern_id dtype torch.long, got {aug_pattern_id.dtype}.")
        if aug_pattern_id.shape != (B,):
            raise ValueError(f"Expected aug_pattern_id shape [{B}], got {[*aug_pattern_id.shape]}.")

        # ===============================================================================
        # Augmentation
        # ===============================================================================
        images_cam = torch.cat([ctxt_images, trgt_images], dim=1)                         # [B, Vc+Vt, H, W, C]
        images_ref = einops.repeat(ref_image, 'B H W C -> B V H W C', V=Vc + Vt)         # [B, Vc+Vt, H, W, C]
        if pose_aug is not None:
            images_cam = pose_aug(images_cam)
            images_ref = pose_aug(images_ref)

        # ===============================================================================
        # Patchify
        # ===============================================================================
        x_cam, loc = self.patchify(images_cam)      # [B, Vc+Vt, P, pD]
        x_ref, _   = self.patchify(images_ref)       # [B, Vc+Vt, P, pD]
        x_orig, _  = self.patchify(torch.cat([ctxt_images, trgt_images], dim=1))
        _, _, P, pD = x_cam.shape

        # ===============================================================================
        # Group selection
        # ===============================================================================
        aug_group_id = self.aug_group_id[aug_pattern_id]                                  # [B, P]
        gid = aug_group_id[:, None, :].expand(-1, Vc + Vt, -1).contiguous()               # [B, Vc+Vt, P]

        def select(val, Pg):
            mask = gid == val
            return (
                x_cam[mask].reshape(-1, Vc + Vt, Pg, pD),
                x_ref[mask].reshape(-1, Vc + Vt, Pg, pD),
                x_orig[mask].reshape(-1, Vc + Vt, Pg, pD),
                loc[mask].reshape(-1, Vc + Vt, Pg, 2),
            )

        xc0, xr0, xo0, l0 = select(0, P)
        xc1, xr1, xo1, l1 = select(1, P // 2)
        xc2, xr2, xo2, l2 = select(2, P // 2)

        # ===============================================================================
        # Encode Camera (3 calls)
        # ===============================================================================
        # Each view x is encoded as z_xA against the reference A.
        cam0, cam1, cam2 = self._encode_train(
            xc0, l0, xr0, xc1, l1, xr1, xc2, l2, xr2,
        )

        ret = {
            "images_cam_enc": images_cam.detach(),
            "images_ref_cam_enc": images_ref.detach(),
        }

        # ===============================================================================
        # Decode (3 calls with camera swap)
        # ===============================================================================
        x0_hat, x1_hat, x2_hat = self._decode_train(
            xo0[:, :Vc], l0[:, :Vc], cam0[:, :Vc], l0[:, Vc:], cam0[:, Vc:],
            xo1[:, :Vc], l1[:, :Vc], cam1[:, :Vc], l1[:, Vc:], cam1[:, Vc:],
            xo2[:, :Vc], l2[:, :Vc], cam2[:, :Vc], l2[:, Vc:], cam2[:, Vc:],
        )

        # ===============================================================================
        # Merge
        # ===============================================================================
        gid_trgt = gid[:, Vc:]  # [B, Vt, P]
        xhat = torch.zeros(B, Vt, P, pD, device=x_orig.device, dtype=x_orig.dtype)
        xhat[gid_trgt == 0] = x0_hat.to(xhat.dtype).reshape(-1, pD)
        xhat[gid_trgt == 1] = x1_hat.to(xhat.dtype).reshape(-1, pD)
        xhat[gid_trgt == 2] = x2_hat.to(xhat.dtype).reshape(-1, pD)
        ret["xhat"] = self.unpatchify(xhat)

        return ret

    def _cam_enc_batched(self, x_views: Tensor, loc: Tensor, x_refs: Tensor) -> Tensor:
        """Encode z_view,reference for each ordered (reference, view) pair."""
        B, V, P, pD = x_views.shape
        if B == 0:
            # Some distributed batch partitions contain no samples in this
            # augmentation group. CUDA SDPA does not accept an empty batch.
            return x_views.new_empty((0, V, self.camera_dim))
        cam = self.camera_enc(
            x_views.reshape(B * V, 1, P, pD),
            loc.reshape(B * V, 1, P, 2),
            x_refs.reshape(B * V, P, pD),
            loc.reshape(B * V, P, 2),
        )
        return cam.reshape(B, V, self.camera_dim)

    def _encode_train(self, xc0, l0, xr0, xc1, l1, xr1, xc2, l2, xr2):
        cam0 = self._cam_enc_batched(xc0, l0, xr0)
        cam1 = self._cam_enc_batched(xc1, l1, xr1)
        cam2 = self._cam_enc_batched(xc2, l2, xr2)
        return cam0, cam1, cam2

    def _default_action_context_geometry(self, cam_ctxt: Tensor) -> Tensor:
        B, Vc, _ = cam_ctxt.shape
        d = self.dec.action_matrix_dim
        K = self.dec.action_blocks_per_head
        eye = torch.eye(d, device=cam_ctxt.device, dtype=cam_ctxt.dtype)
        anchor_geom = eye.view(1, 1, 1, d, d).expand(B, 1, K, d, d)
        if Vc == 1:
            return anchor_geom
        return torch.cat([anchor_geom, self.dec.latent_to_action_geometry(cam_ctxt[:, 1:])], dim=1)

    def _decode_train_view_with_geometry(self, xc, lc, cc, lt, ct, gc, gt):
        if xc.shape[0] == 0:
            return xc.new_empty((0, ct.shape[1], lt.shape[2], xc.shape[-1]))
        return self.dec(
            x_ctxt=xc, loc_ctxt=lc, cam_ctxt=cc, loc_trgt=lt, cam_trgt=ct,
            action_geom_ctxt=gc, action_geom_trgt=gt,
        )

    def _decode_train_group(self, xc, lc, cc, lt, ct):
        if xc.shape[0] == 0:
            return xc.new_empty((0, ct.shape[1], lt.shape[2], xc.shape[-1]))
        action_geom_ctxt = self._default_action_context_geometry(cc)
        action_geom_trgt = self.dec.latent_to_action_geometry(ct)
        xhat = [
            self._decode_train_view_with_geometry(
                xc, lc, cc,
                lt[:, view_idx:view_idx + 1], ct[:, view_idx:view_idx + 1],
                action_geom_ctxt, action_geom_trgt[:, view_idx:view_idx + 1],
            )
            for view_idx in range(ct.shape[1])
        ]
        return torch.cat(xhat, dim=1)

    def _decode_train(
        self,
        x0c, l0c, c0c, l0t, c0t,
        x1c, l1c, c1c, l1t, c1t,
        x2c, l2c, c2c, l2t, c2t,
    ):
        x0_hat = self._decode_train_group(x0c, l0c, c0c, l0t, c0t)
        x1_hat = self._decode_train_group(x1c, l1c, c2c, l1t, c2t)  # SWAP
        x2_hat = self._decode_train_group(x2c, l2c, c1c, l2t, c1t)  # SWAP
        return x0_hat, x1_hat, x2_hat

    # ================================================================================
    # Eval Methods
    # ================================================================================
    def encode_camera(self, images: Tensor, images_ref: Tensor) -> Tensor:
        B, V, H, W, C = images.shape
        x, loc = self.patchify(images)
        x_ref, _ = self.patchify(images_ref)
        x_ref = x_ref[:, None, :, :].expand(-1, V, -1, -1)
        return self._cam_enc_batched(x, loc, x_ref)

    def render(self, ctxt_images, trgt_images, ctxt_ref_image, trgt_ref_image):
        Bc, Vc, H, W, C = ctxt_images.shape
        Bt, Vt, _, _, _ = trgt_images.shape
        B = max(Bc, Bt)
        if Bc != Bt and Bc != 1 and Bt != 1:
            raise ValueError(f"Bc={Bc} and Bt={Bt} must be broadcastable.")

        cam_ctxt = self.encode_camera(ctxt_images, ctxt_ref_image).expand(B, -1, -1)
        cam_trgt = self.encode_camera(trgt_images, trgt_ref_image).expand(B, -1, -1)

        x_ctxt, loc_ctxt = self.patchify(ctxt_images.expand(B, -1, -1, -1, -1))
        _, loc_trgt = self.patchify(trgt_images.expand(B, -1, -1, -1, -1))

        xferred = self.dec(x_ctxt=x_ctxt, loc_ctxt=loc_ctxt, cam_ctxt=cam_ctxt, loc_trgt=loc_trgt, cam_trgt=cam_trgt)
        return self.unpatchify(xferred)
