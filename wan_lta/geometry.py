"""Frozen, destination-first LTA encoder geometry; no new latent bottleneck."""

import torch
from torch import nn


class FrozenGeometry(nn.Module):
    def __init__(self, source):
        super().__init__()
        if source.camera_dim != 256:
            raise ValueError("Expected the 256D LTA encoder representation")
        if source.dec.action_matrix_dim != 16 or not hasattr(source.dec, "latent_to_so"):
            raise ValueError("Expected a 256D / SO(16) source representation")
        self.patchify = source.patchify
        self.camera_enc = source.camera_enc
        self.latent_to_so = source.dec.latent_to_so
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode_latents(self, views, reference):
        # RGB [B,V,H,W,3] in [0,1]; reference [B,H,W,3].
        x, loc = self.patchify(views)
        ref, _ = self.patchify(reference)
        b, v, p, d = x.shape
        cam = self.camera_enc(
            x.reshape(b * v, 1, p, d),
            loc.reshape(b * v, 1, p, 2),
            ref[:, None].expand(-1, v, -1, -1).reshape(b * v, p, d),
            loc.reshape(b * v, p, 2),
        ).reshape(b, v, 256)
        return cam

    @torch.no_grad()
    def forward(self, views, reference):
        # Keep the source SO implementation's own precision policy.
        return self.latent_to_so(self.encode_latents(views, reference)).float()


def load_geometry(source_run, checkpoint, device):
    from src.utils.load_model import load_eval_model

    source, config, path = load_eval_model(source_run, checkpoint, device)
    return FrozenGeometry(source), config, str(path)
