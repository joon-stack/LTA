import torch
from torch import Tensor, nn


class LatentToSO(nn.Module):
    """Learn the inverse-action rotations R used by the decoder on Q/K/V.

    For z_BA = Enc(reference=A, view=B), paper notation defines the forward
    feature action G_BA = R(z_BA).T. This module returns
    R(z) = exp(Omega_code(z)); hence G(z) = exp(-Omega_code(z)).
    These are learned feature actions, not supervised camera pose matrices.
    """

    def __init__(
        self,
        camera_dim: int,
        matrix_dim: int,
        *,
        num_blocks: int,
        raw_E_init_std: float = 0.01,
    ):
        super().__init__()
        self.camera_dim = camera_dim
        self.raw_E = nn.Parameter(torch.empty(num_blocks, camera_dim, matrix_dim, matrix_dim))
        nn.init.normal_(self.raw_E, std=raw_E_init_std)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Released checkpoints store a fixed log_scale buffer of 0 (scale 1),
        # which this module applies implicitly.
        log_scale = state_dict.pop(prefix + "log_scale", None)
        if log_scale is not None and float(log_scale) != 0.0:
            raise ValueError(
                f"{prefix}log_scale={float(log_scale)} in the checkpoint; this code only has scale 1 (log_scale 0)."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.camera_dim:
            raise ValueError(f"Expected latent dim {self.camera_dim}, got {z.shape[-1]}.")
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_f = z.float()
            return torch.linalg.matrix_exp(self.latent_to_omega(z_f))

    def latent_to_omega(self, z: Tensor) -> Tensor:
        """Omega_code(z), the skew-symmetric matrix whose exponential is R(z)."""
        raw_E = self.raw_E.float()
        return torch.einsum("...c,kcij->...kij", z, raw_E - raw_E.transpose(-1, -2))


def apply_tiled_action(x: Tensor, geometry: Tensor) -> Tensor:
    """Left-multiply column features by per-token matrices in d-D blocks.

    x is [batch, heads, tokens, head_dim]; geometry is
    [batch, tokens, blocks, d, d], a separate matrix per block.
    The same matrices are shared across heads. Attention passes R here
    for Q/K/V and R.T for its output; geometry is not necessarily paper G.

    Block k (K = head_dim / d blocks) uses channels k*d ... k*d + d - 1.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected x [B,H,T,C], got {[*x.shape]}.")
    if geometry.ndim != 5:
        raise ValueError(f"Expected geometry [B,T,K,d,d], got {[*geometry.shape]}.")
    B, H, T, C = x.shape
    d = geometry.shape[-1]
    K = geometry.shape[-3]
    if geometry.shape != (B, T, K, d, d):
        raise ValueError(f"Expected geometry [{B},{T},{K},d,d], got {[*geometry.shape]}.")
    if C != K * d:
        raise ValueError(f"Expected head_dim {C} == num_action_blocks {K} * action_matrix_dim {d}.")
    x_blocks = x.reshape(B, H, T, K, d)
    rotation = geometry.to(device=x.device, dtype=x.dtype)
    y = torch.einsum("btkij,bhtkj->bhtki", rotation, x_blocks)
    return y.reshape_as(x)
