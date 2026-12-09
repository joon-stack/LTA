from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .norm import RMSNorm
from .rope import RoPE
from .lta import apply_tiled_action


def autocast(x: Tensor) -> Tensor:
    if torch.is_autocast_enabled(device_type=x.device.type):
        return torch.amp.autocast_mode._cast(x, device_type=x.device.type, dtype=torch.get_autocast_dtype(device_type=x.device.type))
    else:
        return x


def debug() -> bool:
    if torch.compiler.is_compiling():
        return False
    else:
        return __debug__


class AttentionResidual(nn.Module):
    dim: Final[int]
    head_dim: Final[int]
    n_heads: Final[int]

    def __init__(
        self,
        dim: int,
        *,
        head_dim: int | None = None,
        n_heads: int | None = None,
        output_layer: nn.Module | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = min(128, max(dim // 16, 64)) if head_dim is None else head_dim
        self.n_heads = dim // self.head_dim if n_heads is None else n_heads

        self.input_norm = nn.LayerNorm(dim, bias=False)
        self.qnorm = RMSNorm(dim=self.head_dim)
        self.knorm = RMSNorm(dim=self.head_dim)
        self.vnorm = nn.Identity()
        self.qkv = nn.Linear(dim, self.head_dim * self.n_heads * 3, bias=False)
        self.proj = nn.Linear(self.head_dim * self.n_heads, dim, bias=False)
        self.output_layer = output_layer if output_layer is not None else nn.Identity()

    def forward(
        self,
        x: Tensor,
        *,
        rope: RoPE | None = None,
        action_geometry: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x: [B, T, D]
            action_geometry: R [B, T, d, d] or [B, T, K, d, d].
                Paper forward actions are G_i = R_i.T. Q/K normalization
                and spatial RoPE precede R; V gets R without spatial RoPE.
                The output inverse R_i.T precedes the output projection.
                Scores and value transport both use G_i @ G_j.T.
        Returns:
            out: [B, T, D]
        """
        B, T, D = x.shape
        if D != self.dim:
            raise ValueError(f"{[*x.shape]} != [B, T, {self.dim}]")

        qkv: Tensor = self.qkv(self.input_norm(x))
        qkv = qkv.view(B, T, self.n_heads, 3 * self.head_dim).transpose(1, 2)  # [B, n_heads, T, 3*head_dim]
        q, k, v = qkv.chunk(3, dim=-1)  # 3x [B, n_heads, T, head_dim]
        q, k, v = self.qnorm(q), self.knorm(k), self.vnorm(v)
        if rope is not None:
            q = rope.apply(q)
            k = rope.apply(k)
        if action_geometry is not None:
            # Column features: pair scores contain R_i.T @ R_j. The output
            # inverse below gives the same pair operator for value transport.
            # A common LEFT rotation of all R_i therefore preserves attention.
            q = apply_tiled_action(q, action_geometry)
            k = apply_tiled_action(k, action_geometry)
            v = apply_tiled_action(v, action_geometry)
        if debug():
            assert q.shape == k.shape == v.shape == (B, self.n_heads, T, self.head_dim)

        q, k, v = autocast(q.contiguous()), autocast(k.contiguous()), autocast(v.contiguous())
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v)  # [B, n_heads, T, head_dim]
        if action_geometry is not None:
            out = apply_tiled_action(out, action_geometry.transpose(-1, -2))
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)  # [B, T, D]
        out = self.proj(out)

        return self.output_layer(out)
