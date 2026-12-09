from typing import Final

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from einops import rearrange

from .norm import LayerScale
from .attention import AttentionResidual, RoPE
from .mlp import MlpResidual


def debug() -> bool:
    if torch.compiler.is_compiling():
        return False
    else:
        return __debug__


class MvtBlock(nn.Module):
    dim: Final[int]
    head_dim: Final[int]

    def __init__(
        self,
        dim: int,
        *,
        layerscale: float | None = 0.02,
    ):
        super().__init__()
        def _LayerScale() -> nn.Module | LayerScale:
            if layerscale is None:
                return None
            else:
                return LayerScale(dim, init_value=float(layerscale))

        self.frame_attn = AttentionResidual(dim=dim, output_layer=_LayerScale())
        self.mv_attn = AttentionResidual(dim=dim, output_layer=_LayerScale())
        self.mlp = MlpResidual(dim=dim, output_layer=_LayerScale())

        self.dim = dim
        self.head_dim = self.frame_attn.head_dim

    def forward(
        self,
        x: Tensor,
        V: int,
        *,
        rope_frame: RoPE,
        rope_mv: RoPE,
        action_geometry: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x: [B, V*P, D]
            V: number of views (for reshaping)
            action_geometry: Q/K/V rotations R [B, V*P, K, d, d], applied only
                in multi-view attention.
        Returns:
            out: [B, V*P, D]
        """
        B, L, D = x.shape
        P = L // V

        # Frame attention: each view attends within itself. Action geometry is view-relative,
        # so it is intentionally applied only in multi-view attention.
        x_frame = x.view(B * V, P, D)
        x = x + self.frame_attn(x_frame, rope=rope_frame).view(B, L, D)

        # Multi-view attention: all views attend to each other.
        x = x + self.mv_attn(x, rope=rope_mv, action_geometry=action_geometry)

        x = x + self.mlp(x)

        return x


class MultiviewTransformer(nn.Module):
    dim: Final[int]
    head_dim: Final[int]
    n_layers: Final[int]

    def __init__(
        self,
        dim: int,
        n_layers: int,
        *,
        final_layer: nn.Module | None = None,
    ):
        super().__init__()
        if not (n_layers > 0):
            raise ValueError(f"Expected n_layers > 0, got {n_layers}.")
        self.layers = nn.ModuleList([
            MvtBlock(dim=dim, layerscale=0.02) for _ in range(n_layers)
        ])
        self.final_layer = final_layer if final_layer is not None else nn.Identity()

        self.dim = dim
        self.n_layers = len(self.layers)
        self.head_dim = self.layers[0].head_dim

    def forward(
        self,
        x: Tensor,
        loc: Tensor,
        *,
        action_geometry: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x: [B, V, P, D]
            loc: [B, V, P, 2]
            action_geometry: Q/K/V rotations R [B, V, K, d, d]. Each view's R
                is repeated over its patches and reused in every multi-view
                layer and attention head.
        Returns:
            x: [B, V, P, D]
        """
        B, V, P, D = x.shape
        assert D == self.dim, f"Expected input feature dimension {self.dim}, got {D}."

        x = rearrange(x, 'B V P D -> B (V P) D', B=B, V=V, P=P, D=D)
        rope_frame, rope_mv = self.build_ropes(loc)

        action_geometry_mv = None
        if action_geometry is not None:
            d = action_geometry.shape[-1]
            if self.head_dim % d != 0:
                raise ValueError(f"Expected head_dim {self.head_dim} divisible by action_matrix_dim {d}.")
            K = action_geometry.shape[-3]
            if action_geometry.shape != (B, V, K, d, d):
                raise ValueError(f"Expected action_geometry [{B}, {V}, K, d, d], got {[*action_geometry.shape]}.")
            if self.head_dim != K * d:
                raise ValueError(
                    f"Expected head_dim {self.head_dim} == num_action_blocks {K} * action_matrix_dim {d}."
                )
            action_geometry_mv = action_geometry[:, :, None].expand(-1, -1, P, -1, -1, -1).reshape(B, V * P, K, d, d)

        x = self._ckpt_forward(x, V=V, rope_frame=rope_frame, rope_mv=rope_mv, action_geometry=action_geometry_mv)
        x = self.final_layer(x)
        x = rearrange(x, 'B (V P) D -> B V P D', B=B, V=V, P=P, D=D)
        return x

    def build_ropes(self, loc: Tensor) -> tuple[RoPE, RoPE]:
        """Frame and multi-view RoPEs from loc [B, V, P, 2].

        Different batch elements can have different spatial subsets after
        group selection.
        """
        B, V, P, _ = loc.shape
        loc_frame = rearrange(loc, 'B V P d -> (B V) P d', B=B, V=V, P=P)  # [B*V, P, 2]
        loc_mv = rearrange(loc, 'B V P d -> B (V P) d', B=B, V=V, P=P)     # [B, V*P, 2]
        rope_frame = RoPE.build(loc_frame, head_dim=self.head_dim)  # [B*V, nh, P, hd]
        rope_mv = RoPE.build(loc_mv, head_dim=self.head_dim)        # [B, nh, V*P, hd]
        return rope_frame, rope_mv

    def _ckpt_forward(self, x, V, rope_frame, rope_mv, action_geometry) -> Tensor:
        for layer in self.layers:
            if action_geometry is None:
                def _forward(x, layer=layer):
                    return layer(x=x, V=V, rope_frame=rope_frame, rope_mv=rope_mv)
                x = checkpoint(_forward, x, use_reentrant=False)
            else:
                def _forward(x, action_geometry, layer=layer):
                    return layer(x=x, V=V, rope_frame=rope_frame, rope_mv=rope_mv, action_geometry=action_geometry)
                x = checkpoint(_forward, x, action_geometry, use_reentrant=False)
        return x
