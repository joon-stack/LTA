from dataclasses import dataclass

import torch
from torch import Tensor
from einops import rearrange, repeat

def debug() -> bool:
    if torch.compiler.is_compiling():
        return False
    else:
        return __debug__

@dataclass
class RoPE:
    cos: Tensor           # shape: [..., n_heads, L, head_dim]
    sin: Tensor           # shape: [..., n_heads, L, head_dim]

    def __post_init__(self):
        assert self.cos.shape == self.sin.shape, f"cos and sin must have the same shape. Got cos shape {[*self.cos.shape]} and sin shape {[*self.sin.shape]}."

    def apply(self, x: Tensor) -> Tensor:
        if x.size(-1) != self.head_dim:
            raise ValueError(f"Expected head_dim {self.head_dim} but got {x.size(-1)}\ncos shape: {[*self.cos.shape]} | sin shape: {[*self.sin.shape]} | x shape: {[*x.shape]}")
        if x.size(-2) != self.n_tokens:
            raise ValueError(f"Expected n_tokens {self.n_tokens} but got {x.size(-2)}\ncos shape: {[*self.cos.shape]} | sin shape: {[*self.sin.shape]} | x shape: {[*x.shape]}")
        if (x.size(-3) != self.n_heads) and (self.n_heads != 1):
            raise ValueError(f"Expected n_heads {self.n_heads} but got {x.size(-3)}\ncos shape: {[*self.cos.shape]} | sin shape: {[*self.sin.shape]} | x shape: {[*x.shape]}")
        if torch.is_autocast_enabled():
            sin, cos = self.sin.to(dtype=x.dtype), self.cos.to(dtype=x.dtype)
        else:
            sin, cos = self.sin, self.cos
        return  x * cos + self._rotate_half(x) * sin

    @classmethod
    def build(
        cls,
        loc: Tensor,
        head_dim: int,
        *,
        base: float = 10000.0,
        n_heads: int = 1,
    ) -> 'RoPE':
        r"""
        Build RoPE from position coordinates using exponential frequency schedule.

        Frequencies: \omega_i = 1 / base^{2i / D}  for i = 0, ..., n_freqs-1
        where D = head_dim / ndims (frequencies per spatial dimension).

        Args:
            loc: [..., L, ndim]; float position coordinates (integer-valued, e.g. 0,1,...,gH-1).
            head_dim: Head dimension (must be divisible by ndims * 2).
            base: Base for exponential frequency decay. Default 10000.
            n_heads: Number of attention heads for broadcasting.
        Returns:
            RoPE(cos=[..., n_heads, L, head_dim], sin=[..., n_heads, L, head_dim])
        """
        if not loc.is_floating_point():
            raise ValueError(f"loc must be a floating point tensor. Got dtype {loc.dtype}.")

        # -------------------------------------------------------------------
        # parse shape
        # -------------------------------------------------------------------
        L, ndims = loc.shape[-2:]
        n_freqs, rem = divmod(head_dim, ndims * 2)
        assert rem == 0, f"head_dim {head_dim} is not divisible by {ndims}*{2}."

        # -------------------------------------------------------------------
        # compute angular frequencies: 1 / base^(2i/D)
        # -------------------------------------------------------------------
        exponents = torch.arange(n_freqs, device=loc.device, dtype=loc.dtype) / n_freqs
        angular_freqs = 1.0 / (base ** exponents)

        # -------------------------------------------------------------------
        # compute sin, cos.
        # -------------------------------------------------------------------
        angular_freqs = repeat(angular_freqs, 'n_freqs -> (n_freqs two)', n_freqs=n_freqs, two=2)
        angular_freqs = loc[..., None] * angular_freqs # [..., ndims, (n_freqs 2)]
        angular_freqs = rearrange(angular_freqs, '... ndims (n_freqs two) -> ... (ndims n_freqs two)', ndims=ndims, n_freqs=n_freqs, two=2)
        angular_freqs = repeat(angular_freqs, '... L head_dim -> ... n_heads L head_dim', n_heads=n_heads, L=L, head_dim=head_dim)
        cos, sin = angular_freqs.cos(), angular_freqs.sin() # 2 x [..., n_heads, L, head_dim]

        return cls(cos=cos, sin=sin)

    # -----------------------------------------------------------
    # Utils
    # -----------------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.cos.size(-1)
    
    @property
    def n_tokens(self) -> int:
        return self.cos.size(-2)
    
    @property
    def n_heads(self) -> int:
        return self.cos.size(-3)
    
    @property
    def device(self) -> torch.device:
        return self.cos.device
    
    @property
    def dtype(self) -> torch.dtype:
        return self.cos.dtype
    
    @property
    def shape(self) -> torch.Size:
        return self.cos.shape
    
    def to(self, *, device: torch.types.Device = None, dtype: torch.dtype | None = None) -> 'RoPE':
        if device is None:
            device = self.device
        if dtype is None:
            dtype = self.dtype

        return RoPE(
            cos=self.cos.to(device=device, dtype=dtype),
            sin=self.sin.to(device=device, dtype=dtype),
        )
    
    @staticmethod
    def _rotate_half(x: Tensor) -> Tensor:
        x = rearrange(x, '... (d two) -> ... d two', two = 2)
        x1, x2 = x.unbind(dim = -1)
        x = torch.stack((-x2, x1), dim = -1)
        return rearrange(x, '... d two -> ... (d two)')
