import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm) from https://arxiv.org/abs/1910.07467.
    Reference: https://github.com/meta-llama/llama/blob/main/llama/model.py#L34-L77
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return (output * self.weight)
    

class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = 0.02):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim) * init_value)

    def forward(self, x: Tensor) -> Tensor:
        return x.float() * self.scale