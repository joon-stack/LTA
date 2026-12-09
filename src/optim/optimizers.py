import logging
from dataclasses import dataclass, field
from typing import Annotated, Union

import tyro
from torch.optim import AdamW, Optimizer
from torch.optim.optimizer import ParamsT

logger = logging.getLogger(__name__)


@dataclass
class OptimizerConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-2

    def build(self, params: ParamsT) -> "Optimizer": ...


@dataclass
class AdamWConfig(OptimizerConfig):
    betas: tuple[float, float] = field(default_factory=lambda:(0.9, 0.99))
    amsgrad: bool = True
    fused: bool = True

    def build(self, params: ParamsT) -> "AdamW":
        kwargs = vars(self).copy()
        return AdamW(params, **kwargs)
    

type ConfigRegistry = Union[
    Annotated[AdamWConfig, tyro.conf.subcommand(name="AdamW")],
]


__all__ = [
    "ConfigRegistry",
    "OptimizerConfig",
    "AdamWConfig",
]