import logging
from dataclasses import dataclass
from typing import Annotated, Any, Collection, Literal, Mapping, Union

import torch
import tyro

logger = logging.getLogger(__name__)


class GradientMonitor:
    param_groups: Mapping[str, list[torch.nn.Parameter]]

    def __init__(
        self,
        params: Collection[torch.nn.Parameter] | Mapping[str, Collection[torch.nn.Parameter]],
        *,
        allowed_grad_norm: float = float("inf"),
        clip_grad_norm: float | None = None,
        anomalous_grad_strategy: Literal["skip", "die"] = "skip",
    ):
        if not isinstance(params, Collection):
            raise ValueError(f"params must be either Collection[torch.nn.Parameter] or Mapping[str, Collection[torch.nn.Parameter]], but got {type(params)}")
        
        if not isinstance(params, Mapping):
            if not all(isinstance(p, torch.nn.Parameter) for p in params):
                raise ValueError(f"All elements in params must be torch.nn.Parameter, but got {set(type(p) for p in params)}")
            self.param_groups = {
                "": [p for p in params],
            }

        if not isinstance(params, Mapping):
            raise ValueError(f"params must be either Collection[torch.nn.Parameter] or Mapping[str, Collection[torch.nn.Parameter]], but got {type(params)}")

        for k, v in params.items():
            if not isinstance(k, str):
                raise ValueError(f"All keys in params must be str, but got {set(type(k) for k in params.keys())}")
            if not isinstance(v, Collection):
                raise ValueError(f"All values in params must be Collection[torch.nn.Parameter], but got {type(v)} for key {k}")
            if not all(isinstance(p, torch.nn.Parameter) for p in v):
                raise ValueError(f"All elements in params[{k}] must be torch.nn.Parameter, but got {set(type(p) for p in v)}")

        self.param_groups = {k: [p for p in v] for k, v in params.items()}
        self.allowed_grad_norm = allowed_grad_norm
        self.clip_grad_norm = clip_grad_norm
        self.anomalous_grad_strategy = anomalous_grad_strategy


    def state_dict(self) -> dict[str, Any]:
        return {}


    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        pass


    def get_all_params(self, *, exclude: Collection[str] | None = None) -> list[torch.nn.Parameter]:
        if exclude is None:
            exclude = []
        return sum((v for k, v in self.param_groups.items() if k not in exclude), [])


    def get_params_with_grad(self, *, exclude: Collection[str] | None = None) -> list[torch.nn.Parameter]:
        return [p for p in self.get_all_params(exclude=exclude) if p.requires_grad and (p.grad is not None)]


    @torch.no_grad()
    def total_grad_norm(self, *, exclude: Collection[str] | None = None) -> torch.Tensor:
        params = self.get_params_with_grad(exclude=exclude)
        return torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None], norm_type=2.0)

    
    @torch.no_grad()
    def clip_grad(
        self,
        max_grad_norm: float,
        total_grad_norm: torch.Tensor,
    ) -> float:
        torch.nn.utils.clip_grads_with_norm_(
            parameters=self.get_params_with_grad(),
            max_norm=max_grad_norm,
            total_norm=total_grad_norm,
        )

        if total_grad_norm < max_grad_norm:
            clipped_grad_norm = total_grad_norm.item()
        else:
            clipped_grad_norm = max_grad_norm

        return clipped_grad_norm


    def is_anomalous(
        self, 
        total_grad_norm: torch.Tensor | float,
    ) -> bool:
        if isinstance(total_grad_norm, torch.Tensor):
            total_grad_norm = total_grad_norm.item()
        return not (self.allowed_grad_norm > total_grad_norm)


    def step(self) -> dict[str, float]:
        total_grad_norm = self.total_grad_norm()

        if self.is_anomalous(total_grad_norm):
            match self.anomalous_grad_strategy:
                case "die":
                    raise ValueError(f"Grad norm {total_grad_norm:.4f} exceeds allowed grad norm {self.allowed_grad_norm:.4f}")
                case "skip":
                    logger.error(f"Grad norm {total_grad_norm:.4f} exceeds allowed grad norm {self.allowed_grad_norm:.4f}")
                    for p in self.get_params_with_grad():
                        p.grad.zero_()
                    clipped_grad_norm = 0.0
                case _:
                    raise ValueError(f"Invalid anomalous_grad_strategy: {self.anomalous_grad_strategy}")
        else:
            # ------------------------------------------------------------------------------
            # Clip Gradient
            # ------------------------------------------------------------------------------
            if self.clip_grad_norm is not None:
                clipped_grad_norm = self.clip_grad(max_grad_norm=self.clip_grad_norm, total_grad_norm=total_grad_norm)
            else:
                clipped_grad_norm = total_grad_norm.item()

        result = {
            "total_grad_norm": total_grad_norm.item(),
            "clipped_total_grad_norm": clipped_grad_norm,
        }
        return result


@dataclass
class GradientMonitorConfig:
    allowed_grad_norm: float = float("inf")
    clip_grad_norm: float | None = None
    anomalous_grad_strategy: Literal["skip", "die"] = "skip"

    def build(
        self, 
        params: Collection[torch.nn.Parameter] | Mapping[str, Collection[torch.nn.Parameter]],
    ) -> "GradientMonitor":
        kwargs = vars(self).copy()
        return GradientMonitor(params, **kwargs)


@dataclass
class SafeGradientMonitorConfig(GradientMonitorConfig):
    allowed_grad_norm: float = 5.0
    clip_grad_norm: float | None = 1.0


type ConfigRegistry = Union[
    Annotated[GradientMonitorConfig, tyro.conf.subcommand(name="Default")],
    Annotated[SafeGradientMonitorConfig, tyro.conf.subcommand(name="Safe")],
]


__all__ = [
    "ConfigRegistry",
    "GradientMonitor",
    "GradientMonitorConfig"
]