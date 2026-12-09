import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from . import monitors, optimizers, schedulers

logger = logging.getLogger(__name__)


class OptimPipeline:
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    monitor: monitors.GradientMonitor

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_monitor: monitors.GradientMonitor,
    ):
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.grad_monitor = grad_monitor

    def step(self) -> dict[str, float]:
        result = self.grad_monitor.step()
        self.optimizer.step()
        self.scheduler.step()
        self.zero_grad(set_to_none=True)
        return result

    def zero_grad(self, set_to_none=True) -> None:
        return self.optimizer.zero_grad(set_to_none=set_to_none)

    # ====================================================================================================
    # Pipeline States
    # ====================================================================================================
    def state_dict(self):
        state = {
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'grad_monitor': self.grad_monitor.state_dict(),
        }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]):
        self.optimizer.load_state_dict(state_dict['optimizer'])
        self.scheduler.load_state_dict(state_dict['scheduler'])
        self.grad_monitor.load_state_dict(state_dict['grad_monitor'])


@dataclass
class OptimPipelineConfig:
    optim: optimizers.ConfigRegistry = field(default_factory=optimizers.AdamWConfig)
    sched: schedulers.ConfigRegistry = field(default_factory=schedulers.ConstantSchedulerConfig)
    grad: monitors.ConfigRegistry = field(default_factory=monitors.GradientMonitorConfig)

    def build(
        self, 
        params: optimizers.ParamsT | Mapping[str, optimizers.ParamsT],
        *,
        num_training_steps: int | None = None,
    ) -> "OptimPipeline":
        named_pgroup_dict = None
        if isinstance(params, Mapping):
            if all(isinstance(k, str) for k in params.keys()):
                named_pgroup_dict = {
                    k: list(v) for k, v in params.items()
                }
                params: optimizers.ParamsT = sum([list(v) for v in named_pgroup_dict.values()], [])

        optimizer = self.optim.build(params)
        if named_pgroup_dict is None:
            named_pgroup_dict = {}
            for i, pgroup in enumerate(optimizer.param_groups):
                named_pgroup_dict[f"pgroup_{i}"] = pgroup['params']


        scheduler = self.sched.build(optimizer, num_training_steps=num_training_steps)
        grad_monitor = self.grad.build(params=named_pgroup_dict)
        return OptimPipeline(optimizer=optimizer, scheduler=scheduler, grad_monitor=grad_monitor)


__all__ = [
    "OptimPipeline",
]
