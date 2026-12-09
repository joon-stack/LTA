"""
Modified from huggingface Transformers.
https://github.com/huggingface/transformers/blob/7be2d3587efede549bfde514ffb7a00e6a9baa20/src/transformers/optimization.py
"""
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import logging
import math
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Union

import tyro
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

logger = logging.getLogger(__name__)


def _get_constant_schedule_with_warmup_lr_lambda(current_step: int, *, num_warmup_steps: int):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1.0, num_warmup_steps))
    return 1.0


def get_constant_schedule_with_warmup(optimizer: Optimizer, num_warmup_steps: int, last_epoch: int = -1):
    """
    Create a schedule with a constant learning rate preceded by a warmup period during which the learning rate
    increases linearly between 0 and the initial lr set in the optimizer.

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    lr_lambda = partial(_get_constant_schedule_with_warmup_lr_lambda, num_warmup_steps=num_warmup_steps)
    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def _get_linear_schedule_with_warmup_lr_lambda(current_step: int, *, num_warmup_steps: int, num_training_steps: int):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    """
    Create a schedule with a learning rate that decreases linearly from the initial lr set in the optimizer to 0, after
    a warmup period during which it increases linearly from 0 to the initial lr set in the optimizer.

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    lr_lambda = partial(
        _get_linear_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def _get_cosine_schedule_with_warmup_lr_lambda(
    current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: float, end_lr_ratio: float = 0.0
):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
    return end_lr_ratio + (1.0 - end_lr_ratio) * max(0.0, cosine)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int, num_cycles: float = 0.5, end_lr_ratio: float = 0.0, last_epoch: int = -1
):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
    initial lr set in the optimizer.

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        num_cycles (`float`, *optional*, defaults to 0.5):
            The number of waves in the cosine schedule (the defaults is to just decrease from the max value to 0
            following a half-cosine).
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
        end_lr_ratio=end_lr_ratio,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


@dataclass
class SchedulerConfig:
    num_warmup_steps: int = 1000

    def build(self, optimizer: Optimizer, *, num_training_steps: int | None = None) -> "LRScheduler": ...


@dataclass
class ConstantSchedulerConfig(SchedulerConfig):
    def build(self, optimizer: Optimizer, *, num_training_steps: int | None = None) -> "LRScheduler":
        kwargs = vars(self).copy()
        return get_constant_schedule_with_warmup(optimizer, **kwargs)


@dataclass
class LinearSchedulerConfig(SchedulerConfig):
    def build(self, optimizer: Optimizer, *, num_training_steps: int) -> "LRScheduler":
        if num_training_steps is None:
            raise ValueError("num_training_steps must be provided for LinearSchedulerConfig.")
        kwargs = vars(self).copy()
        kwargs["num_training_steps"] = num_training_steps
        return get_linear_schedule_with_warmup(optimizer, **kwargs)


@dataclass
class CosineSchedulerConfig(SchedulerConfig):
    end_lr_ratio: float = 0.0    # floor as fraction of peak lr (e.g. 0.25 = decay to 25% of peak)

    def build(self, optimizer: Optimizer, *, num_training_steps: int) -> "LRScheduler":
        if num_training_steps is None:
            raise ValueError("num_training_steps must be provided for CosineSchedulerConfig.")
        kwargs = vars(self).copy()
        kwargs["num_training_steps"] = num_training_steps
        return get_cosine_schedule_with_warmup(optimizer, **kwargs)
    

type ConfigRegistry = Union[
    Annotated[ConstantSchedulerConfig, tyro.conf.subcommand("Constant")],
    Annotated[LinearSchedulerConfig, tyro.conf.subcommand("Linear")],
    Annotated[CosineSchedulerConfig, tyro.conf.subcommand("Cosine")]
]


__all__ = [
    "ConfigRegistry",
    "SchedulerConfig",
    "CosineSchedulerConfig",
    "LinearSchedulerConfig",
    "ConstantSchedulerConfig"
]