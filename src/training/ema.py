from __future__ import annotations

import copy

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        source = model.module if hasattr(model, "module") else model
        self.ema_model = copy.deepcopy(source).eval()
        for parameter in self.ema_model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = model.module if hasattr(model, "module") else model
        source_state = source.state_dict()
        ema_state = self.ema_model.state_dict()
        for key, value in ema_state.items():
            source_value = source_state[key].detach()
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(source_value, alpha=1.0 - self.decay)
            else:
                value.copy_(source_value)

