from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CrossSectionalRelativeLayer(nn.Module):
    def __init__(self, dim: int, exchange_vocab_size: int, dropout: float = 0.05, eps: float = 1e-5) -> None:
        super().__init__()
        self.exchange_vocab_size = int(exchange_vocab_size)
        self.eps = float(eps)
        self.proj = nn.Sequential(
            nn.LayerNorm(dim * 5),
            nn.Linear(dim * 5, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.gate = nn.Linear(dim * 5, dim)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, h: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=h.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        one_hot = F.one_hot(exchange_ids, num_classes=self.exchange_vocab_size).to(dtype=h.dtype)

        market_mean = h.mean(dim=2, keepdim=True)
        market_std = h.var(dim=2, unbiased=False, keepdim=True).add(self.eps).sqrt()
        market_residual = h - market_mean
        market_zscore = market_residual / market_std

        counts = one_hot.sum(dim=0).clamp_min(1.0)
        exchange_mean = torch.einsum("btsd,se->bted", h, one_hot) / counts.view(1, 1, -1, 1)
        gathered_mean = torch.einsum("bted,se->btsd", exchange_mean, one_hot)
        centered = h - gathered_mean
        exchange_var = torch.einsum("btsd,se->bted", centered.square(), one_hot) / counts.view(1, 1, -1, 1)
        gathered_std = torch.einsum("bted,se->btsd", exchange_var.add(self.eps).sqrt(), one_hot)
        exchange_residual = centered
        exchange_zscore = exchange_residual / gathered_std

        features = torch.cat([h, market_residual, market_zscore, exchange_residual, exchange_zscore], dim=-1)
        update = self.proj(features)
        gate = torch.sigmoid(self.gate(features))
        return h + gate * update
