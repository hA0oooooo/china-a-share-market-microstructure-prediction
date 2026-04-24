from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from config import CSRTConfig
from models.cross_sectional_layers import CrossSectionalRelativeLayer
from models.panel_transformer import AxialAttention, GatedTabularBranch, MLPBranch, SwiGLUFFN, _stabilize_raw_view


class CSRTPointEncoder(nn.Module):
    def __init__(self, config: CSRTConfig, num_features: int) -> None:
        super().__init__()
        self.config = config
        base_groups = 3 if config.use_gauss else 2
        context_groups = 4 if config.use_engineered_context else 0
        in_dim = num_features * (base_groups + context_groups)
        self.branch_a = MLPBranch(in_dim, config.point_branch_hidden_dim, config.d_model, config.point_branch_dropout)
        self.branch_b = GatedTabularBranch(in_dim, config.point_branch_hidden_dim, config.d_model, config.point_branch_dropout)
        self.gate = nn.Linear(config.d_model * 2, config.d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.norm = nn.LayerNorm(config.d_model)

        self.symbol_embedding = nn.Embedding(config.num_stocks, config.symbol_emb_dim)
        self.symbol_proj = nn.Linear(config.symbol_emb_dim, config.d_model, bias=False)
        self.exchange_embedding = nn.Embedding(config.exchange_vocab_size, config.exchange_emb_dim)
        self.exchange_proj = nn.Linear(config.exchange_emb_dim, config.d_model, bias=False)
        self.time_embedding = nn.Embedding(config.num_times, config.time_of_day_emb_dim)
        self.time_proj = nn.Linear(config.time_of_day_emb_dim, config.d_model, bias=False)

    @staticmethod
    def _causal_mean(x: torch.Tensor, width: int) -> torch.Tensor:
        width = max(1, min(int(width), int(x.shape[1])))
        cumsum = torch.cumsum(x, dim=1)
        prefix = cumsum[:, :-width]
        padded = F.pad(prefix, (0, 0, 0, 0, 0, width))
        steps = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        prev_steps = (steps - width).clamp_min(0.0)
        window_sum = cumsum - padded
        denom = (steps - prev_steps).clamp_min(1.0)
        return window_sum / denom

    @staticmethod
    def _market_residual(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=2, keepdim=True)

    def _exchange_residual(self, x: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=x.device, dtype=torch.long).clamp(0, self.config.exchange_vocab_size - 1)
        one_hot = F.one_hot(exchange_ids, num_classes=self.config.exchange_vocab_size).to(dtype=x.dtype)
        counts = one_hot.sum(dim=0).clamp_min(1.0)
        exchange_sum = torch.einsum("btsd,se->bted", x, one_hot)
        exchange_mean = exchange_sum / counts.view(1, 1, -1, 1)
        gathered = exchange_mean.index_select(dim=2, index=exchange_ids)
        return x - gathered

    def _engineered_context(self, raw: torch.Tensor, exchange_ids: torch.Tensor) -> list[torch.Tensor]:
        prev = F.pad(raw[:, :-1], (0, 0, 0, 0, 1, 0))
        delta1 = raw - prev
        mean5 = self._causal_mean(raw, 5)
        delta5 = raw - mean5
        market_residual = self._market_residual(raw)
        exchange_residual = self._exchange_residual(raw, exchange_ids)
        return [delta1, delta5, market_residual, exchange_residual]

    def forward(
        self,
        raw: torch.Tensor,
        mask: torch.Tensor,
        gauss: torch.Tensor | None,
        symbol_ids: torch.Tensor,
        exchange_ids: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        raw = torch.nan_to_num(_stabilize_raw_view(raw.float()), nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.nan_to_num(mask.float(), nan=1.0, posinf=1.0, neginf=1.0)
        inputs = [raw, mask]
        if self.config.use_gauss:
            if gauss is None:
                gauss = torch.zeros_like(raw)
            inputs.append(torch.nan_to_num(gauss.float(), nan=0.0, posinf=0.0, neginf=0.0))
        if self.config.use_engineered_context:
            inputs.extend(self._engineered_context(raw, exchange_ids))
        x = torch.cat(inputs, dim=-1)
        h_a = self.branch_a(x)
        h_b = self.branch_b(x)
        h = h_a + torch.sigmoid(self.gate(torch.cat([h_a, h_b], dim=-1))) * h_b
        h = self.norm(h)

        symbol_ids = symbol_ids.to(device=h.device, dtype=torch.long).clamp(0, self.config.num_stocks - 1)
        exchange_ids = exchange_ids.to(device=h.device, dtype=torch.long).clamp(0, self.config.exchange_vocab_size - 1)
        time_ids = time_ids.to(device=h.device, dtype=torch.long).clamp_min(0).clamp_max(self.config.num_times - 1)

        h = h + self.symbol_proj(self.symbol_embedding(symbol_ids))[None, None, :, :]
        h = h + self.exchange_proj(self.exchange_embedding(exchange_ids))[None, None, :, :]
        h = h + self.time_proj(self.time_embedding(time_ids))[None, :, None, :]
        return h


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, expansion: int, dropout: float, use_rope: bool, softmax_in_fp32: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AxialAttention(dim, heads, dropout, use_rope=use_rope, softmax_in_fp32=softmax_in_fp32)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLUFFN(dim, expansion, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), key_valid=key_valid))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class TemporalAttentionPool(nn.Module):
    def __init__(self, dim: int, dropout: float, last_k: int) -> None:
        super().__init__()
        self.last_k = int(last_k)
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        last_k = min(self.last_k, x.shape[1])
        seq = x[:, -last_k:, :]
        seq_valid = valid[:, -last_k:]
        score = self.score(seq).squeeze(-1)
        score = score.masked_fill(~seq_valid, float("-inf"))
        all_invalid = ~seq_valid.any(dim=1)
        if torch.any(all_invalid):
            score[all_invalid] = 0.0
        attn = torch.softmax(score, dim=1)
        return torch.einsum("bt,btd->bd", attn, seq)


class PerStockTemporalEncoder(nn.Module):
    def __init__(self, config: CSRTConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.d_model,
                    config.num_heads,
                    config.ffn_expansion,
                    config.dropout,
                    use_rope=True,
                    softmax_in_fp32=config.attention_softmax_in_fp32,
                )
                for _ in range(config.temporal_layers)
            ]
        )
        self.temporal_pool = TemporalAttentionPool(config.d_model, config.dropout, config.temporal_pool_last_k) if config.temporal_pool_last_k > 1 else None

    def forward(self, h: torch.Tensor, time_valid: torch.Tensor) -> torch.Tensor:
        batch, steps, stocks, dim = h.shape
        x = h.permute(0, 2, 1, 3).reshape(batch * stocks, steps, dim)
        valid = time_valid.repeat_interleave(stocks, dim=0).bool()
        for layer in self.layers:
            x = layer(x, valid)
        if self.temporal_pool is not None:
            x = self.temporal_pool(x, valid)
        else:
            x = x[:, -1]
        return x.view(batch, stocks, dim)


class CrossSectionalContextGate(nn.Module):
    def __init__(self, config: CSRTConfig) -> None:
        super().__init__()
        self.exchange_vocab_size = config.exchange_vocab_size
        self.update = nn.Sequential(
            nn.LayerNorm(config.d_model * 3),
            nn.Linear(config.d_model * 3, config.d_model),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.d_model),
        )
        self.gate = nn.Linear(config.d_model * 3, config.d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.norm = nn.LayerNorm(config.d_model)

    def _exchange_pool(self, z: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=z.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        one_hot = F.one_hot(exchange_ids, num_classes=self.exchange_vocab_size).to(dtype=z.dtype)
        counts = one_hot.sum(dim=0).clamp_min(1.0)
        return torch.einsum("bsd,se->bed", z, one_hot) / counts.view(1, -1, 1)

    def forward(self, z: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=z.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        market = z.mean(dim=1, keepdim=True).expand(-1, z.shape[1], -1)
        exchanges = self._exchange_pool(z, exchange_ids)
        exchange_context = exchanges.index_select(dim=1, index=exchange_ids)
        features = torch.cat([z, market, exchange_context], dim=-1)
        update = self.update(features)
        gate = torch.sigmoid(self.gate(features))
        return self.norm(z + gate * update)


class TemporalSnapshotFusion(nn.Module):
    def __init__(self, config: CSRTConfig) -> None:
        super().__init__()
        self.temporal_norm = nn.LayerNorm(config.d_model)
        self.snapshot_norm = nn.LayerNorm(config.d_model)
        self.update = nn.Sequential(
            nn.LayerNorm(config.d_model * 2),
            nn.Linear(config.d_model * 2, config.d_model),
            nn.SiLU(),
            nn.Dropout(config.fusion_dropout),
            nn.Linear(config.d_model, config.d_model),
        )
        self.gate = nn.Linear(config.d_model * 2, config.d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.out_norm = nn.LayerNorm(config.d_model)

    def forward(self, temporal_tokens: torch.Tensor, snapshot_tokens: torch.Tensor) -> torch.Tensor:
        features = torch.cat([self.temporal_norm(temporal_tokens), self.snapshot_norm(snapshot_tokens)], dim=-1)
        base = temporal_tokens + snapshot_tokens
        update = self.update(features)
        gate = torch.sigmoid(self.gate(features))
        return self.out_norm(base + gate * update)


class SnapshotAttentionPool(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        seq_len = original_shape[-2]
        dim = original_shape[-1]
        flat = x.reshape(-1, seq_len, dim)
        score = self.score(flat).squeeze(-1)
        attn = torch.softmax(score, dim=1)
        pooled = torch.einsum("bk,bkd->bd", attn, flat)
        return pooled.view(*original_shape[:-2], dim)


class CrossSectionalSetEncoder(nn.Module):
    def __init__(self, config: CSRTConfig) -> None:
        super().__init__()
        self.exchange_vocab_size = config.exchange_vocab_size
        self.writeback_enabled = bool(config.set_writeback_enabled)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.d_model,
                    config.num_heads,
                    config.ffn_expansion,
                    config.dropout,
                    use_rope=False,
                    softmax_in_fp32=config.attention_softmax_in_fp32,
                )
                for _ in range(config.set_layers)
            ]
        )
        if self.writeback_enabled:
            self.market_write = nn.Sequential(
                nn.LayerNorm(config.d_model * 2),
                nn.Linear(config.d_model * 2, config.d_model),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model, config.d_model),
            )
            self.market_gate = nn.Linear(config.d_model * 2, config.d_model)
            nn.init.constant_(self.market_gate.bias, -1.0)
            self.exchange_write = nn.Sequential(
                nn.LayerNorm(config.d_model * 2),
                nn.Linear(config.d_model * 2, config.d_model),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model, config.d_model),
            )
            self.exchange_gate = nn.Linear(config.d_model * 2, config.d_model)
            nn.init.constant_(self.exchange_gate.bias, -1.0)
            self.stock_adapter = nn.Sequential(
                nn.LayerNorm(config.d_model),
                nn.Linear(config.d_model, config.d_model),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model, config.d_model),
            )

    def _exchange_pool(self, z: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=z.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        one_hot = F.one_hot(exchange_ids, num_classes=self.exchange_vocab_size).to(dtype=z.dtype)
        counts = one_hot.sum(dim=0).clamp_min(1.0)
        return torch.einsum("bsd,se->bed", z, one_hot) / counts.view(1, -1, 1)

    def _write_back(self, stocks: torch.Tensor, market: torch.Tensor, exchanges: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        if not self.writeback_enabled:
            return stocks
        exchange_ids = exchange_ids.to(device=stocks.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        market_context = market.unsqueeze(1).expand(-1, stocks.shape[1], -1)
        exchange_context = exchanges.index_select(dim=1, index=exchange_ids)
        market_features = torch.cat([stocks, market_context], dim=-1)
        stocks = stocks + torch.sigmoid(self.market_gate(market_features)) * self.market_write(market_features)
        exchange_features = torch.cat([stocks, exchange_context], dim=-1)
        stocks = stocks + torch.sigmoid(self.exchange_gate(exchange_features)) * self.exchange_write(exchange_features)
        return stocks + self.stock_adapter(stocks)

    def forward(self, z: torch.Tensor, exchange_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        market_token = z.mean(dim=1, keepdim=True)
        exchange_tokens = self._exchange_pool(z, exchange_ids)
        tokens = torch.cat([market_token, exchange_tokens, z], dim=1)
        for layer in self.layers:
            tokens = layer(tokens)
        market = tokens[:, 0]
        exchanges = tokens[:, 1 : 1 + self.exchange_vocab_size]
        stocks = tokens[:, 1 + self.exchange_vocab_size :]
        stocks = self._write_back(stocks, market, exchanges, exchange_ids)
        return stocks, market, exchanges


class StructuredLabelAHead(nn.Module):
    def __init__(self, dim: int, exchange_vocab_size: int, dropout: float) -> None:
        super().__init__()
        self.exchange_vocab_size = exchange_vocab_size
        self.market_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        self.exchange_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        self.stock_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, stock_tokens: torch.Tensor, market_token: torch.Tensor, exchange_tokens: torch.Tensor, exchange_ids: torch.Tensor) -> torch.Tensor:
        exchange_ids = exchange_ids.to(device=stock_tokens.device, dtype=torch.long).clamp(0, self.exchange_vocab_size - 1)
        market = self.market_head(market_token).expand(-1, stock_tokens.shape[1])
        exchange_values = self.exchange_head(exchange_tokens).squeeze(-1)
        exchange_part = exchange_values.index_select(dim=1, index=exchange_ids)
        stock = self.stock_head(stock_tokens).squeeze(-1)
        return market + exchange_part + stock


class CrossSectionalResidualTemporalTransformer(nn.Module):
    def __init__(self, config: CSRTConfig, num_features: int) -> None:
        super().__init__()
        self.config = config
        self.point_encoder = CSRTPointEncoder(config, num_features)
        self.relative_layer = CrossSectionalRelativeLayer(config.d_model, config.exchange_vocab_size, config.dropout)
        self.temporal_encoder = PerStockTemporalEncoder(config)
        self.context_gate = CrossSectionalContextGate(config) if config.context_gate_enabled else None
        self.set_encoder = CrossSectionalSetEncoder(config)
        self.fusion = TemporalSnapshotFusion(config) if config.architecture in {"dualpath", "multisnap"} else None
        self.snapshot_stock_pool = SnapshotAttentionPool(config.d_model, config.dropout) if config.architecture == "multisnap" else None
        self.snapshot_market_pool = SnapshotAttentionPool(config.d_model, config.dropout) if config.architecture == "multisnap" else None
        self.snapshot_exchange_pool = SnapshotAttentionPool(config.d_model, config.dropout) if config.architecture == "multisnap" else None
        self.head = StructuredLabelAHead(config.d_model, config.exchange_vocab_size, config.dropout)

    def _run(self, module: nn.Module, *args):
        if self.training:
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(
        self,
        raw: torch.Tensor,
        mask: torch.Tensor,
        time_valid: torch.Tensor,
        stock_ids: torch.Tensor,
        exchange_ids: torch.Tensor,
        time_ids_window: torch.Tensor,
        gauss: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if stock_ids.dim() > 1:
            stock_ids = stock_ids[0]
        if exchange_ids.dim() > 1:
            exchange_ids = exchange_ids[0]
        if time_ids_window.dim() > 1:
            time_ids_window = time_ids_window[0]

        h = self.point_encoder(raw, mask, gauss, stock_ids, exchange_ids, time_ids_window)
        h = self.relative_layer(h, exchange_ids)
        temporal_tokens = self._run(self.temporal_encoder, h, time_valid)

        if self.config.architecture == "multisnap":
            history_steps = max(1, min(int(self.config.snapshot_history_steps), h.shape[1]))
            snapshot_seq = h[:, -history_steps:]
            flat_snapshot = snapshot_seq.reshape(snapshot_seq.shape[0] * snapshot_seq.shape[1], snapshot_seq.shape[2], snapshot_seq.shape[3])
            if self.context_gate is not None:
                flat_snapshot = self._run(self.context_gate, flat_snapshot, exchange_ids)
            stock_seq, market_seq, exchange_seq = self._run(self.set_encoder, flat_snapshot, exchange_ids)
            stock_seq = stock_seq.view(snapshot_seq.shape[0], history_steps, snapshot_seq.shape[2], snapshot_seq.shape[3])
            market_seq = market_seq.view(snapshot_seq.shape[0], history_steps, snapshot_seq.shape[3])
            exchange_seq = exchange_seq.view(
                snapshot_seq.shape[0],
                history_steps,
                self.config.exchange_vocab_size,
                snapshot_seq.shape[3],
            )
            pooled_stock_tokens = self._run(self.snapshot_stock_pool, stock_seq.permute(0, 2, 1, 3))
            pooled_market_token = self._run(self.snapshot_market_pool, market_seq)
            pooled_exchange_tokens = self._run(self.snapshot_exchange_pool, exchange_seq.permute(0, 2, 1, 3))
            fused_tokens = self._run(self.fusion, temporal_tokens, pooled_stock_tokens)
            pred = self.head(fused_tokens, pooled_market_token, pooled_exchange_tokens, exchange_ids)
        elif self.config.architecture == "dualpath":
            snapshot_tokens = h[:, -1]
            if self.context_gate is not None:
                snapshot_tokens = self._run(self.context_gate, snapshot_tokens, exchange_ids)
            stock_tokens, market_token, exchange_tokens = self._run(self.set_encoder, snapshot_tokens, exchange_ids)
            fused_tokens = self._run(self.fusion, temporal_tokens, stock_tokens)
            pred = self.head(fused_tokens, market_token, exchange_tokens, exchange_ids)
        else:
            z = temporal_tokens
            if self.context_gate is not None:
                z = self._run(self.context_gate, z, exchange_ids)
            stock_tokens, market_token, exchange_tokens = self._run(self.set_encoder, z, exchange_ids)
            pred = self.head(stock_tokens, market_token, exchange_tokens, exchange_ids)
        return {"pred_label_a": torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)}
