from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from config import ModelConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _build_rope_cache(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    position = torch.arange(length, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    freqs = torch.outer(position, inv_freq)
    emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos) + (_rotate_half(x) * sin)


def _build_sincos_table(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim, dtype=torch.float32)
    table[:, 0::2] = torch.sin(position * div_term)
    table[:, 1::2] = torch.cos(position * div_term)
    return table


def geglu(x: torch.Tensor) -> torch.Tensor:
    value, gate = x.chunk(2, dim=-1)
    return value * F.gelu(gate)


def _stabilize_raw_view(x: torch.Tensor) -> torch.Tensor:
    x = torch.sign(x) * torch.log1p(torch.abs(x))
    return x.clamp(min=-20.0, max=20.0)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, expansion: int, dropout: float) -> None:
        super().__init__()
        hidden = dim * expansion
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.fc1(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        x = self.dropout(x)
        return self.fc2(x)


class MLPBranch(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.fc1 = nn.Linear(out_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.input_proj(x)
        h = self.norm(x0)
        h = self.fc1(h)
        h = geglu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        return x0 + h


class GatedTabularBranch(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.g_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        v = self.v_proj(h)
        g = self.g_proj(h)
        h = v * torch.sigmoid(g)
        h = self.dropout(h)
        return self.out_proj(h)


class DualBranchPointEncoder(nn.Module):
    def __init__(self, model_cfg: ModelConfig, in_dim: int) -> None:
        super().__init__()
        hidden_dim = model_cfg.point_branch_hidden_dim
        dropout = model_cfg.point_branch_dropout
        self.branch_a = MLPBranch(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=model_cfg.d_model,
            dropout=dropout,
        )
        self.branch_b = GatedTabularBranch(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=model_cfg.d_model,
            dropout=dropout,
        )
        self.gate = nn.Linear(model_cfg.d_model * 2, model_cfg.d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.out_norm = nn.LayerNorm(model_cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_a = self.branch_a(x)
        h_b = self.branch_b(x)
        g = torch.sigmoid(self.gate(torch.cat([h_a, h_b], dim=-1)))
        h = h_a + g * h_b
        return self.out_norm(h)


class AxialAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float, use_rope: bool, softmax_in_fp32: bool = True) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if use_rope and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        self.use_rope = use_rope
        self.softmax_in_fp32 = bool(softmax_in_fp32)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_rope:
            cos, sin = _build_rope_cache(seq_len, self.head_dim, x.device, x.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        attn_mask = None
        attn_dtype = torch.float32 if self.softmax_in_fp32 and x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        q = q.to(dtype=attn_dtype)
        k = k.to(dtype=attn_dtype)
        v = v.to(dtype=attn_dtype)
        if key_valid is not None:
            attn_mask = torch.zeros((batch, 1, 1, seq_len), device=x.device, dtype=attn_dtype)
            attn_mask.masked_fill_(~key_valid[:, None, None, :], torch.finfo(attn_dtype).min)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.to(dtype=x.dtype).transpose(1, 2).reshape(batch, seq_len, dim)
        return self.out(out)


class TemporalBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, expansion: int, dropout: float, softmax_in_fp32: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AxialAttention(dim, num_heads, dropout, use_rope=True, softmax_in_fp32=softmax_in_fp32)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLUFFN(dim, expansion, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, time_valid: torch.Tensor) -> torch.Tensor:
        batch, steps, stocks, dim = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(batch * stocks, steps, dim)
        valid = time_valid.repeat_interleave(stocks, dim=0).bool()
        seq = seq + self.dropout(self.attn(self.norm1(seq), key_valid=valid))
        seq = seq + self.dropout(self.ffn(self.norm2(seq)))
        return seq.view(batch, stocks, steps, dim).permute(0, 2, 1, 3).contiguous()


class CrossBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, expansion: int, dropout: float, softmax_in_fp32: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AxialAttention(dim, num_heads, dropout, use_rope=False, softmax_in_fp32=softmax_in_fp32)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLUFFN(dim, expansion, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, slot_code: torch.Tensor | None = None) -> torch.Tensor:
        batch, steps, stocks, dim = x.shape
        seq = x if slot_code is None else x + slot_code[:, :, :stocks, :]
        seq = seq.reshape(batch * steps, stocks, dim)
        seq = seq + self.dropout(self.attn(self.norm1(seq)))
        seq = seq + self.dropout(self.ffn(self.norm2(seq)))
        return seq.view(batch, steps, stocks, dim).contiguous()


class AxialFusionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, expansion: int, dropout: float, softmax_in_fp32: bool = True) -> None:
        super().__init__()
        self.temporal = TemporalBlock(dim, num_heads, expansion, dropout, softmax_in_fp32=softmax_in_fp32)
        self.cross = CrossBlock(dim, num_heads, expansion, dropout, softmax_in_fp32=softmax_in_fp32)

    def forward(self, x: torch.Tensor, time_valid: torch.Tensor, stock_slot_code: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x, time_valid)
        x = self.cross(x, stock_slot_code)
        return x


class LabelAHead(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.task_block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor, temporal: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        prefix_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        t_flat = temporal.reshape(-1, temporal.shape[-1])
        c_flat = cross.reshape(-1, cross.shape[-1])
        h = torch.cat([x_flat, t_flat, c_flat], dim=-1)
        h = self.stem(h)
        h = h + 0.1 * self.task_block(h)
        out = self.out(h)
        return out.view(*prefix_shape)


class GenericHead(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prefix_shape = x.shape[:-1]
        out = self.net(x.reshape(-1, x.shape[-1]))
        return out.view(*prefix_shape)


class HybridSpatiotemporalTransformer(nn.Module):
    def __init__(self, model_cfg: ModelConfig, num_features: int) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        exchange_input_dim = model_cfg.exchange_vocab_size
        point_input_dim = num_features * 3 + exchange_input_dim
        self.point_encoder = DualBranchPointEncoder(model_cfg, point_input_dim)

        self.symbol_embedding = nn.Embedding(model_cfg.num_stocks, model_cfg.symbol_emb_dim)
        self.symbol_proj = nn.Linear(model_cfg.symbol_emb_dim, model_cfg.d_model)
        self.exchange_embedding = nn.Embedding(model_cfg.exchange_vocab_size, model_cfg.exchange_emb_dim)
        self.exchange_proj = nn.Linear(model_cfg.exchange_emb_dim, model_cfg.d_model)
        self.time_embedding = nn.Embedding(512, model_cfg.time_of_day_emb_dim)
        self.time_proj = nn.Linear(model_cfg.time_of_day_emb_dim, model_cfg.d_model)

        self.temporal_blocks = nn.ModuleList(
            [
                TemporalBlock(
                    model_cfg.d_model,
                    model_cfg.num_heads,
                    model_cfg.ffn_expansion,
                    model_cfg.dropout,
                    softmax_in_fp32=model_cfg.attention_softmax_in_fp32,
                )
                for _ in range(model_cfg.temporal_blocks)
            ]
        )
        self.cross_blocks = nn.ModuleList(
            [
                CrossBlock(
                    model_cfg.d_model,
                    model_cfg.num_heads,
                    model_cfg.ffn_expansion,
                    model_cfg.dropout,
                    softmax_in_fp32=model_cfg.attention_softmax_in_fp32,
                )
                for _ in range(model_cfg.cross_blocks)
            ]
        )
        self.branch_fuse = nn.Sequential(
            nn.LayerNorm(model_cfg.d_model * 2),
            nn.Linear(model_cfg.d_model * 2, model_cfg.d_model),
            nn.SiLU(),
            nn.Dropout(model_cfg.dropout),
        )
        self.fusion_blocks = nn.ModuleList(
            [
                AxialFusionBlock(
                    model_cfg.d_model,
                    model_cfg.num_heads,
                    model_cfg.ffn_expansion,
                    model_cfg.dropout,
                    softmax_in_fp32=model_cfg.attention_softmax_in_fp32,
                )
                for _ in range(model_cfg.fusion_axial_blocks)
            ]
        )
        stock_slot_code = _build_sincos_table(model_cfg.num_stocks, model_cfg.d_model).unsqueeze(0).unsqueeze(0)
        self.register_buffer("stock_slot_code", stock_slot_code, persistent=False)
        self.summary_tokens = nn.Parameter(torch.randn(model_cfg.num_summary_tokens, model_cfg.d_model) * 0.02)
        self.label_a_head = LabelAHead(model_cfg.d_model, model_cfg.dropout)
        self.label_b_head = GenericHead(model_cfg.d_model, model_cfg.d_model, model_cfg.dropout)
        self.label_c_head = GenericHead(model_cfg.d_model, model_cfg.d_model, model_cfg.dropout)
        self.aux_label_a_head = GenericHead(model_cfg.d_model, model_cfg.d_model, model_cfg.dropout)

    def _run_block(self, module: nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
        if self.training:
            return checkpoint(lambda *args: module(*args), *inputs, use_reentrant=False)
        return module(*inputs)

    def _add_identity_embeddings(
        self,
        encoded: torch.Tensor,
        stock_ids: torch.Tensor,
        exchange_ids: torch.Tensor,
        time_ids_window: torch.Tensor,
        time_valid: torch.Tensor,
    ) -> torch.Tensor:
        if stock_ids.dim() == 1:
            stock_ids = stock_ids.unsqueeze(0)
        if exchange_ids.dim() == 1:
            exchange_ids = exchange_ids.unsqueeze(0)
        if time_ids_window.dim() == 1:
            time_ids_window = time_ids_window.unsqueeze(0)
        if time_valid.dim() == 1:
            time_valid = time_valid.unsqueeze(0)

        stock_token = self.symbol_proj(
            self.symbol_embedding(stock_ids.long().clamp_(0, self.model_cfg.num_stocks - 1))
        ).unsqueeze(1)
        encoded = encoded + stock_token

        exchange_token = self.exchange_proj(
            self.exchange_embedding(exchange_ids.long().clamp_(0, self.model_cfg.exchange_vocab_size - 1))
        ).unsqueeze(1)
        encoded = encoded + exchange_token

        safe_time_ids = time_ids_window.clamp_min(0).long()
        time_token = self.time_proj(self.time_embedding(safe_time_ids)).unsqueeze(2)
        encoded = encoded + time_token * time_valid.unsqueeze(-1).unsqueeze(-1)
        return encoded

    def _run_cross_with_summary(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, stocks, _ = x.shape
        stock_slot = self.stock_slot_code[:, :, :stocks, :].expand(batch, steps, stocks, -1)
        zero_summary_slot = x.new_zeros((batch, steps, self.model_cfg.num_summary_tokens, x.shape[-1]))
        slot_code = torch.cat([zero_summary_slot, stock_slot], dim=2)

        current = x
        for block in self.cross_blocks:
            summary = self.summary_tokens.unsqueeze(0).unsqueeze(0).expand(batch, steps, -1, -1)
            cross_input = torch.cat([summary, current], dim=2)
            cross_output = self._run_block(block, cross_input, slot_code)
            current = cross_output[:, :, self.model_cfg.num_summary_tokens :, :]
        return current

    def forward(
        self,
        raw: torch.Tensor,
        gauss: torch.Tensor,
        feature_mask: torch.Tensor,
        time_valid: torch.Tensor,
        exchange_onehot: torch.Tensor,
        stock_ids: torch.Tensor | None = None,
        time_ids_window: torch.Tensor | None = None,
        exchange_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        raw = _stabilize_raw_view(raw)
        gauss = torch.nan_to_num(gauss, nan=0.0, posinf=0.0, neginf=0.0)
        gauss = gauss.clamp(min=-8.0, max=8.0)
        feature_mask = torch.nan_to_num(feature_mask, nan=0.0, posinf=0.0, neginf=0.0)
        time_valid = torch.nan_to_num(time_valid, nan=0.0, posinf=0.0, neginf=0.0)
        exchange_onehot = torch.nan_to_num(exchange_onehot, nan=0.0, posinf=0.0, neginf=0.0)

        batch, steps, stocks, _ = raw.shape
        if exchange_onehot.shape[-1] < self.model_cfg.exchange_vocab_size:
            pad = self.model_cfg.exchange_vocab_size - exchange_onehot.shape[-1]
            exchange_onehot = F.pad(exchange_onehot, (0, pad))
        elif exchange_onehot.shape[-1] > self.model_cfg.exchange_vocab_size:
            exchange_onehot = exchange_onehot[..., : self.model_cfg.exchange_vocab_size]
        exchange_features = exchange_onehot.unsqueeze(1).expand(-1, steps, -1, -1)
        x_base = torch.cat([raw, gauss, feature_mask, exchange_features], dim=-1)
        encoded = self.point_encoder(x_base)
        encoded = self._add_identity_embeddings(encoded, stock_ids, exchange_ids, time_ids_window, time_valid)

        temporal = encoded
        for block in self.temporal_blocks:
            temporal = self._run_block(block, temporal, time_valid)

        cross = self._run_cross_with_summary(encoded)

        fused = self.branch_fuse(torch.cat([temporal, cross], dim=-1))
        for block in self.fusion_blocks:
            fused = self._run_block(block, fused, time_valid, self.stock_slot_code)

        fused_last = fused[:, -1]
        temporal_last = temporal[:, -1]
        cross_last = cross[:, -1]

        return {
            "pred_A_last": self.label_a_head(fused_last, temporal_last, cross_last),
            "pred_B_last": self.label_b_head(fused_last),
            "pred_C_last": self.label_c_head(fused_last),
            "pred_A_aux": self.aux_label_a_head(fused),
        }
