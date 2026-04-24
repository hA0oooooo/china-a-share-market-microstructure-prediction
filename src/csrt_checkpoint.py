from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from config import ProjectConfig
from models import CrossSectionalResidualTemporalTransformer
from utils.io import strip_module_prefix


def checkpoint_model_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "model" in checkpoint:
        return strip_module_prefix(checkpoint["model"])
    return strip_module_prefix(checkpoint)


def configure_csrt_from_state(config: ProjectConfig, state: dict[str, torch.Tensor]) -> None:
    d_model = int(state["point_encoder.branch_a.input_proj.weight"].shape[0])
    input_dim = int(state["point_encoder.branch_a.input_proj.weight"].shape[1])
    config.csrt.d_model = d_model
    config.csrt.use_gauss = input_dim == config.data.num_features * 3
    base_groups = 3 if config.csrt.use_gauss else 2
    config.csrt.use_engineered_context = input_dim == config.data.num_features * (base_groups + 4)
    config.csrt.point_branch_hidden_dim = int(state["point_encoder.branch_a.fc1.weight"].shape[0] // 2)
    config.csrt.symbol_emb_dim = int(state["point_encoder.symbol_proj.weight"].shape[1])
    config.csrt.exchange_emb_dim = int(state["point_encoder.exchange_proj.weight"].shape[1])
    config.csrt.time_of_day_emb_dim = int(state["point_encoder.time_proj.weight"].shape[1])
    config.csrt.temporal_layers = sum(
        key.startswith("temporal_encoder.layers.") and key.endswith(".norm1.weight")
        for key in state
    )
    config.csrt.set_layers = sum(
        key.startswith("set_encoder.layers.") and key.endswith(".norm1.weight")
        for key in state
    )
    config.csrt.ffn_expansion = int(state["temporal_encoder.layers.0.ffn.fc2.weight"].shape[1] // d_model)
    config.csrt.temporal_pool_last_k = 8 if any(key.startswith("temporal_encoder.temporal_pool.") for key in state) else 1
    if any(key.startswith("snapshot_stock_pool.") for key in state):
        config.csrt.architecture = "multisnap"
        config.csrt.snapshot_history_steps = 4
    elif any(key.startswith("fusion.") for key in state):
        config.csrt.architecture = "dualpath"
    else:
        config.csrt.architecture = "standard"
    config.csrt.context_gate_enabled = any(key.startswith("context_gate.") for key in state)
    config.csrt.set_writeback_enabled = any(key.startswith("set_encoder.market_write.") for key in state)
    if "fusion.update.1.weight" in state:
        config.csrt.fusion_dropout = 0.05


def load_csrt_model(config: ProjectConfig, checkpoint_path: str | Path, device: torch.device) -> CrossSectionalResidualTemporalTransformer:
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    state = checkpoint_model_state(checkpoint)
    configure_csrt_from_state(config, state)
    model = CrossSectionalResidualTemporalTransformer(config.csrt, config.data.num_features).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
