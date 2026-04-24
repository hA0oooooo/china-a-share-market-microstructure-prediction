from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PathConfig:
    project_root: Path
    data_dir: Path
    raw_data_dir: Path
    cache_dir: Path
    panel_cache_dir: Path
    transform_dir: Path
    experiment_dir: Path
    log_dir: Path
    raw_train_path: Path
    raw_test_path: Path
    sample_csv_path: Path


@dataclass(slots=True)
class DataConfig:
    num_features: int = 384
    num_stocks: int = 500
    window_length: int = 60
    full_window_only: bool = True
    prepare_threads: int = 64
    prepare_memory_limit: str = "256GB"
    prepare_batch_rows: int = 250_000
    transform_chunk_rows: int = 200_000
    scored_timeid_cutoff: int = 229
    validation_mode: str = "purged_5fold"
    purge_days: int = 2
    default_num_folds: int = 5


@dataclass(slots=True)
class TransformConfig:
    sample_rows_per_feature: int = 2_000_000
    num_knots: int = 4096
    probability_clip: float = 1e-6
    num_workers: int = 64
    feature_block_size: int = 16


@dataclass(slots=True)
class ModelConfig:
    d_model: int = 256
    symbol_emb_dim: int = 24
    exchange_emb_dim: int = 8
    time_of_day_emb_dim: int = 12
    point_branch_hidden_dim: int = 384
    point_branch_dropout: float = 0.05
    num_summary_tokens: int = 1
    temporal_blocks: int = 2
    cross_blocks: int = 2
    fusion_axial_blocks: int = 2
    num_heads: int = 8
    ffn_expansion: int = 4
    dropout: float = 0.05
    exchange_vocab_size: int = 16
    num_stocks: int = 500
    attention_softmax_in_fp32: bool = True


@dataclass(slots=True)
class CSRTConfig:
    architecture: str = "multisnap"
    d_model: int = 384
    symbol_emb_dim: int = 32
    exchange_emb_dim: int = 8
    time_of_day_emb_dim: int = 16
    point_branch_hidden_dim: int = 768
    point_branch_dropout: float = 0.05
    temporal_layers: int = 4
    set_layers: int = 4
    num_heads: int = 8
    ffn_expansion: int = 4
    dropout: float = 0.05
    exchange_vocab_size: int = 16
    num_stocks: int = 500
    num_times: int = 512
    use_gauss: bool = False
    attention_softmax_in_fp32: bool = True
    temporal_pool_last_k: int = 1
    snapshot_history_steps: int = 4
    context_gate_enabled: bool = True
    set_writeback_enabled: bool = False
    fusion_dropout: float = 0.05
    use_engineered_context: bool = True


@dataclass(slots=True)
class TrainConfig:
    experiment_name: str = "panel_transformer"
    seed: int = 42
    torch_num_threads: int = 4
    torch_num_interop_threads: int = 1
    distributed_timeout_minutes: int = 180
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 4
    num_workers: int = 4
    prefetch_factor: int = 2
    learning_rate: float = 1.5e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.02
    max_epochs: int = 8
    gradient_clip_norm: float = 1.0
    huber_delta: float = 1.0
    label_a_weight: float = 1.0
    aux_b_loss_weight: float = 0.10
    aux_c_loss_weight: float = 0.10
    aux_last_k: int = 5
    aux_labela_weight: float = 0.10
    ema_decay: float = 0.999
    ema_update_after_step: int = 100
    ema_update_every: int = 1
    checkpoint_start_epoch: int = 1
    checkpoint_every_n_steps: int = 2000
    checkpoint_keep_limit: int = 12
    walk_forward_num_splits: int = 0
    walk_forward_gap_days: int = 0
    log_every_n_steps: int = 50
    skip_nonfinite_gradients: bool = True


@dataclass(slots=True)
class FullTrainConfig:
    experiment_name: str = "csrt_multisnap_context"
    seed: int = 42
    torch_num_threads: int = 4
    torch_num_interop_threads: int = 1
    distributed_timeout_minutes: int = 180
    per_device_train_batch_size: int = 10
    num_workers: int = 4
    prefetch_factor: int = 2
    learning_rate: float = 8e-5
    min_learning_rate: float = 4e-6
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.02
    max_epochs: int = 32
    gradient_clip_norm: float = 1.0
    cross_sectional_loss_weight: float = 0.5
    correlation_loss_weight: float = 1e-5
    log_every_n_steps: int = 50
    init_checkpoint: str = ""
    resume_checkpoint: str = ""
    resume_learning_rate: float = 1.2e-5
    resume_min_learning_rate: float = 1e-6
    resume_warmup_ratio: float = 0.01
    resume_extra_epochs: int = 8


@dataclass(slots=True)
class TreeTrainConfig:
    experiment_name: str = "lgb_residual_context"
    seed: int = 42
    mode: str = "residual"
    deep_checkpoint: str = "cache/experiments/csrt_multisnap/full_train/last.pt"
    sample_max_rows: int = 3_000_000
    val_sample_max_rows: int = 600_000
    val_tail_dates: int = 20
    batch_size_windows: int = 16
    feature_num_workers: int = 16
    lgb_num_threads: int = 48
    learning_rate: float = 0.03
    n_estimators: int = 800
    num_leaves: int = 255
    feature_fraction: float = 0.7
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    min_data_in_leaf: int = 200
    lambda_l1: float = 0.0
    lambda_l2: float = 1.0
    early_stopping_rounds: int = 100


@dataclass(slots=True)
class ProjectConfig:
    paths: PathConfig
    data: DataConfig = field(default_factory=DataConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    csrt: CSRTConfig = field(default_factory=CSRTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    full_train: FullTrainConfig = field(default_factory=FullTrainConfig)
    tree_train: TreeTrainConfig = field(default_factory=TreeTrainConfig)


def default_config(project_root: str | Path) -> ProjectConfig:
    root = Path(project_root).resolve()
    data_dir = root / "data"
    raw_data_dir = data_dir / "raw"
    cache_dir = root / "cache"
    return ProjectConfig(
        paths=PathConfig(
            project_root=root,
            data_dir=data_dir,
            raw_data_dir=raw_data_dir,
            cache_dir=cache_dir,
            panel_cache_dir=cache_dir / "panel_cache",
            transform_dir=cache_dir / "transforms",
            experiment_dir=cache_dir / "experiments",
            log_dir=root / "logs",
            raw_train_path=raw_data_dir / "train.parquet",
            raw_test_path=raw_data_dir / "test.parquet",
            sample_csv_path=raw_data_dir / "sample_data.csv",
        )
    )


def config_to_dict(config: ProjectConfig) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        return value

    return convert(asdict(config))


def full_train_config_to_dict(config: ProjectConfig) -> dict[str, Any]:
    return {
        "mode": "full_train",
        "paths": config_to_dict(config)["paths"],
        "data": config_to_dict(config)["data"],
        "csrt": config_to_dict(config)["csrt"],
        "full_train": config_to_dict(config)["full_train"],
    }


def tree_train_config_to_dict(config: ProjectConfig) -> dict[str, Any]:
    return {
        "mode": "tree_train",
        "paths": config_to_dict(config)["paths"],
        "data": config_to_dict(config)["data"],
        "tree_train": config_to_dict(config)["tree_train"],
    }
