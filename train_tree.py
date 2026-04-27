from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from csrt_checkpoint import load_csrt_model
from config import default_config, tree_train_config_to_dict
from datasets.full_dataset import build_full_train_dataset
from tree_features import build_tree_features, flatten_targets
from utils.io import ensure_dir, write_json
from utils.runlog import setup_logger, tee_stderr
from utils.seed import seed_everything

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--mode", choices=("residual", "standalone"), default="")
    parser.add_argument("--deep-checkpoint", type=str, default="")
    return parser.parse_args()


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _build_window_splits(dataset, val_tail_dates: int) -> tuple[np.ndarray, np.ndarray]:
    date_idx = dataset.manifest[:, 0].astype(np.int64, copy=False)
    date_ids = dataset.date_ids[date_idx]
    unique_dates = np.unique(date_ids)
    if unique_dates.size <= 1:
        raise RuntimeError("Not enough dates to build tree train/val split.")
    val_count = max(1, min(int(val_tail_dates), unique_dates.size - 1))
    val_dates = set(unique_dates[-val_count:].tolist())
    is_val = np.isin(date_ids, np.fromiter(val_dates, dtype=np.int64, count=len(val_dates)))
    train_idx = np.flatnonzero(~is_val).astype(np.int64, copy=False)
    val_idx = np.flatnonzero(is_val).astype(np.int64, copy=False)
    if train_idx.size == 0 or val_idx.size == 0:
        raise RuntimeError("Tree split produced empty train or val windows.")
    return train_idx, val_idx


def _sample_window_indices(indices: np.ndarray, max_rows: int, rows_per_window: int, rng: np.random.Generator) -> np.ndarray:
    max_windows = max(1, int(np.ceil(float(max_rows) / float(rows_per_window))))
    if indices.size <= max_windows:
        return np.asarray(indices, dtype=np.int64)
    chosen = rng.choice(indices, size=max_windows, replace=False)
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}


@torch.no_grad()
def _predict_deep_batch(model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> np.ndarray:
    batch = _move_batch(batch, device)
    with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(
            raw=batch["raw"],
            mask=batch["mask"],
            time_valid=batch["time_valid"],
            stock_ids=batch["stockid"],
            exchange_ids=batch["exchange_ids"],
            time_ids_window=batch["time_ids_window"],
        )
    return output["pred_label_a"].float().detach().cpu().numpy()


def _collect_rows(
    dataset,
    window_indices: np.ndarray,
    batch_size_windows: int,
    feature_num_workers: int,
    max_rows: int,
    deep_model: torch.nn.Module | None = None,
    deep_device: torch.device | None = None,
    residual_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(
        Subset(dataset, window_indices.tolist()),
        batch_size=batch_size_windows,
        shuffle=False,
        num_workers=feature_num_workers,
        pin_memory=False,
        persistent_workers=feature_num_workers > 0,
        prefetch_factor=2 if feature_num_workers > 0 else None,
    )
    features_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    deep_chunks: list[np.ndarray] = []
    rows_collected = 0
    for batch in loader:
        deep_pred = _predict_deep_batch(deep_model, batch, deep_device) if deep_model is not None and deep_device is not None else None
        features = build_tree_features(
            raw=_to_numpy(batch["raw"]),
            mask=_to_numpy(batch["mask"]),
            stockid=_to_numpy(batch["stockid"])[0],
            exchange_ids=_to_numpy(batch["exchange_ids"])[0],
            timeid=_to_numpy(batch["timeid"])[:, 0],
            deep_pred=deep_pred,
        )
        target, valid = flatten_targets(_to_numpy(batch["target_a"]), _to_numpy(batch["weight"]))
        deep_flat = deep_pred.reshape(-1).astype(np.float32, copy=False) if deep_pred is not None else np.zeros_like(target)
        if not np.any(valid):
            continue
        features = features[valid]
        deep_flat = deep_flat[valid]
        target = target[valid] - deep_flat if residual_mode else target[valid]
        remaining = max_rows - rows_collected
        if remaining <= 0:
            break
        if features.shape[0] > remaining:
            features = features[:remaining]
            target = target[:remaining]
            deep_flat = deep_flat[:remaining]
        features_chunks.append(features.astype(np.float32, copy=False))
        target_chunks.append(target.astype(np.float32, copy=False))
        deep_chunks.append(deep_flat.astype(np.float32, copy=False))
        rows_collected += int(features.shape[0])
        if rows_collected >= max_rows:
            break
    if not features_chunks:
        raise RuntimeError("No valid rows collected for tree training.")
    return (
        np.concatenate(features_chunks, axis=0),
        np.concatenate(target_chunks, axis=0),
        np.concatenate(deep_chunks, axis=0),
    )


def _rmse(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(pred - target), dtype=np.float64)))


def _r2(target: np.ndarray, pred: np.ndarray) -> float:
    target_mean = float(np.mean(target, dtype=np.float64))
    ss_res = float(np.sum(np.square(target - pred), dtype=np.float64))
    ss_tot = float(np.sum(np.square(target - target_mean), dtype=np.float64))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def main() -> None:
    args = _parse_args()
    config = default_config(PROJECT_ROOT)
    if args.seed >= 0:
        config.tree_train.seed = int(args.seed)
    if args.mode.strip():
        config.tree_train.mode = args.mode.strip()
    if str(config.tree_train.mode).lower() == "standalone":
        config.tree_train.deep_checkpoint = ""
    if args.experiment_name.strip():
        config.tree_train.experiment_name = args.experiment_name.strip()
    elif str(config.tree_train.mode).lower() == "standalone" and config.tree_train.experiment_name == "lgb_residual_context":
        config.tree_train.experiment_name = "lgb_context"
    if args.deep_checkpoint.strip():
        config.tree_train.deep_checkpoint = args.deep_checkpoint.strip()

    experiment_dir = ensure_dir(config.paths.experiment_dir / config.tree_train.experiment_name / "full_train")
    log_dir = ensure_dir(config.paths.log_dir / "train_tree" / config.tree_train.experiment_name)
    log_path = log_dir / "train.log"
    stderr_capture = tee_stderr(log_path)
    logger = setup_logger("train_tree", log_path, stdout=True)

    try:
        seed_everything(config.tree_train.seed)
        write_json(experiment_dir / "config.json", tree_train_config_to_dict(config))

        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError("lightgbm is required for train_tree.py") from exc

        dataset = build_full_train_dataset(config)
        train_windows, val_windows = _build_window_splits(dataset, config.tree_train.val_tail_dates)
        rng = np.random.default_rng(config.tree_train.seed)
        train_windows = _sample_window_indices(train_windows, config.tree_train.sample_max_rows, config.data.num_stocks, rng)
        val_windows = _sample_window_indices(val_windows, config.tree_train.val_sample_max_rows, config.data.num_stocks, rng)
        deep_model = None
        deep_device = None
        residual_mode = str(config.tree_train.mode).lower() == "residual"
        if residual_mode:
            deep_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            deep_model = load_csrt_model(config, config.tree_train.deep_checkpoint, deep_device)

        logger.info(
            "start tree training experiment=%s mode=%s train_windows=%s val_windows=%s",
            config.tree_train.experiment_name,
            config.tree_train.mode,
            train_windows.size,
            val_windows.size,
        )

        train_x, train_y, train_base = _collect_rows(
            dataset=dataset,
            window_indices=train_windows,
            batch_size_windows=config.tree_train.batch_size_windows,
            feature_num_workers=config.tree_train.feature_num_workers,
            max_rows=config.tree_train.sample_max_rows,
            deep_model=deep_model,
            deep_device=deep_device,
            residual_mode=residual_mode,
        )
        val_x, val_y, val_base = _collect_rows(
            dataset=dataset,
            window_indices=val_windows,
            batch_size_windows=config.tree_train.batch_size_windows,
            feature_num_workers=config.tree_train.feature_num_workers,
            max_rows=config.tree_train.val_sample_max_rows,
            deep_model=deep_model,
            deep_device=deep_device,
            residual_mode=residual_mode,
        )

        logger.info(
            "tree_matrix train_rows=%s val_rows=%s feature_dim=%s",
            train_x.shape[0],
            val_x.shape[0],
            train_x.shape[1],
        )

        params = {
            "objective": "regression",
            "metric": "l2",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "learning_rate": float(config.tree_train.learning_rate),
            "num_leaves": int(config.tree_train.num_leaves),
            "feature_fraction": float(config.tree_train.feature_fraction),
            "bagging_fraction": float(config.tree_train.bagging_fraction),
            "bagging_freq": int(config.tree_train.bagging_freq),
            "min_data_in_leaf": int(config.tree_train.min_data_in_leaf),
            "lambda_l1": float(config.tree_train.lambda_l1),
            "lambda_l2": float(config.tree_train.lambda_l2),
            "seed": int(config.tree_train.seed),
            "feature_fraction_seed": int(config.tree_train.seed),
            "bagging_seed": int(config.tree_train.seed),
            "data_random_seed": int(config.tree_train.seed),
            "num_threads": max(1, int(config.tree_train.lgb_num_threads)),
        }

        categorical_features = [train_x.shape[1] - 2, train_x.shape[1] - 1]
        train_set = lgb.Dataset(train_x, label=train_y, free_raw_data=False, categorical_feature=categorical_features)
        val_set = lgb.Dataset(val_x, label=val_y, reference=train_set, free_raw_data=False, categorical_feature=categorical_features)
        booster = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=int(config.tree_train.n_estimators),
            valid_sets=[train_set, val_set],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(int(config.tree_train.early_stopping_rounds)),
                lgb.log_evaluation(50),
            ],
        )

        best_iteration = int(booster.best_iteration or config.tree_train.n_estimators)
        val_residual_pred = booster.predict(val_x, num_iteration=best_iteration)
        train_residual_pred = booster.predict(train_x, num_iteration=best_iteration)
        val_pred = val_residual_pred + val_base if residual_mode else val_residual_pred
        train_pred = train_residual_pred + train_base if residual_mode else train_residual_pred
        val_target = val_y + val_base if residual_mode else val_y
        train_target = train_y + train_base if residual_mode else train_y

        final_x = np.concatenate([train_x, val_x], axis=0)
        final_y = np.concatenate([train_y, val_y], axis=0)
        final_set = lgb.Dataset(final_x, label=final_y, free_raw_data=False, categorical_feature=categorical_features)
        final_booster = lgb.train(
            params=params,
            train_set=final_set,
            num_boost_round=best_iteration,
            valid_sets=[],
            callbacks=[],
        )

        metrics = {
            "mode": config.tree_train.mode,
            "train_rows": int(train_x.shape[0]),
            "val_rows": int(val_x.shape[0]),
            "feature_dim": int(train_x.shape[1]),
            "best_iteration": best_iteration,
            "final_train_rows": int(final_x.shape[0]),
            "train_rmse": _rmse(train_target, train_pred),
            "val_rmse": _rmse(val_target, val_pred),
            "val_r2": _r2(val_target, val_pred),
        }

        model_path = experiment_dir / "model.txt"
        final_booster.save_model(str(model_path), num_iteration=best_iteration)
        write_json(experiment_dir / "metrics.json", metrics)
        logger.info("tree_metrics %s", metrics)
        logger.info("saved_model=%s", model_path)
    finally:
        stderr_capture.close()


if __name__ == "__main__":
    main()
