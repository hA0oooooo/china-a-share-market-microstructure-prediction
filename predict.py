from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from csrt_checkpoint import checkpoint_model_state, configure_csrt_from_state, load_csrt_model
from config import ProjectConfig, default_config
from datasets.dataset import open_panel_cache
from datasets.full_dataset import build_full_test_dataset
from models import CrossSectionalResidualTemporalTransformer, HybridSpatiotemporalTransformer
from tree_features import build_tree_features
from training.builders import build_loader_bundle, get_experiment_run_dir, list_fold_specs, load_train_dateids
from training.engine import Trainer
from training.experiment import finalize_experiment, merge_prediction_shards, save_prediction_shard
from utils.io import ensure_dir, read_json, strip_module_prefix


def _expected_submission_rows(config: ProjectConfig) -> int:
    return int(open_panel_cache(config, "test").meta["row_count"])


def _submission_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _validate_submission(path: Path, expected_rows: int) -> None:
    actual_rows = _submission_rows(path)
    if actual_rows != expected_rows:
        raise RuntimeError(
            f"Bad submission row count: {actual_rows} rows, expected {expected_rows}. "
            "Run prediction again before submitting."
        )


def _load_panel_model(config: ProjectConfig, checkpoint_path: Path, device: torch.device) -> HybridSpatiotemporalTransformer:
    model = HybridSpatiotemporalTransformer(config.model, config.data.num_features).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint_model_state(checkpoint), strict=True)
    model.eval()
    return model


def _load_csrt_model(config: ProjectConfig, checkpoint_path: Path, device: torch.device) -> CrossSectionalResidualTemporalTransformer:
    return load_csrt_model(config, checkpoint_path, device)


def _default_csrt_checkpoint(config: ProjectConfig) -> Path:
    base = config.paths.experiment_dir / config.full_train.experiment_name / "full_train"
    return base / "last.pt"


def _default_tree_checkpoint(config: ProjectConfig) -> Path:
    base = config.paths.experiment_dir / config.tree_train.experiment_name / "full_train"
    return base / "model.txt"


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no visible GPU is available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _predict_panel(config: ProjectConfig, fold_index: int, checkpoint_name: str, device: torch.device) -> dict[str, Any]:
    train_dateids = load_train_dateids(config)
    fold_specs = list_fold_specs(config, train_dateids=train_dateids)
    selected_specs = [fold_specs[fold_index]] if fold_index >= 0 else fold_specs
    test_predictions: list[str] = []
    experiment_dir = get_experiment_run_dir(config, config.train.experiment_name)

    for fold_spec in selected_specs:
        bundle = build_loader_bundle(
            config=config,
            experiment=config.train.experiment_name,
            fold_spec=fold_spec,
            distributed=False,
            train_dateids=train_dateids,
        )
        checkpoint_path = bundle.fold_dir / checkpoint_name
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for fold={fold_spec.fold_id}: {checkpoint_path}")

        model = _load_panel_model(config, checkpoint_path, device)
        trainer = Trainer(config=config, model=model, device=device, metrics_path=bundle.fold_dir / "predict_metrics.jsonl")
        test_payload = trainer.collect_predictions(bundle.test_loader)
        save_prediction_shard(bundle.fold_dir, "test", 0, test_payload)
        output_path = merge_prediction_shards(bundle.fold_dir, "test")
        test_predictions.append(str(output_path))

        del trainer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = finalize_experiment(experiment_dir)
    submission_path = experiment_dir / "submission.csv"
    _validate_submission(submission_path, _expected_submission_rows(config))
    return {"experiment_dir": str(experiment_dir), "submission": str(submission_path), "test_predictions": test_predictions, "summary": summary}


def _finalize_panel(config: ProjectConfig) -> dict[str, Any]:
    experiment_dir = get_experiment_run_dir(config, config.train.experiment_name)
    summary = finalize_experiment(experiment_dir)
    submission_path = experiment_dir / "submission.csv"
    if submission_path.exists():
        _validate_submission(submission_path, _expected_submission_rows(config))
    return {"experiment_dir": str(experiment_dir), "submission": str(submission_path), "summary": summary}


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {key: value.to(device, non_blocking=non_blocking) for key, value in batch.items()}


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _tree_runtime_config(base_config: ProjectConfig, checkpoint_path: Path) -> ProjectConfig:
    config = default_config(PROJECT_ROOT)
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.exists():
        return base_config
    payload = read_json(config_path)
    tree_payload = payload.get("tree_train", {})
    for key, value in tree_payload.items():
        if hasattr(config.tree_train, key):
            setattr(config.tree_train, key, value)
    return config


@torch.no_grad()
def _predict_csrt(config: ProjectConfig, checkpoint_path: Path, output_path: Path, batch_size: int, device: torch.device) -> dict[str, Any]:
    dataset = build_full_test_dataset(config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.full_train.num_workers,
        pin_memory=True,
        persistent_workers=config.full_train.num_workers > 0,
        prefetch_factor=config.full_train.prefetch_factor if config.full_train.num_workers > 0 else None,
    )
    model = _load_csrt_model(config, checkpoint_path, device)
    ensure_dir(output_path.parent)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Uid", "prediction"])
        for batch in loader:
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
            prediction = output["pred_label_a"].float().detach().cpu().numpy().reshape(-1)
            stockid = batch["stockid"].detach().cpu().numpy().reshape(-1)
            dateid = batch["dateid"].detach().cpu().numpy().reshape(-1)
            timeid = batch["timeid"].detach().cpu().numpy().reshape(-1)
            order = np.argsort(batch["row_index"].detach().cpu().numpy().reshape(-1))
            for idx in order:
                writer.writerow([f"{int(stockid[idx])}|{int(dateid[idx])}|{int(timeid[idx])}", float(prediction[idx])])

    _validate_submission(output_path, _expected_submission_rows(config))
    return {"checkpoint": str(checkpoint_path), "submission": str(output_path), "rows": _submission_rows(output_path)}


@torch.no_grad()
def _predict_tree(config: ProjectConfig, checkpoint_path: Path, output_path: Path, batch_size: int, device: torch.device) -> dict[str, Any]:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("lightgbm is required for tree prediction") from exc

    config = _tree_runtime_config(config, checkpoint_path)
    booster = lgb.Booster(model_file=str(checkpoint_path))
    dataset = build_full_test_dataset(config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.tree_train.feature_num_workers,
        pin_memory=False,
        persistent_workers=config.tree_train.feature_num_workers > 0,
        prefetch_factor=2 if config.tree_train.feature_num_workers > 0 else None,
    )
    ensure_dir(output_path.parent)
    deep_model = None
    deep_device = None
    residual_mode = str(config.tree_train.mode).lower() == "residual"
    if residual_mode:
        deep_device = device
        deep_model = load_csrt_model(config, config.tree_train.deep_checkpoint, deep_device)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Uid", "prediction"])
        for batch in loader:
            deep_pred = None
            if residual_mode and deep_model is not None and deep_device is not None:
                moved = _move_batch(batch, deep_device)
                with torch.amp.autocast(device_type="cuda" if deep_device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=deep_device.type == "cuda"):
                    output = deep_model(
                        raw=moved["raw"],
                        mask=moved["mask"],
                        time_valid=moved["time_valid"],
                        stock_ids=moved["stockid"],
                        exchange_ids=moved["exchange_ids"],
                        time_ids_window=moved["time_ids_window"],
                    )
                deep_pred = output["pred_label_a"].float().detach().cpu().numpy()
            features = build_tree_features(
                raw=_to_numpy(batch["raw"]),
                mask=_to_numpy(batch["mask"]),
                stockid=_to_numpy(batch["stockid"])[0],
                exchange_ids=_to_numpy(batch["exchange_ids"])[0],
                timeid=_to_numpy(batch["timeid"])[:, 0],
                deep_pred=deep_pred,
            )
            prediction = booster.predict(features, num_iteration=booster.best_iteration).reshape(-1)
            if deep_pred is not None:
                prediction = prediction + deep_pred.reshape(-1)
            stockid = _to_numpy(batch["stockid"]).reshape(-1)
            dateid = _to_numpy(batch["dateid"]).reshape(-1)
            timeid = _to_numpy(batch["timeid"]).reshape(-1)
            order = np.argsort(_to_numpy(batch["row_index"]).reshape(-1))
            for idx in order:
                writer.writerow([f"{int(stockid[idx])}|{int(dateid[idx])}|{int(timeid[idx])}", float(prediction[idx])])

    _validate_submission(output_path, _expected_submission_rows(config))
    return {"checkpoint": str(checkpoint_path), "submission": str(output_path), "rows": _submission_rows(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("panel", "csrt", "tree"), default="panel")
    parser.add_argument("--fold-index", type=int, default=-1)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--checkpoint-name", type=str, default="best.pt")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    config = default_config(PROJECT_ROOT)
    device = _resolve_device(args.device)
    if args.model == "panel":
        if args.finalize_only:
            print(_finalize_panel(config))
        else:
            print(_predict_panel(config, args.fold_index, args.checkpoint_name, device))
        return

    if args.model == "csrt":
        checkpoint = Path(args.checkpoint) if args.checkpoint else _default_csrt_checkpoint(config)
        output = Path(args.output) if args.output else config.paths.experiment_dir / config.full_train.experiment_name / "full_train" / "submission.csv"
        batch_size = args.batch_size if args.batch_size > 0 else config.train.per_device_eval_batch_size
        print(_predict_csrt(config, checkpoint, output, batch_size, device))
        return

    checkpoint = Path(args.checkpoint) if args.checkpoint else _default_tree_checkpoint(config)
    output = Path(args.output) if args.output else config.paths.experiment_dir / config.tree_train.experiment_name / "full_train" / "submission.csv"
    batch_size = args.batch_size if args.batch_size > 0 else config.tree_train.batch_size_windows
    print(_predict_tree(config, checkpoint, output, batch_size, device))


if __name__ == "__main__":
    main()
