from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import config_to_dict, default_config
from models import HybridSpatiotemporalTransformer
from training.builders import (
    build_loader_bundle,
    get_experiment_run_dir,
    get_transform_cache_paths,
    list_fold_specs,
    load_train_dateids,
)
from training.engine import Trainer
from training.experiment import (
    finalize_experiment,
    merge_prediction_shards,
    save_config_snapshot,
    save_prediction_shard,
    save_summary,
)
from utils.distributed import cleanup_distributed, ddp_barrier, discover_distributed_context, init_distributed
from utils.io import remove_path, strip_module_prefix
from utils.runlog import setup_logger, tee_stderr
from utils.seed import seed_everything


def _require_panel_cache(config) -> None:
    required = (
        config.paths.panel_cache_dir / "stock_ids.npy",
        config.paths.panel_cache_dir / "time_ids.npy",
        config.paths.panel_cache_dir / "exchange_by_stock.npy",
        config.paths.panel_cache_dir / "train" / "meta.json",
        config.paths.panel_cache_dir / "train" / "raw.f32.mmap",
        config.paths.panel_cache_dir / "train" / "mask.u8.mmap",
        config.paths.panel_cache_dir / "train" / "labels.f32.mmap",
        config.paths.panel_cache_dir / "train" / "row_index.i64.mmap",
        config.paths.panel_cache_dir / "test" / "meta.json",
        config.paths.panel_cache_dir / "test" / "raw.f32.mmap",
        config.paths.panel_cache_dir / "test" / "mask.u8.mmap",
        config.paths.panel_cache_dir / "test" / "labels.f32.mmap",
        config.paths.panel_cache_dir / "test" / "row_index.i64.mmap",
    )
    if all(path.exists() and path.stat().st_size > 0 for path in required):
        return
    raise RuntimeError("Panel cache not found. Please run `python prepare_data.py` before training.")


def _count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def _load_best_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(checkpoint["model"])
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(state_dict, strict=True)
    return checkpoint


def _configure_torch_runtime(config) -> None:
    try:
        torch.set_num_threads(max(1, int(config.train.torch_num_threads)))
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(max(1, int(config.train.torch_num_interop_threads)))
    except RuntimeError:
        pass
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _require_transform_cache(config, fold_spec) -> None:
    paths = get_transform_cache_paths(config, config.train.experiment_name, fold_spec)
    missing = [
        str(path)
        for key, path in paths.items()
        if key != "transform_dir" and (not path.exists() or path.stat().st_size == 0)
    ]
    if missing:
        raise RuntimeError(
            "Panel transforms not found for the selected fold. "
            "Please run `python prepare_data.py` first. "
            f"Missing: {missing}"
        )


def _fold_complete(fold_dir: Path) -> bool:
    required = (
        fold_dir / "best.pt",
        fold_dir / "summary.json",
        fold_dir / "val_pred.parquet",
        fold_dir / "test_pred.parquet",
        fold_dir / "config.json",
    )
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def _selected_fold_specs(config, requested_fold_index: int, train_dateids) -> list:
    fold_specs = list_fold_specs(config, train_dateids=train_dateids)
    if requested_fold_index >= 0:
        return [fold_specs[requested_fold_index]]
    return fold_specs


def _fold_log_dir(config, fold_spec) -> Path:
    return (
        config.paths.log_dir
        / "train"
        / config.train.experiment_name
        / config.data.validation_mode
        / f"fold_{fold_spec.fold_id:02d}"
    )


def _run_fold(config, runtime_ctx, fold_spec, experiment_dir: Path, train_dateids) -> None:
    fold_dir = experiment_dir / f"fold_{fold_spec.fold_id:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log_dir = _fold_log_dir(config, fold_spec)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / ("train.log" if runtime_ctx.is_main_process else f"train_rank{runtime_ctx.rank}.log")
    stderr_capture = tee_stderr(log_path)
    logger = setup_logger(
        f"train_fold_{fold_spec.fold_id}_rank{runtime_ctx.rank}",
        log_path,
        stdout=runtime_ctx.is_main_process,
    )

    try:
        logger.info("start train")
        logger.info(
            "experiment=%s validation_mode=%s fold=%s seed=%s world_size=%s rank=%s local_rank=%s",
            config.train.experiment_name,
            config.data.validation_mode,
            fold_spec.fold_id,
            config.train.seed,
            runtime_ctx.world_size,
            runtime_ctx.rank,
            runtime_ctx.local_rank,
        )
        logger.info("log_path=%s", log_path)
        logger.info(
            "loss_weights label_a=%.4f label_b=%.4f label_c=%.4f aux_labela=%.4f",
            config.train.label_a_weight,
            config.train.aux_b_loss_weight,
            config.train.aux_c_loss_weight,
            config.train.aux_labela_weight,
        )

        if _fold_complete(fold_dir):
            logger.info("skip fold=%s: completed artifacts already exist.", fold_spec.fold_id)
            return

        seed_everything(config.train.seed + runtime_ctx.rank + fold_spec.fold_id)
        _require_transform_cache(config, fold_spec)

        if runtime_ctx.is_main_process:
            remove_path(fold_dir / "metrics.jsonl")
            save_config_snapshot(
                fold_dir,
                {
                    **config_to_dict(config),
                    "experiment": config.train.experiment_name,
                    "validation_mode": config.data.validation_mode,
                    "fold_index": fold_spec.fold_id,
                    "fold_spec": {
                        "train_dates": fold_spec.train_dates,
                        "valid_dates": fold_spec.valid_dates,
                        "purged_dates": fold_spec.purged_dates,
                    },
                },
            )
        ddp_barrier()

        bundle = build_loader_bundle(
            config=config,
            experiment=config.train.experiment_name,
            fold_spec=fold_spec,
            distributed=runtime_ctx.enabled,
            train_dateids=train_dateids,
        )
        device = torch.device("cuda", runtime_ctx.local_rank) if torch.cuda.is_available() else torch.device("cpu")
        model = HybridSpatiotemporalTransformer(config.model, config.data.num_features).to(device)
        total_params, trainable_params = _count_parameters(model)
        logger.info("device=%s", device)
        logger.info("model_params total=%s trainable=%s", total_params, trainable_params)

        if runtime_ctx.enabled:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[runtime_ctx.local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )

        trainer = Trainer(
            config=config,
            model=model,
            device=device,
            metrics_path=bundle.fold_dir / "metrics.jsonl",
            distributed_ctx=runtime_ctx,
            logger=logger,
        )
        checkpoint_path = bundle.fold_dir / "best.pt"
        metrics = trainer.fit(bundle.train_loader, bundle.valid_loader, checkpoint_path, bundle.walk_forward_loader)
        ddp_barrier()

        checkpoint = _load_best_checkpoint(model, checkpoint_path, device)
        logger.info("best_metrics=%s", checkpoint.get("metrics", metrics))

        val_payload = trainer.collect_predictions(bundle.valid_loader)
        test_payload = trainer.collect_predictions(bundle.test_loader)
        shard_rank = runtime_ctx.rank if runtime_ctx.enabled else 0
        save_prediction_shard(bundle.fold_dir, "val", shard_rank, val_payload)
        save_prediction_shard(bundle.fold_dir, "test", shard_rank, test_payload)
        ddp_barrier()

        if runtime_ctx.is_main_process:
            merge_prediction_shards(bundle.fold_dir, "val")
            merge_prediction_shards(bundle.fold_dir, "test")
            save_summary(
                bundle.fold_dir,
                {
                    "fold_id": fold_spec.fold_id,
                    "mode": config.data.validation_mode,
                    "best_metrics": checkpoint.get("metrics", metrics),
                },
            )
            logger.info("fold=%s completed", fold_spec.fold_id)
        ddp_barrier()
    finally:
        stderr_capture.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-index", type=int, default=-1)
    args = parser.parse_args()

    config = default_config(PROJECT_ROOT)
    _configure_torch_runtime(config)
    _require_panel_cache(config)
    train_dateids = load_train_dateids(config)
    pre_dist_ctx = discover_distributed_context()
    runtime_ctx = init_distributed(
        pre_dist_ctx,
        timeout=timedelta(minutes=config.train.distributed_timeout_minutes),
    )
    experiment_dir = get_experiment_run_dir(config, config.train.experiment_name)
    requested_folds = _selected_fold_specs(config, args.fold_index, train_dateids)
    try:
        for fold_spec in requested_folds:
            _run_fold(config, runtime_ctx, fold_spec, experiment_dir, train_dateids)
        if runtime_ctx.is_main_process:
            summary = finalize_experiment(experiment_dir)
            print({"experiment_dir": str(experiment_dir), "summary": summary})
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
