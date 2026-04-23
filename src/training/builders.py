from __future__ import annotations

import math
from dataclasses import dataclass
from logging import Logger
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from config import ProjectConfig
from datasets.dataset import PanelWindowDataset, open_panel_cache
from datasets.rankgauss import ApproxRankGauss
from datasets.splits import FoldSpec, build_purged_kfold
from utils.io import ensure_dir, read_json


@dataclass(slots=True)
class LoaderBundle:
    fold_spec: FoldSpec
    fold_dir: Path
    transform_dir: Path
    train_loader: DataLoader
    valid_loader: DataLoader
    walk_forward_loader: DataLoader | None
    test_loader: DataLoader


class ChunkShuffleSampler(Sampler[int]):
    def __init__(self, dataset: Dataset, chunk_size: int, seed: int) -> None:
        self.dataset = dataset
        self.chunk_size = max(1, int(chunk_size))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        num_items = len(self.dataset)
        if num_items == 0:
            return iter(())
        num_chunks = math.ceil(num_items / self.chunk_size)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        chunk_order = torch.randperm(num_chunks, generator=generator).tolist()

        def iterator():
            for chunk_id in chunk_order:
                start = chunk_id * self.chunk_size
                end = min(num_items, start + self.chunk_size)
                for index in range(start, end):
                    yield index

        return iterator()

    def __len__(self) -> int:
        return len(self.dataset)


class DistributedChunkShuffleSampler(Sampler[int]):
    def __init__(self, dataset: Dataset, num_replicas: int, rank: int, chunk_size: int, seed: int) -> None:
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.chunk_size = max(1, int(chunk_size))
        self.seed = seed
        self.epoch = 0
        self.num_samples = math.ceil(len(self.dataset) / self.num_replicas) if len(self.dataset) > 0 else 0
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        num_items = len(self.dataset)
        if num_items == 0:
            return iter(())
        num_chunks = math.ceil(num_items / self.chunk_size)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        chunk_order = torch.randperm(num_chunks, generator=generator).tolist()
        ordered_indices: list[int] = []
        for chunk_id in chunk_order:
            start = chunk_id * self.chunk_size
            end = min(num_items, start + self.chunk_size)
            ordered_indices.extend(range(start, end))
        if not ordered_indices:
            return iter(())
        if len(ordered_indices) < self.total_size:
            ordered_indices.extend(ordered_indices[: self.total_size - len(ordered_indices)])
        else:
            ordered_indices = ordered_indices[: self.total_size]
        assigned_indices = ordered_indices[self.rank : self.total_size : self.num_replicas]

        def iterator():
            for index in assigned_indices:
                yield index

        return iterator()

    def __len__(self) -> int:
        return self.num_samples


class DistributedSliceSampler(Sampler[int]):
    def __init__(self, dataset: Dataset, num_replicas: int, rank: int) -> None:
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        num_items = len(self.dataset)
        start = (num_items * self.rank) // self.num_replicas
        end = (num_items * (self.rank + 1)) // self.num_replicas
        return iter(range(start, end))

    def __len__(self) -> int:
        num_items = len(self.dataset)
        start = (num_items * self.rank) // self.num_replicas
        end = (num_items * (self.rank + 1)) // self.num_replicas
        return max(0, end - start)


def _log(message: str, logger: Logger | None = None) -> None:
    if logger is None:
        return
    logger.info(message)


def get_experiment_run_dir(config: ProjectConfig, experiment: str) -> Path:
    return config.paths.experiment_dir / experiment / config.data.validation_mode


def get_transform_run_dir(config: ProjectConfig, experiment: str) -> Path:
    return config.paths.transform_dir / experiment / config.data.validation_mode


def load_train_dateids(config: ProjectConfig) -> np.ndarray:
    return open_panel_cache(config, "train").date_ids


def list_fold_specs(config: ProjectConfig, train_dateids: np.ndarray | None = None) -> list[FoldSpec]:
    dateids = load_train_dateids(config) if train_dateids is None else np.asarray(train_dateids, dtype=np.int32)
    unique_dates = np.unique(dateids).tolist()
    if config.data.validation_mode in {"purged_kfold", "purged_5fold"}:
        return build_purged_kfold(
            unique_dates=unique_dates,
            num_folds=config.data.default_num_folds,
            purge_days=config.data.purge_days,
            mode=config.data.validation_mode,
        )
    raise ValueError(f"Unsupported validation_mode: {config.data.validation_mode}")


def get_transform_cache_paths(config: ProjectConfig, experiment: str, fold_spec: FoldSpec) -> dict[str, Path]:
    transform_dir = get_transform_run_dir(config, experiment) / f"fold_{fold_spec.fold_id:02d}"
    return {
        "transform_dir": transform_dir,
        "quantile_table": transform_dir / "quantile_table.npz",
        "transform_meta": transform_dir / "transform_meta.json",
        "gauss_train": transform_dir / "gauss_train.f16.mmap",
        "gauss_test": transform_dir / "gauss_test.f16.mmap",
        "train_manifest": transform_dir / "train_manifest.npy",
        "val_manifest": transform_dir / "val_manifest.npy",
        "wf_manifest": transform_dir / "wf_manifest.npy",
        "test_manifest": transform_dir / "test_manifest.npy",
    }


def prepare_all_fold_transforms(
    config: ProjectConfig,
    experiment: str,
    fold_specs: list[FoldSpec],
    seed: int,
    logger: Logger | None = None,
    train_dateids: np.ndarray | None = None,
) -> list[Path]:
    _ = train_dateids
    train_cache = open_panel_cache(config, "train")
    test_cache = open_panel_cache(config, "test")

    train_raw = train_cache.open_raw()
    train_mask = train_cache.open_mask()
    test_raw = test_cache.open_raw()
    test_mask = test_cache.open_mask()

    train_raw_2d = train_raw.reshape(-1, config.data.num_features)
    train_mask_2d = train_mask.reshape(-1, config.data.num_features)
    test_raw_2d = test_raw.reshape(-1, config.data.num_features)
    test_mask_2d = test_mask.reshape(-1, config.data.num_features)

    date_to_train_pos = {int(value): idx for idx, value in enumerate(train_cache.date_ids.tolist())}
    total_folds = len(fold_specs)
    created: list[Path] = []
    for order, fold_spec in enumerate(fold_specs, start=1):
        _log(f"[prepare_data] prepare transform {order}/{total_folds} fold={fold_spec.fold_id}", logger)
        paths = get_transform_cache_paths(config, experiment, fold_spec)
        transform_dir = ensure_dir(paths["transform_dir"])
        train_date_positions = np.asarray(
            [date_to_train_pos[int(value)] for value in fold_spec.train_dates],
            dtype=np.int32,
        )
        valid_date_positions = np.asarray(
            [date_to_train_pos[int(value)] for value in fold_spec.valid_dates],
            dtype=np.int32,
        )
        expected_meta = _expected_transform_meta(config, fold_spec, train_cache, test_cache)
        if _transform_ready(paths, expected_meta):
            _ensure_full_test_manifest(config, test_cache, paths["test_manifest"])
            _log(f"[prepare_data] skip fold={fold_spec.fold_id}: transformed panels already exist.", logger)
            created.append(transform_dir)
            continue

        sample_rows, train_row_count = _sample_train_flat_rows(
            train_date_positions,
            train_cache.num_times,
            train_cache.num_stocks,
            config.transform.sample_rows_per_feature,
            seed + fold_spec.fold_id,
        )
        transformer = ApproxRankGauss.fit(
            raw_features=train_raw_2d,
            feature_mask=train_mask_2d,
            sample_rows=sample_rows,
            config=config,
            train_row_count=train_row_count,
        )
        transformer.save(transform_dir)
        transformer.transform_memmap(
            raw_features=train_raw_2d,
            feature_mask=train_mask_2d,
            output_path=paths["gauss_train"],
            raw_shape=train_raw.shape,
            chunk_rows=config.data.transform_chunk_rows,
            num_workers=config.transform.num_workers,
        )
        transformer.transform_memmap(
            raw_features=test_raw_2d,
            feature_mask=test_mask_2d,
            output_path=paths["gauss_test"],
            raw_shape=test_raw.shape,
            chunk_rows=config.data.transform_chunk_rows,
            num_workers=config.transform.num_workers,
        )

        train_manifest = _build_window_manifest(
            date_positions=train_date_positions,
            time_ids=train_cache.time_ids,
            window_length=config.data.window_length,
            scored_timeid_cutoff=config.data.scored_timeid_cutoff,
            scored_only=True,
            full_window_only=config.data.full_window_only,
        )
        val_manifest = _build_window_manifest(
            date_positions=valid_date_positions,
            time_ids=train_cache.time_ids,
            window_length=config.data.window_length,
            scored_timeid_cutoff=config.data.scored_timeid_cutoff,
            scored_only=True,
            full_window_only=config.data.full_window_only,
        )
        test_manifest = _build_window_manifest(
            date_positions=np.arange(test_cache.num_dates, dtype=np.int32),
            time_ids=test_cache.time_ids,
            window_length=config.data.window_length,
            scored_timeid_cutoff=config.data.scored_timeid_cutoff,
            scored_only=False,
            full_window_only=False,
        )
        wf_manifest = _build_walk_forward_manifest(
            val_manifest=val_manifest,
            num_splits=config.train.walk_forward_num_splits,
            gap_windows=config.train.walk_forward_gap_days * train_cache.num_times,
        )
        np.save(paths["train_manifest"], train_manifest)
        np.save(paths["val_manifest"], val_manifest)
        np.save(paths["wf_manifest"], wf_manifest)
        np.save(paths["test_manifest"], test_manifest)

        from utils.io import write_json

        write_json(paths["transform_meta"], expected_meta)
        created.append(transform_dir)
    return created


def build_loader_bundle(
    config: ProjectConfig,
    experiment: str,
    fold_spec: FoldSpec,
    distributed: bool = False,
    train_dateids: np.ndarray | None = None,
) -> LoaderBundle:
    _ = train_dateids
    fold_dir = ensure_dir(get_experiment_run_dir(config, experiment) / f"fold_{fold_spec.fold_id:02d}")
    transform_dir = get_transform_run_dir(config, experiment) / f"fold_{fold_spec.fold_id:02d}"

    train_cache = open_panel_cache(config, "train")
    test_cache = open_panel_cache(config, "test")
    train_paths = get_transform_cache_paths(config, experiment, fold_spec)

    gauss_train = np.memmap(
        train_paths["gauss_train"],
        mode="r",
        dtype=np.float16,
        shape=(train_cache.num_dates, train_cache.num_times, train_cache.num_stocks, train_cache.num_features),
    )
    gauss_test = np.memmap(
        train_paths["gauss_test"],
        mode="r",
        dtype=np.float16,
        shape=(test_cache.num_dates, test_cache.num_times, test_cache.num_stocks, test_cache.num_features),
    )
    train_manifest = np.load(train_paths["train_manifest"])
    val_manifest = np.load(train_paths["val_manifest"])
    wf_manifest = np.load(train_paths["wf_manifest"]) if train_paths["wf_manifest"].exists() else np.empty((0, 2), dtype=np.int32)
    _ensure_full_test_manifest(config, test_cache, train_paths["test_manifest"])
    test_manifest = np.load(train_paths["test_manifest"])

    train_dataset = PanelWindowDataset(
        raw_panel=train_cache.open_raw(),
        gauss_panel=gauss_train,
        mask_panel=train_cache.open_mask(),
        labels_panel=train_cache.open_labels(),
        row_index_panel=train_cache.open_row_index(),
        manifest=train_manifest,
        date_ids=train_cache.date_ids,
        time_ids=train_cache.time_ids,
        stock_ids=train_cache.stock_ids,
        exchange_by_stock=train_cache.exchange_by_stock,
        window_length=config.data.window_length,
        scored_timeid_cutoff=config.data.scored_timeid_cutoff,
    )
    valid_dataset = PanelWindowDataset(
        raw_panel=train_cache.open_raw(),
        gauss_panel=gauss_train,
        mask_panel=train_cache.open_mask(),
        labels_panel=train_cache.open_labels(),
        row_index_panel=train_cache.open_row_index(),
        manifest=val_manifest,
        date_ids=train_cache.date_ids,
        time_ids=train_cache.time_ids,
        stock_ids=train_cache.stock_ids,
        exchange_by_stock=train_cache.exchange_by_stock,
        window_length=config.data.window_length,
        scored_timeid_cutoff=config.data.scored_timeid_cutoff,
    )
    walk_forward_dataset = None
    if wf_manifest.size > 0:
        walk_forward_dataset = PanelWindowDataset(
            raw_panel=train_cache.open_raw(),
            gauss_panel=gauss_train,
            mask_panel=train_cache.open_mask(),
            labels_panel=train_cache.open_labels(),
            row_index_panel=train_cache.open_row_index(),
            manifest=wf_manifest,
            date_ids=train_cache.date_ids,
            time_ids=train_cache.time_ids,
            stock_ids=train_cache.stock_ids,
            exchange_by_stock=train_cache.exchange_by_stock,
            window_length=config.data.window_length,
            scored_timeid_cutoff=config.data.scored_timeid_cutoff,
        )
    test_dataset = PanelWindowDataset(
        raw_panel=test_cache.open_raw(),
        gauss_panel=gauss_test,
        mask_panel=test_cache.open_mask(),
        labels_panel=test_cache.open_labels(),
        row_index_panel=test_cache.open_row_index(),
        manifest=test_manifest,
        date_ids=test_cache.date_ids,
        time_ids=test_cache.time_ids,
        stock_ids=test_cache.stock_ids,
        exchange_by_stock=test_cache.exchange_by_stock,
        window_length=config.data.window_length,
        scored_timeid_cutoff=config.data.scored_timeid_cutoff,
    )

    if distributed:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        train_sampler: Sampler[int] | None = DistributedChunkShuffleSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            chunk_size=512,
            seed=config.train.seed + fold_spec.fold_id,
        )
        valid_sampler = DistributedSliceSampler(valid_dataset, num_replicas=world_size, rank=rank)
        walk_forward_sampler = (
            DistributedSliceSampler(walk_forward_dataset, num_replicas=world_size, rank=rank)
            if walk_forward_dataset is not None
            else None
        )
        test_sampler = DistributedSliceSampler(test_dataset, num_replicas=world_size, rank=rank)
    else:
        train_sampler = ChunkShuffleSampler(train_dataset, chunk_size=512, seed=config.train.seed + fold_spec.fold_id)
        valid_sampler = None
        walk_forward_sampler = None
        test_sampler = None

    persistent_workers = config.train.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.per_device_train_batch_size,
        sampler=train_sampler,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=config.train.prefetch_factor if persistent_workers else None,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.train.per_device_eval_batch_size,
        sampler=valid_sampler,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=config.train.prefetch_factor if persistent_workers else None,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.train.per_device_eval_batch_size,
        sampler=test_sampler,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=config.train.prefetch_factor if persistent_workers else None,
    )
    walk_forward_loader = None
    if walk_forward_dataset is not None:
        walk_forward_loader = DataLoader(
            walk_forward_dataset,
            batch_size=config.train.per_device_eval_batch_size,
            sampler=walk_forward_sampler,
            shuffle=False,
            num_workers=config.train.num_workers,
            pin_memory=True,
            persistent_workers=persistent_workers,
            prefetch_factor=config.train.prefetch_factor if persistent_workers else None,
        )
    return LoaderBundle(
        fold_spec=fold_spec,
        fold_dir=fold_dir,
        transform_dir=transform_dir,
        train_loader=train_loader,
        valid_loader=valid_loader,
        walk_forward_loader=walk_forward_loader,
        test_loader=test_loader,
    )


def _expected_transform_meta(
    config: ProjectConfig,
    fold_spec: FoldSpec,
    train_cache,
    test_cache,
) -> dict:
    return {
        "validation_mode": config.data.validation_mode,
        "default_num_folds": config.data.default_num_folds,
        "purge_days": config.data.purge_days,
        "window_length": config.data.window_length,
        "full_window_only": config.data.full_window_only,
        "scored_timeid_cutoff": config.data.scored_timeid_cutoff,
        "sample_rows_per_feature": config.transform.sample_rows_per_feature,
        "num_knots": config.transform.num_knots,
        "probability_clip": config.transform.probability_clip,
        "walk_forward_num_splits": config.train.walk_forward_num_splits,
        "walk_forward_gap_days": config.train.walk_forward_gap_days,
        "train_dates": fold_spec.train_dates,
        "valid_dates": fold_spec.valid_dates,
        "train_shape": [train_cache.num_dates, train_cache.num_times, train_cache.num_stocks, train_cache.num_features],
        "test_shape": [test_cache.num_dates, test_cache.num_times, test_cache.num_stocks, test_cache.num_features],
    }


def _transform_ready(paths: dict[str, Path], expected_meta: dict) -> bool:
    required = (
        paths["quantile_table"],
        paths["transform_meta"],
        paths["gauss_train"],
        paths["gauss_test"],
        paths["train_manifest"],
        paths["val_manifest"],
        paths["wf_manifest"],
        paths["test_manifest"],
    )
    if not all(path.exists() and path.stat().st_size > 0 for path in required):
        return False
    existing = read_json(paths["transform_meta"])
    return existing == expected_meta


def _sample_train_flat_rows(
    train_date_positions: np.ndarray,
    num_times: int,
    num_stocks: int,
    sample_rows_per_feature: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    rows_per_date = int(num_times * num_stocks)
    total_rows = int(train_date_positions.size * rows_per_date)
    rng = np.random.default_rng(seed)
    sample_size = min(int(sample_rows_per_feature), total_rows)
    sampled_ordinals = np.sort(rng.choice(total_rows, size=sample_size, replace=False))
    date_choice = sampled_ordinals // rows_per_date
    offset_within_date = sampled_ordinals % rows_per_date
    sampled_rows = train_date_positions[date_choice] * rows_per_date + offset_within_date
    return sampled_rows.astype(np.int64, copy=False), total_rows


def _build_window_manifest(
    date_positions: np.ndarray,
    time_ids: np.ndarray,
    window_length: int,
    scored_timeid_cutoff: int,
    scored_only: bool,
    full_window_only: bool,
) -> np.ndarray:
    min_end_time_idx = max(0, int(window_length) - 1) if full_window_only else 0
    valid_time_positions = np.arange(min_end_time_idx, time_ids.shape[0], dtype=np.int32)
    if scored_only:
        scored_mask = time_ids[valid_time_positions] < scored_timeid_cutoff
        valid_time_positions = valid_time_positions[scored_mask]
    date_column = np.repeat(date_positions.astype(np.int32), valid_time_positions.shape[0])
    time_column = np.tile(valid_time_positions.astype(np.int32), date_positions.shape[0])
    manifest = np.column_stack([date_column, time_column]).astype(np.int32, copy=False)
    return manifest


def _ensure_full_test_manifest(config: ProjectConfig, test_cache, manifest_path: Path) -> None:
    expected_rows = int(test_cache.num_dates * test_cache.num_times)
    needs_write = True
    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        try:
            existing = np.load(manifest_path, mmap_mode="r")
            needs_write = int(existing.shape[0]) != expected_rows
        except Exception:
            needs_write = True
    if not needs_write:
        return
    manifest = _build_window_manifest(
        date_positions=np.arange(test_cache.num_dates, dtype=np.int32),
        time_ids=test_cache.time_ids,
        window_length=config.data.window_length,
        scored_timeid_cutoff=config.data.scored_timeid_cutoff,
        scored_only=False,
        full_window_only=False,
    )
    ensure_dir(manifest_path.parent)
    np.save(manifest_path, manifest)


def _build_walk_forward_manifest(
    val_manifest: np.ndarray,
    num_splits: int,
    gap_windows: int,
) -> np.ndarray:
    if int(num_splits) <= 0:
        return np.empty((0, 2), dtype=np.int32)
    if val_manifest.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    ordered = np.asarray(val_manifest, dtype=np.int32)
    if gap_windows > 0 and ordered.shape[0] > gap_windows:
        ordered = ordered[:-gap_windows]
    if ordered.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    splits = max(1, int(num_splits))
    segment = max(1, ordered.shape[0] // (splits + 1))
    return ordered[-segment:]
