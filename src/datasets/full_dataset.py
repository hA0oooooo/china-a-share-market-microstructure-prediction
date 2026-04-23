from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from config import ProjectConfig
from datasets.dataset import PanelCache, open_panel_cache
from utils.io import ensure_dir


def get_full_manifest_path(config: ProjectConfig) -> Path:
    return config.paths.cache_dir / "manifests" / "full_train_manifest.npy"


def get_full_test_manifest_path(config: ProjectConfig) -> Path:
    return config.paths.cache_dir / "manifests" / "full_test_manifest.npy"


def _build_scored_manifest_for_dates(config: ProjectConfig, cache: PanelCache, date_positions: np.ndarray) -> np.ndarray:
    min_end = config.data.window_length - 1
    valid_time_positions = np.arange(min_end, cache.num_times, dtype=np.int32)
    valid_time_positions = valid_time_positions[cache.time_ids[valid_time_positions] < config.data.scored_timeid_cutoff]
    date_column = np.repeat(date_positions, valid_time_positions.shape[0])
    time_column = np.tile(valid_time_positions, date_positions.shape[0])
    return np.column_stack([date_column, time_column]).astype(np.int32, copy=False)


def build_full_train_manifest(config: ProjectConfig, cache: PanelCache | None = None) -> np.ndarray:
    cache = cache or open_panel_cache(config, "train")
    train_positions = np.arange(cache.num_dates, dtype=np.int32)
    manifest = _build_scored_manifest_for_dates(config, cache, train_positions)
    path = get_full_manifest_path(config)
    ensure_dir(path.parent)
    np.save(path, manifest)
    return manifest


def build_full_test_manifest(config: ProjectConfig, cache: PanelCache | None = None) -> np.ndarray:
    cache = cache or open_panel_cache(config, "test")
    path = get_full_test_manifest_path(config)
    expected_rows = int(cache.num_dates * cache.num_times)
    if path.exists() and path.stat().st_size > 0:
        manifest = np.load(path)
        if int(manifest.shape[0]) == expected_rows:
            return manifest

    valid_time_positions = np.arange(0, cache.num_times, dtype=np.int32)
    date_positions = np.arange(cache.num_dates, dtype=np.int32)
    date_column = np.repeat(date_positions, valid_time_positions.shape[0])
    time_column = np.tile(valid_time_positions, date_positions.shape[0])
    manifest = np.column_stack([date_column, time_column]).astype(np.int32, copy=False)
    ensure_dir(path.parent)
    np.save(path, manifest)
    return manifest


class FullPanelWindowDataset(Dataset[dict[str, np.ndarray]]):
    def __init__(
        self,
        raw_panel: np.memmap,
        mask_panel: np.memmap,
        labels_panel: np.memmap,
        row_index_panel: np.memmap,
        manifest: np.ndarray,
        date_ids: np.ndarray,
        time_ids: np.ndarray,
        stock_ids: np.ndarray,
        exchange_by_stock: np.ndarray,
        window_length: int,
    ) -> None:
        self.raw_panel = raw_panel
        self.mask_panel = mask_panel
        self.labels_panel = labels_panel
        self.row_index_panel = row_index_panel
        self.manifest = np.asarray(manifest, dtype=np.int32)
        self.date_ids = np.asarray(date_ids, dtype=np.int32)
        self.time_ids = np.asarray(time_ids, dtype=np.int32)
        self.stock_ids = np.asarray(stock_ids, dtype=np.int32)
        self.exchange_ids = np.asarray(exchange_by_stock, dtype=np.int64)
        self.window_length = int(window_length)

    def __len__(self) -> int:
        return int(self.manifest.shape[0])

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        date_idx = int(self.manifest[index, 0])
        end_time_idx = int(self.manifest[index, 1])
        start_time_idx = end_time_idx - self.window_length + 1
        src_start = max(0, start_time_idx)
        pad = max(0, -start_time_idx)
        src = slice(src_start, end_time_idx + 1)
        dst = slice(pad, pad + (end_time_idx - src_start + 1))

        raw = np.zeros((self.window_length, self.stock_ids.shape[0], self.raw_panel.shape[-1]), dtype=np.float32)
        mask = np.ones_like(raw)
        time_valid = np.zeros((self.window_length,), dtype=np.float32)
        time_ids_window = np.full((self.window_length,), -1, dtype=np.int64)
        raw[dst] = np.asarray(self.raw_panel[date_idx, src], dtype=np.float32)
        mask[dst] = np.asarray(self.mask_panel[date_idx, src], dtype=np.float32)
        np.nan_to_num(raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        time_valid[dst] = 1.0
        time_ids_window[dst] = self.time_ids[src].astype(np.int64, copy=False)
        labels = np.asarray(self.labels_panel[date_idx, end_time_idx, :, 0], dtype=np.float32).copy()
        weight = np.isfinite(labels).astype(np.float32)
        np.nan_to_num(labels, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        row_index = np.asarray(self.row_index_panel[date_idx, end_time_idx], dtype=np.int64).copy()

        return {
            "raw": raw,
            "mask": mask,
            "time_valid": time_valid,
            "time_ids_window": time_ids_window,
            "stockid": self.stock_ids.astype(np.int64, copy=True),
            "exchange_ids": self.exchange_ids.astype(np.int64, copy=True),
            "row_index": row_index,
            "dateid": np.full((self.stock_ids.shape[0],), self.date_ids[date_idx], dtype=np.int64),
            "timeid": np.full((self.stock_ids.shape[0],), self.time_ids[end_time_idx], dtype=np.int64),
            "target_a": labels,
            "weight": weight,
        }


def build_full_train_dataset(config: ProjectConfig) -> FullPanelWindowDataset:
    cache = open_panel_cache(config, "train")
    manifest = build_full_train_manifest(config, cache)
    return FullPanelWindowDataset(
        raw_panel=cache.open_raw(),
        mask_panel=cache.open_mask(),
        labels_panel=cache.open_labels(),
        row_index_panel=cache.open_row_index(),
        manifest=manifest,
        date_ids=cache.date_ids,
        time_ids=cache.time_ids,
        stock_ids=cache.stock_ids,
        exchange_by_stock=cache.exchange_by_stock,
        window_length=config.data.window_length,
    )


def build_full_test_dataset(config: ProjectConfig) -> FullPanelWindowDataset:
    cache = open_panel_cache(config, "test")
    manifest = build_full_test_manifest(config, cache)
    return FullPanelWindowDataset(
        raw_panel=cache.open_raw(),
        mask_panel=cache.open_mask(),
        labels_panel=cache.open_labels(),
        row_index_panel=cache.open_row_index(),
        manifest=manifest,
        date_ids=cache.date_ids,
        time_ids=cache.time_ids,
        stock_ids=cache.stock_ids,
        exchange_by_stock=cache.exchange_by_stock,
        window_length=config.data.window_length,
    )
