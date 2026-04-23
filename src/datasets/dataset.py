from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from config import ProjectConfig
from utils.io import read_json


@dataclass(slots=True)
class PanelCache:
    split_dir: Path
    meta: dict
    stock_ids: np.ndarray
    time_ids: np.ndarray
    date_ids: np.ndarray
    exchange_by_stock: np.ndarray

    @property
    def num_dates(self) -> int:
        return int(self.meta["num_dates"])

    @property
    def num_times(self) -> int:
        return int(self.meta["num_times"])

    @property
    def num_stocks(self) -> int:
        return int(self.meta["num_stocks"])

    @property
    def num_features(self) -> int:
        return int(self.meta["num_features"])

    def open_raw(self) -> np.memmap:
        return np.memmap(
            self.split_dir / "raw.f32.mmap",
            mode="r",
            dtype=np.float32,
            shape=(self.num_dates, self.num_times, self.num_stocks, self.num_features),
        )

    def open_mask(self) -> np.memmap:
        return np.memmap(
            self.split_dir / "mask.u8.mmap",
            mode="r",
            dtype=np.uint8,
            shape=(self.num_dates, self.num_times, self.num_stocks, self.num_features),
        )

    def open_labels(self) -> np.memmap:
        return np.memmap(
            self.split_dir / "labels.f32.mmap",
            mode="r",
            dtype=np.float32,
            shape=(self.num_dates, self.num_times, self.num_stocks, 3),
        )

    def open_row_index(self) -> np.memmap:
        return np.memmap(
            self.split_dir / "row_index.i64.mmap",
            mode="r",
            dtype=np.int64,
            shape=(self.num_dates, self.num_times, self.num_stocks),
        )


def open_panel_cache(config: ProjectConfig, split: str) -> PanelCache:
    root = config.paths.panel_cache_dir
    split_dir = root / split
    meta = read_json(split_dir / "meta.json")
    stock_ids = np.load(root / "stock_ids.npy")
    time_ids = np.load(root / "time_ids.npy")
    exchange_by_stock = np.load(root / "exchange_by_stock.npy")
    date_ids = np.load(split_dir / "date_ids.npy")
    return PanelCache(
        split_dir=split_dir,
        meta=meta,
        stock_ids=np.asarray(stock_ids, dtype=np.int32),
        time_ids=np.asarray(time_ids, dtype=np.int32),
        date_ids=np.asarray(date_ids, dtype=np.int32),
        exchange_by_stock=np.asarray(exchange_by_stock, dtype=np.int16),
    )


class PanelWindowDataset(Dataset[dict[str, np.ndarray]]):
    def __init__(
        self,
        raw_panel: np.memmap,
        gauss_panel: np.memmap,
        mask_panel: np.memmap,
        labels_panel: np.memmap,
        row_index_panel: np.memmap,
        manifest: np.ndarray,
        date_ids: np.ndarray,
        time_ids: np.ndarray,
        stock_ids: np.ndarray,
        exchange_by_stock: np.ndarray,
        window_length: int,
        scored_timeid_cutoff: int,
    ) -> None:
        self.raw_panel = raw_panel
        self.gauss_panel = gauss_panel
        self.mask_panel = mask_panel
        self.labels_panel = labels_panel
        self.row_index_panel = row_index_panel
        self.manifest = np.asarray(manifest, dtype=np.int32)
        self.date_ids = np.asarray(date_ids, dtype=np.int32)
        self.time_ids = np.asarray(time_ids, dtype=np.int32)
        self.stock_ids = np.asarray(stock_ids, dtype=np.int32)
        self.window_length = int(window_length)
        self.scored_timeid_cutoff = int(scored_timeid_cutoff)
        self.exchange_ids = np.asarray(exchange_by_stock, dtype=np.int64)
        num_exchanges = int(self.exchange_ids.max()) + 1 if self.exchange_ids.size else 1
        self.exchange_onehot = np.eye(num_exchanges, dtype=np.float32)[self.exchange_ids]

    def __len__(self) -> int:
        return int(self.manifest.shape[0])

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        date_idx = int(self.manifest[index, 0])
        end_time_idx = int(self.manifest[index, 1])

        raw_window = np.zeros(
            (self.window_length, self.stock_ids.shape[0], self.raw_panel.shape[-1]),
            dtype=np.float32,
        )
        gauss_window = np.zeros_like(raw_window)
        mask_window = np.ones_like(raw_window)
        time_valid = np.zeros((self.window_length,), dtype=np.float32)
        time_ids_window = np.full((self.window_length,), -1, dtype=np.int64)
        target_a_window = np.full((self.window_length, self.stock_ids.shape[0]), np.nan, dtype=np.float32)
        scored_mask_window = np.zeros((self.window_length, self.stock_ids.shape[0]), dtype=np.float32)

        start_time_idx = end_time_idx - self.window_length + 1
        src_start = max(0, start_time_idx)
        pad = max(0, -start_time_idx)
        src = slice(src_start, end_time_idx + 1)
        dst = slice(pad, pad + (end_time_idx - src_start + 1))

        raw_window[dst] = np.asarray(self.raw_panel[date_idx, src], dtype=np.float32)
        gauss_window[dst] = np.asarray(self.gauss_panel[date_idx, src], dtype=np.float32)
        mask_window[dst] = np.asarray(self.mask_panel[date_idx, src], dtype=np.float32)
        np.nan_to_num(raw_window, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.nan_to_num(gauss_window, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        time_valid[dst] = 1.0
        time_ids_window[dst] = self.time_ids[src].astype(np.int64, copy=False)

        label_window = np.asarray(self.labels_panel[date_idx, src], dtype=np.float32)
        target_a_window[dst] = label_window[..., 0]
        scored_time_mask = (self.time_ids[src] < self.scored_timeid_cutoff).astype(np.float32)[:, None]
        scored_mask_window[dst] = np.isfinite(label_window[..., 0]).astype(np.float32) * scored_time_mask
        labels = np.asarray(self.labels_panel[date_idx, end_time_idx], dtype=np.float32)
        row_index = np.asarray(self.row_index_panel[date_idx, end_time_idx], dtype=np.int64)
        weight = np.isfinite(labels[:, 0]).astype(np.float32)

        return {
            "raw": raw_window.copy(),
            "gauss": gauss_window.copy(),
            "mask": mask_window.copy(),
            "time_valid": time_valid.copy(),
            "time_ids_window": time_ids_window.copy(),
            "exchange_onehot": self.exchange_onehot.astype(np.float32, copy=True),
            "exchange_ids": self.exchange_ids.astype(np.int64, copy=True),
            "row_index": np.asarray(row_index, dtype=np.int64).copy(),
            "stockid": self.stock_ids.astype(np.int64, copy=True),
            "dateid": np.full((self.stock_ids.shape[0],), self.date_ids[date_idx], dtype=np.int64),
            "timeid": np.full((self.stock_ids.shape[0],), self.time_ids[end_time_idx], dtype=np.int64),
            "target_a": np.asarray(labels[:, 0], dtype=np.float32).copy(),
            "target_a_window": target_a_window.copy(),
            "target_bc": np.asarray(labels[:, 1:], dtype=np.float32).copy(),
            "scored_mask_window": scored_mask_window.copy(),
            "weight": np.asarray(weight, dtype=np.float32).copy(),
        }
