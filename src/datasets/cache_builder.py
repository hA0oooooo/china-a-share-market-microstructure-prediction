from __future__ import annotations

import importlib
import tempfile
from dataclasses import asdict, dataclass
from logging import Logger
from pathlib import Path

import numpy as np

from config import ProjectConfig
from datasets.schema import FEATURE_COLUMNS
from utils.io import ensure_dir, read_json, remove_path, write_json


def _require_module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"Missing optional dependency '{name}'. Please install the required package before running."
        ) from exc


def _log(message: str, logger: Logger | None = None) -> None:
    if logger is None:
        print(message)
        return
    logger.info(message)


@dataclass(slots=True)
class PanelSplitSummary:
    split: str
    row_count: int
    num_dates: int
    num_times: int
    num_stocks: int
    num_features: int
    missing_rate: float
    files: dict[str, str]


@dataclass(slots=True)
class CacheBuildSummary:
    train_rows: int
    test_rows: int
    train_dates: int
    test_dates: int
    num_times: int
    num_stocks: int


def prepare_cache(
    config: ProjectConfig,
    duckdb_threads: int | None = None,
    duckdb_memory_limit: str | None = None,
    logger: Logger | None = None,
) -> CacheBuildSummary:
    duckdb = _require_module("duckdb")
    pc = _require_module("pyarrow.compute")

    _prepare_dirs(config)
    con, temp_dir = _connect_duckdb(
        duckdb,
        duckdb_threads=duckdb_threads,
        duckdb_memory_limit=duckdb_memory_limit,
    )
    try:
        axes = _build_global_axes(con, config)
        _write_global_axes(config, axes)
        train_summary = _build_split_cache(con, pc, config, "train", axes, logger)
        test_summary = _build_split_cache(con, pc, config, "test", axes, logger)
    finally:
        con.close()
        remove_path(temp_dir)

    summary = CacheBuildSummary(
        train_rows=train_summary.row_count,
        test_rows=test_summary.row_count,
        train_dates=train_summary.num_dates,
        test_dates=test_summary.num_dates,
        num_times=train_summary.num_times,
        num_stocks=train_summary.num_stocks,
    )
    write_json(config.paths.panel_cache_dir / "cache_summary.json", asdict(summary))
    _log(f"[prepare_data] panel cache summary: {summary}", logger)
    return summary


def _prepare_dirs(config: ProjectConfig) -> None:
    for path in (
        config.paths.cache_dir,
        config.paths.panel_cache_dir,
        config.paths.transform_dir,
        config.paths.log_dir,
    ):
        ensure_dir(path)


def _connect_duckdb(duckdb, duckdb_threads: int | None, duckdb_memory_limit: str | None):
    con = duckdb.connect()
    temp_dir = Path(tempfile.mkdtemp(prefix="duckdb_tmp_", dir="/tmp"))
    con.execute(f"PRAGMA temp_directory='{temp_dir.as_posix()}'")
    if duckdb_threads is not None:
        con.execute(f"PRAGMA threads={int(duckdb_threads)}")
    if duckdb_memory_limit is not None:
        con.execute(f"PRAGMA memory_limit='{duckdb_memory_limit}'")
    return con, temp_dir


def _query_int_array(con, query: str) -> np.ndarray:
    rows = con.execute(query).fetchall()
    return np.asarray([int(row[0]) for row in rows], dtype=np.int32)


def _build_global_axes(con, config: ProjectConfig) -> dict[str, np.ndarray]:
    train_path = config.paths.raw_train_path.as_posix()
    test_path = config.paths.raw_test_path.as_posix()
    stock_ids = _query_int_array(
        con,
        f"""
        SELECT stockid
        FROM (
            SELECT DISTINCT stockid FROM read_parquet('{train_path}')
            UNION
            SELECT DISTINCT stockid FROM read_parquet('{test_path}')
        )
        ORDER BY stockid
        """,
    )
    time_ids = _query_int_array(
        con,
        f"""
        SELECT timeid
        FROM (
            SELECT DISTINCT timeid FROM read_parquet('{train_path}')
            UNION
            SELECT DISTINCT timeid FROM read_parquet('{test_path}')
        )
        ORDER BY timeid
        """,
    )
    exchange_rows = con.execute(
        f"""
        SELECT stockid, MIN(exchangeid) AS exchangeid
        FROM (
            SELECT stockid, exchangeid FROM read_parquet('{train_path}')
            UNION ALL
            SELECT stockid, exchangeid FROM read_parquet('{test_path}')
        )
        GROUP BY stockid
        ORDER BY stockid
        """
    ).fetchall()
    exchange_by_stock = np.asarray([int(row[1]) for row in exchange_rows], dtype=np.int16)
    return {
        "stock_ids": stock_ids,
        "time_ids": time_ids,
        "exchange_by_stock": exchange_by_stock,
    }


def _write_global_axes(config: ProjectConfig, axes: dict[str, np.ndarray]) -> None:
    root = ensure_dir(config.paths.panel_cache_dir)
    np.save(root / "stock_ids.npy", axes["stock_ids"])
    np.save(root / "time_ids.npy", axes["time_ids"])
    np.save(root / "exchange_by_stock.npy", axes["exchange_by_stock"])


def _split_ready(split_dir: Path) -> bool:
    required = (
        split_dir / "raw.f32.mmap",
        split_dir / "mask.u8.mmap",
        split_dir / "labels.f32.mmap",
        split_dir / "row_index.i64.mmap",
        split_dir / "date_ids.npy",
        split_dir / "meta.json",
    )
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def _build_split_cache(
    con,
    pc,
    config: ProjectConfig,
    split: str,
    axes: dict[str, np.ndarray],
    logger: Logger | None,
) -> PanelSplitSummary:
    split_dir = ensure_dir(config.paths.panel_cache_dir / split)
    meta_path = split_dir / "meta.json"
    if _split_ready(split_dir) and meta_path.exists():
        payload = read_json(meta_path)
        _log(f"[prepare_data] skip {split}: existing panel cache detected.", logger)
        return PanelSplitSummary(**payload)

    remove_path(split_dir)
    split_dir = ensure_dir(split_dir)

    input_path = config.paths.raw_train_path if split == "train" else config.paths.raw_test_path
    input_posix = input_path.as_posix()
    date_ids = _query_int_array(
        con,
        f"SELECT DISTINCT dateid FROM read_parquet('{input_posix}') ORDER BY dateid",
    )
    stock_ids = axes["stock_ids"]
    time_ids = axes["time_ids"]

    num_dates = int(date_ids.size)
    num_times = int(time_ids.size)
    num_stocks = int(stock_ids.size)
    num_features = int(config.data.num_features)
    row_count = int(
        con.execute(f"SELECT COUNT(*) FROM read_parquet('{input_posix}')").fetchone()[0]
    )

    _log(f"[prepare_data] building {split} panel cache with {row_count} rows ...", logger)

    raw_path = split_dir / "raw.f32.mmap"
    mask_path = split_dir / "mask.u8.mmap"
    labels_path = split_dir / "labels.f32.mmap"
    row_index_path = split_dir / "row_index.i64.mmap"

    panel_shape = (num_dates, num_times, num_stocks, num_features)
    label_shape = (num_dates, num_times, num_stocks, 3)
    row_shape = (num_dates, num_times, num_stocks)

    raw = np.memmap(raw_path, mode="w+", dtype=np.float32, shape=panel_shape)
    raw[:] = 0.0
    mask = np.memmap(mask_path, mode="w+", dtype=np.uint8, shape=panel_shape)
    mask[:] = 1
    labels = np.memmap(labels_path, mode="w+", dtype=np.float32, shape=label_shape)
    labels[:] = np.nan
    row_index = np.memmap(row_index_path, mode="w+", dtype=np.int64, shape=row_shape)
    row_index[:] = -1

    flat_raw = raw.reshape(-1, num_features)
    flat_mask = mask.reshape(-1, num_features)
    flat_labels = labels.reshape(-1, 3)
    flat_row_index = row_index.reshape(-1)

    date_idx_map = {int(value): idx for idx, value in enumerate(date_ids.tolist())}
    time_idx_map = {int(value): idx for idx, value in enumerate(time_ids.tolist())}
    stock_idx_map = {int(value): idx for idx, value in enumerate(stock_ids.tolist())}

    query = _build_stream_query(split, input_posix)
    cursor = con.execute(query)
    reader = cursor.fetch_record_batch(config.data.prepare_batch_rows)

    offset = 0
    missing_values = 0
    for batch in reader:
        num_rows = batch.num_rows
        if num_rows == 0:
            continue

        stockid = _arrow_to_numpy(batch, "stockid", np.int32)
        dateid = _arrow_to_numpy(batch, "dateid", np.int32)
        timeid = _arrow_to_numpy(batch, "timeid", np.int32)

        date_idx = np.fromiter((date_idx_map[int(value)] for value in dateid), dtype=np.int64, count=num_rows)
        time_idx = np.fromiter((time_idx_map[int(value)] for value in timeid), dtype=np.int64, count=num_rows)
        stock_idx = np.fromiter((stock_idx_map[int(value)] for value in stockid), dtype=np.int64, count=num_rows)
        flat_index = (date_idx * num_times + time_idx) * num_stocks + stock_idx

        feature_chunk = np.column_stack(
            [
                _arrow_to_numpy(batch, name, np.float32, fill_null=np.nan, pc=pc)
                for name in FEATURE_COLUMNS
            ]
        ).astype(np.float32, copy=False)
        feature_mask = ~np.isfinite(feature_chunk)
        missing_values += int(feature_mask.sum())

        flat_raw[flat_index] = np.nan_to_num(feature_chunk, nan=0.0, posinf=0.0, neginf=0.0)
        flat_mask[flat_index] = feature_mask.astype(np.uint8, copy=False)
        flat_row_index[flat_index] = np.arange(offset, offset + num_rows, dtype=np.int64)

        if split == "train":
            label_chunk = np.column_stack(
                [
                    _arrow_to_numpy(batch, "LabelA", np.float32, fill_null=np.nan, pc=pc),
                    _arrow_to_numpy(batch, "LabelB", np.float32, fill_null=np.nan, pc=pc),
                    _arrow_to_numpy(batch, "LabelC", np.float32, fill_null=np.nan, pc=pc),
                ]
            ).astype(np.float32, copy=False)
            flat_labels[flat_index] = label_chunk
        offset += num_rows

    raw.flush()
    mask.flush()
    labels.flush()
    row_index.flush()

    np.save(split_dir / "date_ids.npy", date_ids)
    meta = PanelSplitSummary(
        split=split,
        row_count=row_count,
        num_dates=num_dates,
        num_times=num_times,
        num_stocks=num_stocks,
        num_features=num_features,
        missing_rate=float(missing_values / max(row_count * num_features, 1)),
        files={
            "raw": raw_path.name,
            "mask": mask_path.name,
            "labels": labels_path.name,
            "row_index": row_index_path.name,
            "date_ids": "date_ids.npy",
        },
    )
    write_json(meta_path, asdict(meta))
    _log(f"[prepare_data] finished {split} panel cache.", logger)
    return meta


def _build_stream_query(split: str, input_path: str) -> str:
    label_clause = ", LabelA, LabelB, LabelC" if split == "train" else ""
    feature_clause = ", ".join(FEATURE_COLUMNS)
    return f"""
    SELECT stockid, dateid, timeid, exchangeid, {feature_clause}{label_clause}
    FROM read_parquet('{input_path}')
    ORDER BY dateid, timeid, stockid
    """


def _arrow_to_numpy(batch, column_name: str, dtype, fill_null=None, pc=None):
    column = batch.column(batch.schema.get_field_index(column_name))
    if fill_null is not None and column.null_count > 0:
        if pc is None:
            raise ValueError("pyarrow.compute module is required when fill_null is specified.")
        column = pc.fill_null(column, fill_null)
    return np.asarray(column.to_numpy(zero_copy_only=False), dtype=dtype)
