from __future__ import annotations

import csv
import importlib
from pathlib import Path
from typing import Any

import numpy as np

from training.metrics import grouped_weighted_r2, weighted_r2
from utils.io import ensure_dir, remove_path, write_json


def _require_module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"Missing optional dependency '{name}'.") from exc


def save_config_snapshot(fold_dir: Path, payload: dict[str, Any]) -> None:
    ensure_dir(fold_dir)
    write_json(fold_dir / "config.json", payload)


def save_summary(fold_dir: Path, payload: dict[str, Any]) -> None:
    ensure_dir(fold_dir)
    write_json(fold_dir / "summary.json", payload)


def save_prediction_shard(
    fold_dir: Path,
    split_name: str,
    rank: int,
    payload: dict[str, np.ndarray],
) -> Path:
    pa = _require_module("pyarrow")
    pq = _require_module("pyarrow.parquet")
    ensure_dir(fold_dir)
    shard_path = fold_dir / f"{split_name}_rank{rank}.parquet"
    table = pa.Table.from_pydict(payload)
    pq.write_table(table, shard_path)
    return shard_path


def merge_prediction_shards(fold_dir: Path, split_name: str) -> Path | None:
    pa = _require_module("pyarrow")
    pq = _require_module("pyarrow.parquet")
    shard_paths = sorted(fold_dir.glob(f"{split_name}_rank*.parquet"))
    if not shard_paths:
        return None

    tables = [pq.read_table(path) for path in shard_paths]
    merged = pa.concat_tables(tables)
    order = np.argsort(merged["row_index"].to_numpy())
    merged = merged.take(pa.array(order))
    output_path = fold_dir / f"{split_name}_pred.parquet"
    pq.write_table(merged, output_path)
    for path in shard_paths:
        remove_path(path)
    return output_path


def finalize_experiment(experiment_dir: Path) -> dict[str, Any]:
    pa = _require_module("pyarrow")
    pq = _require_module("pyarrow.parquet")

    experiment_dir = ensure_dir(experiment_dir)
    val_tables = []
    test_tables = []
    for fold_dir in sorted(experiment_dir.glob("fold_*")):
        val_path = fold_dir / "val_pred.parquet"
        test_path = fold_dir / "test_pred.parquet"
        if val_path.exists():
            val_tables.append(pq.read_table(val_path))
        if test_path.exists():
            test_tables.append(pq.read_table(test_path))

    summary: dict[str, Any] = {}

    if val_tables:
        oof_table = pa.concat_tables(val_tables)
        oof_order = np.argsort(oof_table["row_index"].to_numpy())
        oof_table = oof_table.take(pa.array(oof_order))
        pq.write_table(oof_table, experiment_dir / "oof.parquet")

        pred = oof_table["prediction"].to_numpy()
        target = oof_table["target"].to_numpy()
        weight = oof_table["weight"].to_numpy()
        dateid = oof_table["dateid"].to_numpy()
        stockid = oof_table["stockid"].to_numpy()

        oof_r2 = weighted_r2(pred, target, weight)
        date_metrics = grouped_weighted_r2(pred, target, dateid, weight, group_name="dateid")
        stock_metrics = grouped_weighted_r2(pred, target, stockid, weight, group_name="stockid")

        if date_metrics:
            pq.write_table(pa.Table.from_pylist(date_metrics), experiment_dir / "date_metrics.parquet")
        if stock_metrics:
            pq.write_table(pa.Table.from_pylist(stock_metrics), experiment_dir / "stock_metrics.parquet")

        summary.update(
            {
                "oof_r2_original": oof_r2,
                "num_oof_rows": int(oof_table.num_rows),
                "num_completed_folds": len(val_tables),
            }
        )
        write_json(experiment_dir / "oof_summary.json", summary)

    if test_tables:
        test_arrays = [_sorted_test_payload(table) for table in test_tables]
        reference = test_arrays[0]
        stacked_predictions = np.stack([payload["prediction"] for payload in test_arrays], axis=0)
        mean_prediction = stacked_predictions.mean(axis=0)

        with (experiment_dir / "submission.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Uid", "prediction"])
            for stockid, dateid, timeid, prediction in zip(
                reference["stockid"],
                reference["dateid"],
                reference["timeid"],
                mean_prediction,
                strict=True,
            ):
                writer.writerow([f"{int(stockid)}|{int(dateid)}|{int(timeid)}", float(prediction)])
        summary["num_test_folds_ensembled"] = len(test_tables)

    if summary:
        write_json(experiment_dir / "oof_summary.json", summary)
    return summary


def _sorted_test_payload(table) -> dict[str, np.ndarray]:
    order = np.argsort(table["row_index"].to_numpy())
    return {
        "row_index": table["row_index"].to_numpy()[order],
        "stockid": table["stockid"].to_numpy()[order],
        "dateid": table["dateid"].to_numpy()[order],
        "timeid": table["timeid"].to_numpy()[order],
        "prediction": table["prediction"].to_numpy()[order],
    }
