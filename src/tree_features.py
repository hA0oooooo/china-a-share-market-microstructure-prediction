from __future__ import annotations

import numpy as np


def build_tree_features(
    raw: np.ndarray,
    mask: np.ndarray,
    stockid: np.ndarray,
    exchange_ids: np.ndarray,
    timeid: np.ndarray,
    deep_pred: np.ndarray | None = None,
) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    stockid = np.asarray(stockid, dtype=np.int64)
    exchange_ids = np.asarray(exchange_ids, dtype=np.int64)
    timeid = np.asarray(timeid, dtype=np.int64)

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    last = raw[:, -1]
    mean64 = raw.mean(axis=1, dtype=np.float64)
    std64 = raw.std(axis=1, dtype=np.float64)
    mean = mean64.astype(np.float32, copy=False)
    std = std64.astype(np.float32, copy=False)
    last_minus_mean = last - mean
    mask_last = mask[:, -1]
    mask_mean = mask.mean(axis=1, dtype=np.float32)
    last_market_mean64 = last.mean(axis=1, keepdims=True, dtype=np.float64)
    last_market_mean = last_market_mean64.astype(np.float32, copy=False)
    last_market_residual = last - last_market_mean

    batch, stocks, _ = last.shape
    stock_feature = np.broadcast_to(stockid[:, None], (stocks, 1)).reshape(1, stocks, 1).repeat(batch, axis=0).astype(np.float32)
    exchange_feature = np.broadcast_to(exchange_ids[:, None], (stocks, 1)).reshape(1, stocks, 1).repeat(batch, axis=0).astype(np.float32)
    time_feature = timeid.reshape(batch, 1, 1).astype(np.float32)
    time_feature = np.broadcast_to(time_feature, (batch, stocks, 1))
    time_sin = np.sin(2.0 * np.pi * time_feature / 240.0).astype(np.float32)
    time_cos = np.cos(2.0 * np.pi * time_feature / 240.0).astype(np.float32)
    if deep_pred is None:
        deep_feature = np.zeros((batch, stocks, 1), dtype=np.float32)
    else:
        deep_feature = np.asarray(deep_pred, dtype=np.float32).reshape(batch, stocks, 1)

    features = np.concatenate(
        [
            last,
            mean,
            std,
            last_minus_mean,
            mask_last,
            mask_mean,
            last_market_residual,
            stock_feature,
            exchange_feature,
            time_sin,
            time_cos,
            deep_feature,
        ],
        axis=-1,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).reshape(batch * stocks, -1)


def flatten_targets(target_a: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray(target_a, dtype=np.float32).reshape(-1)
    weight = np.asarray(weight, dtype=np.float32).reshape(-1)
    valid = np.isfinite(target) & (weight > 0)
    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    return target, valid
