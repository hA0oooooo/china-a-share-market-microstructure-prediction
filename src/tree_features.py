from __future__ import annotations

import numpy as np


def _window_mean(raw: np.ndarray, width: int) -> np.ndarray:
    width = max(1, min(int(width), int(raw.shape[1])))
    return raw[:, -width:].mean(axis=1, dtype=np.float64).astype(np.float32, copy=False)


def _market_residual(value: np.ndarray) -> np.ndarray:
    market_mean = value.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32, copy=False)
    return value - market_mean


def _exchange_residual(value: np.ndarray, exchange_ids: np.ndarray) -> np.ndarray:
    out = np.empty_like(value, dtype=np.float32)
    for exchange in np.unique(exchange_ids):
        stock_mask = exchange_ids == exchange
        exchange_mean = value[:, stock_mask, :].mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32, copy=False)
        out[:, stock_mask, :] = value[:, stock_mask, :] - exchange_mean
    return out


def _market_residual_scalar(value: np.ndarray) -> np.ndarray:
    market_mean = value.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32, copy=False)
    return value - market_mean


def _exchange_residual_scalar(value: np.ndarray, exchange_ids: np.ndarray) -> np.ndarray:
    out = np.empty_like(value, dtype=np.float32)
    for exchange in np.unique(exchange_ids):
        stock_mask = exchange_ids == exchange
        exchange_mean = value[:, stock_mask].mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32, copy=False)
        out[:, stock_mask] = value[:, stock_mask] - exchange_mean
    return out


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
    prev = raw[:, -2] if raw.shape[1] >= 2 else np.zeros_like(last)
    mean = raw.mean(axis=1, dtype=np.float64).astype(np.float32, copy=False)
    std = raw.std(axis=1, dtype=np.float64).astype(np.float32, copy=False)
    mean5 = _window_mean(raw, 5)
    mean10 = _window_mean(raw, 10)
    last_minus_mean = last - mean
    last_minus_prev = last - prev
    last_minus_mean5 = last - mean5
    mean5_minus_mean10 = mean5 - mean10

    mask_last = mask[:, -1]
    mask_mean = mask.mean(axis=1, dtype=np.float32)
    mask5_mean = mask[:, -min(5, mask.shape[1]) :].mean(axis=1, dtype=np.float32)
    mask10_mean = mask[:, -min(10, mask.shape[1]) :].mean(axis=1, dtype=np.float32)

    last_market_residual = _market_residual(last)
    mean_market_residual = _market_residual(mean)
    last_exchange_residual = _exchange_residual(last, exchange_ids)
    mean_exchange_residual = _exchange_residual(mean, exchange_ids)

    batch, stocks, _ = last.shape
    time_feature = np.broadcast_to(timeid.reshape(batch, 1, 1).astype(np.float32), (batch, stocks, 1))
    time_sin = np.sin(2.0 * np.pi * time_feature / 240.0).astype(np.float32)
    time_cos = np.cos(2.0 * np.pi * time_feature / 240.0).astype(np.float32)

    stock_feature = np.broadcast_to(stockid[:, None], (stocks, 1)).reshape(1, stocks, 1).repeat(batch, axis=0).astype(np.float32)
    exchange_feature = np.broadcast_to(exchange_ids[:, None], (stocks, 1)).reshape(1, stocks, 1).repeat(batch, axis=0).astype(np.float32)

    if deep_pred is None:
        deep_feature = np.zeros((batch, stocks, 1), dtype=np.float32)
        deep_market_residual = np.zeros((batch, stocks, 1), dtype=np.float32)
        deep_exchange_residual = np.zeros((batch, stocks, 1), dtype=np.float32)
    else:
        deep_value = np.asarray(deep_pred, dtype=np.float32).reshape(batch, stocks)
        deep_feature = deep_value.reshape(batch, stocks, 1)
        deep_market_residual = _market_residual_scalar(deep_value).reshape(batch, stocks, 1)
        deep_exchange_residual = _exchange_residual_scalar(deep_value, exchange_ids).reshape(batch, stocks, 1)

    features = np.concatenate(
        [
            last,
            mean,
            std,
            mean5,
            mean10,
            last_minus_mean,
            last_minus_prev,
            last_minus_mean5,
            mean5_minus_mean10,
            mask_last,
            mask_mean,
            mask5_mean,
            mask10_mean,
            last_market_residual,
            mean_market_residual,
            last_exchange_residual,
            mean_exchange_residual,
            time_sin,
            time_cos,
            deep_feature,
            deep_market_residual,
            deep_exchange_residual,
            stock_feature,
            exchange_feature,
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
