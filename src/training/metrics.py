from __future__ import annotations

import numpy as np


def weighted_r2_from_sums(
    sum_weight: float,
    sum_weight_target: float,
    sum_weight_target_sq: float,
    sum_weight_error_sq: float,
) -> float:
    if sum_weight <= 1e-12:
        return 0.0
    denom = sum_weight_target_sq - (sum_weight_target * sum_weight_target) / sum_weight
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - (sum_weight_error_sq / denom))


def weighted_r2(pred: np.ndarray, target: np.ndarray, weight: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(target) & (weight > 0)
    if not valid.any():
        return 0.0
    pred = pred[valid]
    target = target[valid]
    weight = weight[valid]
    return weighted_r2_from_sums(
        float(weight.sum()),
        float((weight * target).sum()),
        float((weight * target * target).sum()),
        float((weight * np.square(target - pred)).sum()),
    )


def grouped_weighted_r2(
    pred: np.ndarray,
    target: np.ndarray,
    group_ids: np.ndarray,
    weight: np.ndarray,
    group_name: str,
) -> list[dict[str, float | int]]:
    pred = np.asarray(pred)
    target = np.asarray(target)
    group_ids = np.asarray(group_ids)
    weight = np.asarray(weight)
    output: list[dict[str, float | int]] = []
    for group in np.unique(group_ids):
        mask = group_ids == group
        output.append(
            {
                group_name: int(group),
                "r2": weighted_r2(pred[mask], target[mask], weight[mask]),
                "rows": int(mask.sum()),
                "weight_sum": float(weight[mask].sum()),
            }
        )
    return output
