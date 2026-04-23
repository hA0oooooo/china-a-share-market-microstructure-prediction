from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(slots=True)
class FoldSpec:
    fold_id: int
    mode: str
    train_dates: list[int]
    valid_dates: list[int]
    purged_dates: list[int]


def build_purged_kfold(
    unique_dates: Iterable[int],
    num_folds: int,
    purge_days: int,
    mode: str = "purged_kfold",
) -> list[FoldSpec]:
    dates = np.asarray(sorted(int(value) for value in set(unique_dates)), dtype=np.int32)
    if len(dates) < num_folds:
        raise ValueError("Not enough dates to build purged_kfold split.")

    blocks = np.array_split(dates, num_folds)
    folds: list[FoldSpec] = []
    start = 0
    for fold_id, block in enumerate(blocks):
        if block.size == 0:
            continue
        valid_start = start
        valid_end = start + block.size
        purge_left_start = max(0, valid_start - purge_days)
        purge_right_end = min(len(dates), valid_end + purge_days)

        train_dates = np.concatenate([dates[:purge_left_start], dates[purge_right_end:]])
        purged_dates = np.concatenate([dates[purge_left_start:valid_start], dates[valid_end:purge_right_end]])

        folds.append(
            FoldSpec(
                fold_id=fold_id,
                mode=mode,
                train_dates=train_dates.astype(np.int32).tolist(),
                valid_dates=block.astype(np.int32).tolist(),
                purged_dates=purged_dates.astype(np.int32).tolist(),
            )
        )
        start = valid_end
    return folds
