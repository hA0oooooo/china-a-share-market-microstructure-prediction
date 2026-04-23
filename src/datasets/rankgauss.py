from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

from config import ProjectConfig
from utils.io import ensure_dir, read_json, write_json


_FIT_RAW = None
_FIT_MASK = None
_FIT_SAMPLE_ROWS = None
_FIT_PROBABILITIES = None
_FIT_NUM_KNOTS = None

_TRANSFORM_RAW = None
_TRANSFORM_MASK = None
_TRANSFORM_OUTPUT_PATH = None
_TRANSFORM_ROW_COUNT = None
_TRANSFORM_NUM_FEATURES = None
_TRANSFORM_X_KNOTS = None
_TRANSFORM_Y_KNOTS = None


def _configure_worker_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


@dataclass(slots=True)
class RankGaussMetadata:
    num_features: int
    num_knots: int
    probability_clip: float
    sample_rows_per_feature: int
    train_row_count: int


class ApproxRankGauss:
    def __init__(self, x_knots: np.ndarray, y_knots: np.ndarray, metadata: RankGaussMetadata) -> None:
        self.x_knots = np.asarray(x_knots, dtype=np.float32)
        self.y_knots = np.asarray(y_knots, dtype=np.float32)
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        raw_features: np.memmap,
        feature_mask: np.memmap,
        sample_rows: np.ndarray,
        config: ProjectConfig,
        train_row_count: int,
    ) -> "ApproxRankGauss":
        sample_rows = np.asarray(sample_rows, dtype=np.int64)
        probabilities = np.linspace(
            config.transform.probability_clip,
            1.0 - config.transform.probability_clip,
            config.transform.num_knots,
            dtype=np.float64,
        )
        y_knots = np.asarray([NormalDist().inv_cdf(float(value)) for value in probabilities], dtype=np.float32)
        x_knots = np.empty((config.data.num_features, config.transform.num_knots), dtype=np.float32)

        worker_count = _resolve_worker_count(config.transform.num_workers)
        feature_blocks = _feature_blocks(config.data.num_features, config.transform.feature_block_size)
        if worker_count <= 1 or len(feature_blocks) <= 1:
            for feature_indices in feature_blocks:
                _, block = _fit_feature_block_local(
                    raw_features,
                    feature_mask,
                    sample_rows,
                    probabilities,
                    config.transform.num_knots,
                    feature_indices,
                )
                for feature_idx, values in zip(feature_indices, block, strict=True):
                    x_knots[feature_idx] = values
        else:
            with ProcessPoolExecutor(
                max_workers=min(worker_count, len(feature_blocks)),
                initializer=_init_fit_worker,
                initargs=(
                    str(raw_features.filename),
                    str(feature_mask.filename),
                    tuple(raw_features.shape),
                    tuple(feature_mask.shape),
                    sample_rows,
                    probabilities,
                    config.transform.num_knots,
                ),
            ) as executor:
                futures = [executor.submit(_fit_feature_block, feature_indices) for feature_indices in feature_blocks]
                for future in as_completed(futures):
                    feature_indices, block = future.result()
                    for feature_idx, values in zip(feature_indices, block, strict=True):
                        x_knots[feature_idx] = values

        metadata = RankGaussMetadata(
            num_features=config.data.num_features,
            num_knots=config.transform.num_knots,
            probability_clip=config.transform.probability_clip,
            sample_rows_per_feature=config.transform.sample_rows_per_feature,
            train_row_count=int(train_row_count),
        )
        return cls(x_knots=x_knots, y_knots=y_knots, metadata=metadata)

    @classmethod
    def load(cls, directory: Path) -> "ApproxRankGauss":
        payload = np.load(directory / "quantile_table.npz")
        metadata = RankGaussMetadata(**read_json(directory / "transform_meta.json"))
        return cls(payload["x_knots"], payload["y_knots"], metadata)

    def save(self, directory: Path) -> None:
        ensure_dir(directory)
        np.savez(directory / "quantile_table.npz", x_knots=self.x_knots, y_knots=self.y_knots)
        write_json(directory / "transform_meta.json", asdict(self.metadata))

    def transform_memmap(
        self,
        raw_features: np.memmap,
        feature_mask: np.memmap,
        output_path: Path,
        raw_shape: tuple[int, ...],
        chunk_rows: int,
        num_workers: int,
    ) -> Path:
        row_count = int(np.prod(raw_shape[:-1]))
        num_features = int(raw_shape[-1])
        output = np.memmap(output_path, mode="w+", dtype=np.float16, shape=raw_shape)
        output.flush()

        row_chunks = [(start, min(row_count, start + chunk_rows)) for start in range(0, row_count, chunk_rows)]
        worker_count = _resolve_worker_count(num_workers)
        if worker_count <= 1 or len(row_chunks) <= 1:
            flat_output = output.reshape(row_count, num_features)
            for start, end in row_chunks:
                raw_chunk = np.asarray(raw_features[start:end], dtype=np.float32)
                mask_chunk = np.asarray(feature_mask[start:end], dtype=np.uint8)
                flat_output[start:end] = self.transform_array(raw_chunk, mask_chunk).astype(np.float16, copy=False)
            output.flush()
            return output_path

        del output
        with ProcessPoolExecutor(
            max_workers=min(worker_count, len(row_chunks)),
            initializer=_init_transform_worker,
            initargs=(
                str(raw_features.filename),
                str(feature_mask.filename),
                str(output_path),
                tuple(raw_features.shape),
                tuple(feature_mask.shape),
                row_count,
                num_features,
                self.x_knots,
                self.y_knots,
            ),
        ) as executor:
            futures = [executor.submit(_transform_chunk_task, chunk) for chunk in row_chunks]
            for future in as_completed(futures):
                future.result()
        return output_path

    def transform_array(self, raw_chunk: np.ndarray, feature_mask: np.ndarray) -> np.ndarray:
        return _transform_array_impl(raw_chunk, feature_mask, self.x_knots, self.y_knots)


def _init_fit_worker(
    raw_path: str,
    mask_path: str,
    raw_shape: tuple[int, int],
    mask_shape: tuple[int, int],
    sample_rows: np.ndarray,
    probabilities: np.ndarray,
    num_knots: int,
) -> None:
    global _FIT_RAW, _FIT_MASK, _FIT_SAMPLE_ROWS, _FIT_PROBABILITIES, _FIT_NUM_KNOTS
    _configure_worker_threads()
    _FIT_RAW = np.memmap(raw_path, mode="r", dtype=np.float32, shape=raw_shape)
    _FIT_MASK = np.memmap(mask_path, mode="r", dtype=np.uint8, shape=mask_shape)
    _FIT_SAMPLE_ROWS = np.asarray(sample_rows, dtype=np.int64)
    _FIT_PROBABILITIES = np.asarray(probabilities, dtype=np.float64)
    _FIT_NUM_KNOTS = int(num_knots)


def _fit_feature_block(feature_indices: tuple[int, ...]) -> tuple[tuple[int, ...], np.ndarray]:
    assert _FIT_RAW is not None
    assert _FIT_MASK is not None
    assert _FIT_SAMPLE_ROWS is not None
    assert _FIT_PROBABILITIES is not None
    assert _FIT_NUM_KNOTS is not None

    feature_index_array = np.asarray(feature_indices, dtype=np.int64)
    sampled_block = np.asarray(_FIT_RAW[np.ix_(_FIT_SAMPLE_ROWS, feature_index_array)], dtype=np.float32)
    sampled_mask = np.asarray(_FIT_MASK[np.ix_(_FIT_SAMPLE_ROWS, feature_index_array)], dtype=np.uint8)
    block = np.empty((len(feature_indices), _FIT_NUM_KNOTS), dtype=np.float32)
    for position, _feature_idx in enumerate(feature_indices):
        sampled_values = sampled_block[:, position]
        valid = sampled_mask[:, position] == 0
        sampled_values = sampled_values[valid]
        if sampled_values.size == 0:
            block[position] = np.linspace(-1.0, 1.0, _FIT_NUM_KNOTS, dtype=np.float32)
            continue
        quantiles = _quantile(sampled_values, _FIT_PROBABILITIES).astype(np.float32)
        block[position] = _make_strictly_increasing(quantiles)
    return feature_indices, block


def _init_transform_worker(
    raw_path: str,
    mask_path: str,
    output_path: str,
    raw_shape: tuple[int, int],
    mask_shape: tuple[int, int],
    row_count: int,
    num_features: int,
    x_knots: np.ndarray,
    y_knots: np.ndarray,
) -> None:
    global _TRANSFORM_RAW, _TRANSFORM_MASK, _TRANSFORM_OUTPUT_PATH
    global _TRANSFORM_ROW_COUNT, _TRANSFORM_NUM_FEATURES, _TRANSFORM_X_KNOTS, _TRANSFORM_Y_KNOTS
    _configure_worker_threads()
    _TRANSFORM_RAW = np.memmap(raw_path, mode="r", dtype=np.float32, shape=raw_shape)
    _TRANSFORM_MASK = np.memmap(mask_path, mode="r", dtype=np.uint8, shape=mask_shape)
    _TRANSFORM_OUTPUT_PATH = output_path
    _TRANSFORM_ROW_COUNT = int(row_count)
    _TRANSFORM_NUM_FEATURES = int(num_features)
    _TRANSFORM_X_KNOTS = np.asarray(x_knots, dtype=np.float32)
    _TRANSFORM_Y_KNOTS = np.asarray(y_knots, dtype=np.float32)


def _transform_chunk_task(start_end: tuple[int, int]) -> tuple[int, int]:
    assert _TRANSFORM_RAW is not None
    assert _TRANSFORM_MASK is not None
    assert _TRANSFORM_OUTPUT_PATH is not None
    assert _TRANSFORM_ROW_COUNT is not None
    assert _TRANSFORM_NUM_FEATURES is not None
    assert _TRANSFORM_X_KNOTS is not None
    assert _TRANSFORM_Y_KNOTS is not None

    start, end = start_end
    output = np.memmap(
        _TRANSFORM_OUTPUT_PATH,
        mode="r+",
        dtype=np.float16,
        shape=(_TRANSFORM_ROW_COUNT, _TRANSFORM_NUM_FEATURES),
    )
    raw_chunk = np.asarray(_TRANSFORM_RAW[start:end], dtype=np.float32)
    mask_chunk = np.asarray(_TRANSFORM_MASK[start:end], dtype=np.uint8)
    output[start:end] = _transform_array_impl(raw_chunk, mask_chunk, _TRANSFORM_X_KNOTS, _TRANSFORM_Y_KNOTS).astype(
        np.float16,
        copy=False,
    )
    output.flush()
    return start, end


def _fit_feature_block_local(
    raw_features: np.memmap,
    feature_mask: np.memmap,
    sample_rows: np.ndarray,
    probabilities: np.ndarray,
    num_knots: int,
    feature_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], np.ndarray]:
    feature_index_array = np.asarray(feature_indices, dtype=np.int64)
    sampled_block = np.asarray(raw_features[np.ix_(sample_rows, feature_index_array)], dtype=np.float32)
    sampled_mask = np.asarray(feature_mask[np.ix_(sample_rows, feature_index_array)], dtype=np.uint8)
    block = np.empty((len(feature_indices), num_knots), dtype=np.float32)
    for position, _feature_idx in enumerate(feature_indices):
        sampled_values = sampled_block[:, position]
        valid = sampled_mask[:, position] == 0
        sampled_values = sampled_values[valid]
        if sampled_values.size == 0:
            block[position] = np.linspace(-1.0, 1.0, num_knots, dtype=np.float32)
            continue
        quantiles = _quantile(sampled_values, probabilities).astype(np.float32)
        block[position] = _make_strictly_increasing(quantiles)
    return feature_indices, block


def _transform_array_impl(
    raw_chunk: np.ndarray,
    feature_mask: np.ndarray,
    x_knots: np.ndarray,
    y_knots: np.ndarray,
) -> np.ndarray:
    transformed = np.zeros_like(raw_chunk, dtype=np.float32)
    for feature_idx in range(raw_chunk.shape[1]):
        valid = feature_mask[:, feature_idx] == 0
        if not np.any(valid):
            continue
        transformed[valid, feature_idx] = np.interp(
            raw_chunk[valid, feature_idx],
            x_knots[feature_idx],
            y_knots,
            left=float(y_knots[0]),
            right=float(y_knots[-1]),
        ).astype(np.float32, copy=False)
    return transformed


def _make_strictly_increasing(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32).copy()
    for idx in range(1, len(result)):
        if result[idx] <= result[idx - 1]:
            result[idx] = np.float32(np.nextafter(result[idx - 1], np.float32(np.inf)))
    return result


def _quantile(sampled_values: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    try:
        return np.quantile(sampled_values, probabilities, method="linear")
    except TypeError:
        return np.quantile(sampled_values, probabilities, interpolation="linear")


def _resolve_worker_count(requested_workers: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(requested_workers), int(cpu_count)))


def _feature_blocks(num_features: int, block_size: int) -> list[tuple[int, ...]]:
    size = max(1, int(block_size))
    return [tuple(range(start, min(num_features, start + size))) for start in range(0, num_features, size)]
