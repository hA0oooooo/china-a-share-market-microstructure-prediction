from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import default_config
from datasets.cache_builder import prepare_cache
from training.builders import load_train_dateids, list_fold_specs, prepare_all_fold_transforms
from utils.process_lock import exclusive_file_lock
from utils.runlog import build_log_path, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--memory-limit", type=str, default=None)
    args = parser.parse_args()

    config = default_config(PROJECT_ROOT)
    cpu_count = os.cpu_count() or 1
    effective_threads = args.threads if args.threads is not None else config.data.prepare_threads
    effective_threads = max(1, min(int(effective_threads), cpu_count))
    effective_memory_limit = args.memory_limit if args.memory_limit is not None else config.data.prepare_memory_limit

    log_path = build_log_path(config.paths.log_dir, "prepare_data")
    logger = setup_logger("prepare_data", log_path)
    logger.info("start prepare_data")
    logger.info("project_root=%s", PROJECT_ROOT)
    logger.info("duckdb_threads=%s duckdb_memory_limit=%s", effective_threads, effective_memory_limit)
    logger.info("log_path=%s", log_path)

    lock_path = config.paths.cache_dir / "prepare_data.lock"
    with exclusive_file_lock(lock_path, purpose="prepare_data"):
        summary = prepare_cache(
            config=config,
            duckdb_threads=effective_threads,
            duckdb_memory_limit=effective_memory_limit,
            logger=logger,
        )
        train_dateids = load_train_dateids(config)
        fold_specs = list_fold_specs(config, train_dateids=train_dateids)
        logger.info(
            "prepare panel transforms for experiment=%s validation_mode=%s folds=%s",
            config.train.experiment_name,
            config.data.validation_mode,
            [fold.fold_id for fold in fold_specs],
        )
        prepare_all_fold_transforms(
            config=config,
            experiment=config.train.experiment_name,
            fold_specs=fold_specs,
            seed=config.train.seed,
            logger=logger,
            train_dateids=train_dateids,
        )

    logger.info("finished prepare_data: %s", summary)
    print(summary)


if __name__ == "__main__":
    main()
