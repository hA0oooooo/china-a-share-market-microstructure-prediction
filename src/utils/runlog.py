from __future__ import annotations

import io
import logging
import sys
from datetime import datetime
from pathlib import Path

from utils.io import ensure_dir


def build_log_path(log_dir: str | Path, stage: str, rank: int | None = None) -> Path:
    stage_dir = ensure_dir(Path(log_dir) / stage)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rank_suffix = f"_rank{rank}" if rank is not None else ""
    return stage_dir / f"{stage}_{timestamp}{rank_suffix}.log"


def setup_logger(name: str, log_path: str | Path, stdout: bool = True) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    if stdout:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


class _TeeStream(io.TextIOBase):
    def __init__(self, *streams: io.TextIOBase) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


class _StderrTeeHandle:
    def __init__(self, original_stderr: io.TextIOBase, file_handle: io.TextIOWrapper) -> None:
        self.original_stderr = original_stderr
        self.file_handle = file_handle
        self.tee_stream = _TeeStream(original_stderr, file_handle)
        sys.stderr = self.tee_stream

    def close(self) -> None:
        if sys.stderr is self.tee_stream:
            sys.stderr = self.original_stderr
        self.file_handle.close()


def tee_stderr(log_path: str | Path) -> _StderrTeeHandle:
    file_handle = open(log_path, "a", encoding="utf-8", buffering=1)
    return _StderrTeeHandle(sys.stderr, file_handle)
