from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from utils.io import ensure_dir


@contextmanager
def exclusive_file_lock(lock_path: str | Path, purpose: str) -> None:
    import fcntl

    path = Path(lock_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another process is already running for {purpose}. "
                f"Lock file: {path}"
            ) from exc
        handle.write(str(os.getpid()))
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
