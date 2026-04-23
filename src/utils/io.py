from __future__ import annotations

import json
import shutil
import time
from logging import Logger
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path: str | Path, payload: Any) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def remove_path(path: str | Path) -> None:
    target = Path(path)
    if not target.exists():
        return
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()


def strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if any(key.startswith("module.") for key in state_dict):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


def wait_for_paths(
    paths: list[str | Path],
    timeout_seconds: float,
    poll_seconds: float = 5.0,
    logger: Logger | None = None,
    description: str | None = None,
) -> None:
    targets = [Path(path) for path in paths]
    deadline = time.time() + timeout_seconds
    last_report = 0.0
    description = description or "paths"

    while True:
        missing = [str(path) for path in targets if not path.exists() or path.stat().st_size == 0]
        if not missing:
            return
        now = time.time()
        if now >= deadline:
            raise TimeoutError(f"Timed out waiting for {description}: {missing}")
        if logger is not None and now - last_report >= 60.0:
            logger.info("waiting for %s: missing=%s", description, missing)
            last_report = now
        time.sleep(poll_seconds)
