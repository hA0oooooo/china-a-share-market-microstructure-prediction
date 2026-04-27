from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _parse_kv(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE, got: {text}")
    key, value = text.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key or not value:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE, got: {text}")
    return key, value


def _parse_submission(text: str) -> tuple[str, Path]:
    name, value = _parse_kv(text)
    return name, Path(value).expanduser().resolve()


def _parse_blend_spec(text: str) -> tuple[str, dict[str, float]]:
    name, value = _parse_kv(text)
    weights: dict[str, float] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError(f"Expected alias:weight in blend spec, got: {item}")
        alias, weight_text = item.split(":", 1)
        alias = alias.strip()
        if not alias:
            raise argparse.ArgumentTypeError(f"Bad alias in blend spec: {item}")
        try:
            weight = float(weight_text.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Bad weight in blend spec: {item}") from exc
        weights[alias] = weight
    if not weights:
        raise argparse.ArgumentTypeError(f"Blend spec has no weights: {text}")
    return name, weights


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blend multiple submission CSV files in one streaming pass."
    )
    parser.add_argument(
        "--submission",
        action="append",
        required=True,
        type=_parse_submission,
        help="Submission alias and path, e.g. deep=cache/.../submission_last.csv",
    )
    parser.add_argument(
        "--blend",
        action="append",
        required=True,
        type=_parse_blend_spec,
        help="Blend output name and weights, e.g. deep_only=deep:1.0 or mix=deep:0.9,tree:0.1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "cache" / "experiments" / "blends",
        help="Directory to write blended CSV files into.",
    )
    return parser.parse_args()


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(weights.values()))
    if total <= 0.0:
        raise ValueError(f"Blend weights must sum to a positive value, got: {weights}")
    return {key: float(value / total) for key, value in weights.items()}


def _normalize_csv_row(row: list[str] | None) -> list[str] | None:
    if row is None:
        return None
    return [item.strip() for item in row]


def main() -> None:
    args = _parse_args()

    submissions = dict(args.submission)
    if len(submissions) != len(args.submission):
        raise RuntimeError("Submission aliases must be unique.")

    blends = [(name, _normalize_weights(weights)) for name, weights in args.blend]
    for blend_name, weights in blends:
        missing = sorted(alias for alias in weights if alias not in submissions)
        if missing:
            raise RuntimeError(f"Blend '{blend_name}' references unknown submissions: {missing}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    readers: dict[str, tuple[object, csv.reader]] = {}
    try:
        for alias, path in submissions.items():
            handle = path.open("r", newline="", encoding="utf-8")
            reader = csv.reader(handle)
            header = _normalize_csv_row(next(reader, None))
            if header != ["Uid", "prediction"]:
                raise RuntimeError(f"Unexpected header in {path}: {header}")
            readers[alias] = (handle, reader)

        writers: list[tuple[object, csv.writer, str, dict[str, float], Path]] = []
        for blend_name, weights in blends:
            output_path = output_dir / f"{blend_name}.csv"
            handle = output_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(handle)
            writer.writerow(["Uid", "prediction"])
            writers.append((handle, writer, blend_name, weights, output_path))

        num_rows = 0
        aliases = list(submissions.keys())
        while True:
            first_row = _normalize_csv_row(next(readers[aliases[0]][1], None))
            if first_row is None:
                break
            if len(first_row) != 2:
                raise RuntimeError(f"Malformed row in submission '{aliases[0]}' at row {num_rows + 2}: {first_row}")
            uid = first_row[0]
            values = {aliases[0]: float(first_row[1])}

            for alias in aliases[1:]:
                row = _normalize_csv_row(next(readers[alias][1], None))
                if row is None:
                    raise RuntimeError(f"Submission '{alias}' ended early at row {num_rows + 2}.")
                if len(row) != 2:
                    raise RuntimeError(f"Malformed row in submission '{alias}' at row {num_rows + 2}: {row}")
                if row[0] != uid:
                    raise RuntimeError(
                        f"Uid mismatch at row {num_rows + 2}: '{aliases[0]}' has {uid}, '{alias}' has {row[0]}"
                    )
                values[alias] = float(row[1])

            for _, writer, _, weights, _ in writers:
                pred = 0.0
                for alias, weight in weights.items():
                    pred += weight * values[alias]
                writer.writerow([uid, pred])

            num_rows += 1

        for alias in aliases:
            tail = _normalize_csv_row(next(readers[alias][1], None))
            if tail is not None:
                raise RuntimeError(f"Submission '{alias}' has extra rows beyond {num_rows}.")

        metadata = {
            "rows": num_rows,
            "submissions": {name: str(path) for name, path in submissions.items()},
            "blends": [
                {
                    "name": blend_name,
                    "weights": weights,
                    "output": str(output_path),
                }
                for _, _, blend_name, weights, output_path in writers
            ],
        }
        with (output_dir / "blend_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)

        print(f"wrote {len(writers)} blended submissions to {output_dir}")
        print(f"rows={num_rows}")
    finally:
        for handle, _ in readers.values():
            handle.close()
        for item in locals().get("writers", []):
            item[0].close()


if __name__ == "__main__":
    main()
