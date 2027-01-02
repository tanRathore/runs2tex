from __future__ import annotations

import csv
from pathlib import Path

import yaml

from ..run import EmptyRunError, Run

METRICS = {
    "train_loss": "train/loss",
    "eval_loss": "val/loss",
    "eval_top1": "accuracy_top1",
    "eval_top5": "accuracy_top5",
}


def matches(path: Path) -> bool:
    # Either file is enough to identify a likely timm run, so read() can give a
    # useful missing-file error when the other required output is absent.
    return (path / "summary.csv").exists() or (path / "args.yaml").exists()


def to_float(value: str | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def accuracy(value: str | None) -> float:
    return to_float(value) / 100


def read(path: Path, name: str) -> Run:
    summary = path / "summary.csv"
    history: dict[str, list[float]] = {}
    rows = 0
    try:
        with summary.open(newline="") as f:
            for row in csv.DictReader(f, strict=True):
                rows += 1
                for column, metric in METRICS.items():
                    if column in row:
                        value = (
                            accuracy(row[column])
                            if column in {"eval_top1", "eval_top5"}
                            else to_float(row[column])
                        )
                        history.setdefault(metric, []).append(value)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{path}: required timm file summary.csv is missing") from exc
    except csv.Error as exc:
        raise ValueError(f"{summary}: could not parse CSV: {exc}") from exc

    if rows == 0:
        raise EmptyRunError(
            f"{path}: summary.csv has no data rows, so the run recorded no epochs "
            "(it may have crashed before the first epoch)"
        )

    args = path / "args.yaml"
    config = {}
    if args.is_file():
        try:
            loaded = yaml.safe_load(args.read_text())
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{args}: could not parse YAML: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"{args}: expected a YAML mapping of training arguments")
        config = loaded or {}

    return Run(name=name, path=path, config=config, history=history)
