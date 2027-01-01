from __future__ import annotations

import csv
import re
from pathlib import Path

import yaml

from ..run import EmptyRunError, Run

HEADS = {"B": "box", "M": "mask", "P": "pose"}
METRIC = re.compile(r"metrics/([\w.\-]+?)(?:\((\w)\))?")


def matches(path: Path) -> bool:
    return (path / "results.csv").is_file()


def metric_name(column: str) -> str | None:
    column = column.strip()
    hit = METRIC.fullmatch(column)
    if hit:
        name, head = hit.groups()
        return f"{HEADS.get(head, head)}/{name}" if head else name
    if column.startswith(("train/", "val/")):
        return column
    return None


def to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def with_f1(history: dict[str, list[float]]) -> dict[str, list[float]]:
    out = {}
    for key, values in history.items():
        out[key] = values
        if not key.endswith("recall"):
            continue
        precision = history.get(key[: -len("recall")] + "precision")
        if precision is None:
            continue
        out[key[: -len("recall")] + "F1"] = [
            2 * p * r / (p + r) if p + r > 0 else 0.0
            for p, r in zip(precision, values, strict=True)
        ]
    return out


def read(path: Path, name: str) -> Run:
    history: dict[str, list[float]] = {}
    rows = 0
    with open(path / "results.csv", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            for column, value in row.items():
                key = metric_name(column or "")
                if key is not None:
                    history.setdefault(key, []).append(to_float(value))
    if rows == 0:
        raise EmptyRunError(
            f"{path}: results.csv has no data rows, so the run recorded no epochs "
            "(it may have crashed before the first epoch)"
        )
    args = path / "args.yaml"
    config = yaml.safe_load(args.read_text()) if args.is_file() else None
    return Run(name=name, path=path, config=config or {}, history=with_f1(history))
