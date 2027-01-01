from __future__ import annotations

import math
from statistics import mean, stdev

from .run import Group, Run

IGNORED_KEYS = {"name", "project", "save_dir", "exist_ok", "resume", "seed", "device", "workers"}
SELECT_ORDER = ["box/mAP50-95", "mask/mAP50-95", "pose/mAP50-95", "accuracy_top1"]


def score_metrics(group: Group) -> list[str]:
    return [m for m in group.metrics if not m.startswith(("train/", "val/"))]


def default_select(groups: list[Group]) -> str:
    available = set.intersection(*(set(score_metrics(g)) for g in groups))
    for metric in SELECT_ORDER:
        if metric in available:
            return metric
    if not available:
        raise ValueError("the runs share no score metric to select the best epoch by")
    return sorted(available)[0]


def best_epoch(run: Run, select: str) -> int:
    values = run.history[select]
    scored = [(v, i) for i, v in enumerate(values) if not math.isnan(v)]
    if not scored:
        raise ValueError(f"{run.name} has no values for {select}")
    return max(scored)[1]


def at_best(run: Run, select: str) -> dict[str, float]:
    epoch = best_epoch(run, select)
    return {metric: values[epoch] for metric, values in run.history.items() if epoch < len(values)}


def summarize(group: Group, select: str, metrics: list[str]) -> dict[str, tuple[float, float]]:
    rows = [at_best(run, select) for run in group.runs]
    out = {}
    for metric in metrics:
        values = [row[metric] for row in rows if metric in row]
        spread = stdev(values) if len(values) > 1 else 0.0
        out[metric] = (mean(values), spread)
    return out


def curve(group: Group, metric: str) -> tuple[list[float], list[float]]:
    series = [run.history[metric] for run in group.runs]
    length = min(len(s) for s in series)
    means, spreads = [], []
    for epoch in range(length):
        values = [s[epoch] for s in series]
        means.append(mean(values))
        spreads.append(stdev(values) if len(values) > 1 else 0.0)
    return means, spreads


def config_diff(groups: list[Group]) -> dict[str, list]:
    configs = [group.runs[0].config for group in groups]
    keys = sorted(set().union(*configs) - IGNORED_KEYS)
    diff = {}
    for key in keys:
        values = [config.get(key) for config in configs]
        if any(value != values[0] for value in values[1:]):
            diff[key] = values
    return diff


def shared_config(groups: list[Group], keys: tuple[str, ...]) -> dict[str, object]:
    configs = [run.config for group in groups for run in group.runs]
    shared = {}
    for key in keys:
        values = [config.get(key) for config in configs]
        if values[0] is not None and all(value == values[0] for value in values):
            shared[key] = values[0]
    return shared


def group_warnings(groups: list[Group]) -> list[str]:
    notes = []
    for group in groups:
        configs = [run.config for run in group.runs]
        for key in sorted(set().union(*configs) - IGNORED_KEYS):
            values = []
            for config in configs:
                value = repr(config[key]) if key in config else "not set"
                if value not in values:
                    values.append(value)
            if len(values) > 1:
                notes.append(f"Group {group.label} has mixed {key} values: {', '.join(values)}.")
    return notes
