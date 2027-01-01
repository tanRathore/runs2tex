from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from .run import Group
from .summary import curve


def file_stem(metric: str) -> str:
    return metric.replace("/", "_")


def plot_metric(groups: list[Group], metric: str, out_dir: Path, formats=("pdf", "png")) -> str:
    plt.switch_backend("Agg")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    lowest, highest = 0.0, 1.0
    for group in groups:
        means, spreads = curve(group, metric)
        epochs = range(1, len(means) + 1)
        (line,) = ax.plot(epochs, means, linewidth=1.6, label=group.label)
        if len(group.runs) > 1:
            lower = [m - s for m, s in zip(means, spreads, strict=True)]
            upper = [m + s for m, s in zip(means, spreads, strict=True)]
            ax.fill_between(epochs, lower, upper, color=line.get_color(), alpha=0.18, linewidth=0)
        lowest, highest = min(lowest, *means), max(highest, *means)
    if lowest >= 0.0 and highest <= 1.0:
        ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = file_stem(metric)
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", dpi=200)
    plt.close(fig)
    return stem
