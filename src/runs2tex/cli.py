from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

from . import __version__
from .plots import plot_metric
from .readers import load
from .render import latex, markdown
from .run import EmptyRunError, Group
from .summary import (
    config_diff,
    default_select,
    group_warnings,
    score_metrics,
    shared_config,
    summarize,
)

SHARED_KEYS = ("model", "data", "epochs", "imgsz", "batch", "optimizer")


def parse_spec(spec: str) -> list[Group]:
    label, _, pattern = spec.partition("=") if "=" in spec else ("", "", spec)
    folders = sorted(Path(p) for p in glob.glob(pattern) if Path(p).is_dir())
    if not folders:
        raise SystemExit(f"no run folders match {pattern}")
    runs = []
    empty = []
    for folder in folders:
        try:
            runs.append(load(folder))
        except EmptyRunError as error:
            empty.append(str(error))
            print(f"warning: skipping empty run: {error}", file=sys.stderr)
    if not runs:
        raise SystemExit("no usable runs: every matched run is empty:\n" + "\n".join(empty))
    if label:
        return [Group(label, runs)]
    return [Group(run.name, [run]) for run in runs]


def write_csv(path: Path, labels, sizes, summaries, metrics) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "n", *(f"{m} {part}" for m in metrics for part in ("mean", "std"))])
        for label, size, summary in zip(labels, sizes, summaries, strict=True):
            writer.writerow([label, size, *(value for m in metrics for value in summary[m])])


def report(args) -> None:
    groups = [group for spec in args.runs for group in parse_spec(spec)]
    select = args.select or default_select(groups)
    metrics = [m for m in score_metrics(groups[0]) if all(m in score_metrics(g) for g in groups)]
    if select not in metrics:
        raise SystemExit(
            f"{select} is not a metric every run has. Choose from: {', '.join(metrics)}"
        )
    labels = [group.label for group in groups]
    sizes = [len(group.runs) for group in groups]
    summaries = [summarize(group, select, metrics) for group in groups]
    out = Path(args.out)
    figures = [(metric, plot_metric(groups, metric, out / "figures")) for metric in metrics]
    notes = group_warnings(groups)
    for note in notes:
        print(f"warning: {note}", file=sys.stderr)
    content = (
        args.title,
        select,
        labels,
        sizes,
        summaries,
        metrics,
        config_diff(groups),
        shared_config(groups, SHARED_KEYS),
        figures,
        notes,
    )
    (out / "report.tex").write_text(latex.document(*content))
    (out / "report.md").write_text(markdown.document(*content))
    write_csv(out / "summary.csv", labels, sizes, summaries, metrics)
    print(f"wrote {out / 'report.tex'}, {out / 'report.md'} and {len(figures)} figures")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="runs2tex")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    rep = commands.add_parser("report", help="compare run folders and write a report")
    rep.add_argument("runs", nargs="+", help="run folder, glob, or label=glob to average a group")
    rep.add_argument("--out", default="report", help="output folder")
    rep.add_argument("--title", default="Experiment report")
    rep.add_argument("--select", help="metric that picks each run's best epoch")
    rep.set_defaults(func=report)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
