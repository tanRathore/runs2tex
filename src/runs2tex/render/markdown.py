from __future__ import annotations


def cell(value: tuple[float, float], best: bool, grouped: bool, digits: int) -> str:
    mean, spread = value
    text = f"{mean:.{digits}f}"
    if best:
        text = f"**{text}**"
    if grouped:
        text += f" ± {spread:.{digits}f}"
    return text


def escape(text) -> str:
    return (
        str(text).replace("\r\n", "\n").replace("\r", "\n").replace("|", r"\|").replace("\n", " ")
    )


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(escape(h) for h in header) + " |",
        "|" + "|".join(" --- " for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(escape(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def metrics_table(labels, sizes, summaries, metrics, digits=3) -> str:
    grouped = any(size > 1 for size in sizes)
    compare = len(summaries) > 1
    best = {m: max(summary[m][0] for summary in summaries) for m in metrics}
    rows = [
        [label, str(size)]
        + [cell(summary[m], compare and summary[m][0] == best[m], grouped, digits) for m in metrics]
        for label, size, summary in zip(labels, sizes, summaries, strict=True)
    ]
    return table(["Run", "n", *metrics], rows)


def document(
    title, select, labels, sizes, summaries, metrics, diff, shared, figures, notes=()
) -> str:
    parts = [f"# {title}", "## Objective", "## Experimental Setup"]
    if shared:
        settings = ", ".join(f"`{key}={value}`" for key, value in shared.items())
        parts.append(f"Settings shared by every run: {settings}.")
    if diff:
        rows = [[f"`{key}`", *(str(v) for v in values)] for key, values in diff.items()]
        parts.append(table(["Setting", *labels], rows))
    elif len(labels) > 1:
        parts.append("No recorded settings differ between the compared runs.")
    for note in notes:
        parts.append("Note: " + note)
    note = f"Metrics at each run's best epoch, selected by `{select}`."
    if any(size > 1 for size in sizes):
        note += " Values are mean ± standard deviation over the runs in a group."
    parts += ["## Results", note, metrics_table(labels, sizes, summaries, metrics)]
    parts += [f"![{metric}](figures/{stem}.png)" for metric, stem in figures]
    parts += ["## Discussion", "## Conclusion"]
    return "\n\n".join(parts) + "\n"
