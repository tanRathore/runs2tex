from __future__ import annotations

SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(text) -> str:
    return "".join(SPECIAL.get(char, char) for char in str(text))


def cell(value: tuple[float, float], best: bool, grouped: bool, digits: int) -> str:
    mean, spread = value
    text = f"{mean:.{digits}f}"
    if best:
        text = rf"\textbf{{{text}}}"
    if grouped:
        text += rf" $\pm$ {spread:.{digits}f}"
    return text


def metrics_table(labels, sizes, summaries, metrics, digits=3) -> str:
    grouped = any(size > 1 for size in sizes)
    compare = len(summaries) > 1
    best = {m: max(summary[m][0] for summary in summaries) for m in metrics}
    lines = [
        r"\begin{tabular}{l" + "r" * (len(metrics) + 1) + "}",
        r"\toprule",
        " & ".join(["Run", "$n$", *(escape(m) for m in metrics)]) + r" \\",
        r"\midrule",
    ]
    for label, size, summary in zip(labels, sizes, summaries, strict=True):
        cells = [
            cell(summary[m], compare and summary[m][0] == best[m], grouped, digits) for m in metrics
        ]
        lines.append(" & ".join([escape(label), str(size), *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def config_table(labels, diff) -> str:
    lines = [
        r"\begin{tabular}{l" + "l" * len(labels) + "}",
        r"\toprule",
        " & ".join(["Setting", *(escape(label) for label in labels)]) + r" \\",
        r"\midrule",
    ]
    for key, values in diff.items():
        lines.append(" & ".join([escape(key), *(escape(v) for v in values)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def float_table(body: str, caption: str) -> str:
    return "\n".join(
        [
            r"\begin{table}[h]",
            r"\centering",
            body,
            rf"\caption{{{escape(caption)}}}",
            r"\end{table}",
        ]
    )


def figure(stem: str, caption: str) -> str:
    return "\n".join(
        [
            r"\begin{figure}[h]",
            r"\centering",
            rf"\includegraphics[width=0.8\linewidth]{{figures/{stem}.pdf}}",
            rf"\caption{{{escape(caption)}}}",
            r"\end{figure}",
        ]
    )


def document(
    title, select, labels, sizes, summaries, metrics, diff, shared, figures, notes=()
) -> str:
    setup = ", ".join(f"{escape(key)} = {escape(value)}" for key, value in shared.items())
    parts = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        rf"\title{{{escape(title)}}}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\section{Objective}",
        r"\section{Experimental Setup}",
    ]
    if setup:
        parts.append(f"Settings shared by every run: {setup}.")
    if diff:
        parts.append(float_table(config_table(labels, diff), "Settings that differ between runs."))
    elif len(labels) > 1:
        parts.append("No recorded settings differ between the compared runs.")
    for note in notes:
        parts.append("Note: " + escape(note))
    caption = f"Metrics at each run's best epoch, selected by {select}."
    if any(size > 1 for size in sizes):
        caption += " Values are mean and standard deviation over the runs in a group."
    parts += [
        r"\section{Results}",
        float_table(metrics_table(labels, sizes, summaries, metrics), caption),
    ]
    parts += [figure(stem, f"{metric} per epoch.") for metric, stem in figures]
    parts += [r"\section{Discussion}", r"\section{Conclusion}", r"\end{document}"]
    return "\n\n".join(parts) + "\n"
