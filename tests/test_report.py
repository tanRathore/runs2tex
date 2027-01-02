import csv

import pytest

from runs2tex.cli import main
from runs2tex.render import latex, markdown


def test_latex_escape():
    assert latex.escape("lr_0 & 50%") == r"lr\_0 \& 50\%"


def test_markdown_escape():
    assert markdown.escape("a|b") == r"a\|b"
    assert markdown.escape("line1\nline2\r\nline3") == "line1 line2 line3"
    assert markdown.escape("a|b\nc|d") == r"a\|b c\|d"


def test_markdown_table_escapes_labels_and_settings():
    summaries = [{"box/mAP50": (0.5, 0.0)}]
    md = markdown.metrics_table(["a|b\nc"], [1], summaries, ["box/mAP50"])
    assert r"| a\|b c | 1 | 0.500 |" in md
    doc = markdown.document(
        "Title",
        "box/mAP50",
        ["a|b"],
        [1],
        summaries,
        ["box/mAP50"],
        {"note": ["x|y\nz"]},
        {},
        [],
    )
    assert r"| Setting | a\|b |" in doc
    assert r"| `note` | x\|y z |" in doc


def test_tables_bold_the_best_value():
    summaries = [{"box/mAP50": (0.5, 0.1)}, {"box/mAP50": (0.7, 0.0)}]
    tex = latex.metrics_table(["a", "b"], [2, 1], summaries, ["box/mAP50"])
    assert r"\textbf{0.700} $\pm$ 0.000" in tex
    assert r"0.500 $\pm$ 0.100" in tex
    md = markdown.metrics_table(["a", "b"], [1, 1], summaries, ["box/mAP50"])
    assert "| b | 1 | **0.700** |" in md
    assert "±" not in md


def test_a_single_run_has_no_bold():
    summaries = [{"box/mAP50": (0.5, 0.0)}]
    assert "textbf" not in latex.metrics_table(["a"], [1], summaries, ["box/mAP50"])
    assert "**" not in markdown.metrics_table(["a"], [1], summaries, ["box/mAP50"])


def test_report_writes_everything(make_run, tmp_path, capsys):
    make_run("base_seed0", [0.5, 0.7], [0.5, 0.5], [0.3, 0.6], [0.1, 0.4], mosaic=1.0)
    make_run("base_seed1", [0.5, 0.6], [0.5, 0.5], [0.3, 0.5], [0.1, 0.3], mosaic=1.0)
    make_run("plain", [0.2, 0.3], [0.2, 0.2], [0.1, 0.2], [0.1, 0.1], mosaic=0.0)
    out = tmp_path / "out"
    main(
        [
            "report",
            f"base={tmp_path}/base_seed*",
            f"{tmp_path}/plain",
            "--out",
            str(out),
            "--title",
            "Mosaic_test",
        ]
    )
    tex = (out / "report.tex").read_text()
    assert r"\title{Mosaic\_test}" in tex
    assert "mosaic" in tex
    assert r"\includegraphics[width=0.8\linewidth]{figures/box_mAP50-95.pdf}" in tex
    assert "| base | 2 |" in (out / "report.md").read_text()
    for stem in ("box_precision", "box_recall", "box_F1", "box_mAP50", "box_mAP50-95"):
        assert (out / "figures" / f"{stem}.pdf").stat().st_size > 0
        assert (out / "figures" / f"{stem}.png").stat().st_size > 0
    rows = list(csv.reader(open(out / "summary.csv")))
    assert rows[1][:2] == ["base", "2"]
    assert "5 figures" in capsys.readouterr().out


def test_report_rejects_missing_runs_and_metrics(make_run, tmp_path):
    with pytest.raises(SystemExit, match="no run folders match"):
        main(["report", f"{tmp_path}/nothing*"])
    make_run("a", [0.5], [0.5], [0.3], [0.1])
    with pytest.raises(SystemExit, match="not a metric every run has"):
        main(["report", f"{tmp_path}/a", "--out", str(tmp_path / "o"), "--select", "mask/mAP50"])
