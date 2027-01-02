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


def test_report_skips_a_header_only_run_with_a_warning(make_run, tmp_path, capsys):
    make_run("base_seed0", [0.5, 0.7], [0.5, 0.5], [0.3, 0.6], [0.1, 0.4])
    make_run("base_seed1", [], [], [], [])
    out = tmp_path / "out"
    main(["report", f"base={tmp_path}/base_seed*", "--out", str(out)])
    captured = capsys.readouterr()
    assert "warning: skipping empty run" in captured.err
    assert "base_seed1" in captured.err
    assert "| base | 1 |" in (out / "report.md").read_text()


def test_report_exits_clearly_when_every_run_is_header_only(make_run, tmp_path, capsys):
    make_run("crashed", [], [], [], [])
    with pytest.raises(SystemExit, match="every matched run is empty"):
        main(["report", f"{tmp_path}/crashed", "--out", str(tmp_path / "out")])
    assert "crashed" in capsys.readouterr().err


def test_report_rejects_missing_runs_and_metrics(make_run, tmp_path):
    with pytest.raises(SystemExit, match="no run folders match"):
        main(["report", f"{tmp_path}/nothing*"])
    make_run("a", [0.5], [0.5], [0.3], [0.1])
    with pytest.raises(SystemExit, match="not a metric every run has"):
        main(["report", f"{tmp_path}/a", "--out", str(tmp_path / "o"), "--select", "mask/mAP50"])


def test_mixed_settings_within_group(make_run, tmp_path, capsys):
    for seed, batch in enumerate((8, 16, 8)):
        make_run(f"run{seed}", [0.5], [0.5], [0.3], [0.1], batch=batch, seed=seed)
    out = tmp_path / "out"
    main(["report", f"base={tmp_path}/run*", "--out", str(out)])
    warning = capsys.readouterr().err
    assert warning.count("Group base has mixed batch values: 8, 16.") == 1
    assert "mixed seed" not in warning
    for name in ("report.md", "report.tex"):
        text = (out / name).read_text()
        assert "Note: Group base has mixed batch values: 8, 16." in text
        assert "batch=" not in text and "batch =" not in text


def test_missing_setting_in_report(make_run, tmp_path):
    make_run("run1", [0.5], [0.5], [0.3], [0.1], batch=8)
    make_run("run2", [0.5], [0.5], [0.3], [0.1])
    out = tmp_path / "out"
    main(["report", f"base={tmp_path}/run*", "--out", str(out)])
    for name in ("report.md", "report.tex"):
        text = (out / name).read_text()
        assert "mixed batch values: 8, not set." in text
        assert "<missing>" not in text


def test_identical_settings_note(make_run, tmp_path):
    make_run("run1", [0.5], [0.5], [0.3], [0.1], batch=8, mosaic=1.0)
    make_run("run2", [0.6], [0.6], [0.4], [0.2], batch=8, mosaic=1.0)
    out = tmp_path / "out"
    main(["report", f"{tmp_path}/run1", f"{tmp_path}/run2", "--out", str(out)])
    md = (out / "report.md").read_text()
    tex = (out / "report.tex").read_text()
    assert "Settings shared by every run: `model=yolo26n.pt`, `batch=8`." in md
    assert "Settings shared by every run: model = yolo26n.pt, batch = 8." in tex
    for text in (md, tex):
        assert "No recorded settings differ between the compared runs." in text


def test_single_run_omits_identical_settings_note(make_run, tmp_path):
    make_run("only", [0.5], [0.5], [0.3], [0.1], batch=8)
    out = tmp_path / "out"
    main(["report", f"{tmp_path}/only", "--out", str(out)])
    for name in ("report.md", "report.tex"):
        assert "No recorded settings differ" not in (out / name).read_text()
