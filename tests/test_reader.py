import math

import pytest

from runs2tex import EmptyRunError, load
from runs2tex.readers.ultralytics import metric_name


@pytest.mark.parametrize(
    "column, expected",
    [
        ("metrics/precision(B)", "box/precision"),
        ("   metrics/mAP50-95(M)", "mask/mAP50-95"),
        ("metrics/mAP50(P)", "pose/mAP50"),
        ("metrics/accuracy_top1", "accuracy_top1"),
        ("train/box_loss", "train/box_loss"),
        ("lr/pg0", None),
        ("epoch", None),
    ],
)
def test_metric_name(column, expected):
    assert metric_name(column) == expected


def test_load_reads_history_config_and_f1(make_run):
    folder = make_run("a", [0.5, 0.8], [0.5, 0.4], [0.3, 0.6], [0.1, 0.4], lr0=0.01)
    run = load(folder)
    assert run.name == "a"
    assert run.epochs == 2
    assert run.config["lr0"] == 0.01
    assert run.history["box/mAP50-95"] == [0.1, 0.4]
    assert run.history["box/F1"][0] == pytest.approx(0.5)
    assert run.history["box/F1"][1] == pytest.approx(2 * 0.8 * 0.4 / 1.2)
    assert "lr/pg0" not in run.history


def test_bad_values_become_nan(make_run):
    folder = make_run("a", [0.5], [0.5], [0.3], [0.1])
    text = (folder / "results.csv").read_text().replace("0.3", "oops")
    (folder / "results.csv").write_text(text)
    assert math.isnan(load(folder).history["box/mAP50"][0])


def test_header_only_results_file_is_a_clear_error(make_run):
    folder = make_run("crashed", [], [], [], [])
    with pytest.raises(EmptyRunError, match="crashed.*results.csv has no data rows"):
        load(folder)


def test_unknown_folder_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not a run folder"):
        load(tmp_path)
