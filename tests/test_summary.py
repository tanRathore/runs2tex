import pytest

from runs2tex import Group, load
from runs2tex.summary import (
    best_epoch,
    config_diff,
    curve,
    default_select,
    shared_config,
    summarize,
)


@pytest.fixture
def groups(make_run):
    a0 = load(
        make_run(
            "a0",
            [0.5, 0.7, 0.6],
            [0.5, 0.5, 0.5],
            [0.3, 0.6, 0.5],
            [0.1, 0.4, 0.3],
            lr0=0.01,
            epochs=3,
        )
    )
    a1 = load(
        make_run(
            "a1",
            [0.5, 0.6, 0.9],
            [0.5, 0.5, 0.5],
            [0.3, 0.5, 0.7],
            [0.1, 0.3, 0.6],
            lr0=0.01,
            epochs=3,
        )
    )
    b0 = load(
        make_run(
            "b0",
            [0.2, 0.3, 0.4],
            [0.2, 0.2, 0.2],
            [0.1, 0.2, 0.3],
            [0.1, 0.1, 0.2],
            lr0=0.1,
            epochs=3,
        )
    )
    return [Group("a", [a0, a1]), Group("b", [b0])]


def test_best_epoch_uses_each_runs_own_peak(groups):
    a0, a1 = groups[0].runs
    assert best_epoch(a0, "box/mAP50-95") == 1
    assert best_epoch(a1, "box/mAP50-95") == 2


def test_summarize_gives_mean_and_std(groups):
    summary = summarize(groups[0], "box/mAP50-95", ["box/mAP50-95", "box/precision"])
    assert summary["box/mAP50-95"][0] == pytest.approx(0.5)
    assert summary["box/mAP50-95"][1] == pytest.approx(0.1414, abs=1e-3)
    assert summary["box/precision"][0] == pytest.approx(0.8)
    assert summarize(groups[1], "box/mAP50-95", ["box/mAP50-95"])["box/mAP50-95"] == (0.2, 0.0)


def test_curve_averages_per_epoch(groups):
    means, spreads = curve(groups[0], "box/mAP50-95")
    assert means == pytest.approx([0.1, 0.35, 0.45])
    assert spreads[0] == 0.0
    assert spreads[2] > 0.0


def test_default_select_and_config(groups):
    assert default_select(groups) == "box/mAP50-95"
    assert config_diff(groups) == {"lr0": [0.01, 0.1]}
    assert shared_config(groups, ("model", "epochs", "lr0")) == {"model": "yolo26n.pt", "epochs": 3}
