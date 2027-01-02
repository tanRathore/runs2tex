import shutil
from pathlib import Path

import pytest

from runs2tex import EmptyRunError, load

FIXTURE = Path(__file__).parent / "fixtures" / "timm"


def copy_run(tmp_path):
    folder = tmp_path / "timm-run"
    shutil.copytree(FIXTURE, folder)
    return folder


def test_loads_timm_history_and_arguments(tmp_path):
    run = load(copy_run(tmp_path))

    assert run.name == "timm-run"
    assert run.epochs == 2
    assert run.config == {
        "model": "resnet50",
        "pretrained": True,
        "num_classes": 10,
        "batch_size": 32,
        "epochs": 2,
        "opt": "adamw",
        "lr": 0.001,
        "weight_decay": 0.05,
    }
    assert run.history["train/loss"] == [1.25, 0.74]
    assert run.history["val/loss"] == [0.82, 0.51]
    assert run.history["accuracy_top1"] == pytest.approx([0.725, 0.842])
    assert run.history["accuracy_top5"] == pytest.approx([0.914, 0.968])


def test_missing_optional_metrics_and_args_are_supported(tmp_path):
    folder = tmp_path / "timm-run"
    folder.mkdir()
    (folder / "summary.csv").write_text("epoch,train_loss,eval_loss\n0,1.0,0.5\n")

    run = load(folder)

    assert run.config == {}
    assert run.history == {"train/loss": [1.0], "val/loss": [0.5]}


def test_args_yaml_alone_does_not_match_a_run(tmp_path):
    folder = tmp_path / "timm-run"
    folder.mkdir()
    (folder / "args.yaml").write_text("model: resnet50\n")

    with pytest.raises(ValueError, match="is not a run folder that any reader understands"):
        load(folder)


def test_empty_summary_csv_has_clear_error(tmp_path):
    folder = tmp_path / "timm-run"
    folder.mkdir()
    (folder / "summary.csv").write_text("epoch,train_loss,eval_top1\n")

    with pytest.raises(EmptyRunError, match="summary.csv has no data rows"):
        load(folder)


def test_malformed_summary_csv_has_clear_error(tmp_path):
    folder = tmp_path / "timm-run"
    folder.mkdir()
    (folder / "summary.csv").write_text('epoch,train_loss\n0,"unfinished\n')

    with pytest.raises(ValueError, match="summary.csv: could not parse CSV"):
        load(folder)


def test_malformed_args_yaml_has_clear_error(tmp_path):
    folder = copy_run(tmp_path)
    (folder / "args.yaml").write_text("model: [resnet50\n")

    with pytest.raises(ValueError, match="args.yaml: could not parse YAML"):
        load(folder)


def test_args_yaml_must_be_a_mapping(tmp_path):
    folder = copy_run(tmp_path)
    (folder / "args.yaml").write_text("- resnet50\n")

    with pytest.raises(ValueError, match="expected a YAML mapping"):
        load(folder)
