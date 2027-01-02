import enum
import json
import math
import pickle
import zipfile

import pytest

from runs2tex import EmptyRunError, load
from runs2tex.cli import main

LOG = [
    {"epoch": 0.5, "step": 5, "loss": 1.0, "learning_rate": 5e-5, "grad_norm": 2.0},
    {"epoch": 1.0, "step": 10, "loss": 0.6, "learning_rate": 4e-5},
    {
        "epoch": 1.0,
        "step": 10,
        "eval_loss": 0.7,
        "eval_accuracy": 0.6,
        "eval_runtime": 1.2,
        "eval_samples_per_second": 80.0,
        "eval_steps_per_second": 10.0,
    },
    {"epoch": 2.0, "step": 20, "loss": 0.4},
    {"epoch": 2.0, "step": 20, "eval_loss": 0.5, "eval_accuracy": 0.8},
    {"epoch": 2.0, "step": 20, "train_loss": 0.67, "train_runtime": 9.0, "total_flos": 1.0},
]


class Optim(enum.Enum):
    ADAMW = "adamw_torch"


class Arguments:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def explode(message):
    raise SystemExit(message)


class Explosive:
    def __reduce__(self):
        return (explode, ("code stored in training_args.bin was run",))


def write_state(folder, log=LOG, step=20, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    state = {"global_step": step, "log_history": log, **extra}
    (folder / "trainer_state.json").write_text(json.dumps(state))
    return folder


def write_arguments(folder, **fields):
    with zipfile.ZipFile(folder / "training_args.bin", "w") as archive:
        archive.writestr("training_args/data.pkl", pickle.dumps(Arguments(**fields), protocol=2))


def test_reads_losses_and_scores_per_epoch(tmp_path):
    write_state(tmp_path / "run" / "checkpoint-20")

    run = load(tmp_path / "run")

    assert run.name == "run"
    assert run.epochs == 2
    assert run.history == {
        "train/loss": pytest.approx([0.8, 0.4]),
        "val/loss": [0.7, 0.5],
        "accuracy": [0.6, 0.8],
    }


def test_uses_latest_checkpoint_by_step_number(tmp_path):
    write_state(tmp_path / "checkpoint-9", LOG[:3], step=9)
    write_state(tmp_path / "checkpoint-20")
    (tmp_path / "checkpoint-30").mkdir()

    assert load(tmp_path).history["accuracy"] == [0.6, 0.8]


@pytest.mark.parametrize("root_step, expected", [(20, [0.6, 0.8]), (5, [0.6])])
def test_state_in_the_folder_itself_is_used_unless_a_checkpoint_got_further(
    tmp_path, root_step, expected
):
    write_state(tmp_path, LOG if root_step == 20 else LOG[:1], step=root_step)
    write_state(tmp_path / "checkpoint-10", LOG[:3], step=10)

    assert load(tmp_path).history["accuracy"] == expected


def test_keeps_last_evaluation_in_each_epoch_and_marks_gaps(tmp_path):
    log = [
        {"epoch": 0, "eval_f1": 0.1},
        {"epoch": 0.5, "eval_f1": 0.3},
        {"epoch": 0.99, "eval_f1": 0.2},
        {"epoch": 2.5, "eval_f1": 0.5},
    ]

    values = load(write_state(tmp_path, log)).history["f1"]

    assert values[0] == 0.2
    assert math.isnan(values[1])
    assert values[2] == 0.5


def test_named_evaluation_sets_keep_their_name(tmp_path):
    log = [{"epoch": 1, "eval_dev_loss": 0.4, "eval_dev_f1": 0.7, "eval_dev_runtime": 3.0}]

    assert load(write_state(tmp_path, log)).history == {"val/dev_loss": [0.4], "dev_f1": [0.7]}


def test_reads_settings_without_running_stored_code(tmp_path):
    folder = write_state(tmp_path / "checkpoint-20", num_train_epochs=9, train_batch_size=99)
    (folder / "config.json").write_text(json.dumps({"model_type": "bert"}))
    write_arguments(
        folder,
        learning_rate=5e-5,
        num_train_epochs=2,
        per_device_train_batch_size=8,
        optim=Optim.ADAMW,
        max_steps=-1,
        seed=1,
        output_dir="somewhere",
        extra=Explosive(),
    )

    assert load(tmp_path).config == {
        "model": "bert",
        "learning_rate": 5e-5,
        "epochs": 2,
        "batch": 8,
        "optimizer": "adamw_torch",
        "seed": 1,
    }


def test_unreadable_settings_fall_back_to_the_trainer_state(tmp_path):
    write_state(tmp_path, num_train_epochs=2, train_batch_size=8)
    (tmp_path / "training_args.bin").write_bytes(b"not a zip file")

    assert load(tmp_path).config == {"epochs": 2, "batch": 8}


@pytest.mark.parametrize(
    "entry", [{"epoch": 1.0, "train_runtime": 3.0}, {"epoch": 0, "eval_accuracy": 0.5}]
)
def test_run_without_results_from_training_is_empty(tmp_path, entry):
    with pytest.raises(EmptyRunError, match="no logged losses or evaluations"):
        load(write_state(tmp_path, [entry]))


@pytest.mark.parametrize("text", ["{broken", "[]", "{}", '{"log_history": [1]}'])
def test_malformed_state_has_a_clear_error(tmp_path, text):
    (tmp_path / "trainer_state.json").write_text(text)

    with pytest.raises(ValueError, match="trainer_state.json") as error:
        load(tmp_path)
    assert not isinstance(error.value, EmptyRunError)


def test_report_compares_trainer_runs(tmp_path):
    for name, rate in (("low", 1e-5), ("high", 5e-5)):
        write_arguments(write_state(tmp_path / name / "checkpoint-20"), learning_rate=rate)

    out = tmp_path / "report"
    main(["report", str(tmp_path / "low"), str(tmp_path / "high"), "--out", str(out)])

    text = (out / "report.md").read_text()
    assert "learning_rate" in text
    assert "0.800" in text
