from __future__ import annotations

import json
import math
import pickle
import re
import zipfile
from pathlib import Path

from ..run import EmptyRunError, Run

NAN = float("nan")
STATE = "trainer_state.json"
TIMING_SUFFIXES = (
    "_runtime",
    "_samples_per_second",
    "_steps_per_second",
    "_jit_compilation_time",
    "_model_preparation_time",
)
# TrainingArguments has over a hundred fields, many of them paths that differ in every run.
ARGUMENTS = {
    "num_train_epochs": "epochs",
    "max_steps": "max_steps",
    "per_device_train_batch_size": "batch",
    "gradient_accumulation_steps": "gradient_accumulation_steps",
    "optim": "optimizer",
    "learning_rate": "learning_rate",
    "lr_scheduler_type": "lr_scheduler_type",
    "warmup_steps": "warmup_steps",
    "warmup_ratio": "warmup_ratio",
    "weight_decay": "weight_decay",
    "max_grad_norm": "max_grad_norm",
    "label_smoothing_factor": "label_smoothing_factor",
    "fp16": "fp16",
    "bf16": "bf16",
    "seed": "seed",
}


def checkpoints(path: Path) -> list[Path]:
    """Checkpoint folders that hold a trainer state, latest step first."""
    found = []
    for folder in path.glob("checkpoint-*"):
        step = re.fullmatch(r"checkpoint-(\d+)", folder.name)
        if step and (folder / STATE).is_file():
            found.append((int(step[1]), folder))
    return [folder for _, folder in sorted(found, reverse=True)]


def matches(path: Path) -> bool:
    return (path / STATE).is_file() or bool(checkpoints(path))


def load_state(file: Path) -> dict:
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{file}: could not parse JSON: {exc}") from exc
    log = state.get("log_history") if isinstance(state, dict) else None
    if not isinstance(log, list) or not all(isinstance(entry, dict) for entry in log):
        raise ValueError(f"{file}: expected a log_history list of logged entries")
    return state


def latest_state(path: Path) -> tuple[Path, dict]:
    """The state that got furthest: the latest checkpoint's or one saved in path itself."""
    folders = [path] if (path / STATE).is_file() else []
    folders += checkpoints(path)[:1]
    states = [(folder, load_state(folder / STATE)) for folder in folders]
    return max(states, key=lambda item: item[1].get("global_step") or 0)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def metric_name(key: str) -> str | None:
    if key == "loss":
        return "train/loss"
    if not key.startswith("eval_") or key.endswith(TIMING_SUFFIXES):
        return None
    name = key.removeprefix("eval_")
    return f"val/{name}" if name == "loss" or name.endswith("_loss") else name


def read_history(log: list[dict]) -> dict[str, list[float]]:
    """One value per epoch: mean training loss, and the last evaluation in the epoch."""
    logged: dict[str, dict[int, list[float]]] = {}
    for entry in log:
        position = entry.get("epoch")
        if not is_number(position) or not math.isfinite(position) or position <= 0:
            continue
        epoch = max(1, math.ceil(position - 1e-6))
        for key, value in entry.items():
            metric = metric_name(key)
            if metric and is_number(value):
                logged.setdefault(metric, {}).setdefault(epoch, []).append(float(value))
    epochs = max((max(values) for values in logged.values()), default=0)
    history = {}
    for metric, values in logged.items():
        history[metric] = [NAN] * epochs
        for epoch, numbers in values.items():
            mean = metric == "train/loss"
            history[metric][epoch - 1] = sum(numbers) / len(numbers) if mean else numbers[-1]
    return history


class Placeholder:
    """Stands in for every class in training_args.bin, so none of them is imported or run."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class ArgumentsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return Placeholder

    def persistent_load(self, pid):
        return None


def read_arguments(file: Path) -> dict:
    """Plain values from training_args.bin, or nothing if it is missing or unreadable."""
    try:
        with zipfile.ZipFile(file) as archive:
            member = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
            with archive.open(member) as f:
                fields = vars(ArgumentsUnpickler(f).load())
    except Exception:  # a broken pickle can raise almost anything, and the settings are optional
        return {}
    config = {}
    for key, name in ARGUMENTS.items():
        value = fields.get(key)
        if isinstance(value, Placeholder) and len(value.args) == 1:
            value = value.args[0]  # an enum such as OptimizerNames("adamw_torch")
        if isinstance(value, (str, int, float)):
            config[name] = value
    return config


def read_model(file: Path) -> dict:
    try:
        model = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(model, dict):
        return {}
    name = model.get("_name_or_path") or model.get("model_type")
    return {"model": name} if name else {}


def read_config(path: Path, folder: Path, state: dict) -> dict:
    config = {}
    for key, name in (("num_train_epochs", "epochs"), ("train_batch_size", "batch")):
        if is_number(state.get(key)):
            config[name] = state[key]
    for source in dict.fromkeys((path, folder)):
        config |= read_model(source / "config.json")
        config |= read_arguments(source / "training_args.bin")
    if config.get("max_steps", 0) <= 0:
        config.pop("max_steps", None)
    return config


def read(path: Path, name: str) -> Run:
    folder, state = latest_state(path)
    history = read_history(state["log_history"])
    if not history:
        raise EmptyRunError(
            f"{path}: {folder / STATE} has no logged losses or evaluations "
            "(the run may have stopped before its first log)"
        )
    return Run(name=name, path=path, config=read_config(path, folder, state), history=history)
