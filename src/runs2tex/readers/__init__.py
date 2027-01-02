from __future__ import annotations

from pathlib import Path

from ..run import Run
from . import huggingface, timm, ultralytics

READERS = [ultralytics, timm, huggingface]


def load(path: str | Path, name: str | None = None) -> Run:
    path = Path(path)
    for reader in READERS:
        if reader.matches(path):
            return reader.read(path, name or path.name)
    raise ValueError(f"{path} is not a run folder that any reader understands")
