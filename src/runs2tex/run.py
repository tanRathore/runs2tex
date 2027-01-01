from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


class EmptyRunError(ValueError):
    """A run folder whose results file has no data rows (e.g. it crashed early)."""


@dataclass
class Run:
    name: str
    path: Path
    config: dict = field(default_factory=dict)
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def epochs(self) -> int:
        return max((len(values) for values in self.history.values()), default=0)


@dataclass
class Group:
    label: str
    runs: list[Run]

    @property
    def metrics(self) -> list[str]:
        shared = [set(run.history) for run in self.runs]
        return [m for m in self.runs[0].history if all(m in s for s in shared)]
