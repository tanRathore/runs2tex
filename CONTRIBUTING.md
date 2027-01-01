# Contributing

Thanks for helping. This is a small project and pull requests get a quick answer.

If this is your first pull request anywhere, start with [docs/first-pr.md](docs/first-pr.md).

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/runs2tex.git
cd runs2tex
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Before you open a pull request

```bash
ruff format .
ruff check .
pytest -q
```

All three have to pass. CI runs the same commands.

## What makes a pull request easy to merge

- It does one thing and links the issue it closes.
- It comes with a test. The `make_run` fixture in `tests/conftest.py` builds a small run folder for you.
- It keeps the dependencies as they are, unless the issue says otherwise.
- If the output of the report changes, paste a before and after in the description.

Comment on an issue before you start so two people do not build the same thing.

## Adding a reader

A reader teaches runs2tex one more kind of run folder. It is a module in `src/runs2tex/readers/` with two functions:

```python
def matches(path: Path) -> bool: ...
def read(path: Path, name: str) -> Run: ...
```

`matches` says whether the folder belongs to this reader. `read` returns a `Run` with a `config` dict and a `history` dict that maps a metric name to one value per epoch. Add the module to `READERS` in `src/runs2tex/readers/__init__.py`, and add a test that builds a tiny folder in that format and loads it.

Metric names follow `head/metric`, for example `box/mAP50` or `mask/recall`. Losses keep their `train/` or `val/` prefix.
