# Your first pull request to runs2tex

About 30 minutes from nothing to an open pull request, if you pick a small issue.

## 1. Get the code running (10 minutes)

Fork the repo on GitHub: open https://github.com/tanRathore/runs2tex and click **Fork**.

Then, with your own username in the first line:

```bash
git clone https://github.com/YOUR_USERNAME/runs2tex.git
cd runs2tex
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

On Windows, activate with `.venv\Scripts\activate` instead.

You should see every test pass. Now build the example report so you know what the tool does:

```bash
runs2tex report "baseline=examples/runs/baseline_seed*" "low_lr=examples/runs/low_lr_seed*" --out /tmp/first_report
```

Open `/tmp/first_report/report.md`. That table and those figures are what your change will affect.

## 2. Pick an issue (2 minutes)

Go to https://github.com/tanRathore/runs2tex/issues and filter by the `good first issue` label.

Leave a comment saying you're taking it. If someone already did, pick another one. There are plenty.

## 3. Find your way around (5 minutes)

| Where | What is there |
| --- | --- |
| `src/runs2tex/readers/` | One module per kind of run folder. `ultralytics.py` is the model to copy. |
| `src/runs2tex/summary.py` | Best epoch, mean and standard deviation, which settings differ. |
| `src/runs2tex/plots.py` | The figures. |
| `src/runs2tex/render/` | `latex.py` and `markdown.py` turn the numbers into a document. |
| `src/runs2tex/cli.py` | The command line. New options start here. |
| `tests/conftest.py` | `make_run`, a fixture that writes a small fake run folder. |

## 4. Make the change (10 minutes for a small one)

Work on a branch:

```bash
git checkout -b short-name-for-your-change
```

Write the test first. Most tests look like this:

```python
def test_something(make_run, tmp_path):
    make_run("a", [0.5, 0.7], [0.5, 0.5], [0.3, 0.6], [0.1, 0.4], lr0=0.01)
    main(["report", f"{tmp_path}/a", "--out", str(tmp_path / "out")])
    assert "0.400" in (tmp_path / "out" / "report.md").read_text()
```

The four lists are precision, recall, mAP50 and mAP50-95, one value per epoch. Keyword arguments end up in the run's settings.

Run only your test while you work:

```bash
pytest -q -k something
```

It should fail before your change and pass after it.

## 5. Check and push (3 minutes)

```bash
ruff format .
ruff check .
pytest -q
git add -A
git commit -m "Say what the change does in one line"
git push -u origin short-name-for-your-change
```

GitHub prints a link after the push. Open it, and in the description:

- Write `Closes #NUMBER` with the issue number.
- Say what changed in two or three sentences.
- If the report looks different now, paste a before and after.

## What happens next

CI runs the same three commands you just ran. A maintainer reads the diff, usually within a day, and either merges it or asks for a change. A request for changes is normal and not a rejection. Push more commits to the same branch and the pull request updates itself.

## If you get stuck

Comment on the issue with what you tried and the error you got. A half-finished draft pull request is a fine way to ask a question.
