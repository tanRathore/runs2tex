# runs2tex

Point it at a few training run folders and get the comparison you would otherwise build by hand: a booktabs table of each run's best epoch, the settings that differ between runs, and one figure per metric with every run on the same axes. Seeds or folds of the same experiment are averaged and shown as mean and standard deviation.

It writes `report.tex`, `report.md`, `summary.csv` and a `figures/` folder. The section headings for objective, setup, results, discussion and conclusion are already there, so the writing is the only part left.

## Install

```bash
pip install git+https://github.com/tanRathore/runs2tex
```

## Use

Compare individual runs:

```bash
runs2tex report runs/detect/yolo_s runs/detect/yolo_m --out report
```

Average seeds or folds by giving a group a label and a glob:

```bash
runs2tex report \
  "baseline=runs/baseline_seed*" \
  "low_lr=runs/low_lr_seed*" \
  "frozen_backbone=runs/frozen_backbone_seed*" \
  --title "Learning rate and backbone freezing on African Wildlife" \
  --out report
```

Options:

| Option | What it does |
| --- | --- |
| `--out DIR` | Output folder. Default `report`. |
| `--title TEXT` | Title of the report. |
| `--select METRIC` | Metric that picks each run's best epoch. Default `box/mAP50-95` when the runs have it. |

## What you get

The command above, on three seeds per setting. These are small CPU runs made to have something to show: 10 epochs each on a tenth of the [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife/) training set, with the detection head trained from scratch, so the scores are low and the seeds disagree a lot. The logs are in `examples/runs`, so you can rebuild the report without training anything:

```bash
runs2tex report "baseline=examples/runs/baseline_seed*" "low_lr=examples/runs/low_lr_seed*" "frozen_backbone=examples/runs/frozen_backbone_seed*" --out report
```

| Setting | baseline | low_lr | frozen_backbone |
| --- | --- | --- | --- |
| `freeze` | None | None | 10 |
| `lr0` | 0.002 | 0.0004 | 0.002 |

| Run | n | box/precision | box/recall | box/F1 | box/mAP50 | box/mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 3 | **0.819** ± 0.004 | 0.135 ± 0.011 | 0.231 ± 0.015 | 0.097 ± 0.025 | 0.056 ± 0.015 |
| low_lr | 3 | 0.722 ± 0.131 | 0.119 ± 0.045 | 0.200 ± 0.068 | 0.116 ± 0.020 | 0.070 ± 0.014 |
| frozen_backbone | 3 | 0.624 ± 0.261 | **0.256** ± 0.184 | **0.295** ± 0.093 | **0.140** ± 0.069 | **0.073** ± 0.027 |

![box/precision per epoch](examples/report/figures/box_precision.png)

The same content goes into `report.tex` with booktabs tables and PDF figures. See [examples/report/report.pdf](examples/report/report.pdf).

## Which run folders work

Supported run folders:

- Ultralytics YOLO runs (`results.csv` and `args.yaml`), for detection, segmentation, pose and classification.
- timm training runs (`summary.csv` and optionally `args.yaml`), with training/evaluation loss and top-1/top-5 evaluation accuracy when those columns are present.
- Hugging Face `Trainer` output folders (`trainer_state.json` in the folder or in its `checkpoint-*` folders).

A timm run folder can be passed to the same command as an Ultralytics run:

```bash
runs2tex report runs/timm/resnet50 --out report
```

timm's `summary.csv` commonly contains `epoch`, `train_loss`, `eval_loss`, `eval_top1`, `eval_top5` and `lr`. runs2tex exports the tracked columns as `train/loss`, `val/loss`, `accuracy_top1` and `accuracy_top5`; accuracy values are converted from percentages to a 0–1 scale. Training arguments from `args.yaml` are included in the run configuration.

For a Hugging Face run, pass the `output_dir` given to `TrainingArguments`:

```bash
runs2tex report runs/bert_lr2e-5 runs/bert_lr5e-5 --select accuracy --out report
```

runs2tex reads the state that got furthest, normally the latest checkpoint. Each epoch gets the mean of its logged training losses (`train/loss`) and its last evaluation: `eval_loss` becomes `val/loss`, and a score such as `eval_accuracy` becomes `accuracy`. Common settings (learning rate, batch size, optimizer, epochs, seed and similar) come from `training_args.bin`, which is read without importing `torch` or `transformers` and without running any code stored in it. The best epoch is the one with the highest `--select` value, so choose a score where higher is better.

Support for other trainers is added through small reader modules. Lightning, MMDetection and Detectron2 have open issues, and they are good places to start contributing.

## How the numbers are made

- Each run is read at its own best epoch, chosen by the selection metric.
- A group's value is the mean of its runs at their best epochs, with the sample standard deviation.
- F1 is computed per epoch from precision and recall.
- Curves for a group are the per-epoch mean with a band of one standard deviation.
- Metrics that stay between 0 and 1 are drawn on a 0 to 1 axis, so figures from different reports can be compared by eye.

## Contributing

Issues are scoped so that one pull request closes one issue. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and for how to add a reader.

## License

MIT
