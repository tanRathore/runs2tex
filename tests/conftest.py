import csv

import pytest
import yaml


@pytest.fixture
def make_run(tmp_path):
    def build(name, precision, recall, map50, map5095, **config):
        folder = tmp_path / name
        folder.mkdir()
        with open(folder / "results.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train/box_loss",
                    "   metrics/precision(B)",
                    "metrics/recall(B)",
                    "metrics/mAP50(B)",
                    "metrics/mAP50-95(B)",
                    "lr/pg0",
                ]
            )
            for epoch, row in enumerate(zip(precision, recall, map50, map5095, strict=True), 1):
                writer.writerow([epoch, 1.0 / epoch, *row, 0.01])
        (folder / "args.yaml").write_text(yaml.safe_dump({"model": "yolo26n.pt", **config}))
        return folder

    return build
