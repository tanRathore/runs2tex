# Learning rate and backbone freezing on African Wildlife

## Objective

## Experimental Setup

Settings shared by every run: `model=yolo26n.pt`, `data=african-wildlife.yaml`, `epochs=10`, `imgsz=224`, `batch=16`, `optimizer=AdamW`.

| Setting | baseline | low_lr | frozen_backbone |
| --- | --- | --- | --- |
| `freeze` | None | None | 10 |
| `lr0` | 0.002 | 0.0004 | 0.002 |

## Results

Metrics at each run's best epoch, selected by `box/mAP50-95`. Values are mean ± standard deviation over the runs in a group.

| Run | n | box/precision | box/recall | box/F1 | box/mAP50 | box/mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 3 | **0.819** ± 0.004 | 0.135 ± 0.011 | 0.231 ± 0.015 | 0.097 ± 0.025 | 0.056 ± 0.015 |
| low_lr | 3 | 0.722 ± 0.131 | 0.119 ± 0.045 | 0.200 ± 0.068 | 0.116 ± 0.020 | 0.070 ± 0.014 |
| frozen_backbone | 3 | 0.624 ± 0.261 | **0.256** ± 0.184 | **0.295** ± 0.093 | **0.140** ± 0.069 | **0.073** ± 0.027 |

![box/precision](figures/box_precision.png)

![box/recall](figures/box_recall.png)

![box/F1](figures/box_F1.png)

![box/mAP50](figures/box_mAP50.png)

![box/mAP50-95](figures/box_mAP50-95.png)

## Discussion

## Conclusion
