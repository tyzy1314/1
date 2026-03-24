# Project Status

## Current State

| Area | Status | Notes |
| --- | --- | --- |
| Main path | Full-image `convnext_tiny` | This is the active training, inference, and evaluation workflow. |
| Experimental path | `convnext_tiny_feature_fusion` | Retained only as a documented negative-result experiment. |
| Legacy path | `legacy/roi_yolo_pipeline/` | Preserved for historical reference and optional ablation only. |

## Is YOLO Still Used?

Direct answer: not in the active main path.

- Active main path: no YOLO dependency
- Legacy / ablation path: yes, inside `legacy/roi_yolo_pipeline/`
- Default workflow: does not require YOLO weights or YOLO inference

The only current code path that can still invoke the old YOLO/ROI stack is the optional ablation flow in `run_experiments.py` when `--run-ablation` is used.

## Recommended Development Direction

- Keep the plain full-image `convnext_tiny` baseline as the primary runtime path.
- Treat `convnext_tiny_feature_fusion` as experiment history, not as the default model.
- Keep `legacy/roi_yolo_pipeline/` available for comparison, regression checks, and historical context only.
- Invest new model work in improvements that beat the full-image ConvNeXt baseline on the validation set.

## Why Feature Fusion Is Not Promoted

The handcrafted-feature fusion branch was implemented and evaluated, but it did not remain better than the plain ConvNeXt baseline across retraining seeds. It is therefore kept as documented evidence, not as the promoted runtime path.

## Legacy YOLO / ROI Note

The legacy YOLO/ROI code is intentionally preserved for history and ablation. It should not be confused with the active workflow used for current training, inference, or evaluation.
