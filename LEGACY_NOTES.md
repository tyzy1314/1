# Legacy Notes

## Why The Old ROI / YOLO Path Was Moved To `legacy/`

The repository originally contained an ROI-centered pipeline built around segmentation, detection, handcrafted logic, and RAG-style arbitration. That path was moved under `legacy/roi_yolo_pipeline/` because it is no longer the active workflow and it underperformed the current full-image ConvNeXt path in the repository’s ablation work.

## When The Legacy Code May Still Be Useful

- reproducing older experiments or historical comparisons
- running optional ablation checks
- reading previous design decisions and failure-analysis logic
- comparing newer full-image results against the former ROI-based approach

## What Should Not Be Confused With The Active Workflow

The following are legacy-only and should not be treated as the default project path:

- ROI-first diagnosis logic
- YOLO segmentation / detection weights
- the old RAG arbitration pipeline
- legacy ROI inference entrypoints

The active workflow is the plain full-image `convnext_tiny` path exposed through `train_classifier.py`, `inference.py`, and `evaluate.py`.

## `run_experiments.py` And Legacy Code

`run_experiments.py` can still invoke the preserved legacy evaluator when `--run-ablation` is passed. This is intentional. It allows the current main path to be compared against the historical ROI/YOLO system without making the legacy code part of the default runtime.

## Warning

`legacy/roi_yolo_pipeline/` is preserved for reference and optional ablation only. It is not the active default pipeline, and new collaborators should not start there unless they are specifically working on historical comparison or legacy reproduction.
