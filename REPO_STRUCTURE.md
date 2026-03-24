# Repository Structure

## Top-Level Overview

| Path | Purpose | Status |
| --- | --- | --- |
| `core/` | Shared model definitions and runtime helpers | Main path |
| `utils/` | Config, logging, and image helper utilities | Main path |
| `legacy/roi_yolo_pipeline/` | Old ROI / YOLO / RAG system | Legacy |
| `evaluation_results/` | Retained comparison-report artifacts only | Experimental evidence |
| `archive/` | Local-only archived outputs, logs, and old binaries | Local-only, gitignored |
| `train_classifier.py` | Canonical model training entrypoint | Main path |
| `inference.py` | Canonical full-image inference entrypoint | Main path |
| `evaluate.py` | Canonical full-image evaluation entrypoint | Main path |
| `run_experiments.py` | Canonical experiment driver | Experimental |
| `evaluate_full_image_classifier.py` | Full-image comparison evaluator | Experimental |
| `make_fixed_eval_subset.py` | Deterministic validation subset builder | Experimental |
| `README.md` | Main project entry documentation | Main path |
| `EXPERIMENTS.md` | Experiment policy and experiment commands | Experimental |

## Important Files

| File | What It Does |
| --- | --- |
| `train_classifier.py` | Trains the current full-image classifiers, including the active ConvNeXt path and comparison architectures. |
| `inference.py` | Runs the current full-image inference workflow. |
| `evaluate.py` | Evaluates the current full-image runtime on an ImageFolder dataset. |
| `evaluate_full_image_classifier.py` | Runs explicit comparison evaluations for full-image classifiers such as MedCLIP. |
| `run_experiments.py` | Rebuilds a fixed validation subset, runs main-path evaluations, and can optionally invoke legacy ROI ablations. |
| `core/models.py` | Defines the supported classifier architectures. |
| `core/full_image_runtime.py` | Loads checkpoints and runs full-image inference / scoring. |
| `core/handcrafted_features.py` | Extracts handcrafted full-image features for the retained fusion experiment. |
| `core/feature_expert.py` | Feature extraction helper used by the experimental fusion branch and some legacy analysis code. |
| `config.yaml` | Central runtime and experiment configuration. |

## Path Classification

### Main Path

- `train_classifier.py`
- `inference.py`
- `evaluate.py`
- `core/__init__.py`
- `core/models.py`
- `core/full_image_runtime.py`
- `utils/`
- `config.yaml`
- `README.md`
- `requirements.txt`

### Experimental Path

- `run_experiments.py`
- `evaluate_full_image_classifier.py`
- `make_fixed_eval_subset.py`
- `EXPERIMENTS.md`
- `core/handcrafted_features.py`
- `core/feature_expert.py`
- `balance_dataset.py`
- `check_dataset.py`
- `evaluation_results/main_path_comparison.json`
- `evaluation_results/main_path_comparison.md`

### Legacy Path

- `legacy/roi_yolo_pipeline/`
- Legacy ROI / YOLO / RAG scripts and configs inside that directory

## Local-Only Artifacts

The following are intentionally local-only and are not intended for regular Git tracking:

- datasets such as `dataset_cls_final/`, `dataset/`, `dataset_A/`, `dataset_B/`
- local image corpora such as `vocal_cord_images/`
- checkpoints such as `*.pth`
- archived outputs under `archive/`
- run outputs under `output/`, `runs/`, and most of `evaluation_results/`
- temporary subsets such as `tmp_eval_subset_*` and `tmp_rag_subset_*`

These paths are excluded by `.gitignore` so the tracked repository stays small and reviewable.
