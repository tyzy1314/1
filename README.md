# Hyper-Vocal

Hyper-Vocal is a vocal-cord lesion classification project. The runtime is now aligned around full-image classification, with `ConvNeXt-Tiny` as the primary model path.

## Project Status

- Active main path: plain full-image `ConvNeXt-Tiny`
- Experimental path: `convnext_tiny_feature_fusion` is retained only as a documented negative-result experiment
- Legacy path: ROI / YOLO code is preserved under `legacy/roi_yolo_pipeline/` for history and optional ablation only

## Current Direction

- Primary runtime: full-image `ConvNeXt-Tiny`
- Primary inference entrypoint: `inference.py`
- Primary evaluation entrypoint: `evaluate.py`
- Feature fusion: documented negative-result experiment only
- ROI / segmentation / detection / RAG pipeline: ablation and failure analysis only

## Canonical Entrypoints

- Training: `train_classifier.py`
- Full-image inference: `inference.py`
- Evaluation: `evaluate.py`
- Experiments: `run_experiments.py`

## Documentation

- [PROJECT_STATUS.md](PROJECT_STATUS.md)
- [REPO_STRUCTURE.md](REPO_STRUCTURE.md)
- [LEGACY_NOTES.md](LEGACY_NOTES.md)
- [GIT_PUSH_GUIDE.md](GIT_PUSH_GUIDE.md)

## Setup

PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Before running anything, verify machine-specific paths in `config.yaml`, especially dataset paths and model checkpoints.

## Primary Full-Image Pipeline

Default training now targets the primary `ConvNeXt-Tiny` checkpoint:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml
```

Explicit MedCLIP baseline training:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml --architecture medclip_adapter --output best_medclip_adapter.pth
```

Default full-image inference:

```powershell
python inference.py --image path\to\image.jpg --config config.yaml
```

By default this uses:

- `config.runtime.primary_architecture = convnext_tiny`
- `config.paths.primary_classifier = best_convnext_tiny_full_image.pth`

Default evaluation:

```powershell
python evaluate.py --data dataset_cls_final/val --config config.yaml
```

## Standard Experiments

Build a fixed validation subset:

```powershell
python make_fixed_eval_subset.py --source dataset_cls_final/val --output tmp_eval_subset_val_fixed_cap10_seed20260322 --cap-per-class 10 --seed 20260322
```

Run the standard experiment bundle:

```powershell
python run_experiments.py --config config.yaml --run-ablation
```

Direct model comparison commands:

```powershell
python evaluate.py --data dataset_cls_final/val --config config.yaml --architecture convnext_tiny --checkpoint best_convnext_tiny_full_image.pth --output evaluation_results/full_image_convnext_fullval
python evaluate_full_image_classifier.py --data dataset_cls_final/val --config config.yaml --architecture medclip_adapter --checkpoint best_medclip_adapter.pth --output evaluation_results/full_image_medclip_fullval
```

## Ablation / Legacy Area

The old ROI/YOLO system scripts were moved to `legacy/roi_yolo_pipeline/`.

Common ablation commands:

```powershell
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode classifier_only --output evaluation_results/ablation_fullval_classifier_only
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode roi_classifier_only --output evaluation_results/ablation_fullval_roi_classifier_only
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode full --output evaluation_results/ablation_fullval_full
python legacy/roi_yolo_pipeline/inference_refactored.py --image path\to\image.jpg --config config.yaml
python legacy/roi_yolo_pipeline/build_rag_db_refactored.py --data dataset_cls_final/train --config config.yaml
```

## Repository Layout

- `core/`: shared models and runtime helpers
- `train_classifier.py`: canonical training entrypoint
- `inference.py`: canonical full-image inference entrypoint
- `evaluate.py`: canonical full-image evaluation entrypoint
- `run_experiments.py`: canonical experiment driver
- `legacy/roi_yolo_pipeline/`: confirmed-inferior ROI/YOLO pipeline retained only for ablation and historical reference
- `archive/`: local-only archived outputs, weights, and logs; ignored by Git

## Notes

- `best_convnext_tiny_full_image.pth` is the primary runtime checkpoint.
- `best_medclip_adapter.pth` is retained as a full-image comparison baseline.
- `best_convnext_tiny_feature_fusion.pth` is retained only as a documented negative-result experiment.
- ROI outputs are still useful for error analysis, but they are no longer the default model path.

See [EXPERIMENTS.md](/C:/Users/太阳/Desktop/python/7/EXPERIMENTS.md) for the current experiment plan.

## Full-Image Feature Fusion (Documented Negative Result)

The baseline `ConvNeXt-Tiny` path remains unchanged. The fusion branch is retained only for reproducibility and comparison reporting:

- `convnext_tiny_feature_fusion`

This model concatenates ConvNeXt image features with a small handcrafted full-image feature vector derived from:

- redness
- whiteness
- purple ratio
- bounded roughness
- mean RGB
- grayscale contrast
- saturation mean
- non-black coverage

Train the fusion experiment:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml --architecture convnext_tiny_feature_fusion --output best_convnext_tiny_feature_fusion.pth
```

Evaluate the fusion experiment:

```powershell
python evaluate.py --data dataset_cls_final/val --config config.yaml --architecture convnext_tiny_feature_fusion --checkpoint best_convnext_tiny_feature_fusion.pth --output evaluation_results/full_image_convnext_feature_fusion_fullval
```

Run the comparison bundle and write a summary report:

```powershell
python run_experiments.py --config config.yaml --run-feature-fusion
```

This writes comparison artifacts under `evaluation_results/`, including `main_path_comparison.json` and `main_path_comparison.md`. The fusion branch is currently a documented negative result and is not part of the default runtime.
