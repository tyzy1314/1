# Experiment Notes

## Current Direction

- Primary runtime path: full-image `ConvNeXt-Tiny`
- Primary comparison: full-image `ConvNeXt-Tiny` vs full-image `MedCLIP adapter`
- Feature fusion: documented negative-result branch kept only for reproducibility
- Primary validation views:
  - fixed stratified validation subset
  - full validation set
- ROI-based pipelines are not the main model path

## What ROI Is For Now

- ROI extraction / segmentation: ablation only
- lesion detection: failure analysis / metadata
- RAG + rules: explanation or old-system comparison
- full ROI system: retained for regression checks, not as the main benchmark

## Canonical Experiment Driver

```powershell
python run_experiments.py --config config.yaml --run-ablation
```

This driver:

1. Rebuilds the fixed validation subset unless `--skip-subset` is passed.
2. Evaluates the primary full-image ConvNeXt path on the fixed subset and full validation set.
3. Evaluates the MedCLIP full-image baseline for comparison.
4. Optionally runs ROI/YOLO legacy ablations from `legacy/roi_yolo_pipeline/`.

## Direct Commands

Build a deterministic fixed validation subset:

```powershell
python make_fixed_eval_subset.py --source dataset_cls_final/val --output tmp_eval_subset_val_fixed_cap10_seed20260322 --cap-per-class 10 --seed 20260322
```

Train the primary full-image model:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml --architecture convnext_tiny --output best_convnext_tiny_full_image.pth
```

Train the MedCLIP comparison baseline:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml --architecture medclip_adapter --output best_medclip_adapter.pth
```

Evaluate the primary full-image model:

```powershell
python evaluate.py --data dataset_cls_final/val --config config.yaml --architecture convnext_tiny --checkpoint best_convnext_tiny_full_image.pth --output evaluation_results/full_image_convnext_fullval
```

Evaluate the MedCLIP comparison baseline:

```powershell
python evaluate_full_image_classifier.py --data dataset_cls_final/val --config config.yaml --architecture medclip_adapter --checkpoint best_medclip_adapter.pth --output evaluation_results/full_image_medclip_fullval
```

Run ROI/system ablations:

```powershell
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode classifier_only --output evaluation_results/ablation_fullval_classifier_only
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode roi_classifier_only --output evaluation_results/ablation_fullval_roi_classifier_only
python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data dataset_cls_final/val --config config.yaml --mode full --output evaluation_results/ablation_fullval_full
```

## Decision Rule

- Invest first in improvements that raise full-image ConvNeXt validation quality.
- Keep ROI, lesion detection, RAG, and rules as analysis tooling unless they beat the primary full-image classifier on the validation set.
- Any new system component should justify itself against the full-image baseline before it becomes part of the default runtime.

## Fusion Experiment Status

The `convnext_tiny_feature_fusion` branch is retained as a documented negative result. It did not beat the plain `convnext_tiny` baseline across retraining seeds.

- `convnext_tiny`: baseline
- `convnext_tiny_feature_fusion`: ConvNeXt image branch plus handcrafted full-image features

The handcrafted branch currently uses:

- redness
- whiteness
- purple ratio
- bounded roughness
- mean RGB
- grayscale standard deviation
- saturation mean
- non-black coverage

Train the fusion model:

```powershell
python train_classifier.py --data dataset_cls_final --config config.yaml --architecture convnext_tiny_feature_fusion --output best_convnext_tiny_feature_fusion.pth
```

Evaluate the fusion model:

```powershell
python evaluate.py --data dataset_cls_final/val --config config.yaml --architecture convnext_tiny_feature_fusion --checkpoint best_convnext_tiny_feature_fusion.pth --output evaluation_results/full_image_convnext_feature_fusion_fullval
```

Run the standard bundle with comparison report output:

```powershell
python run_experiments.py --config config.yaml --run-feature-fusion
```

This produces:

- `evaluation_results/main_path_comparison.json`
- `evaluation_results/main_path_comparison.md`
