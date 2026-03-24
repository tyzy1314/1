# Ablation / Legacy Scripts

These scripts are retained for ROI/system ablations, failure analysis, and historical reproduction.

Main retained entrypoints:

- `evaluate_roi_system.py`: old ROI/system evaluator with `--mode full|classifier_only|roi_classifier_only|simple_classifier`
- `inference_refactored.py`: ROI/system inference path
- `inference_roi_system.py`: older monolithic ROI/system inference script
- `build_rag_db_refactored.py`: RAG database builder for the ROI/system branch

The primary runtime is now in the repository root:

- `train_classifier.py`
- `inference.py`
- `evaluate.py`
- `run_experiments.py`
