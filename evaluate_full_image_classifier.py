"""Standalone evaluation for full-image classifiers."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torchvision import datasets

from core.handcrafted_features import FullImageHandcraftedFeatureExtractor, requires_handcrafted_features
from core.full_image_runtime import (
    build_model,
    build_transform,
    resolve_class_names,
    topk_predictions,
)
from utils.config import get_config
from utils.logger import get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate full-image classifier baselines")
    parser.add_argument("--data", "-d", required=True, help="ImageFolder dataset path")
    parser.add_argument("--config", "-c", default="config.yaml", help="Config path")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument(
        "--architecture",
        required=True,
        choices=["medclip_adapter", "convnext_tiny", "convnext_tiny_feature_fusion"],
        help="Classifier architecture"
    )
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    return parser.parse_args()

def load_dataset(data_dir: str, architecture: str, image_size: int):
    dataset = datasets.ImageFolder(data_dir, build_transform(architecture, image_size))
    return dataset

def extract_per_class_metrics(report: dict, classes: list):
    metrics = []
    for cls in classes:
        if cls in report and cls != "accuracy":
            metrics.append({
                "class": cls,
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1_score": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"])
            })
    return metrics


def compute_runtime_stats(results):
    total = len(results)
    pred_counts = Counter(row["pred_label"] for row in results)
    return {
        "overall": {
            "total_samples": total,
            "prediction_counts": dict(pred_counts)
        }
    }


def save_results(output_dir, accuracy, cm, report, classes, results, per_class_metrics, runtime_stats, mode):
    logger = get_logger()
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix (Accuracy: {accuracy:.4f})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    with open(os.path.join(output_dir, "confusion_matrix.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": classes, "matrix": cm.tolist(), "accuracy": float(accuracy)}, f, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "per_class_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(per_class_metrics, f, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "per_class_metrics.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1_score", "support"])
        writer.writeheader()
        writer.writerows(per_class_metrics)

    with open(os.path.join(output_dir, "detailed_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "runtime_stats.json"), "w", encoding="utf-8") as f:
        json.dump(runtime_stats, f, indent=2, ensure_ascii=False)

    summary = {
        "mode": mode,
        "total_samples": len(results),
        "accuracy": float(accuracy),
        "error_count": len([r for r in results if not r["correct"]]),
        "classes": classes,
        "per_class_metrics": {
            metric["class"]: {
                "precision": metric["precision"],
                "recall": metric["recall"],
                "f1_score": metric["f1_score"],
                "support": metric["support"]
            } for metric in per_class_metrics
        },
        "runtime_stats": runtime_stats
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved classifier evaluation to: {output_dir}")


def main():
    args = parse_args()
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get("log_dir", "logs"),
        level=config.get("logging.level", "INFO")
    )

    dataset = load_dataset(args.data, args.architecture, int(config.get("model.image_size", 224)))
    class_names, display_names = resolve_class_names(config)
    handcrafted_extractor = None
    if requires_handcrafted_features(args.architecture):
        handcrafted_extractor = FullImageHandcraftedFeatureExtractor(args.config)
    logger.info(f"Loaded {len(dataset)} validation images from {args.data}")
    logger.info(f"Classes: {class_names}")

    device_name = config.get("model.device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() and device_name == "cuda" else "cpu")
    model = build_model(args.architecture, len(class_names), config).to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    y_true = []
    y_pred = []
    results = []

    for image_tensor, label_idx in dataset:
        image_path, _ = dataset.samples[len(results)]
        true_label = os.path.basename(os.path.dirname(image_path))
        input_tensor = image_tensor.unsqueeze(0).to(device)
        handcrafted_vector = None
        handcrafted_tensor = None
        if handcrafted_extractor is not None:
            handcrafted_vector = handcrafted_extractor.extract_from_path(image_path)
            handcrafted_tensor = torch.from_numpy(handcrafted_vector).unsqueeze(0).to(device)

        with torch.no_grad():
            if handcrafted_tensor is not None:
                _, logits = model(input_tensor, handcrafted_tensor)
            else:
                _, logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_label = class_names[pred_idx]
        top3 = topk_predictions(probs, class_names, display_names, k=3)

        y_true.append(true_label)
        y_pred.append(pred_label)
        row = {
            "image": os.path.basename(image_path),
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": pred_label == true_label,
            "classifier_top1": pred_label,
            "classifier_confidence": float(probs[pred_idx]),
            "classifier_top3": top3,
            "runtime": {
                "pipeline_mode": f"full_image_{args.architecture}"
            }
        }
        if handcrafted_vector is not None:
            row["handcrafted_features"] = handcrafted_extractor.feature_dict(handcrafted_vector)
            row["handcrafted_feature_names"] = handcrafted_extractor.feature_names
        results.append(row)

    classes = sorted(list(set(y_true + y_pred)))
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(
        y_true,
        y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )
    per_class_metrics = extract_per_class_metrics(report, classes)
    runtime_stats = compute_runtime_stats(results)
    save_results(
        args.output,
        accuracy,
        cm,
        report,
        classes,
        results,
        per_class_metrics,
        runtime_stats,
        mode=f"full_image_{args.architecture}"
    )


if __name__ == "__main__":
    main()
