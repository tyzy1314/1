"""Primary evaluation entrypoint for full-image classifiers."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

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
    resolve_checkpoint,
    resolve_class_names,
    resolve_primary_architecture,
    select_device,
    topk_predictions,
)
from utils.config import get_config
from utils.logger import get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the primary full-image classifiers")
    parser.add_argument("--data", "-d", required=True, help="ImageFolder dataset path")
    parser.add_argument("--config", "-c", default="config.yaml", help="Config path")
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    parser.add_argument(
        "--architecture",
        default=None,
        choices=["convnext_tiny", "convnext_tiny_feature_fusion", "medclip_adapter"],
        help="Classifier architecture. Defaults to config.runtime.primary_architecture.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override classifier checkpoint. Defaults to config primary path.",
    )
    return parser.parse_args()


def extract_per_class_metrics(report: dict, classes: list):
    rows = []
    for cls in classes:
        if cls in report and cls != "accuracy":
            rows.append({
                "class": cls,
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1_score": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"]),
            })
    return rows


def save_results(output_dir, accuracy, cm, report, classes, results, per_class_metrics, runtime_stats, mode):
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix (Accuracy: {accuracy:.4f})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    with open(os.path.join(output_dir, "confusion_matrix.json"), "w", encoding="utf-8") as file_obj:
        json.dump({"labels": classes, "matrix": cm.tolist(), "accuracy": float(accuracy)}, file_obj, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "classification_report.json"), "w", encoding="utf-8") as file_obj:
        json.dump(report, file_obj, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "per_class_metrics.json"), "w", encoding="utf-8") as file_obj:
        json.dump(per_class_metrics, file_obj, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "per_class_metrics.csv"), "w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=["class", "precision", "recall", "f1_score", "support"])
        writer.writeheader()
        writer.writerows(per_class_metrics)

    with open(os.path.join(output_dir, "detailed_results.json"), "w", encoding="utf-8") as file_obj:
        json.dump(results, file_obj, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "runtime_stats.json"), "w", encoding="utf-8") as file_obj:
        json.dump(runtime_stats, file_obj, indent=2, ensure_ascii=False)

    summary = {
        "mode": mode,
        "total_samples": len(results),
        "accuracy": float(accuracy),
        "error_count": len([row for row in results if not row["correct"]]),
        "classes": classes,
        "per_class_metrics": {
            row["class"]: {
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1_score"],
                "support": row["support"],
            }
            for row in per_class_metrics
        },
        "runtime_stats": runtime_stats,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get("log_dir", "logs"),
        level=config.get("logging.level", "INFO"),
    )

    architecture = resolve_primary_architecture(config, args.architecture)
    checkpoint = resolve_checkpoint(config, architecture, args.checkpoint)
    class_names, display_names = resolve_class_names(config)
    device = select_device(config)
    output_dir = args.output or os.path.join("evaluation_results", f"full_image_{architecture}")
    handcrafted_extractor = None
    if requires_handcrafted_features(architecture):
        handcrafted_extractor = FullImageHandcraftedFeatureExtractor(args.config)

    dataset = datasets.ImageFolder(
        args.data,
        build_transform(architecture, int(config.get("model.image_size", 224))),
    )

    model = build_model(architecture, len(class_names), config).to(device)
    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    logger.info(f"Loaded {len(dataset)} images from {args.data}")
    logger.info(f"Architecture: {architecture}")
    logger.info(f"Checkpoint: {checkpoint}")

    y_true = []
    y_pred = []
    results = []

    for index, (image_tensor, _) in enumerate(dataset):
        image_path, _ = dataset.samples[index]
        true_label = Path(image_path).parent.name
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
            "image_path": os.path.abspath(image_path),
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": pred_label == true_label,
            "classifier_top1": pred_label,
            "classifier_confidence": float(probs[pred_idx]),
            "classifier_top3": top3,
            "runtime": {
                "pipeline_mode": f"full_image_{architecture}",
                "architecture": architecture,
                "checkpoint": os.path.abspath(checkpoint),
                "device": str(device),
            },
        }
        if handcrafted_vector is not None:
            row["handcrafted_features"] = handcrafted_extractor.feature_dict(handcrafted_vector)
            row["handcrafted_feature_names"] = handcrafted_extractor.feature_names
        results.append(row)

    labels = sorted(list(set(y_true + y_pred)))
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class_metrics = extract_per_class_metrics(report, labels)
    runtime_stats = {
        "overall": {
            "total_samples": len(results),
            "prediction_counts": dict(Counter(row["pred_label"] for row in results)),
        }
    }

    save_results(
        output_dir,
        accuracy,
        cm,
        report,
        labels,
        results,
        per_class_metrics,
        runtime_stats,
        mode=f"full_image_{architecture}",
    )
    logger.info(f"Saved evaluation to: {output_dir}")


if __name__ == "__main__":
    main()
