"""Shared runtime helpers for the primary full-image classifiers."""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from core.handcrafted_features import (
    FullImageHandcraftedFeatureExtractor,
    requires_handcrafted_features,
)
from core.models import (
    ConvNeXtTinyClassifier,
    ConvNeXtTinyFeatureFusionClassifier,
    MedCLIPAdapter,
)
from utils.config import get_config


DEFAULT_CLASS_NAMES = [
    "granuloma",
    "hemangioma",
    "hyperplasia",
    "laryngitis",
    "leuko",
    "nodule",
    "normal",
    "polyp",
]


def resolve_class_names(config) -> Tuple[List[str], Dict[str, str]]:
    class_map = config.get("class_names", {})
    if isinstance(class_map, dict) and class_map:
        return list(class_map.keys()), class_map

    fallback_map = {name: name for name in DEFAULT_CLASS_NAMES}
    return DEFAULT_CLASS_NAMES[:], fallback_map


def resolve_primary_architecture(config, architecture: Optional[str] = None) -> str:
    return architecture or config.get("runtime.primary_architecture", "convnext_tiny")


def resolve_checkpoint(config, architecture: str, checkpoint: Optional[str] = None) -> str:
    if checkpoint:
        return checkpoint

    if architecture == "convnext_tiny_feature_fusion":
        return (
            config.get("paths.full_image_convnext_feature_fusion")
            or "best_convnext_tiny_feature_fusion.pth"
        )

    if architecture == "convnext_tiny":
        return (
            config.get("paths.primary_classifier")
            or config.get("paths.full_image_convnext")
            or "best_convnext_tiny_full_image.pth"
        )

    return (
        config.get("paths.full_image_medclip")
        or config.get("paths.model_c")
        or "best_medclip_adapter.pth"
    )


def select_device(config) -> torch.device:
    device_name = config.get("model.device", "cuda")
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_transform(architecture: str, image_size: int = 224):
    if architecture in {"convnext_tiny", "convnext_tiny_feature_fusion"}:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    else:
        mean = (0.481, 0.457, 0.408)
        std = (0.268, 0.261, 0.275)

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_model(architecture: str, num_classes: int, config):
    dropout = config.get("training.classifier.dropout", 0.3)

    if architecture == "convnext_tiny_feature_fusion":
        handcrafted_dim = FullImageHandcraftedFeatureExtractor(config.config_path).feature_dim
        return ConvNeXtTinyFeatureFusionClassifier(
            num_classes,
            handcrafted_dim=handcrafted_dim,
            dropout=dropout,
            pretrained=False,
            handcrafted_hidden_dim=int(config.get("feature_fusion.handcrafted_hidden_dim", 64)),
            fusion_hidden_dim=int(config.get("feature_fusion.fusion_hidden_dim", 256)),
        )

    if architecture == "convnext_tiny":
        return ConvNeXtTinyClassifier(num_classes, dropout=dropout, pretrained=False)

    return MedCLIPAdapter(
        num_classes,
        model_name=config.get("model.clip_model_name"),
        dropout=dropout,
        clip_local_path=config.get("model.clip_local_path"),
        clip_prefer_local=config.get("model.clip_prefer_local", False),
        clip_local_files_only=config.get("model.clip_local_files_only", False),
        clip_use_safetensors=config.get("model.clip_use_safetensors", True),
        clip_cache_dir=config.get("model.clip_cache_dir"),
    )


def topk_predictions(probs: np.ndarray, class_names: List[str], display_names: Dict[str, str], k: int = 3):
    top_idx = np.argsort(probs)[::-1][:k]
    return [
        {
            "class": class_names[int(idx)],
            "display_name": display_names.get(class_names[int(idx)], class_names[int(idx)]),
            "confidence": float(probs[int(idx)]),
        }
        for idx in top_idx
    ]


class FullImageInferenceRuntime:
    """Primary runtime for full-image classifier inference."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        architecture: Optional[str] = None,
        checkpoint: Optional[str] = None,
    ):
        self.config_path = config_path
        self.config = get_config(config_path)
        self.architecture = resolve_primary_architecture(self.config, architecture)
        self.class_names, self.display_names = resolve_class_names(self.config)
        self.checkpoint = resolve_checkpoint(self.config, self.architecture, checkpoint)
        self.device = select_device(self.config)
        self.transform = build_transform(
            self.architecture,
            int(self.config.get("model.image_size", 224)),
        )
        self.handcrafted_extractor = None
        if requires_handcrafted_features(self.architecture):
            self.handcrafted_extractor = FullImageHandcraftedFeatureExtractor(config_path)

        if not os.path.exists(self.checkpoint):
            raise FileNotFoundError(f"Classifier checkpoint not found: {self.checkpoint}")

        self.model = build_model(self.architecture, len(self.class_names), self.config).to(self.device)
        state_dict = torch.load(self.checkpoint, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    def predict_image(self, image_path: str):
        image_path = os.path.abspath(image_path)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        handcrafted_vector = None
        handcrafted_tensor = None
        if self.handcrafted_extractor is not None:
            handcrafted_vector = self.handcrafted_extractor.extract_from_path(image_path)
            handcrafted_tensor = torch.from_numpy(handcrafted_vector).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if handcrafted_tensor is not None:
                _, logits = self.model(input_tensor, handcrafted_tensor)
            else:
                _, logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        top3 = topk_predictions(probs, self.class_names, self.display_names, k=3)
        top1 = top3[0]
        result = {
            "image_path": image_path,
            "diagnosis": top1["class"],
            "diagnosis_display_name": top1["display_name"],
            "confidence": top1["confidence"],
            "top3": top3,
            "architecture": self.architecture,
            "checkpoint": os.path.abspath(self.checkpoint),
            "device": str(self.device),
            "pipeline_mode": f"full_image_{self.architecture}",
        }
        if handcrafted_vector is not None:
            result["handcrafted_features"] = self.handcrafted_extractor.feature_dict(handcrafted_vector)
            result["handcrafted_feature_names"] = self.handcrafted_extractor.feature_names
        return result

    def predict_batch(self, folder_path: str):
        folder = Path(folder_path)
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = sorted(
            [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in image_exts],
            key=lambda path: path.name,
        )
        return [self.predict_image(str(image_path)) for image_path in images]

    def save_result(self, result: dict, output_dir: str) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        image_path = result["image_path"]
        stem = Path(image_path).stem

        image = Image.open(image_path).convert("RGB")
        figure = plt.figure(figsize=(10, 5))
        axes = figure.subplots(1, 2)
        axes[0].imshow(image)
        axes[0].set_title("Input")
        axes[0].axis("off")

        top3_lines = "\n".join(
            f"{idx + 1}. {row['class']} ({row['confidence']:.3f})"
            for idx, row in enumerate(result["top3"])
        )
        summary = (
            f"Prediction: {result['diagnosis']}\n"
            f"Confidence: {result['confidence']:.3f}\n"
            f"Architecture: {result['architecture']}\n"
            f"Checkpoint: {os.path.basename(result['checkpoint'])}\n\n"
            f"Top-3:\n{top3_lines}"
        )
        axes[1].text(0.0, 1.0, summary, va="top", ha="left", fontsize=11, family="monospace")
        axes[1].axis("off")
        figure.tight_layout()

        image_output = os.path.join(output_dir, f"{stem}_full_image_prediction.png")
        json_output = os.path.join(output_dir, f"{stem}_full_image_prediction.json")
        figure.savefig(image_output, dpi=150)
        plt.close(figure)

        with open(json_output, "w", encoding="utf-8") as file_obj:
            json.dump(result, file_obj, indent=2, ensure_ascii=False)

        return {
            "image_output": image_output,
            "json_output": json_output,
        }
