"""Handcrafted full-image features for main-path fusion experiments."""
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

from core.feature_expert import MedicalFeatureExpert
from utils.image_utils import cv2_imread


FUSION_FEATURE_NAMES = [
    "redness",
    "whiteness",
    "purple",
    "roughness_bounded",
    "mean_red",
    "mean_green",
    "mean_blue",
    "gray_std",
    "saturation_mean",
    "mask_coverage",
]

FUSION_ARCHITECTURES = {"convnext_tiny_feature_fusion"}


def requires_handcrafted_features(architecture: str) -> bool:
    return architecture in FUSION_ARCHITECTURES


class FullImageHandcraftedFeatureExtractor:
    """Extract a small, bounded feature vector from the full input image."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.expert = MedicalFeatureExpert(config_path)
        self.feature_names = FUSION_FEATURE_NAMES[:]
        self.roughness_scale = float(
            self.expert.feat_config.get("texture", {}).get("roughness_scale", 100.0)
        )

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names)

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = cv2_imread(image_path)
        if image is None:
            raise ValueError(f"Unable to read image for handcrafted features: {image_path}")
        return self.extract_from_array(image)

    def extract_from_array(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None or image_bgr.size == 0:
            return np.zeros(self.feature_dim, dtype=np.float32)

        mask = self.expert.get_roi_mask(image_bgr) > 0
        if not np.any(mask):
            mask = np.ones(image_bgr.shape[:2], dtype=bool)

        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        features = self.expert.extract_all_features(image_bgr)

        valid_rgb = rgb[mask]
        valid_hsv = hsv[mask]
        valid_gray = gray[mask]

        coverage = float(mask.mean())
        roughness = float(features["roughness"])
        roughness_bounded = roughness / (roughness + self.roughness_scale) if roughness > 0 else 0.0

        vector = np.array([
            float(features["redness"]),
            float(features["whiteness"]),
            float(features["purple"]),
            float(roughness_bounded),
            float(valid_rgb[:, 0].mean() / 255.0),
            float(valid_rgb[:, 1].mean() / 255.0),
            float(valid_rgb[:, 2].mean() / 255.0),
            float(valid_gray.std() / 255.0),
            float(valid_hsv[:, 1].mean() / 255.0),
            coverage,
        ], dtype=np.float32)

        return vector

    def feature_dict(self, vector: np.ndarray) -> Dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(self.feature_names, vector.tolist())
        }


class FeatureFusionImageFolder(Dataset):
    """ImageFolder wrapper that adds cached handcrafted feature vectors."""

    def __init__(self, root: str, transform, config_path: str = "config.yaml"):
        self.dataset = datasets.ImageFolder(root, transform=transform)
        self.samples = self.dataset.samples
        self.imgs = self.dataset.imgs
        self.targets = self.dataset.targets
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        self.transform = transform
        self.extractor = FullImageHandcraftedFeatureExtractor(config_path)
        self.feature_names = self.extractor.feature_names
        self._feature_cache: Dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.dataset)

    def _get_cached_features(self, image_path: str) -> np.ndarray:
        if image_path not in self._feature_cache:
            self._feature_cache[image_path] = self.extractor.extract_from_path(image_path)
        return self._feature_cache[image_path]

    def __getitem__(self, index: int):
        image_tensor, label = self.dataset[index]
        image_path, _ = self.samples[index]
        features = self._get_cached_features(image_path)
        return image_tensor, torch.from_numpy(features.copy()), label
