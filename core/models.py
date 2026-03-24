"""模型定义模块 - 重构版"""
import os
import torch
import torch.nn as nn
from transformers import CLIPVisionModel
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from typing import Optional, Tuple


class AdapterModule(nn.Module):
    """适配器模块"""
    
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        return x


class ResidualAdapter(nn.Module):
    """残差适配器模块（Pro版）"""
    
    def __init__(self, in_dim: int, hidden_dim: int = 512, dropout: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, in_dim)
        self.bn2 = nn.BatchNorm1d(in_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        return self.act(out + identity)


class MedCLIPAdapter(nn.Module):
    """MedCLIP适配器模型"""
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = "openai/clip-vit-base-patch32",
        dropout: float = 0.3,
        use_residual: bool = False,
        clip_local_path: Optional[str] = None,
        clip_prefer_local: bool = False,
        clip_local_files_only: bool = False,
        clip_use_safetensors: bool = True,
        clip_cache_dir: Optional[str] = None
    ):
        super(MedCLIPAdapter, self).__init__()
        
        # 加载CLIP骨干网络
        self.backbone = self._load_backbone(
            model_name=model_name,
            clip_local_path=clip_local_path,
            clip_prefer_local=clip_prefer_local,
            clip_local_files_only=clip_local_files_only,
            clip_use_safetensors=clip_use_safetensors,
            clip_cache_dir=clip_cache_dir
        )
        self.feature_dim = self.backbone.config.hidden_size
        
        # 选择适配器类型
        if use_residual:
            self.adapter = ResidualAdapter(self.feature_dim, dropout=dropout)
            adapter_out_dim = self.feature_dim
        else:
            self.adapter = AdapterModule(self.feature_dim, 768, dropout=dropout)
            adapter_out_dim = 768
        
        # 分类头
        self.head = nn.Sequential(
            nn.Linear(adapter_out_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像张量
        
        Returns:
            (adapted_features, logits)
        """
        with torch.no_grad():
            features = self.backbone(x).pooler_output
        
        adapted_features = self.adapter(features)
        logits = self.head(adapted_features)
        
        return adapted_features, logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        仅提取特征（用于RAG）
        
        Args:
            x: 输入图像张量
        
        Returns:
            特征向量
        """
        with torch.no_grad():
            features = self.backbone(x).pooler_output
            adapted_features = self.adapter(features)
        
        return adapted_features

    @staticmethod
    def _load_backbone(
        model_name: str,
        clip_local_path: Optional[str],
        clip_prefer_local: bool,
        clip_local_files_only: bool,
        clip_use_safetensors: bool,
        clip_cache_dir: Optional[str]
    ) -> CLIPVisionModel:
        """支持本地缓存优先和离线加载的CLIP骨干网络加载逻辑"""
        candidates = []
        common_kwargs = {}
        if clip_cache_dir:
            common_kwargs["cache_dir"] = clip_cache_dir

        if clip_local_path and os.path.isdir(clip_local_path):
            candidates.append((clip_local_path, {"local_files_only": True}))

        if os.path.isdir(model_name):
            candidates.append((model_name, {"local_files_only": True}))
        elif clip_prefer_local:
            # 优先尝试从本地HF缓存中加载同名模型，而不是直接联网。
            candidates.append((model_name, {"local_files_only": True, **common_kwargs}))

        candidates.append(
            (model_name, {"local_files_only": clip_local_files_only, **common_kwargs})
        )

        seen = set()
        last_error = None

        for target, kwargs in candidates:
            candidate_key = (target, tuple(sorted(kwargs.items())))
            if candidate_key in seen:
                continue
            seen.add(candidate_key)

            try:
                if clip_use_safetensors:
                    return CLIPVisionModel.from_pretrained(
                        target,
                        use_safetensors=True,
                        **kwargs
                    )
                return CLIPVisionModel.from_pretrained(target, **kwargs)
            except OSError as exc:
                last_error = exc

                # 本地缓存经常只有 bin 权重，缺少 safetensors 时自动回退。
                if clip_use_safetensors:
                    try:
                        return CLIPVisionModel.from_pretrained(target, **kwargs)
                    except OSError as fallback_exc:
                        last_error = fallback_exc

        raise last_error


class FocalLoss(nn.Module):
    """Focal Loss - 解决类别不平衡"""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算Focal Loss
        
        Args:
            inputs: 模型输出logits
            targets: 真实标签
        
        Returns:
            损失值
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class ConvNeXtTinyClassifier(nn.Module):
    """基于 torchvision ConvNeXt-Tiny 的全图分类器。"""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.3,
        pretrained: bool = True
    ):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = convnext_tiny(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.flatten = backbone.classifier[1]
        in_features = backbone.classifier[2].in_features
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm(x)
        x = self.flatten(x)
        features = self.dropout(x)
        logits = self.head(features)
        return features, logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.features(x)
            x = self.avgpool(x)
            x = self.norm(x)
            x = self.flatten(x)
        return x


class ConvNeXtTinyFeatureFusionClassifier(nn.Module):
    """ConvNeXt-Tiny plus a small handcrafted-feature fusion branch."""

    def __init__(
        self,
        num_classes: int,
        handcrafted_dim: int,
        dropout: float = 0.3,
        pretrained: bool = True,
        handcrafted_hidden_dim: int = 64,
        fusion_hidden_dim: int = 256
    ):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = convnext_tiny(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.flatten = backbone.classifier[1]
        self.image_dim = backbone.classifier[2].in_features
        self.image_dropout = nn.Dropout(dropout)

        self.feature_proj = nn.Sequential(
            nn.Linear(handcrafted_dim, handcrafted_hidden_dim),
            nn.BatchNorm1d(handcrafted_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.head = nn.Sequential(
            nn.Linear(self.image_dim + handcrafted_hidden_dim, fusion_hidden_dim),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm(x)
        x = self.flatten(x)
        return self.image_dropout(x)

    def forward(
        self,
        x: torch.Tensor,
        handcrafted_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if handcrafted_features is None:
            raise ValueError("handcrafted_features is required for ConvNeXtTinyFeatureFusionClassifier")

        image_features = self.encode_image(x)
        projected_features = self.feature_proj(handcrafted_features)
        fused_features = torch.cat([image_features, projected_features], dim=1)
        logits = self.head(fused_features)
        return fused_features, logits

    def extract_features(
        self,
        x: torch.Tensor,
        handcrafted_features: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            image_features = self.encode_image(x)
            projected_features = self.feature_proj(handcrafted_features)
            return torch.cat([image_features, projected_features], dim=1)
