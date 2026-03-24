import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from transformers import CLIPVisionModel
import numpy as np
import copy
import time

# ================= 🏆 Pro 版配置 =================
DATA_DIR = r"C:\Users\太阳\Desktop\python\7\dataset_cls_final"
MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 32
EPOCHS = 60  # 加一点轮数，因为加了正则化收敛会变慢
LR = 1e-4  # 学习率
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================================

# --- 1. 定义 Focal Loss (解决难易样本不平衡) ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# --- 2. 定义 Residual Adapter (残差结构，更稳) ---
class ResidualAdapter(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)  # Dropout 调大一点抗过拟合
        self.fc2 = nn.Linear(hidden_dim, in_dim)  # 映射回原维度以便相加
        self.bn2 = nn.BatchNorm1d(in_dim)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        return self.act(out + identity)  # 残差连接


class MedCLIPPro(nn.Module):
    def __init__(self, num_classes):
        super(MedCLIPPro, self).__init__()
        print(f"🚀 加载底座: {MODEL_NAME} (SafeTensors enabled)")
        # 强制使用 safetensors 避免报错
        self.backbone = CLIPVisionModel.from_pretrained(MODEL_NAME, use_safetensors=True)

        # 🥶 默认冻结所有层
        for param in self.backbone.parameters():
            param.requires_grad = False

        # 🔓 [可选] 解冻最后1层 Encoder
        for param in self.backbone.vision_model.encoder.layers[-1].parameters():
            param.requires_grad = True

        feat_dim = self.backbone.config.hidden_size

        # 使用残差适配器
        self.adapter = ResidualAdapter(feat_dim)

        # 分类头
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        with torch.no_grad():  # 确保骨干不更新(除非上面解冻了)
            features = self.backbone(x).pooler_output

        adapted = self.adapter(features)
        logits = self.head(adapted)
        return adapted, logits


# --- 3. 数据增强 (针对声带特性优化) ---
def get_dataloaders():
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            # 强力增强
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),  # 颜色增强
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # 模糊增强(模拟对焦不准)
            transforms.ToTensor(),
            transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
                      for x in ['train', 'val']}

    # 计算采样权重
    targets = image_datasets['train'].targets
    class_counts = np.bincount(targets)
    class_weights = 1. / class_counts
    sample_weights = class_weights[targets]

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, num_workers=0),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    }
    return dataloaders, len(image_datasets['train'].classes)


# --- 4. 训练主流程 ---
def train():
    dataloaders, num_classes = get_dataloaders()
    model = MedCLIPPro(num_classes).to(DEVICE)

    # 过滤冻结的参数
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=LR, weight_decay=1e-3)  # 加大 weight_decay 抗过拟合

    # 使用 Focal Loss
    criterion = FocalLoss(gamma=2.0)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    print(f"\n🔥 Pro版训练开始 (Focal Loss + Residual Adapter)...")

    for epoch in range(EPOCHS):
        print(f'Epoch {epoch + 1}/{EPOCHS}')

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    _, outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'best_medclip_pro.pth')
                print(f'   🌟 新纪录! Acc: {best_acc:.4f}')

    print(f'\n🎉 最终最佳验证集准确率: {best_acc:.4f}')


if __name__ == '__main__':
    train()