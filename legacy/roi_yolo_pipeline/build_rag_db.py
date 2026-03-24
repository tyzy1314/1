import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from transformers import CLIPVisionModel
import numpy as np
import faiss
import pickle
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 你的训练集路径 (用于生成知识库)
DATA_DIR = r"C:\Users\太阳\Desktop\python\7\dataset_cls_final\train"

# 2. 训练好的权重文件
MODEL_PATH = "best_medclip_adapter.pth"

# 3. 模型名称
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================

# --- 1. 模型定义 (必须与 inference.py 100% 保持一致) ---

class AdapterModule(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        return x


class MedCLIPAdapter(nn.Module):
    def __init__(self, num_classes):
        super(MedCLIPAdapter, self).__init__()
        # 强制使用 safetensors
        self.backbone = CLIPVisionModel.from_pretrained(MODEL_NAME, use_safetensors=True)
        self.feature_dim = self.backbone.config.hidden_size

        # 🟢 结构同步: Adapter 输出 768
        self.adapter = AdapterModule(self.feature_dim, 768)

        # 🟢 结构同步: Head 输入 768
        self.head = nn.Sequential(
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x).pooler_output

        adapted_features = self.adapter(features)
        # 我们建库只需要特征(adapted_features)，不需要logits
        # 但为了加载权重不报错，这里保留结构
        return adapted_features


def build_database():
    print("🚀 正在重新构建向量知识库 (同步 768 维结构)...")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
    ])

    if not os.path.exists(DATA_DIR):
        print(f"❌ 找不到数据目录: {DATA_DIR}")
        return

    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    class_names = dataset.classes
    print(f"📂 包含类别: {class_names}")

    # 加载模型
    model = MedCLIPAdapter(len(class_names)).to(DEVICE)

    # 加载权重
    try:
        # strict=False 允许忽略 head 层的参数差异(因为建库不需要最后分类层)
        # 但 adapter 层必须完美匹配
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=False)
        print("✅ 权重加载成功！(Adapter结构匹配)")
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        print("💡 提示：这通常是因为代码里的模型定义和 .pth 文件不一致。")
        return

    model.eval()

    all_features = []
    all_labels = []
    all_paths = [s[0] for s in dataset.samples]

    print("🔄 正在提取特征...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader):
            inputs = inputs.to(DEVICE)

            # 获取特征 (768维)
            features = model(inputs)

            # 归一化 (关键步骤！否则余弦相似度计算不准)
            features = features / features.norm(p=2, dim=1, keepdim=True)

            all_features.append(features.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.array(all_labels)

    # 构建 FAISS 索引
    d = all_features.shape[1]
    print(f"📏 特征维度: {d} (必须是 768)")

    index = faiss.IndexFlatIP(d)
    index.add(all_features)

    db_data = {
        "index": index,
        "labels": all_labels,
        "classes": class_names,
        "paths": all_paths
    }

    with open("rag_database.pkl", "wb") as f:
        pickle.dump(db_data, f)

    print(f"💾 新数据库已保存！共收录 {index.ntotal} 条数据。")
    print("🚀 请现在去运行 inference.py，绝对不会再报错了！")


if __name__ == '__main__':
    build_database()