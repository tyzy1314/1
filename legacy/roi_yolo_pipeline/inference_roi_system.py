import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from transformers import CLIPVisionModel
from ultralytics import YOLO
import numpy as np
import pickle
import faiss
from PIL import Image
import matplotlib

# 强制使用 TkAgg 后端，修复绘图报错
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import textwrap

# --- 引入特征专家 ---
# 必须确保 feature_expert.py 在同一目录下
from fea import MedicalFeatureExpert

# ================= 🏆 系统配置 =================
MODEL_A_PATH = r"runs/segment/model_A_anatomy/weights/best.pt"
MODEL_B_PATH = r"runs/detect/model_B_final2/weights/best.pt"
ADAPTER_PATH = "best_medclip_adapter.pth"
DB_PATH = "rag_database.pkl"
# 待测图片 (你可以随时修改这里)
TEST_IMAGE_PATH = r"C:\Users\太阳\Desktop\python\7\vocal_cord_images\hemangioma\hemangioma_(20).jpg"

MODEL_WEIGHT = 0.4
RAG_WEIGHT = 0.6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================================

# --- 1. 模型定义 (适配器结构，匹配 768 维) ---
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
        self.backbone = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
        self.feature_dim = self.backbone.config.hidden_size

        # 结构：Adapter(768) -> Head(768->Class)
        self.adapter = AdapterModule(self.feature_dim, 768)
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
        logits = self.head(adapted_features)
        return adapted_features, logits


# --- 2. 核心推理系统 ---
class HyperVocalSystem:
    def __init__(self):
        print("🚀 [1/4] 初始化解剖定位系统 (YOLO Model A)...")
        if not os.path.exists(MODEL_A_PATH): raise FileNotFoundError(f"找不到 Model A: {MODEL_A_PATH}")
        self.model_a = YOLO(MODEL_A_PATH)

        print("🚀 [2/4] 初始化病灶检测系统 (YOLO Model B)...")
        if not os.path.exists(MODEL_B_PATH): raise FileNotFoundError(f"找不到 Model B: {MODEL_B_PATH}")
        self.model_b = YOLO(MODEL_B_PATH)

        print("🧠 [3/4] 加载 RAG 知识库...")
        if not os.path.exists(DB_PATH): raise FileNotFoundError(f"找不到数据库: {DB_PATH}")
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
        self.index = db["index"]
        self.db_labels = db["labels"]
        self.classes = db["classes"]
        self.db_paths = db["paths"]

        print("🧠 [4/4] 加载认知适配器 (Model C)...")
        if not os.path.exists(ADAPTER_PATH): raise FileNotFoundError(f"找不到 Adapter: {ADAPTER_PATH}")

        self.model_c = MedCLIPAdapter(len(self.classes)).to(DEVICE)
        # strict=False 容错加载
        state_dict = torch.load(ADAPTER_PATH, map_location=DEVICE)
        self.model_c.load_state_dict(state_dict, strict=False)
        self.model_c.eval()

        self.expert = MedicalFeatureExpert()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
        ])

        # 字体设置，防止乱码
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        print("✅ Hyper-Vocal 系统就绪！")

    def diagnose(self, img_path):
        print(f"\n🔍 正在诊断: {os.path.basename(img_path)}")
        img_arr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), -1)
        if img_arr is None: raise ValueError(f"无法读取图片: {img_path}")

        # === 阶段 1: 解剖抠图 ===
        res_a = self.model_a.predict(img_arr, conf=0.25, verbose=False, retina_masks=True)[0]
        if res_a.masks is None:
            print("⚠️ 未检测到声带，使用原图。")
            roi_img = img_arr
        else:
            h, w = img_arr.shape[:2]
            combined_mask = np.zeros((h, w), dtype=np.float32)
            for m in res_a.masks.data.cpu().numpy():
                m_resized = cv2.resize(m, (w, h))
                combined_mask = np.maximum(combined_mask, m_resized)
            binary_mask = (combined_mask > 0.5).astype(np.uint8)
            roi_img = cv2.bitwise_and(img_arr, img_arr, mask=binary_mask)
            ys, xs = np.where(binary_mask > 0)
            if len(ys) > 0:
                y1, y2 = max(0, min(ys) - 10), min(h, max(ys) + 10)
                x1, x2 = max(0, min(xs) - 10), min(w, max(xs) + 10)
                roi_img = roi_img[y1:y2, x1:x2]

        # === 阶段 2: 检测 ===
        res_b = self.model_b.predict(img_arr, conf=0.15, verbose=False)[0]
        det_cls, det_conf, det_box = "None", 0.0, None
        if len(res_b.boxes) > 0:
            best_box = sorted(res_b.boxes, key=lambda x: x.conf, reverse=True)[0]
            det_cls = res_b.names[int(best_box.cls)]
            det_conf = float(best_box.conf)
            det_box = best_box.xyxy[0].cpu().numpy()
            print(f"👁️ Model B 检测结果: {det_cls} (Conf: {det_conf:.2f})")

        # === 阶段 3: 认知推理 ===
        roi_pil = Image.fromarray(cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB))
        input_tensor = self.transform(roi_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            feat, logits = self.model_c(input_tensor)
            feat_norm = feat / feat.norm(p=2, dim=1, keepdim=True)
            probs_model = torch.softmax(logits, dim=1).cpu().numpy()[0]

        # RAG
        try:
            D, I = self.index.search(feat_norm.cpu().numpy(), 5)
        except AssertionError:
            raise RuntimeError("维度不匹配！请重新运行 build_rag_db.py")

        rag_votes = np.zeros(len(self.classes))
        retrieved_evidence = []

        print("📚 RAG 检索证据链:")
        rag_max_sim = 0.0  # 记录最高相似度
        for i, idx in enumerate(I[0]):
            label_id = self.db_labels[idx]
            label_name = self.classes[label_id]
            sim = D[0][i]
            rag_votes[label_id] += sim
            if sim > rag_max_sim: rag_max_sim = sim

            retrieved_evidence.append({"path": self.db_paths[idx], "class": label_name, "sim": sim})
            print(f"   - 证据 {i + 1}: {label_name} (相似度: {sim:.4f})")

        if rag_votes.sum() > 0:
            probs_rag = rag_votes / rag_votes.sum()
        else:
            probs_rag = np.zeros_like(probs_model)
        rag_top1 = self.classes[np.argmax(probs_rag)]

        # === 阶段 4: 特征专家 ===
        redness = self.expert.analyze_redness(roi_img)
        roughness = self.expert.analyze_texture_roughness(roi_img)
        whiteness = self.expert.analyze_whiteness(roi_img)
        is_back, _ = self.expert.analyze_position(det_box, img_arr.shape[0])
        is_purple = self.expert.analyze_purple_hemangioma(roi_img)
        print(f"📊 特征: 红度={redness:.2f}, 粗糙={roughness:.1f}, 白度={whiteness:.2f}, 紫色={is_purple:.2f}")

        # === 阶段 5: 仲裁 (最终修正版 - 专治误判) ===
        final_result = "Normal"
        reason = "综合判断"

        # ------------------------------------------------------
        # 逻辑 A: 强检测优先 (Model B 看到瘤子了)
        # ------------------------------------------------------
        strong_detection_classes = ['polyp', 'nodule', 'leuko', 'granuloma', 'hemangioma']

        # 只有置信度够高才信 Model B
        if det_conf > 0.55 and det_cls in strong_detection_classes:
            final_result = det_cls
            reason = f"Model B 高置信度检测 ({det_conf:.2f})"

            # 特例修正: 息肉 vs 肉芽肿
            if det_cls == 'polyp':
                if is_back and rag_top1 == 'granuloma':
                    final_result = 'granuloma'
                    reason = "检测为息肉，但位置靠后且RAG支持 -> 修正为肉芽肿"

            if det_cls == 'granuloma':
                reason = "Model B 确诊肉芽肿"

        # ------------------------------------------------------
        # 逻辑 B: 规则特判 (仅当特征极度显著时触发)
        # ------------------------------------------------------

        # 1. 血管瘤 (紫色)
        elif is_purple > 0.05 and rag_top1 != 'normal':
            final_result = 'hemangioma'
            reason = "HSV紫色特征显著"

        # 2. 喉炎 (红度) - 提高阈值
        elif redness > 0.75:
            final_result = 'laryngitis'
            reason = f"全局红度极高 ({redness:.2f}) -> 严重充血"
        elif redness > 0.55 and rag_top1 == 'laryngitis':
            final_result = 'laryngitis'
            reason = f"红度较高 ({redness:.2f}) + RAG确认 -> 喉炎"

        # 3. 增生 (粗糙度)
        elif roughness > 25.0:
            if rag_top1 == 'hyperplasia':
                final_result = 'hyperplasia'
                reason = "纹理粗糙 + RAG 确认"
            elif roughness > 50.0:  # 极度粗糙
                final_result = 'hyperplasia'
                reason = "纹理极度粗糙"

        # 4. 白斑 (白度)
        elif whiteness > 0.15 and rag_top1 == 'leuko':
            final_result = 'leuko'
            reason = "白色斑块特征 + RAG"

        # ------------------------------------------------------
        # 逻辑 C: 兜底 (如果 Model B 没看到，特征也不显著)
        # ------------------------------------------------------
        else:
            # 如果 RAG 相似度太低 (比如 < 0.55)，说明跟病变图都不像，倾向于 Normal
            if rag_max_sim < 0.55:
                final_result = 'normal'
                reason = f"特征不明显且RAG置信度低 ({rag_max_sim:.2f}) -> 判定正常"
            else:
                # 融合概率
                final_probs = (probs_model * MODEL_WEIGHT) + (probs_rag * RAG_WEIGHT)
                pred_id = np.argmax(final_probs)
                final_result = self.classes[pred_id]
                reason = f"多模态融合推理 (倾向: {rag_top1})"

        print(f"🏆 最终诊断: {final_result}")
        print(f"💡 决策依据: {reason}")
        self.visualize(img_arr, roi_img, final_result, reason, retrieved_evidence)

    def visualize(self, orig, roi, result, reason, evidence):
        plt.figure(figsize=(14, 6))
        plt.subplot(1, 4, 1)
        plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        plt.title(f"结果: {result}", color='red', fontsize=12, weight='bold')
        plt.axis('off')

        plt.subplot(1, 4, 2)
        plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        plt.title("ROI", fontsize=10)
        plt.axis('off')

        plt.subplot(1, 4, 3)
        wrapped_reason = "\n".join(textwrap.wrap(reason, width=20))
        plt.text(0.1, 0.5, f"依据:\n{wrapped_reason}", fontsize=12, wrap=True)
        plt.axis('off')

        if len(evidence) > 0:
            ev = evidence[0]
            if os.path.exists(ev['path']):
                ev_img = cv2.imdecode(np.fromfile(ev['path'], dtype=np.uint8), -1)
                plt.subplot(1, 4, 4)
                plt.imshow(cv2.cvtColor(ev_img, cv2.COLOR_BGR2RGB))
                plt.title(f"参考: {ev['class']}\nSim: {ev['sim']:.3f}", color='blue')
                plt.axis('off')

        plt.tight_layout()
        save_name = "final_diagnosis_result.jpg"
        plt.savefig(save_name, dpi=150)
        print(f"🖼️ 诊断报告已保存为: {save_name}")
        plt.close()


if __name__ == '__main__':
    if os.path.exists(TEST_IMAGE_PATH):
        system = HyperVocalSystem()
        system.diagnose(TEST_IMAGE_PATH)
    else:
        print(f"❌ 找不到测试图片: {TEST_IMAGE_PATH}")