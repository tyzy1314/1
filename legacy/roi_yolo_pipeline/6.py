import os
import cv2
import numpy as np
from ultralytics import YOLO
import shutil

# ================= 配置区域 =================
# 1. 刚刚训练好的 Model A 路径
MODEL_PATH = r"runs/segment/model_A_anatomy/weights/best.pt"

# 2. 原始图片根目录 (你的 8 个分类文件夹都在这里面)
SOURCE_ROOT = r"C:\Users\太阳\Desktop\python\7\vocal_cord_images"

# 3. 处理后的保存目录
OUTPUT_ROOT = r"C:\Users\太阳\Desktop\python\7\dataset_cropped"

# 4. 裁剪时的留白 (Padding)
PADDING = 10


# ===========================================

def cv2_imread(file_path):
    """支持中文路径读取图片"""
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)


def cv2_imwrite(file_path, img):
    """支持中文路径保存图片"""
    try:
        cv2.imencode('.jpg', img)[1].tofile(file_path)
    except Exception as e:
        print(f"   ❌ 保存失败: {file_path}, 错误: {e}")


def process_dataset():
    # 1. 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 找不到模型: {MODEL_PATH}")
        return
    print(f"🚀 加载解剖提取模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 2. 遍历源目录
    if not os.path.exists(SOURCE_ROOT):
        print(f"❌ 找不到源目录: {SOURCE_ROOT}")
        return

    classes = [d for d in os.listdir(SOURCE_ROOT) if os.path.isdir(os.path.join(SOURCE_ROOT, d))]
    print(f"📂 检测到 {len(classes)} 个类别文件夹: {classes}")

    total_count = 0
    success_count = 0

    for cls_name in classes:
        src_dir = os.path.join(SOURCE_ROOT, cls_name)
        dst_dir = os.path.join(OUTPUT_ROOT, cls_name)

        os.makedirs(dst_dir, exist_ok=True)

        images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"\n🔄 正在处理类别 [{cls_name}] - 共 {len(images)} 张...")

        for img_name in images:
            img_path = os.path.join(src_dir, img_name)
            save_path = os.path.join(dst_dir, img_name)
            total_count += 1

            try:
                # 预测
                results = model.predict(img_path, conf=0.25, verbose=False, retina_masks=True, device='0')
                result = results[0]

                if result.masks is None:
                    print(f"   ⚠️ 未检测到声带: {img_name} (跳过)")
                    continue

                # 读取原图
                orig_img = result.orig_img
                h, w = orig_img.shape[:2]

                # 合并掩膜
                combined_mask = np.zeros((h, w), dtype=np.uint8)
                masks = result.masks.data.cpu().numpy()

                for mask in masks:
                    mask_resized = cv2.resize(mask, (w, h))
                    binary_mask = (mask_resized > 0.5).astype(np.uint8)

                    # 🔴 修复点：使用 cv2.bitwise_or 代替 cv2.maximum
                    combined_mask = cv2.bitwise_or(combined_mask, binary_mask)

                # 1. 背景涂黑
                masked_img = cv2.bitwise_and(orig_img, orig_img, mask=combined_mask)

                # 2. 自动裁剪 (ROI Crop)
                ys, xs = np.where(combined_mask > 0)
                if len(ys) > 0 and len(xs) > 0:
                    y1, y2 = min(ys), max(ys)
                    x1, x2 = min(xs), max(xs)

                    # 增加 Padding (防止越界)
                    y1 = max(0, y1 - PADDING)
                    y2 = min(h, y2 + PADDING)
                    x1 = max(0, x1 - PADDING)
                    x2 = min(w, x2 + PADDING)

                    final_img = masked_img[y1:y2, x1:x2]
                else:
                    final_img = masked_img

                # 保存
                cv2_imwrite(save_path, final_img)
                success_count += 1

            except Exception as e:
                print(f"   ❌ 处理出错 {img_name}: {e}")

    print(f"\n🎉 全部处理完成！")
    print(f"📊 成功生成: {success_count}/{total_count} 张")
    print(f"📁 结果保存在: {OUTPUT_ROOT}")


if __name__ == '__main__':
    process_dataset()