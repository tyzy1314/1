import os
import cv2
import numpy as np
from ultralytics import YOLO

# ================= 配置区域 =================
# 1. 训练好的模型路径 (根据你刚才训练的 save_dir 修改)
# 通常在 runs/segment/model_A_anatomy/weights/best.pt
MODEL_PATH = r"runs/segment/model_A_anatomy/weights/best.pt"

# 2. 想要预测的新图片路径
SOURCE_IMAGE_PATH = r"C:\Users\太阳\Desktop\python\7\vocal_cord_images\polyp\polyp_(223).jpg"

# 3. 结果保存路径
OUTPUT_DIR = r"output_roi"


# ===========================================

def extract_vocal_cord():
    # 1. 检查模型是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误：找不到模型文件 {MODEL_PATH}")
        return

    # 创建输出文件夹
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"🚀 加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"🖼️ 正在处理: {SOURCE_IMAGE_PATH}")

    # 2. 开始预测
    # retina_masks=True: 生成更边缘更平滑的高质量掩膜
    # conf=0.25: 置信度阈值
    results = model.predict(source=SOURCE_IMAGE_PATH, save=False, conf=0.25, retina_masks=True, device='0')

    result = results[0]
    file_name = os.path.basename(SOURCE_IMAGE_PATH)

    # 获取原始图片 (OpenCV 格式: BGR)
    orig_img = result.orig_img
    h, w = orig_img.shape[:2]

    # 3. 处理掩膜
    if result.masks is not None:
        print("✅ 检测到声带区域！正在抠图...")

        # 获取所有掩膜数据
        masks = result.masks.data.cpu().numpy()

        # 创建一个全黑的画布
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        # 合并所有检测到的部分 (防止声带左右断开被识别成两个物体)
        for mask in masks:
            # 调整掩膜大小以匹配原图
            mask_resized = cv2.resize(mask, (w, h))
            # 二值化：大于0.5的设为1 (前景)，否则0
            binary_mask = (mask_resized > 0.5).astype(np.uint8)
            # 逻辑或运算：合并掩膜
            combined_mask = cv2.bitwise_or(combined_mask, binary_mask)

        # 4. 核心步骤：背景涂黑
        # bitwise_and: 掩膜为1的地方保留原图像素，为0的地方变黑
        final_img = cv2.bitwise_and(orig_img, orig_img, mask=combined_mask)

        # 5. (可选) 裁剪黑边：只保留声带的最小矩形框
        # 找到所有白色像素的坐标
        ys, xs = np.where(combined_mask > 0)
        if len(ys) > 0 and len(xs) > 0:
            y1, y2 = min(ys), max(ys)
            x1, x2 = min(xs), max(xs)

            # 稍微外扩一点点 (Padding)，避免边缘切太死
            pad = 10
            y1 = max(0, y1 - pad)
            y2 = min(h, y2 + pad)
            x1 = max(0, x1 - pad)
            x2 = min(w, x2 + pad)

            final_img = final_img[y1:y2, x1:x2]
            print(f"✂️ 已自动裁剪多余黑边，新尺寸: {final_img.shape[:2]}")

        # 6. 保存结果
        save_path = os.path.join(OUTPUT_DIR, "roi_" + file_name)
        # 使用 imencode 支持中文路径保存
        cv2.imencode('.jpg', final_img)[1].tofile(save_path)

        print(f"💾 结果已保存至: {save_path}")

        # (可选) 弹窗显示结果
        # cv2.imshow("Vocal Cord ROI", final_img)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

    else:
        print("⚠️ 未检测到声带区域！请检查图片或降低 conf 阈值。")


if __name__ == '__main__':
    extract_vocal_cord()