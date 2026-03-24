import os
import shutil
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 指向你刚刚修复好的【训练集】路径
LABEL_DIR = r"C:\Users\太阳\Desktop\python\7\dataset_B_repaired\labels\train"
IMAGE_DIR = r"C:\Users\太阳\Desktop\python\7\dataset_B_repaired\images\train"

# 2. 定义扩充倍数 (根据你刚才的日志定制)
# 格式: {类别ID: 复制次数}
AUGMENT_RULES = {
    0: 30,  # 肉芽肿: 11 * 30 = 330
    1: 20,  # 血管瘤: 16 * 20 = 320
    4: 20,  # 白斑: 假设有少量，扩充一下
    5: 3,  # 结节: 99 * 3 = 297
    6: 40,  # 息肉: 9 * 40 = 360 (重点抢救！)
}


# 增生(2) 和 喉炎(3) 不在列表里，不会被复制
# ===========================================

def augment_data():
    print(f"🚀 开始对 dataset_B_repaired 进行物理扩充...")

    files = [f for f in os.listdir(LABEL_DIR) if f.endswith('.txt')]
    count_aug = 0

    for label_file in tqdm(files):
        label_path = os.path.join(LABEL_DIR, label_file)

        # 1. 检查这张图属于哪个类
        # (如果一张图有多个框，取最大的扩充倍数)
        target_factor = 0
        has_target_class = False

        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.split()
                if not parts: continue
                cls_id = int(parts[0])

                if cls_id in AUGMENT_RULES:
                    has_target_class = True
                    # 取当前文件里所有类别中需要复制最多的那个倍数
                    if AUGMENT_RULES[cls_id] > target_factor:
                        target_factor = AUGMENT_RULES[cls_id]

        # 2. 如果包含需要扩充的类别，开始复制
        if has_target_class and target_factor > 1:
            # 找对应的图片 (尝试 jpg, png, jpeg)
            image_name = None
            base_name = os.path.splitext(label_file)[0]
            for ext in ['.jpg', '.png', '.jpeg']:
                if os.path.exists(os.path.join(IMAGE_DIR, base_name + ext)):
                    image_name = base_name + ext
                    break

            if image_name is None:
                continue  # 没找到图，跳过

            src_img = os.path.join(IMAGE_DIR, image_name)

            # 开始循环复制
            for i in range(target_factor - 1):  # 减1是因为原图本身算一份
                new_base = f"{base_name}_aug_{i}"
                new_img_name = new_base + os.path.splitext(image_name)[1]
                new_txt_name = new_base + ".txt"

                dst_img = os.path.join(IMAGE_DIR, new_img_name)
                dst_txt = os.path.join(LABEL_DIR, new_txt_name)

                shutil.copy2(src_img, dst_img)
                shutil.copy2(label_path, dst_txt)
                count_aug += 1

    print(f"\n✅ 扩充完成！")
    print(f"🎉 额外生成了 {count_aug} 份数据。")
    print("现在所有的局部病灶（肉芽肿、血管瘤、结节、息肉）数量应该都平衡在 300 张左右了。")


if __name__ == '__main__':
    augment_data()