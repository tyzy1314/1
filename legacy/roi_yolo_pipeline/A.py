import os
import yaml
import torch
from ultralytics import YOLO
from multiprocessing import freeze_support

# --- 显卡稳定设置 ---
torch.backends.cudnn.benchmark = False
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# --- 路径配置 (对应你上一 步生成的 dataset_A) ---
# 确保这个路径是你刚才脚本生成的文件夹路径
DATASET_ROOT = r"C:\Users\太阳\Desktop\python\7\dataset_A"
YAML_PATH = os.path.join(DATASET_ROOT, "data_A.yaml")


def create_yaml():
    """自动生成 data_A.yaml 配置文件"""
    # 检查数据集是否存在
    if not os.path.exists(DATASET_ROOT):
        print(f"❌ 错误：找不到数据集目录 {DATASET_ROOT}")
        print("请先运行上一步的 'prepare_dataset_A.py' 脚本！")
        exit(1)

    # 定义 YAML 内容
    yaml_data = {
        'path': DATASET_ROOT,  # 数据集根目录 (绝对路径)
        'train': 'images/train',  # 训练集图片 (相对路径)
        'val': 'images/val',  # 验证集图片 (相对路径)
        'nc': 1,  # 类别数量：只有 1 类 (声带)
        'names': {0: 'vocal_cord'}  # 类别名称
    }

    # 写入文件
    with open(YAML_PATH, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_data, f, allow_unicode=True)
    print(f"✅ 配置文件已生成: {YAML_PATH}")


if __name__ == '__main__':
    freeze_support()

    # 1. 准备配置文件
    create_yaml()

    # 2. 加载模型
    print("🚀 加载 yolov11s-seg (Small 版本) 用于声带分割训练...")
    # 首次运行会自动下载 yolov11s-seg.pt
    model = YOLO("yolo11s-seg.pt")

    try:
        print("🚀 开始训练 Model A (解剖定位)...")
        model.train(
            data=YAML_PATH,  # 使用刚才生成的 yaml
            epochs=100,  # 100轮通常足够收敛
            imgsz=640,
            batch=4,  # 4050显卡建议设为4，如果爆显存改成2
            workers=0,  # ⚠️ Windows 必须设为 0，否则容易卡死

            # --- 核心参数 ---
            single_cls=True,  # 🌟 关键！强制单类模式 (只认声带，不认病)
            name="model_A_anatomy",  # 训练结果保存名字
            project="runs/segment",

            # --- 数据增强 (适度增强) ---
            degrees=15.0,  # 稍微旋转，适应不同拍摄角度
            fliplr=0.5,  # 左右翻转 (声带通常对称)
            mosaic=1.0,  # 马赛克增强，提升小目标检测能力
            scale=0.5,  # 缩放增强

            # --- 稳定性 ---
            amp=False,  # 关闭混合精度，防止报错
            device="0",
            patience=30,  # 早停机制
            cache=False,
            verbose=True
        )
        print("🎉 训练结束！模型已保存到 runs/segment/model_A_anatomy")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        print("💡 提示：如果报 OOM (Out of Memory)，请把 batch 改为 2")