from ultralytics import YOLO
from multiprocessing import freeze_support

if __name__ == '__main__':
    freeze_support()

    # 1. 加载检测模型
    # 注意：这里用 "yolo11s.pt" (检测版)，不要用 "-seg" (分割版)
    # Model B 的任务是画框，不是抠图
    print("🚀 正在加载 YOLOv11-Detect 模型...")
    model = YOLO("yolo11s.pt")

    # 2. 开始训练
    try:
        model.train(
            data="data_B.yaml",  # 指向刚才创建的配置文件
            epochs=100,  # 训练100轮
            imgsz=640,  # 图片大小
            batch=4,  # 显存如果只有6G，建议设为4或8
            workers=0,  # Windows 必须设为0
            device="0",  # 使用 GPU

            # --- 针对少样本的增强策略 ---
            mosaic=1.0,  # 开启马赛克增强 (拼接4张图，增加小目标丰富度)
            mixup=0.1,  # 图像混合
            degrees=10.0,  # 轻微旋转
            fliplr=0.5,  # 左右翻转

            # --- 优化参数 ---
            patience=30,  # 早停机制
            project="runs/detect",
            name="model_B_final"  # 结果保存在 runs/detect/model_B_final
        )
        print("✅ Model B 训练完成！")

    except Exception as e:
        print(f"❌ 训练出错: {e}")