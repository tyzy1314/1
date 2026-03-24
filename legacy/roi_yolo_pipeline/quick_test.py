"""
快速测试脚本 - 验证系统是否正常工作

使用方法:
    python quick_test.py
"""
import os
import sys
from pathlib import Path

def check_file(path, description):
    """检查文件是否存在"""
    exists = os.path.exists(path)
    status = "✅" if exists else "❌"
    print(f"{status} {description}: {path}")
    return exists

def check_import(module_name):
    """检查模块是否可导入"""
    try:
        __import__(module_name)
        print(f"✅ 模块 {module_name} 导入成功")
        return True
    except ImportError as e:
        print(f"❌ 模块 {module_name} 导入失败: {e}")
        return False

def main():
    """主函数"""
    print("=" * 60)
    print("Hyper-Vocal 系统检查")
    print("=" * 60)
    
    all_ok = True
    
    # 1. 检查配置文件
    print("\n[1] 检查配置文件...")
    all_ok &= check_file("config.yaml", "配置文件")
    
    # 2. 检查核心模块
    print("\n[2] 检查核心模块...")
    core_files = [
        ("core/__init__.py", "核心模块初始化"),
        ("core/models.py", "模型定义"),
        ("legacy/roi_yolo_pipeline/core/rag_system.py", "RAG系统"),
        ("core/feature_expert.py", "特征专家"),
        ("legacy/roi_yolo_pipeline/core/inference_system.py", "推理系统"),
    ]
    for file, desc in core_files:
        all_ok &= check_file(file, desc)
    
    # 3. 检查工具模块
    print("\n[3] 检查工具模块...")
    util_files = [
        ("utils/__init__.py", "工具模块初始化"),
        ("utils/config.py", "配置管理"),
        ("utils/logger.py", "日志管理"),
        ("utils/image_utils.py", "图像工具"),
    ]
    for file, desc in util_files:
        all_ok &= check_file(file, desc)
    
    # 4. 检查主程序
    print("\n[4] 检查主程序...")
    main_files = [
        ("legacy/roi_yolo_pipeline/inference_refactored.py", "推理主程序"),
        ("evaluate.py", "评估脚本"),
        ("train_classifier.py", "训练脚本"),
        ("legacy/roi_yolo_pipeline/build_rag_db_refactored.py", "RAG构建脚本"),
    ]
    for file, desc in main_files:
        all_ok &= check_file(file, desc)
    
    # 5. 检查依赖包
    print("\n[5] 检查依赖包...")
    required_packages = [
        "torch",
        "torchvision",
        "transformers",
        "ultralytics",
        "faiss",
        "cv2",
        "PIL",
        "numpy",
        "matplotlib",
        "seaborn",
        "sklearn",
        "yaml",
        "tqdm"
    ]
    
    missing_packages = []
    for pkg in required_packages:
        if not check_import(pkg):
            missing_packages.append(pkg)
            all_ok = False
    
    # 6. 检查模型文件（可选）
    print("\n[6] 检查模型文件（可选）...")
    try:
        from utils.config import get_config
        config = get_config("config.yaml")
        
        model_files = [
            (config.paths.get('model_a'), "Model A (解剖定位)"),
            (config.paths.get('model_b'), "Model B (病灶检测)"),
            (config.paths.get('model_c'), "Model C (认知适配器)"),
            (config.paths.get('rag_database'), "RAG知识库"),
        ]
        
        for file, desc in model_files:
            if file:
                check_file(file, desc)
    except Exception as e:
        print(f"⚠️  无法检查模型文件: {e}")
    
    # 7. 测试导入核心模块
    print("\n[7] 测试导入核心模块...")
    try:
        from core.models import MedCLIPAdapter, FocalLoss
        from legacy.roi_yolo_pipeline.core.rag_system import RAGSystem
        from core.feature_expert import MedicalFeatureExpert
        from utils.config import get_config
        from utils.logger import get_logger
        print("✅ 所有核心模块导入成功")
    except Exception as e:
        print(f"❌ 核心模块导入失败: {e}")
        all_ok = False
    
    # 总结
    print("\n" + "=" * 60)
    if all_ok:
        print("✅ 系统检查通过！可以开始使用。")
        print("\n快速开始:")
        print("  1. 构建RAG知识库:")
        print("     python legacy/roi_yolo_pipeline/build_rag_db_refactored.py --data dataset_cls_final/train")
        print("\n  2. 推理诊断:")
        print("     python legacy/roi_yolo_pipeline/inference_refactored.py --image test.jpg")
        print("\n  3. 模型评估:")
        print("     python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data test_dataset")
    else:
        print("❌ 系统检查未通过，请解决以上问题。")
        
        if missing_packages:
            print("\n缺少的依赖包:")
            for pkg in missing_packages:
                print(f"  - {pkg}")
            print("\n安装依赖:")
            print("  pip install -r requirements.txt")
    
    print("=" * 60)
    
    return 0 if all_ok else 1

if __name__ == '__main__':
    sys.exit(main())
