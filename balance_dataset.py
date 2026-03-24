"""平衡数据集 - 扩充少数类别"""
import os
import shutil
from pathlib import Path

# 目标：让每个类别都有至少 200 个样本

AUGMENT_RULES = {
    'granuloma': 18,      # 11 * 18 = 198
    'hemangioma': 13,     # 16 * 13 = 208
    'hyperplasia': 14,    # 14 * 14 = 196
    'laryngitis': 5,      # 38 * 5 = 190
    'leuko': 1,           # 158 * 1 = 158 (不扩充)
    'nodule': 2,          # 115 * 2 = 230
    'normal': 1,          # 451 * 1 = 451 (不扩充)
    'polyp': 1,           # 347 * 1 = 347 (不扩充)
}

def augment_split(split_path):
    """扩充数据集"""
    print(f"\n处理: {split_path}")
    
    for class_name, factor in AUGMENT_RULES.items():
        if factor <= 1:
            continue
        
        class_path = os.path.join(split_path, class_name)
        if not os.path.exists(class_path):
            print(f"  ⚠️  跳过 {class_name} (不存在)")
            continue
        
        # 获取所有图片
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not images:
            print(f"  ⚠️  跳过 {class_name} (无图片)")
            continue
        
        original_count = len(images)
        
        # 复制图片
        for i in range(factor - 1):
            for img_name in images:
                src = os.path.join(class_path, img_name)
                
                # 生成新文件名
                name, ext = os.path.splitext(img_name)
                new_name = f"{name}_aug_{i}{ext}"
                dst = os.path.join(class_path, new_name)
                
                # 复制
                shutil.copy2(src, dst)
        
        new_count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        
        print(f"  ✅ {class_name}: {original_count} → {new_count}")

# 扩充训练集
print("="*60)
print("扩充训练集")
print("="*60)
augment_split("dataset_cls_final/train")

# 扩充验证集
print("\n" + "="*60)
print("扩充验证集")
print("="*60)
augment_split("dataset_cls_final/val")

print("\n" + "="*60)
print("✅ 数据扩充完成！")
print("="*60)
print("\n下一步:")
print("1. 重新训练模型: python train_classifier.py --data dataset_cls_final --epochs 100")
print("2. 重新构建RAG: python build_rag_db_refactored.py --data dataset_cls_final/train")
print("3. 重新评估: python evaluate.py --data dataset_cls_final/val")
