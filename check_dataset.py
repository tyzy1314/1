"""检查数据集分布"""
import os
from collections import Counter

def check_split(split_name, path):
    """检查数据集分割"""
    if not os.path.exists(path):
        print(f"❌ {split_name} 不存在: {path}")
        return
    
    print(f"\n{'='*60}")
    print(f"{split_name}: {path}")
    print('='*60)
    
    classes = {}
    total = 0
    
    for cls in sorted(os.listdir(path)):
        cls_path = os.path.join(path, cls)
        if os.path.isdir(cls_path):
            files = [f for f in os.listdir(cls_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            count = len(files)
            classes[cls] = count
            total += count
    
    print(f"\n总样本数: {total}")
    print(f"\n类别分布:")
    for cls, count in sorted(classes.items()):
        pct = count / total * 100 if total > 0 else 0
        print(f"  {cls:15s}: {count:4d} ({pct:5.1f}%)")
    
    # 检查不平衡程度
    if classes:
        max_count = max(classes.values())
        min_count = min(classes.values())
        ratio = max_count / min_count if min_count > 0 else float('inf')
        print(f"\n不平衡比例: {ratio:.1f}:1 (最多/最少)")
        
        if ratio > 10:
            print("⚠️  警告: 类别严重不平衡！")
        elif ratio > 5:
            print("⚠️  注意: 类别不平衡")
        else:
            print("✅ 类别相对平衡")

# 检查训练集和验证集
check_split("训练集", "dataset_cls_final/train")
check_split("验证集", "dataset_cls_final/val")

# 对比分析
print(f"\n{'='*60}")
print("对比分析")
print('='*60)

train_path = "dataset_cls_final/train"
val_path = "dataset_cls_final/val"

if os.path.exists(train_path) and os.path.exists(val_path):
    train_classes = set(os.listdir(train_path))
    val_classes = set(os.listdir(val_path))
    
    missing_in_val = train_classes - val_classes
    missing_in_train = val_classes - train_classes
    
    if missing_in_val:
        print(f"\n⚠️  训练集有但验证集没有的类别: {missing_in_val}")
    if missing_in_train:
        print(f"\n⚠️  验证集有但训练集没有的类别: {missing_in_train}")
    
    if not missing_in_val and not missing_in_train:
        print("\n✅ 训练集和验证集类别一致")
