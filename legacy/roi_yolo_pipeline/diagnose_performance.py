"""性能诊断脚本"""
import os
import json
from collections import Counter

# 读取评估结果
results_file = "evaluation_results/detailed_results.json"

if os.path.exists(results_file):
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 统计预测分布
    predictions = [r['pred_label'] for r in results]
    true_labels = [r['true_label'] for r in results]
    
    print("=" * 60)
    print("预测分布分析")
    print("=" * 60)
    
    pred_counter = Counter(predictions)
    true_counter = Counter(true_labels)
    
    print("\n真实标签分布:")
    for label, count in sorted(true_counter.items()):
        print(f"  {label}: {count}")
    
    print("\n预测标签分布:")
    for label, count in sorted(pred_counter.items()):
        print(f"  {label}: {count}")
    
    print("\n" + "=" * 60)
    print("问题分析")
    print("=" * 60)
    
    # 分析每个类别的预测情况
    for true_label in sorted(true_counter.keys()):
        samples = [r for r in results if r['true_label'] == true_label]
        preds = [r['pred_label'] for r in samples]
        pred_dist = Counter(preds)
        
        print(f"\n{true_label} (共 {len(samples)} 个样本):")
        print(f"  被预测为:")
        for pred, count in sorted(pred_dist.items(), key=lambda x: -x[1]):
            pct = count / len(samples) * 100
            print(f"    {pred}: {count} ({pct:.1f}%)")
    
    # 分析决策依据
    print("\n" + "=" * 60)
    print("决策依据分析")
    print("=" * 60)
    
    reasons = [r.get('reason', 'Unknown') for r in results]
    reason_counter = Counter(reasons)
    
    for reason, count in sorted(reason_counter.items(), key=lambda x: -x[1])[:10]:
        pct = count / len(results) * 100
        print(f"  {reason}: {count} ({pct:.1f}%)")
    
else:
    print(f"找不到评估结果文件: {results_file}")
    print("请先运行: python evaluate.py --data dataset_cls_final/val")
