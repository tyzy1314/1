"""
模型评估脚本

使用方法:
    python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data path/to/test_dataset
    python legacy/roi_yolo_pipeline/evaluate_roi_system.py --data path/to/test_dataset --config config.yaml
"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns

from legacy.roi_yolo_pipeline.core.inference_system import HyperVocalSystem
from utils.logger import get_logger
from utils.config import get_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Hyper-Vocal 模型评估')
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        required=True,
        help='测试数据集路径 (ImageFolder格式: class1/img1.jpg, class2/img2.jpg)'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='evaluation_results',
        help='评估结果输出目录'
    )
    
    parser.add_argument(
        '--save-errors',
        action='store_true',
        help='保存错误样本的诊断结果'
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'classifier_only', 'roi_classifier_only', 'simple_classifier'],
        help='评估模式: full / classifier_only / roi_classifier_only / simple_classifier'
    )
    
    return parser.parse_args()


def load_test_dataset(data_dir: str):
    """
    加载测试数据集
    
    Args:
        data_dir: 数据集目录 (ImageFolder格式)
    
    Returns:
        [(image_path, true_label), ...]
    """
    logger = get_logger()
    data_path = Path(data_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"数据集不存在: {data_dir}")
    
    # 支持的图片格式
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # 遍历类别文件夹
    dataset = []
    class_folders = [f for f in data_path.iterdir() if f.is_dir()]
    
    for class_folder in class_folders:
        class_name = class_folder.name
        images = [
            f for f in class_folder.iterdir()
            if f.is_file() and f.suffix.lower() in image_exts
        ]
        
        for img_path in images:
            dataset.append((str(img_path), class_name))
    
    logger.info(f"加载测试集: {len(dataset)} 张图片")
    
    # 统计类别分布
    class_counts = defaultdict(int)
    for _, label in dataset:
        class_counts[label] += 1
    
    logger.info("类别分布:")
    for cls, count in sorted(class_counts.items()):
        logger.info(f"  {cls}: {count}")
    
    return dataset


def evaluate_model(
    system: HyperVocalSystem,
    dataset: list,
    output_dir: str,
    save_errors: bool = False,
    mode: str = 'full'
):
    """
    评估模型
    
    Args:
        system: 诊断系统
        dataset: 测试数据集
        output_dir: 输出目录
        save_errors: 是否保存错误样本
    """
    logger = get_logger()
    os.makedirs(output_dir, exist_ok=True)
    debug_vis_dir = os.path.join(output_dir, 'debug_visuals')
    os.makedirs(debug_vis_dir, exist_ok=True)
    
    y_true = []
    y_pred = []
    results = []
    errors = []
    
    logger.info(f"开始评估，共 {len(dataset)} 个样本...")
    
    for i, (img_path, true_label) in enumerate(dataset, 1):
        if i % 10 == 0:
            logger.info(f"进度: {i}/{len(dataset)}")
        
        try:
            # 诊断
            result = system.diagnose(
                img_path,
                save_result=False,
                debug_output_dir=debug_vis_dir,
                debug_true_label=true_label,
                mode=mode
            )
            
            pred_label = result['diagnosis']
            
            y_true.append(true_label)
            y_pred.append(pred_label)
            
            runtime = result.get('runtime', {})
            debug = result.get('debug', {})

            lesion_effect = debug.get('lesion_detection_effect', {})
            results.append({
                'image': os.path.basename(img_path),
                'true_label': true_label,
                'pred_label': pred_label,
                'correct': true_label == pred_label,
                'reason': result['reason'],
                'detection': result['detection'],
                'classifier_top1': debug.get('classifier_top1'),
                'classifier_confidence': debug.get('classifier_confidence'),
                'classifier_top3': debug.get('classifier_top3', []),
                'rag_top1': result['rag_top1'],
                'rag_similarity': result['rag_similarity'],
                'fusion_score_breakdown': debug.get('fusion_score_breakdown', {}),
                'lesion_detection_effect': lesion_effect,
                'fusion_top1_before_detection': lesion_effect.get('fusion_prediction_without_detection'),
                'fusion_top1_after_detection': lesion_effect.get('fusion_prediction_with_detection'),
                'fusion_top1_changed_by_detection': lesion_effect.get('detection_changed_fusion_top1', False),
                'normal_score_before_detection': lesion_effect.get('normal_score_before'),
                'normal_score_after_detection': lesion_effect.get('normal_score_after'),
                'lesion_detection_effect_summary': lesion_effect.get('effect_summary'),
                'lesion_detection_final_effect_summary': lesion_effect.get('final_effect_summary'),
                'lesion_detection_final_decision_route': lesion_effect.get('final_decision_route'),
                'lesion_detected': runtime.get('detection_found', False),
                'lesion_detection_pass': runtime.get('lesion_detection_pass', 'none'),
                'lesion_detected_second_pass': runtime.get('lesion_detected_second_pass', False),
                'lesion_raw_box_count': runtime.get('lesion_raw_box_count', 0),
                'lesion_raw_top_confidence': runtime.get('lesion_raw_top_confidence', 0.0),
                'lesion_filtered_box_count': runtime.get('lesion_filtered_box_count', 0),
                'lesion_detector_conf_threshold': runtime.get('lesion_detector_conf_threshold', 0.0),
                'lesion_detector_input_source': runtime.get('lesion_detector_input_source', 'none'),
                'lesion_detection_attempts': debug.get('lesion_detection_attempts', []),
                'roi_fallback_used': runtime.get('roi_fallback_used', False),
                'pipeline_mode': runtime.get('pipeline_mode', mode),
                'runtime': runtime
            })
            
            # 记录错误样本
            if true_label != pred_label:
                errors.append({
                    'image': img_path,
                    'true_label': true_label,
                    'pred_label': pred_label,
                    'reason': result['reason']
                })
        
        except Exception as e:
            logger.error(f"评估失败 {img_path}: {e}")
            y_true.append(true_label)
            y_pred.append('ERROR')
            results.append({
                'image': os.path.basename(img_path),
                'true_label': true_label,
                'pred_label': 'ERROR',
                'correct': False,
                'reason': str(e),
                'classifier_top1': None,
                'classifier_confidence': None,
                'classifier_top3': [],
                'rag_top1': None,
                'rag_similarity': None,
                'fusion_score_breakdown': {},
                'lesion_detection_effect': {},
                'fusion_top1_before_detection': None,
                'fusion_top1_after_detection': None,
                'fusion_top1_changed_by_detection': False,
                'normal_score_before_detection': None,
                'normal_score_after_detection': None,
                'lesion_detection_effect_summary': None,
                'lesion_detection_final_effect_summary': None,
                'lesion_detection_final_decision_route': None,
                'lesion_detected': False,
                'lesion_detection_pass': 'none',
                'lesion_detected_second_pass': False,
                'lesion_raw_box_count': 0,
                'lesion_raw_top_confidence': 0.0,
                'lesion_filtered_box_count': 0,
                'lesion_detector_conf_threshold': 0.0,
                'lesion_detector_input_source': 'none',
                'lesion_detection_attempts': [],
                'roi_fallback_used': False,
                'pipeline_mode': mode,
                'runtime': {
                    'roi_mask_found': False,
                    'roi_fallback_used': False,
                    'detection_found': False,
                    'lesion_detection_pass': 'none',
                    'lesion_detected_second_pass': False,
                    'lesion_raw_box_count': 0,
                    'lesion_raw_top_confidence': 0.0,
                    'lesion_filtered_box_count': 0,
                    'lesion_detector_conf_threshold': 0.0,
                    'lesion_detector_input_source': 'none',
                    'pipeline_mode': mode,
                    'decision_route': 'error',
                    'used_low_similarity_fallback': False
                }
            })
    
    logger.info("评估完成，生成报告...")
    
    # 计算指标
    accuracy = accuracy_score(y_true, y_pred)
    
    # 获取所有类别
    classes = sorted(list(set(y_true + y_pred)))
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    # 分类报告
    report = classification_report(
        y_true, y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )
    
    # 保存结果
    per_class_metrics = _extract_per_class_metrics(report, classes)
    runtime_stats = _compute_runtime_stats(results)

    _save_evaluation_results(
        output_dir, accuracy, cm, report, classes, results, errors,
        per_class_metrics, runtime_stats, save_errors, mode
    )
    
    # 打印摘要
    logger.info("\n" + "=" * 60)
    logger.info("评估结果摘要")
    logger.info("=" * 60)
    logger.info(f"总样本数: {len(dataset)}")
    logger.info(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"错误样本数: {len(errors)}")
    logger.info("=" * 60)
    
    # 打印每个类别的指标
    logger.info("\n各类别性能:")
    logger.info(f"{'类别':<15} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'样本数':<10}")
    logger.info("-" * 60)
    for cls in classes:
        if cls in report and cls != 'accuracy':
            metrics = report[cls]
            logger.info(
                f"{cls:<15} "
                f"{metrics['precision']:<10.4f} "
                f"{metrics['recall']:<10.4f} "
                f"{metrics['f1-score']:<10.4f} "
                f"{metrics['support']:<10.0f}"
            )

    logger.info("\nROI / Fallback统计:")
    logger.info(
        f"  ROI回退: {runtime_stats['overall']['roi_fallback_count']}/"
        f"{runtime_stats['overall']['total_samples']} "
        f"({runtime_stats['overall']['roi_fallback_rate']:.2%})"
    )
    logger.info(
        f"  未检测到病灶: {runtime_stats['overall']['no_detection_count']}/"
        f"{runtime_stats['overall']['total_samples']} "
        f"({runtime_stats['overall']['no_detection_rate']:.2%})"
    )
    logger.info(
        f"  低相似度融合回退: {runtime_stats['overall']['low_similarity_fallback_count']}/"
        f"{runtime_stats['overall']['total_samples']} "
        f"({runtime_stats['overall']['low_similarity_fallback_rate']:.2%})"
    )
    logger.info(f"  决策路径分布: {runtime_stats['overall']['decision_route_counts']}")
    
    return accuracy, cm, report, errors


def _extract_per_class_metrics(report: dict, classes: list) -> list:
    """提取更易消费的逐类别指标结构。"""
    metrics = []
    for cls in classes:
        if cls in report and cls != 'accuracy':
            metrics.append({
                'class': cls,
                'precision': float(report[cls]['precision']),
                'recall': float(report[cls]['recall']),
                'f1_score': float(report[cls]['f1-score']),
                'support': int(report[cls]['support'])
            })
    return metrics


def _compute_runtime_stats(results: list) -> dict:
    """统计ROI回退、检测缺失和决策回退路径。"""
    total_samples = len(results)
    route_counts = Counter()
    by_true_label = defaultdict(lambda: {
        'samples': 0,
        'roi_fallback_count': 0,
        'no_detection_count': 0,
        'low_similarity_fallback_count': 0,
        'decision_route_counts': Counter()
    })

    roi_fallback_count = 0
    no_detection_count = 0
    low_similarity_fallback_count = 0

    for result in results:
        runtime = result.get('runtime', {})
        true_label = result.get('true_label', 'UNKNOWN')
        route = runtime.get('decision_route', 'unknown')
        roi_fallback = bool(runtime.get('roi_fallback_used', False))
        no_detection = not bool(runtime.get('detection_found', False))
        low_similarity_fallback = bool(runtime.get('used_low_similarity_fallback', False))

        route_counts[route] += 1
        roi_fallback_count += int(roi_fallback)
        no_detection_count += int(no_detection)
        low_similarity_fallback_count += int(low_similarity_fallback)

        by_label = by_true_label[true_label]
        by_label['samples'] += 1
        by_label['roi_fallback_count'] += int(roi_fallback)
        by_label['no_detection_count'] += int(no_detection)
        by_label['low_similarity_fallback_count'] += int(low_similarity_fallback)
        by_label['decision_route_counts'][route] += 1

    by_true_label_stats = {}
    for label, stats in by_true_label.items():
        samples = stats['samples']
        by_true_label_stats[label] = {
            'samples': samples,
            'roi_fallback_count': stats['roi_fallback_count'],
            'roi_fallback_rate': stats['roi_fallback_count'] / samples if samples else 0.0,
            'no_detection_count': stats['no_detection_count'],
            'no_detection_rate': stats['no_detection_count'] / samples if samples else 0.0,
            'low_similarity_fallback_count': stats['low_similarity_fallback_count'],
            'low_similarity_fallback_rate': (
                stats['low_similarity_fallback_count'] / samples if samples else 0.0
            ),
            'decision_route_counts': dict(stats['decision_route_counts'])
        }

    return {
        'overall': {
            'total_samples': total_samples,
            'roi_fallback_count': roi_fallback_count,
            'roi_fallback_rate': roi_fallback_count / total_samples if total_samples else 0.0,
            'no_detection_count': no_detection_count,
            'no_detection_rate': no_detection_count / total_samples if total_samples else 0.0,
            'low_similarity_fallback_count': low_similarity_fallback_count,
            'low_similarity_fallback_rate': (
                low_similarity_fallback_count / total_samples if total_samples else 0.0
            ),
            'decision_route_counts': dict(route_counts)
        },
        'by_true_label': by_true_label_stats
    }


def _save_evaluation_results(
    output_dir: str,
    accuracy: float,
    cm: np.ndarray,
    report: dict,
    classes: list,
    results: list,
    errors: list,
    per_class_metrics: list,
    runtime_stats: dict,
    save_errors: bool,
    mode: str
):
    """保存评估结果"""
    logger = get_logger()
    
    # 1. 保存混淆矩阵图
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=classes, yticklabels=classes
    )
    plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    logger.info(f"混淆矩阵已保存: {cm_path}")

    cm_json_path = os.path.join(output_dir, 'confusion_matrix.json')
    with open(cm_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'labels': classes,
            'matrix': cm.tolist(),
            'accuracy': float(accuracy)
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"混淆矩阵数据已保存: {cm_json_path}")
    
    # 2. 保存分类报告
    report_path = os.path.join(output_dir, 'classification_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"分类报告已保存: {report_path}")

    per_class_path = os.path.join(output_dir, 'per_class_metrics.json')
    with open(per_class_path, 'w', encoding='utf-8') as f:
        json.dump(per_class_metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"逐类别指标已保存: {per_class_path}")

    per_class_csv_path = os.path.join(output_dir, 'per_class_metrics.csv')
    with open(per_class_csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['class', 'precision', 'recall', 'f1_score', 'support']
        )
        writer.writeheader()
        writer.writerows(per_class_metrics)
    logger.info(f"逐类别指标CSV已保存: {per_class_csv_path}")
    
    # 3. 保存详细结果
    results_path = os.path.join(output_dir, 'detailed_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"详细结果已保存: {results_path}")
    
    # 4. 保存错误样本
    if errors:
        errors_path = os.path.join(output_dir, 'error_samples.json')
        with open(errors_path, 'w', encoding='utf-8') as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
        logger.info(f"错误样本已保存: {errors_path}")
        
        # 如果需要，保存错误样本的诊断图
        if save_errors:
            logger.info("正在保存错误样本的诊断结果...")
            # 这里可以重新诊断错误样本并保存可视化结果
    
    # 5. 保存摘要
    runtime_stats_path = os.path.join(output_dir, 'roi_fallback_stats.json')
    with open(runtime_stats_path, 'w', encoding='utf-8') as f:
        json.dump(runtime_stats, f, indent=2, ensure_ascii=False)
    logger.info(f"ROI / Fallback统计已保存: {runtime_stats_path}")

    summary = {
        'mode': mode,
        'total_samples': len(results),
        'accuracy': float(accuracy),
        'error_count': len(errors),
        'error_rate': len(errors) / len(results) if results else 0,
        'classes': classes,
        'per_class_metrics': {
            metric['class']: {
                'precision': metric['precision'],
                'recall': metric['recall'],
                'f1_score': metric['f1_score'],
                'support': metric['support']
            }
            for metric in per_class_metrics
        },
        'runtime_stats': runtime_stats
    }
    
    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"评估摘要已保存: {summary_path}")


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get('log_dir', 'logs'),
        level=config.get('logging.level', 'INFO')
    )
    
    # 加载测试数据集
    dataset = load_test_dataset(args.data)
    
    # 初始化系统
    logger.info("正在初始化 Hyper-Vocal 系统...")
    system = HyperVocalSystem(args.config)
    
    # 评估
    evaluate_model(
        system,
        dataset,
        args.output,
        save_errors=args.save_errors,
        mode=args.mode
    )
    
    logger.info(f"\n✅ 评估完成！结果已保存到: {args.output}")


if __name__ == '__main__':
    main()
