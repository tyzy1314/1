"""
Hyper-Vocal 推理主程序 - 重构版

使用方法:
    python legacy/roi_yolo_pipeline/inference_refactored.py --image path/to/image.jpg
    python legacy/roi_yolo_pipeline/inference_refactored.py --image path/to/image.jpg --config custom_config.yaml
    python legacy/roi_yolo_pipeline/inference_refactored.py --batch path/to/folder --output results
"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import argparse
from pathlib import Path
from legacy.roi_yolo_pipeline.core.inference_system import HyperVocalSystem
from utils.logger import get_logger
from utils.config import get_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Hyper-Vocal 声带病变诊断系统')
    
    parser.add_argument(
        '--image', '-i',
        type=str,
        help='单张图片路径'
    )
    
    parser.add_argument(
        '--batch', '-b',
        type=str,
        help='批量处理文件夹路径'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='配置文件路径 (默认: config.yaml)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='输出目录 (默认: 从配置文件读取)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='不保存可视化结果'
    )
    
    return parser.parse_args()


def diagnose_single_image(
    system: HyperVocalSystem,
    img_path: str,
    output_dir: str = None,
    save_result: bool = True
):
    """诊断单张图片"""
    logger = get_logger()
    
    try:
        result = system.diagnose(
            img_path,
            save_result=save_result,
            output_dir=output_dir
        )
        
        # 打印结果摘要
        logger.info("=" * 60)
        logger.info("诊断结果摘要:")
        logger.info(f"  最终诊断: {result['diagnosis']}")
        logger.info(f"  决策依据: {result['reason']}")
        logger.info(f"  检测结果: {result['detection']['class']} "
                   f"(置信度: {result['detection']['confidence']:.3f})")
        logger.info(f"  RAG Top1: {result['rag_top1']} "
                   f"(相似度: {result['rag_similarity']:.3f})")
        logger.info("=" * 60)
        
        return result
        
    except Exception as e:
        logger.error(f"诊断失败: {e}")
        raise


def diagnose_batch(
    system: HyperVocalSystem,
    folder_path: str,
    output_dir: str = None,
    save_result: bool = True
):
    """批量诊断"""
    logger = get_logger()
    
    # 支持的图片格式
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # 获取所有图片
    folder = Path(folder_path)
    images = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in image_exts
    ]
    
    if not images:
        logger.warning(f"未找到图片文件: {folder_path}")
        return
    
    logger.info(f"找到 {len(images)} 张图片，开始批量诊断...")
    
    results = []
    success_count = 0
    
    for i, img_path in enumerate(images, 1):
        logger.info(f"\n[{i}/{len(images)}] 处理: {img_path.name}")
        
        try:
            result = system.diagnose(
                str(img_path),
                save_result=save_result,
                output_dir=output_dir
            )
            results.append({
                'image': img_path.name,
                'diagnosis': result['diagnosis'],
                'reason': result['reason']
            })
            success_count += 1
            
        except Exception as e:
            logger.error(f"处理失败 {img_path.name}: {e}")
            results.append({
                'image': img_path.name,
                'diagnosis': 'ERROR',
                'reason': str(e)
            })
    
    # 打印汇总
    logger.info("\n" + "=" * 60)
    logger.info("批量诊断完成")
    logger.info(f"成功: {success_count}/{len(images)}")
    logger.info("=" * 60)
    
    # 打印结果表格
    logger.info("\n诊断结果汇总:")
    logger.info(f"{'图片':<30} {'诊断':<15} {'依据':<30}")
    logger.info("-" * 80)
    for r in results:
        logger.info(f"{r['image']:<30} {r['diagnosis']:<15} {r['reason']:<30}")
    
    return results


def main():
    """主函数"""
    args = parse_args()
    
    # 检查参数
    if not args.image and not args.batch:
        print("错误: 请指定 --image 或 --batch 参数")
        print("使用 --help 查看帮助")
        return
    
    # 加载配置
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get('log_dir', 'logs'),
        level=config.get('logging.level', 'INFO')
    )
    
    # 输出目录
    output_dir = args.output or config.paths.get('output_dir', 'output')
    
    # 初始化系统
    logger.info("正在初始化 Hyper-Vocal 系统...")
    system = HyperVocalSystem(args.config)
    
    # 执行诊断
    if args.image:
        # 单张图片
        if not os.path.exists(args.image):
            logger.error(f"图片不存在: {args.image}")
            return
        
        diagnose_single_image(
            system,
            args.image,
            output_dir,
            save_result=not args.no_save
        )
    
    elif args.batch:
        # 批量处理
        if not os.path.isdir(args.batch):
            logger.error(f"文件夹不存在: {args.batch}")
            return
        
        diagnose_batch(
            system,
            args.batch,
            output_dir,
            save_result=not args.no_save
        )


if __name__ == '__main__':
    main()
