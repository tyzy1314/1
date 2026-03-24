"""
RAG知识库构建脚本 - 重构版

使用方法:
    python legacy/roi_yolo_pipeline/build_rag_db_refactored.py --data dataset_cls_final/train
    python legacy/roi_yolo_pipeline/build_rag_db_refactored.py --data dataset_cls_final/train --config config.yaml
"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import argparse
import torch
import numpy as np
import faiss
import pickle
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from core.models import MedCLIPAdapter
from utils.config import get_config
from utils.logger import get_logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='构建RAG知识库')
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        required=True,
        help='训练集路径 (用于构建知识库)'
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        default=None,
        help='模型权重路径 (默认从配置文件读取)'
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
        default=None,
        help='数据库保存路径 (默认从配置文件读取)'
    )
    
    parser.add_argument(
        '--batch', '-b',
        type=int,
        default=32,
        help='批次大小'
    )
    
    return parser.parse_args()


def build_database(
    data_dir: str,
    model_path: str,
    output_path: str,
    config,
    batch_size: int = 32
):
    """
    构建RAG知识库
    
    Args:
        data_dir: 数据集目录
        model_path: 模型权重路径
        output_path: 输出路径
        config: 配置对象
        batch_size: 批次大小
    """
    logger = get_logger()
    
    logger.section("构建RAG知识库")
    
    # 设备
    device_name = config.get('model.device', 'cuda')
    device = torch.device(
        device_name if torch.cuda.is_available() and device_name == 'cuda' else 'cpu'
    )
    logger.info(f"使用设备: {device}")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
    ])
    
    # 加载数据集
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据集不存在: {data_dir}")
    
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    class_names = dataset.classes
    logger.info(f"数据集: {len(dataset)} 张图片")
    logger.info(f"类别: {class_names}")
    
    # 加载模型
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型不存在: {model_path}")
    
    logger.info(f"加载模型: {model_path}")
    model_name = config.get('model.clip_model_name')
    num_classes = len(class_names)
    
    model = MedCLIPAdapter(
        num_classes,
        model_name=model_name,
        clip_local_path=config.get('model.clip_local_path'),
        clip_prefer_local=config.get('model.clip_prefer_local', False),
        clip_local_files_only=config.get('model.clip_local_files_only', False),
        clip_use_safetensors=config.get('model.clip_use_safetensors', True),
        clip_cache_dir=config.get('model.clip_cache_dir')
    ).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # 提取特征
    logger.info("提取特征...")
    all_features = []
    all_labels = []
    all_paths = [s[0] for s in dataset.samples]
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="提取特征"):
            inputs = inputs.to(device)
            
            # 提取特征
            features = model.extract_features(inputs)
            
            # 归一化（关键！）
            features = features / features.norm(p=2, dim=1, keepdim=True)
            
            all_features.append(features.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.array(all_labels)
    
    logger.info(f"特征提取完成，维度: {all_features.shape}")
    
    # 构建FAISS索引
    d = all_features.shape[1]
    logger.info(f"构建FAISS索引 (维度: {d})...")
    
    # 使用内积索引（因为特征已归一化，内积等价于余弦相似度）
    index = faiss.IndexFlatIP(d)
    index.add(all_features)
    
    logger.info(f"索引构建完成，共 {index.ntotal} 条记录")
    
    # 保存数据库
    db_data = {
        "index": index,
        "labels": all_labels,
        "classes": class_names,
        "paths": all_paths,
        "feature_dim": d
    }
    
    with open(output_path, "wb") as f:
        pickle.dump(db_data, f)
    
    logger.info(f"✅ 知识库已保存: {output_path}")
    
    # 验证
    logger.info("\n验证知识库...")
    test_query = all_features[0:1]
    D, I = index.search(test_query, 5)
    logger.info(f"测试检索 Top-5 相似度: {D[0]}")
    logger.info(f"测试检索 Top-5 类别: {[class_names[all_labels[i]] for i in I[0]]}")


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get('log_dir', 'logs'),
        level=config.get('logging.level', 'INFO')
    )
    
    # 模型路径
    model_path = args.model or config.paths.get('model_c')
    if not model_path:
        logger.error("请指定模型路径 (--model 或在配置文件中设置)")
        return
    
    # 输出路径
    output_path = args.output or config.paths.get('rag_database', 'rag_database.pkl')
    
    # 构建数据库
    build_database(
        args.data,
        model_path,
        output_path,
        config,
        batch_size=args.batch
    )


if __name__ == '__main__':
    main()
