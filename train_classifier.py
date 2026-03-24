"""
分类模型训练脚本 - 重构版 (Model C)

使用方法:
    python train_classifier.py --data dataset_cls_final --config config.yaml
    python train_classifier.py --data dataset_cls_final --architecture convnext_tiny
    python train_classifier.py --data dataset_cls_final --dry-run
"""
import os
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import numpy as np
import copy

from core.handcrafted_features import (
    FeatureFusionImageFolder,
    FullImageHandcraftedFeatureExtractor,
    requires_handcrafted_features,
)
from core.models import (
    MedCLIPAdapter,
    ConvNeXtTinyClassifier,
    ConvNeXtTinyFeatureFusionClassifier,
    FocalLoss,
)
from utils.config import get_config
from utils.logger import get_logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练分类模型')
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        required=True,
        help='数据集根目录 (包含train和val子文件夹)'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--epochs', '-e',
        type=int,
        default=None,
        help='训练轮数 (覆盖配置文件)'
    )
    
    parser.add_argument(
        '--batch', '-b',
        type=int,
        default=None,
        help='批次大小 (覆盖配置文件)'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='学习率 (覆盖配置文件)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='模型保存路径 (默认根据架构自动选择)'
    )
    
    parser.add_argument(
        '--use-residual',
        action='store_true',
        help='使用残差适配器 (Pro版)'
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='仅验证数据加载和前向传播，不执行训练或保存模型'
    )

    parser.add_argument(
        '--architecture',
        type=str,
        default='convnext_tiny',
        choices=['medclip_adapter', 'convnext_tiny', 'convnext_tiny_feature_fusion'],
        help='分类器架构 (默认: convnext_tiny)'
    )

    parser.add_argument(
        '--no-pretrained',
        action='store_true',
        help='仅对 ConvNeXt 生效：不加载 ImageNet 预训练权重'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=20260322,
        help='随机种子，用于控制训练复现性'
    )
    
    return parser.parse_args()


def build_transforms(config, architecture: str):
    """根据架构构建训练/验证变换。"""
    aug_config = config.get('augmentation.classifier', {})
    image_size = int(config.get('model.image_size', 224))

    if architecture in {'convnext_tiny', 'convnext_tiny_feature_fusion'}:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    else:
        mean = (0.481, 0.457, 0.408)
        std = (0.268, 0.261, 0.275)

    return {
        'train': transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(aug_config.get('rotation', 20)),
            transforms.ColorJitter(
                brightness=aug_config.get('brightness', 0.2),
                contrast=aug_config.get('contrast', 0.2),
                saturation=aug_config.get('saturation', 0.2),
                hue=aug_config.get('hue', 0.05)
            ),
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=tuple(aug_config.get('gaussian_blur_sigma', [0.1, 2.0]))
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
        'val': transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
    }


def set_random_seed(seed: int):
    """设置训练随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_dataloaders(data_dir: str, config, architecture: str, seed: int = 20260322):
    """
    创建数据加载器
    
    Args:
        data_dir: 数据集目录
        config: 配置对象
    
    Returns:
        (dataloaders, num_classes)
    """
    logger = get_logger()
    
    data_transforms = build_transforms(config, architecture)
    
    # 加载数据集
    if requires_handcrafted_features(architecture):
        image_datasets = {
            x: FeatureFusionImageFolder(
                os.path.join(data_dir, x),
                data_transforms[x],
                config_path=config.config_path
            )
            for x in ['train', 'val']
        }
    else:
        image_datasets = {
            x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
            for x in ['train', 'val']
        }

    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    
    # 计算类别权重（用于加权采样）
    targets = image_datasets['train'].targets
    class_counts = np.bincount(targets)
    
    # 打印类别分布
    logger.info("训练集类别分布:")
    for i, (cls_name, count) in enumerate(zip(class_names, class_counts)):
        logger.info(f"  {cls_name}: {count}")
    
    # 计算不平衡比例
    max_count = class_counts.max()
    min_count = class_counts.min()
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    logger.info(f"不平衡比例: {imbalance_ratio:.1f}:1")
    
    if imbalance_ratio > 10:
        logger.warning("⚠️  类别严重不平衡！建议使用数据增强")
    
    class_weights = 1. / class_counts
    sample_weights = class_weights[targets]
    
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(seed)

    sampler = WeightedRandomSampler(
        sample_weights,
        len(sample_weights),
        replacement=True,
        generator=sampler_generator
    )
    
    batch_size = config.get('model.batch_size', 32)
    
    dataloaders = {
        'train': DataLoader(
            image_datasets['train'],
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0
        ),
        'val': DataLoader(
            image_datasets['val'],
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
    }
    
    logger.info(f"数据集加载完成:")
    logger.info(f"  训练集: {len(image_datasets['train'])} 张")
    logger.info(f"  验证集: {len(image_datasets['val'])} 张")
    logger.info(f"  类别数: {num_classes}")
    logger.info(f"  类别: {class_names}")
    logger.info(f"  类别分布: {class_counts.tolist()}")
    
    return dataloaders, num_classes


def unpack_batch(batch, device: torch.device):
    """统一解包普通分类器和特征融合分类器的batch。"""
    if len(batch) == 3:
        inputs, handcrafted_features, labels = batch
        return inputs.to(device), handcrafted_features.to(device), labels.to(device)

    inputs, labels = batch
    return inputs.to(device), None, labels.to(device)


def run_model_forward(model: nn.Module, inputs: torch.Tensor, handcrafted_features: torch.Tensor = None):
    if handcrafted_features is not None:
        return model(inputs, handcrafted_features)
    return model(inputs)


def train_model(
    model: nn.Module,
    dataloaders: dict,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    num_epochs: int,
    device: torch.device,
    save_path: str
):
    """
    训练模型
    
    Args:
        model: 模型
        dataloaders: 数据加载器
        criterion: 损失函数
        optimizer: 优化器
        scheduler: 学习率调度器
        num_epochs: 训练轮数
        device: 设备
        save_path: 模型保存路径
    
    Returns:
        最佳模型权重
    """
    logger = get_logger()
    
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    logger.section("开始训练")
    
    for epoch in range(num_epochs):
        logger.info(f'Epoch {epoch + 1}/{num_epochs}')
        logger.info('-' * 40)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0
            
            for batch in dataloaders[phase]:
                inputs, handcrafted_features, labels = unpack_batch(batch, device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    _, outputs = run_model_forward(model, inputs, handcrafted_features)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train' and scheduler is not None:
                scheduler.step()
            
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            
            logger.info(f'{phase:5s} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            # 保存最佳模型
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), save_path)
                logger.info(f'   🌟 新纪录! 验证准确率: {best_acc:.4f}')
        
        logger.info('')
    
    logger.info(f'训练完成！最佳验证准确率: {best_acc:.4f}')
    logger.info(f'模型已保存: {save_path}')
    
    return best_model_wts


def run_dry_run(
    model: nn.Module,
    dataloaders: dict,
    criterion: nn.Module,
    device: torch.device
):
    """执行真正的训练干跑，仅跑一个batch验证训练链路。"""
    logger = get_logger()
    logger.section("Dry Run")

    summary = {}

    for phase in ['train', 'val']:
        batch_iter = iter(dataloaders[phase])
        try:
            batch = next(batch_iter)
        except StopIteration as exc:
            raise ValueError(f"{phase} 数据加载器为空，无法执行 dry-run") from exc

        inputs, handcrafted_features, labels = unpack_batch(batch, device)

        model.eval()
        with torch.no_grad():
            features, outputs = run_model_forward(model, inputs, handcrafted_features)
            loss = criterion(outputs, labels)
            preds = torch.argmax(outputs, dim=1)

        phase_summary = {
            'batch_shape': list(inputs.shape),
            'feature_shape': list(features.shape),
            'logit_shape': list(outputs.shape),
            'label_shape': list(labels.shape),
            'loss': float(loss.item()),
            'unique_preds': sorted(preds.cpu().unique().tolist())
        }
        summary[phase] = phase_summary

        logger.info(
            f"{phase:5s} batch={phase_summary['batch_shape']} "
            f"features={phase_summary['feature_shape']} "
            f"logits={phase_summary['logit_shape']} "
            f"loss={phase_summary['loss']:.4f} "
            f"preds={phase_summary['unique_preds']}"
        )

    logger.info("Dry-run 完成：已验证数据加载、模型前向传播和损失计算，未执行反向传播或保存模型。")
    return summary


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get('log_dir', 'logs'),
        level=config.get('logging.level', 'INFO')
    )
    set_random_seed(args.seed)
    logger.info(f"随机种子: {args.seed}")
    
    # 训练参数（命令行参数优先）
    train_config = config.get('training', {})
    epochs = args.epochs or train_config.get('epochs', 60)
    lr = args.lr or train_config.get('learning_rate', 1e-4)
    weight_decay = train_config.get('weight_decay', 1e-3)
    
    if args.batch:
        config.set('model.batch_size', args.batch)
    
    output_path = args.output
    if output_path is None:
        if args.architecture == 'convnext_tiny_feature_fusion':
            output_path = (
                config.paths.get('full_image_convnext_feature_fusion')
                or 'best_convnext_tiny_feature_fusion.pth'
            )
        elif args.architecture == 'convnext_tiny':
            output_path = (
                config.paths.get('primary_classifier')
                or config.paths.get('full_image_convnext')
                or 'best_convnext_tiny_full_image.pth'
            )
        else:
            output_path = (
                config.paths.get('full_image_medclip')
                or config.paths.get('model_c')
                or 'best_medclip_adapter.pth'
            )

    # 设备
    device_name = config.get('model.device', 'cuda')
    device = torch.device(
        device_name if torch.cuda.is_available() and device_name == 'cuda' else 'cpu'
    )
    logger.info(f"使用设备: {device}")
    
    # 加载数据
    dataloaders, num_classes = get_dataloaders(args.data, config, args.architecture, seed=args.seed)
    
    # 创建模型
    logger.info("创建模型...")
    dropout = train_config.get('classifier', {}).get('dropout', 0.3)

    if args.architecture == 'convnext_tiny_feature_fusion':
        handcrafted_dim = FullImageHandcraftedFeatureExtractor(config.config_path).feature_dim
        model = ConvNeXtTinyFeatureFusionClassifier(
            num_classes,
            handcrafted_dim=handcrafted_dim,
            dropout=dropout,
            pretrained=not args.no_pretrained,
            handcrafted_hidden_dim=int(config.get('feature_fusion.handcrafted_hidden_dim', 64)),
            fusion_hidden_dim=int(config.get('feature_fusion.fusion_hidden_dim', 256))
        ).to(device)
        logger.info(
            f"模型类型: ConvNeXt-Tiny + Handcrafted Fusion ({'ImageNet预训练' if not args.no_pretrained else '随机初始化'})"
        )
    elif args.architecture == 'convnext_tiny':
        model = ConvNeXtTinyClassifier(
            num_classes,
            dropout=dropout,
            pretrained=not args.no_pretrained
        ).to(device)
        logger.info(
            f"模型类型: ConvNeXt-Tiny ({'ImageNet预训练' if not args.no_pretrained else '随机初始化'})"
        )
    else:
        model_name = config.get('model.clip_model_name')
        model = MedCLIPAdapter(
            num_classes,
            model_name=model_name,
            dropout=dropout,
            use_residual=args.use_residual,
            clip_local_path=config.get('model.clip_local_path'),
            clip_prefer_local=config.get('model.clip_prefer_local', False),
            clip_local_files_only=config.get('model.clip_local_files_only', False),
            clip_use_safetensors=config.get('model.clip_use_safetensors', True),
            clip_cache_dir=config.get('model.clip_cache_dir')
        ).to(device)
        logger.info(f"模型类型: {'Residual Adapter (Pro)' if args.use_residual else 'Standard Adapter'}")
    
    # 损失函数
    focal_gamma = train_config.get('classifier', {}).get('focal_loss_gamma', 2.0)
    criterion = FocalLoss(gamma=focal_gamma)
    logger.info(f"损失函数: Focal Loss (gamma={focal_gamma})")
    
    # 优化器
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    logger.info(f"优化器: AdamW (lr={lr}, weight_decay={weight_decay})")
    
    # 学习率调度器
    scheduler_config = train_config.get('classifier', {})
    t0 = scheduler_config.get('scheduler_t0', 10)
    t_mult = scheduler_config.get('scheduler_tmult', 2)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=t0, T_mult=t_mult
    )
    logger.info(f"学习率调度: CosineAnnealingWarmRestarts (T_0={t0}, T_mult={t_mult})")
    logger.info(f"输出路径: {output_path}")

    if args.dry_run:
        run_dry_run(model, dataloaders, criterion, device)
        return
    
    # 训练
    train_model(
        model,
        dataloaders,
        criterion,
        optimizer,
        scheduler,
        epochs,
        device,
        output_path
    )


if __name__ == '__main__':
    main()
