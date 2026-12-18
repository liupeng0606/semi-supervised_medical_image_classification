#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行Global Latent Mixing半监督学习方法

基于论文：Semi-supervised medical image classification with global latent mixing
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import logging
import time

from datasets.data_loader import get_semi_supervised_datasets
from scripts.train_eval import train_model, evaluate_model
from methods.global_latent_mixing import GlobalLatentMixing

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/global_latent_mixing_{time.strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='运行Global Latent Mixing半监督学习方法')
    
    # 数据集配置
    parser.add_argument('--dataset_root', type=str, default='data',
                       help='数据集根目录路径')
    parser.add_argument('--dataset_name', type=str, default='custom',
                       help='数据集名称')
    parser.add_argument('--labeled_ratio', type=float, default=0.1,
                       help='有标签数据的比例')
    parser.add_argument('--labeled_count', type=int, default=None,
                       help='有标签数据的具体数量（优先级高于labeled_ratio）')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载器的工作线程数')
    
    # 模型配置
    parser.add_argument('--num_classes', type=int, default=10,
                       help='分类类别数量')
    parser.add_argument('--latent_dim', type=int, default=4096,
                       help='潜在空间维度')
    parser.add_argument('--lambda_latent', type=float, default=1.0,
                       help='潜在混合损失权重')
    parser.add_argument('--temperature', type=float, default=0.1,
                       help='温度参数')
    parser.add_argument('--mix_prob', type=float, default=0.5,
                       help='执行混合的概率')
    parser.add_argument('--alpha', type=float, default=0.75,
                       help='Beta分布参数')
    
    # 训练配置
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='优化器动量')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                       help='权重衰减')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='使用的设备（cuda或cpu）')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='模型保存目录')
    parser.add_argument('--resume', type=str, default=None,
                       help='从中断处恢复训练的模型路径')
    parser.add_argument('--log_interval', type=int, default=100,
                       help='日志记录间隔')
    
    # 配置文件
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='配置文件路径')
    
    return parser.parse_args()

def load_config(config_path):
    """
    加载配置文件
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    """
    主函数
    """
    # 解析命令行参数
    args = parse_args()
    
    # 加载配置文件
    config = load_config(args.config)
    
    # 更新配置
    config['model']['num_classes'] = args.num_classes
    config['dataset']['root'] = args.dataset_root
    config['dataset']['name'] = args.dataset_name
    config['dataset']['batch_size'] = args.batch_size
    config['dataset']['num_workers'] = args.num_workers
    config['training']['epochs'] = args.epochs
    config['training']['lr'] = args.lr
    config['training']['momentum'] = args.momentum
    config['training']['weight_decay'] = args.weight_decay
    config['training']['device'] = args.device
    config['training']['save_dir'] = args.save_dir
    config['training']['method'] = 'global_latent_mixing'
    
    # 设置有标签数据配置
    if args.labeled_count is not None:
        config['dataset']['labeled_count'] = args.labeled_count
        config['dataset']['labeled_ratio'] = args.labeled_ratio
    else:
        config['dataset']['labeled_ratio'] = args.labeled_ratio
    
    # 更新Global Latent Mixing特定参数
    config['global_latent_mixing']['latent_dim'] = args.latent_dim
    config['global_latent_mixing']['lambda_latent'] = args.lambda_latent
    config['global_latent_mixing']['temperature'] = args.temperature
    config['global_latent_mixing']['mix_prob'] = args.mix_prob
    config['global_latent_mixing']['alpha'] = args.alpha
    
    logger.info(f"配置信息: {config}")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'global_latent_mixing'), exist_ok=True)
    
    # 准备数据集
    logger.info("准备数据集...")
    
    # 数据变换
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 获取数据集
    labeled_dataset, unlabeled_dataset, test_dataset = get_semi_supervised_datasets(
        root_dir=args.dataset_root,
        dataset_name=args.dataset_name,
        labeled_ratio=args.labeled_ratio,
        labeled_count=args.labeled_count,
        train_transform=train_transform,
        test_transform=test_transform
    )
    
    logger.info(f"有标签数据样本数: {len(labeled_dataset)}")
    logger.info(f"无标签数据样本数: {len(unlabeled_dataset)}")
    logger.info(f"测试数据样本数: {len(test_dataset)}")
    
    # 创建数据加载器
    labeled_loader = DataLoader(
        labeled_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 创建模型
    logger.info("创建Global Latent Mixing模型...")
    model = GlobalLatentMixing(
        num_classes=args.num_classes,
        latent_dim=args.latent_dim,
        lambda_latent=args.lambda_latent,
        temperature=args.temperature,
        mix_prob=args.mix_prob,
        alpha=args.alpha
    )
    
    # 移至指定设备
    model = model.to(args.device)
    
    # 创建优化器
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # 创建学习率调度器
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30,
        gamma=0.1
    )
    
    # 恢复训练（如果指定）
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f"加载检查点: {args.resume}")
            checkpoint = torch.load(args.resume)
            
            # 加载模型状态（必选）
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            
            # 加载epoch（如果存在）
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch']
            
            # 加载最佳精度（如果存在）
            if 'dev_accuracy' in checkpoint:
                best_acc = checkpoint['dev_accuracy']
            elif 'best_acc' in checkpoint:
                best_acc = checkpoint['best_acc']
            
            # 尝试加载optimizer状态
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                logger.info("加载optimizer状态")
            else:
                # 尝试从单独的optimizer文件加载
                optimizer_path = args.resume.replace('.pth', '_optimizer.pth')
                if os.path.isfile(optimizer_path):
                    try:
                        optimizer_checkpoint = torch.load(optimizer_path)
                        if 'optimizer_state_dict' in optimizer_checkpoint:
                            optimizer.load_state_dict(optimizer_checkpoint['optimizer_state_dict'])
                            logger.info(f"从单独文件加载optimizer状态: {optimizer_path}")
                    except Exception as e:
                        logger.warning(f"无法加载optimizer状态: {e}")
            
            # 尝试加载scheduler状态（如果存在）
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                logger.info("加载scheduler状态")
            
            logger.info(f"加载完成，从 epoch {start_epoch} 继续训练")
        else:
            logger.error(f"未找到检查点文件: {args.resume}")
    
    # 训练模型
    logger.info("开始训练模型...")
    
    # 定义数据增强函数（用于无标签数据的两次增强）
    def augment_fn(x):
        """对输入样本进行增强"""
        # 弱增强
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(5)
        ])
        
        augmented_x = []
        for img in x:
            # 添加批次维度
            img = img.unsqueeze(0)
            # 应用变换
            augmented = transform(img)
            augmented_x.append(augmented.squeeze(0))
        
        return torch.stack(augmented_x)
    
    # 训练模型
    best_model, history = train_model(
        model=model,
        labeled_loader=labeled_loader,
        unlabeled_loader=unlabeled_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        start_epoch=start_epoch,
        best_acc=best_acc,
        augment_fn=augment_fn
    )
    
    # 在测试集上评估最佳模型
    logger.info("在测试集上评估最佳模型...")
    test_acc = evaluate_model(best_model, test_loader, args.device)
    logger.info(f"测试集准确率: {test_acc:.4f}")
    
    logger.info("训练完成！")

if __name__ == '__main__':
    main()