import os
import sys
import torch
import numpy as np
import yaml
import argparse

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_eval import train, evaluate
from scripts.data_loader import get_dataloaders
from utils.logger import Logger

def run_pseudo_label(config_path='../configs/config.yaml', dataset_root=None, labeled_ratio=0.1, 
                     temperature=1.0, threshold=0.9, lambda_u=1.0, labeled_count=None):
    """
    运行Pseudo-Label伪标签半监督学习方法
    
    Args:
        config_path: 配置文件路径
        dataset_root: 数据集根目录
        labeled_ratio: 有标签数据比例（当labeled_count为None时使用）
        temperature: 温度参数，用于软化预测概率
        threshold: 置信度阈值
        lambda_u: 无标签损失权重
        labeled_count: 有标签数据的数量（优先于labeled_ratio）
    """
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 如果提供了数据集路径，则更新配置
    if dataset_root is not None:
        config['dataset']['root'] = dataset_root
    
    # 设置有标签数据配置
    if labeled_count is not None:
        config['dataset']['labeled_count'] = labeled_count
    config['dataset']['labeled_ratio'] = labeled_ratio
    
    # 设置Pseudo-Label特定参数
    config['pseudo_label'] = {
        'temperature': temperature,
        'threshold': threshold,
        'lambda_u': lambda_u
    }
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建日志记录器
    logger = Logger(config)
    
    # 获取数据加载器
    labeled_loader, unlabeled_loader, test_loader = get_dataloaders(
        dataset_name=config['dataset']['name'],
        root=config['dataset']['root'],
        labeled_ratio=config['dataset']['labeled_ratio'],
        labeled_count=config['dataset'].get('labeled_count'),
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers']
    )
    
    # 设置方法为pseudo_label
    config['method'] = 'pseudo_label'
    
    # 训练模型
    model = train(
        method=config['method'],
        labeled_loader=labeled_loader,
        unlabeled_loader=unlabeled_loader,
        test_loader=test_loader,
        device=device,
        config=config,
        logger=logger
    )
    
    # 评估模型
    final_acc = evaluate(model, test_loader, device)
    logger.log(f'Final test accuracy: {final_acc:.4f}')
    
    return final_acc

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Pseudo-Label Semi-Supervised Learning')
    parser.add_argument('--config_path', type=str, default='../configs/config.yaml',
                        help='Path to the configuration file')
    parser.add_argument('--dataset_root', type=str, default=None,
                        help='Root directory of the dataset')
    parser.add_argument('--labeled_ratio', type=float, default=0.1,
                        help='Ratio of labeled data (0.0-1.0)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature parameter for softmax')
    parser.add_argument('--threshold', type=float, default=0.9,
                        help='Confidence threshold for pseudo-labels')
    parser.add_argument('--lambda_u', type=float, default=1.0,
                        help='Weight for unlabeled loss')
    parser.add_argument('--labeled_count', type=int, default=None,
                        help='Number of labeled data (takes precedence over labeled_ratio)')
    
    args = parser.parse_args()
    
    # 运行Pseudo-Label方法
    run_pseudo_label(
        config_path=args.config_path,
        dataset_root=args.dataset_root,
        labeled_ratio=args.labeled_ratio,
        temperature=args.temperature,
        threshold=args.threshold,
        lambda_u=args.lambda_u,
        labeled_count=args.labeled_count
    )