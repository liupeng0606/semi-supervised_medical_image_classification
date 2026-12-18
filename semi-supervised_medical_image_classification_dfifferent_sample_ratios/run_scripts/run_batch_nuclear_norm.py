import os
import sys
import yaml

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.train_eval import train, get_model, get_datasets, get_data_loaders, set_seed
import torch

def run_batch_nuclear_norm(config_path='../configs/config.yaml', dataset_root=None, labeled_ratio=0.1, lambda_nn=0.1, temperature=1.0, xi=1e-6, epsilon=1.0, ip=1, lambda_u=1.0, labeled_count=None):
    """
    运行Batch Nuclear-norm Maximization半监督学习方法
    论文: Towards Discriminability and Diversity: Batch Nuclear-norm Maximization under Label Insufficient Situations
    
    Args:
        config_path: 配置文件路径
        dataset_root: 数据集根目录路径（如果为None，则使用配置文件中的路径）
        labeled_ratio: 有标签数据的比例
        lambda_nn: 核范数损失的权重
        temperature: 温度参数，用于特征归一化
        xi: VAT扰动参数（数值稳定性）
        epsilon: VAT扰动大小
        ip: VAT幂迭代次数
        lambda_u: VAT无标签损失权重
    """
    # 设置随机种子
    set_seed()
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 更新配置
    config['training']['method'] = 'batch_nuclear_norm'
    if dataset_root is not None:
        config['dataset']['root_dir'] = dataset_root
    
    # 设置有标签数据配置
    if labeled_count is not None:
        config['dataset']['labeled_count'] = labeled_count
        config['dataset']['labeled_ratio'] = labeled_ratio
    else:
        config['dataset']['labeled_ratio'] = labeled_ratio
    
    # 更新Batch Nuclear-norm Maximization特定参数（基于VAT）
    config['batch_nuclear_norm']['lambda_nn'] = lambda_nn
    config['batch_nuclear_norm']['temperature'] = temperature
    # VAT相关参数
    config['batch_nuclear_norm']['xi'] = xi  # VAT扰动参数（数值稳定性）
    config['batch_nuclear_norm']['epsilon'] = epsilon  # VAT扰动大小
    config['batch_nuclear_norm']['ip'] = ip  # VAT幂迭代次数
    config['batch_nuclear_norm']['lambda_u'] = lambda_u  # VAT无标签损失权重
    
    # 设置设备
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 加载数据集
    print('Loading datasets...')
    datasets = get_datasets(
        root_dir=config['dataset']['root_dir'],
        train_dir=config['dataset']['train_dir'],
        dev_dir=config['dataset']['dev_dir'],
        test_dir=config['dataset']['test_dir'],
        img_size=config['dataset']['img_size'],
        labeled_ratio=config['dataset']['labeled_ratio'],
        labeled_count=config['dataset'].get('labeled_count')
    )
    
    # 创建数据加载器
    data_loaders = get_data_loaders(
        datasets,
        batch_size=config['dataset']['batch_size'],
        num_workers=4
    )
    
    # 创建模型
    print(f"Creating Batch Nuclear-norm Maximization model...")
    model = get_model(config)
    model.to(device)
    
    # 开始训练
    train(model, data_loaders, config, device)

if __name__ == '__main__':
    # 可以在这里修改参数
    # 例如：run_batch_nuclear_norm(dataset_root='/path/to/your/dataset', labeled_ratio=0.05, lambda_nn=0.2, xi=1e-6, epsilon=1.0, ip=1, lambda_u=1.0)
    run_batch_nuclear_norm()