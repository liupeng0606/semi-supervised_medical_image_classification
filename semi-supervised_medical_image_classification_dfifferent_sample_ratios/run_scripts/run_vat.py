import os
import sys
import yaml

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.train_eval import train, get_model, get_datasets, get_data_loaders, set_seed
import torch

def run_vat(config_path='../configs/config.yaml', dataset_root=None, labeled_ratio=0.1, xi=1e-6, epsilon=1.0, ip=1, lambda_u=1.0, labeled_count=None):
    """
    运行VAT (Virtual Adversarial Training)半监督学习方法
    
    Args:
        config_path: 配置文件路径
        dataset_root: 数据集根目录路径（如果为None，则使用配置文件中的路径）
        labeled_ratio: 有标签数据的比例
        xi: 扰动参数
        epsilon: 扰动大小
        ip: 幂迭代次数
        lambda_u: 无标签损失权重
    """
    # 设置随机种子
    set_seed()
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 更新配置
    config['training']['method'] = 'vat'
    if dataset_root is not None:
        config['dataset']['root_dir'] = dataset_root
    
    # 设置有标签数据配置
    if labeled_count is not None:
        config['dataset']['labeled_count'] = labeled_count
        config['dataset']['labeled_ratio'] = labeled_ratio
    else:
        config['dataset']['labeled_ratio'] = labeled_ratio
    
    # 更新VAT特定参数
    config['vat']['xi'] = xi
    config['vat']['epsilon'] = epsilon
    config['vat']['ip'] = ip
    config['vat']['lambda_u'] = lambda_u
    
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
    print(f"Creating VAT model...")
    model = get_model(config)
    model.to(device)
    
    # 开始训练
    train(model, data_loaders, config, device)

if __name__ == '__main__':
    # 可以在这里修改参数
    # 例如：run_vat(dataset_root='/path/to/your/dataset', labeled_ratio=0.05, epsilon=2.0, lambda_u=2.0)
    run_vat()