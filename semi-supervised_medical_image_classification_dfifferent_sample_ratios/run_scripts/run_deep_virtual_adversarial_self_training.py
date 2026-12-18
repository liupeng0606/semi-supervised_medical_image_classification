import os
import sys
import yaml
import argparse
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_eval import train_and_evaluate

def parse_arguments():
    parser = argparse.ArgumentParser(description='Deep Virtual Adversarial Self-training for Semi-supervised Medical Image Classification')
    parser.add_argument('--config_path', type=str, default='configs/config.yaml',
                        help='Path to the configuration file')
    parser.add_argument('--dataset_root', type=str, default='data',
                        help='Root directory of the dataset')
    parser.add_argument('--labeled_ratio', type=float, default=0.1,
                        help='Ratio of labeled data to use (0.0-1.0)')
    parser.add_argument('--labeled_count', type=int, default=None,
                        help='Number of labeled samples to use')
    parser.add_argument('--latent_dim', type=int, default=None,
                        help='Latent dimension size')
    parser.add_argument('--lambda_adv', type=float, default=None,
                        help='Adversarial loss weight')
    parser.add_argument('--lambda_cons', type=float, default=None,
                        help='Consistency loss weight')
    parser.add_argument('--xi', type=float, default=None,
                        help='Small perturbation parameter for VAT')
    parser.add_argument('--eps', type=float, default=None,
                        help='Adversarial perturbation size limit')
    parser.add_argument('--ip', type=int, default=None,
                        help='Number of iterations for VAT')
    parser.add_argument('--threshold', type=float, default=None,
                        help='Confidence threshold for pseudo-labels')
    parser.add_argument('--alpha', type=float, default=None,
                        help='EMA coefficient for teacher model update')
    return parser.parse_args()

def run_deep_virtual_adversarial_self_training(config_path='configs/config.yaml',
                                              dataset_root='data',
                                              labeled_ratio=0.1,
                                              labeled_count=None,
                                              latent_dim=None,
                                              lambda_adv=None,
                                              lambda_cons=None,
                                              xi=None,
                                              eps=None,
                                              ip=None,
                                              threshold=None,
                                              alpha=None):
    # 获取配置路径的绝对路径
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), config_path)
    
    # 读取配置文件
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 更新配置
    config['dataset']['root'] = dataset_root
    config['training']['method'] = 'deep_virtual_adversarial_self_training'
    
    # 设置有标签数据配置
    if labeled_count is not None:
        config['dataset']['labeled_count'] = labeled_count
        config['dataset']['labeled_ratio'] = labeled_ratio
    else:
        config['dataset']['labeled_ratio'] = labeled_ratio
    
    # 更新DVAT特定参数
    if latent_dim is not None:
        config['deep_virtual_adversarial_self_training']['latent_dim'] = latent_dim
    if lambda_adv is not None:
        config['deep_virtual_adversarial_self_training']['lambda_adv'] = lambda_adv
    if lambda_cons is not None:
        config['deep_virtual_adversarial_self_training']['lambda_cons'] = lambda_cons
    if xi is not None:
        config['deep_virtual_adversarial_self_training']['xi'] = xi
    if eps is not None:
        config['deep_virtual_adversarial_self_training']['eps'] = eps
    if ip is not None:
        config['deep_virtual_adversarial_self_training']['ip'] = ip
    if threshold is not None:
        config['deep_virtual_adversarial_self_training']['threshold'] = threshold
    if alpha is not None:
        config['deep_virtual_adversarial_self_training']['alpha'] = alpha
    
    # 创建实验名称
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = f'dvat_lr{labeled_ratio}_{timestamp}'
    
    # 运行训练和评估
    train_and_evaluate(
        config=config,
        experiment_name=experiment_name
    )

if __name__ == '__main__':
    # 从环境变量或命令行参数获取配置
    if len(sys.argv) > 1 and sys.argv[1] != 'run_deep_virtual_adversarial_self_training':
        # 从命令行参数获取
        args = parse_arguments()
        run_deep_virtual_adversarial_self_training(
            config_path=args.config_path,
            dataset_root=args.dataset_root,
            labeled_ratio=args.labeled_ratio,
            labeled_count=args.labeled_count,
            latent_dim=args.latent_dim,
            lambda_adv=args.lambda_adv,
            lambda_cons=args.lambda_cons,
            xi=args.xi,
            eps=args.eps,
            ip=args.ip,
            threshold=args.threshold,
            alpha=args.alpha
        )
    else:
        # 从环境变量获取
        config_path = os.environ.get('config_path', 'configs/config.yaml')
        dataset_root = os.environ.get('dataset_root', 'data')
        labeled_ratio = float(os.environ.get('labeled_ratio', 0.1))
        latent_dim = int(os.environ.get('latent_dim', 128)) if 'latent_dim' in os.environ else None
        lambda_adv = float(os.environ.get('lambda_adv', 1.0)) if 'lambda_adv' in os.environ else None
        lambda_cons = float(os.environ.get('lambda_cons', 0.5)) if 'lambda_cons' in os.environ else None
        xi = float(os.environ.get('xi', 1e-6)) if 'xi' in os.environ else None
        eps = float(os.environ.get('eps', 1.0)) if 'eps' in os.environ else None
        ip = int(os.environ.get('ip', 1)) if 'ip' in os.environ else None
        threshold = float(os.environ.get('threshold', 0.95)) if 'threshold' in os.environ else None
        alpha = float(os.environ.get('alpha', 0.99)) if 'alpha' in os.environ else None
        labeled_count = int(os.environ.get('labeled_count')) if 'labeled_count' in os.environ else None
        
        run_deep_virtual_adversarial_self_training(
            config_path=config_path,
            dataset_root=dataset_root,
            labeled_ratio=labeled_ratio,
            labeled_count=labeled_count,
            latent_dim=latent_dim,
            lambda_adv=lambda_adv,
            lambda_cons=lambda_cons,
            xi=xi,
            eps=eps,
            ip=ip,
            threshold=threshold,
            alpha=alpha
        )