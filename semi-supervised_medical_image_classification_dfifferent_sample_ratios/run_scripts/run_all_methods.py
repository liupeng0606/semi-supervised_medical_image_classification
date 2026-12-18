import os
import sys
import argparse
from run_mean_teacher import run_mean_teacher
from run_mixmatch import run_mixmatch
from run_fixmatch import run_fixmatch
from run_vat import run_vat
from run_batch_nuclear_norm import run_batch_nuclear_norm
from run_global_latent_mixing import run_global_latent_mixing
from run_deep_virtual_adversarial_self_training import run_deep_virtual_adversarial_self_training
from run_pseudo_label import run_pseudo_label

def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='半监督学习方法运行脚本')
    parser.add_argument('--method', type=str, required=True, 
                        choices=['mean_teacher', 'mixmatch', 'fixmatch', 'vat', 'batch_nuclear_norm', 'global_latent_mixing', 'deep_virtual_adversarial_self_training', 'pseudo_label'],
                        help='选择要运行的半监督学习方法')
    parser.add_argument('--dataset_root', type=str, default=None,
                        help='数据集根目录路径')
    parser.add_argument('--labeled_ratio', type=float, default=0.1,
                        help='有标签数据的比例')
    parser.add_argument('--labeled_count', type=int, default=None,
                        help='有标签数据的数量')
    parser.add_argument('--config_path', type=str, default='../configs/config.yaml',
                        help='配置文件路径')
    
    # Mean Teacher 特定参数
    parser.add_argument('--alpha', type=float, default=None,
                        help='Mean Teacher中的EMA参数（用于mean_teacher方法）')
    
    # MixMatch 特定参数
    parser.add_argument('--mixmatch_T', type=float, default=0.5,
                        help='MixMatch中的温度参数（用于mixmatch方法）')
    parser.add_argument('--mixmatch_K', type=int, default=2,
                        help='MixMatch中每个无标签样本的增强次数（用于mixmatch方法）')
    parser.add_argument('--mixmatch_alpha', type=float, default=0.75,
                        help='MixMatch中的Beta分布参数（用于mixmatch方法）')
    
    # FixMatch 特定参数
    parser.add_argument('--threshold', type=float, default=0.95,
                        help='FixMatch中的置信度阈值（用于fixmatch方法）')
    parser.add_argument('--fixmatch_T', type=float, default=1.0,
                        help='FixMatch中的温度参数（用于fixmatch方法）')
    
    # VAT 特定参数
    parser.add_argument('--xi', type=float, default=1e-6,
                        help='VAT中的扰动参数（用于vat方法）')
    parser.add_argument('--epsilon', type=float, default=1.0,
                        help='VAT中的扰动大小（用于vat方法）')
    parser.add_argument('--ip', type=int, default=1,
                        help='VAT中的幂迭代次数（用于vat方法）')
    
    # Batch Nuclear-norm Maximization 特定参数
    parser.add_argument('--lambda_nn', type=float, default=0.1,
                        help='核范数损失的权重（用于batch_nuclear_norm方法）')
    parser.add_argument('--bnn_temperature', type=float, default=1.0,
                        help='温度参数（用于batch_nuclear_norm方法）')
    
    # Global Latent Mixing 特定参数
    parser.add_argument('--latent_dim', type=int, default=4096,
                        help='Global Latent Mixing: 潜在空间维度')
    parser.add_argument('--lambda_latent', type=float, default=1.0,
                        help='Global Latent Mixing: 潜在混合损失权重')
    parser.add_argument('--glm_temperature', type=float, default=0.1,
                        help='Global Latent Mixing: 温度参数')
    parser.add_argument('--mix_prob', type=float, default=0.5,
                        help='Global Latent Mixing: 执行混合的概率')
    parser.add_argument('--alpha', type=float, default=0.75,
                        help='Global Latent Mixing: Beta分布参数')
    # Deep Virtual Adversarial Self-training 特定参数
    parser.add_argument('--lambda_adv', type=float, default=1.0,
                        help='Deep VAT: 对抗损失权重')
    parser.add_argument('--lambda_cons', type=float, default=0.5,
                        help='Deep VAT: 一致性损失权重')
    parser.add_argument('--xi', type=float, default=1e-6,
                        help='Deep VAT: 小扰动参数')
    parser.add_argument('--eps', type=float, default=1.0,
                        help='Deep VAT: 对抗扰动大小限制')
    parser.add_argument('--ip', type=int, default=1,
                        help='Deep VAT: 迭代次数')
    parser.add_argument('--threshold', type=float, default=0.95,
                        help='Deep VAT: 伪标签置信度阈值')
    
    # Pseudo-Label 特定参数
    parser.add_argument('--temperature_pl', type=float, default=1.0,
                        help='Pseudo-Label中的温度参数（用于pseudo_label方法）')
    parser.add_argument('--threshold_pl', type=float, default=0.9,
                        help='Pseudo-Label中的置信度阈值（用于pseudo_label方法）')
    parser.add_argument('--lambda_u_pl', type=float, default=1.0,
                        help='Pseudo-Label中的无标签损失权重（用于pseudo_label方法）')
    
    # 通用参数
    parser.add_argument('--lambda_u', type=float, default=None,
                        help='无标签损失权重')
    
    return parser.parse_args()

def main():
    """
    主函数，根据参数运行相应的半监督学习方法
    """
    args = parse_args()
    
    print(f"运行 {args.method} 半监督学习方法")
    if args.labeled_count is not None:
        print(f"有标签数据数量: {args.labeled_count}")
    else:
        print(f"有标签数据比例: {args.labeled_ratio}")
    if args.dataset_root:
        print(f"数据集路径: {args.dataset_root}")
    
    # 根据选择的方法运行相应的函数
    if args.method == 'mean_teacher':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_mean_teacher(**kwargs)
    elif args.method == 'mixmatch':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root,
            'T': args.mixmatch_T,
            'K': args.mixmatch_K,
            'alpha': args.mixmatch_alpha,
            'lambda_u': args.lambda_u if args.lambda_u is not None else 100
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_mixmatch(**kwargs)
    elif args.method == 'fixmatch':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root,
            'threshold': args.threshold,
            'T': args.fixmatch_T,
            'lambda_u': args.lambda_u if args.lambda_u is not None else 1.0
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_fixmatch(**kwargs)
    elif args.method == 'vat':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root,
            'xi': args.xi,
            'epsilon': args.epsilon,
            'ip': args.ip,
            'lambda_u': args.lambda_u if args.lambda_u is not None else 1.0
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_vat(**kwargs)
    elif args.method == 'batch_nuclear_norm':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root,
            'lambda_nn': args.lambda_nn,
            'temperature': args.bnn_temperature
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_batch_nuclear_norm(**kwargs)
    elif args.method == 'global_latent_mixing':
        os.environ['latent_dim'] = str(args.latent_dim)
        os.environ['lambda_latent'] = str(args.lambda_latent)
        os.environ['temperature'] = str(args.glm_temperature)
        os.environ['mix_prob'] = str(args.mix_prob)
        os.environ['alpha'] = str(args.alpha)
        if args.labeled_count is not None:
            os.environ['labeled_count'] = str(args.labeled_count)
        else:
            os.environ['labeled_ratio'] = str(args.labeled_ratio)
        os.environ['config_path'] = args.config_path
        if args.dataset_root:
            os.environ['dataset_root'] = args.dataset_root
        run_global_latent_mixing()
    elif args.method == 'deep_virtual_adversarial_self_training':
        os.environ['latent_dim'] = str(args.latent_dim)
        os.environ['lambda_adv'] = str(args.lambda_adv)
        os.environ['lambda_cons'] = str(args.lambda_cons)
        os.environ['xi'] = str(args.xi)
        os.environ['eps'] = str(args.eps)
        os.environ['ip'] = str(args.ip)
        os.environ['threshold'] = str(args.threshold)
        os.environ['alpha'] = str(args.alpha)
        if args.labeled_count is not None:
            os.environ['labeled_count'] = str(args.labeled_count)
        else:
            os.environ['labeled_ratio'] = str(args.labeled_ratio)
        os.environ['config_path'] = args.config_path
        if args.dataset_root:
            os.environ['dataset_root'] = args.dataset_root
        run_deep_virtual_adversarial_self_training()
    elif args.method == 'pseudo_label':
        kwargs = {
            'config_path': args.config_path,
            'dataset_root': args.dataset_root,
            'temperature': args.temperature_pl,
            'threshold': args.threshold_pl,
            'lambda_u': args.lambda_u_pl
        }
        if args.labeled_count is not None:
            kwargs['labeled_count'] = args.labeled_count
        else:
            kwargs['labeled_ratio'] = args.labeled_ratio
        run_pseudo_label(**kwargs)

if __name__ == '__main__':
    main()