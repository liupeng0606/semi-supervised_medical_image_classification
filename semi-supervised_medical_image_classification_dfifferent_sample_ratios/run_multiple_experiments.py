import os
import torch
import numpy as np
import pandas as pd
import yaml
import time
import json
from datetime import datetime

# 导入train_eval中的函数
from scripts.train_eval import load_config, get_model, get_datasets, get_data_loaders, train, evaluate, main as train_eval_main

# 所有可用的半监督学习方法
METHODS = [

    "our_L_25_U_0",
    "our_L_100_U_100",
    "our_L_25_U_25",
    "our_L_25_U_50",
    "our_L_25_U_75",
    "our_L_25_U_100",
    "our_L_50_U_0",
    "our_L_50_U_25",
    "our_L_50_U_50",
    "our_L_50_U_75",
    "our_L_50_U_100",
    "our_L_75_U_0",
    "our_L_75_U_25",
    "our_L_75_U_50",
    "our_L_75_U_75",
    "our_L_75_U_100",
    "our_L_100_U_0",
    "our_L_100_U_25",
    "our_L_100_U_50",
    "our_L_100_U_75"
]

# 种子列表：每个种子对应一次独立运行
# 可以通过命令行 --seeds 参数覆盖
SEEDS = [42, 123, 456, 789, 1024, 2048, 3072, 4096, 5120, 6144]

# 实验配置
NUM_RUNS = len(SEEDS)  # 每种方法运行的次数（等于种子数量）
CONFIG_PATH = 'configs/config.yaml'
RESULTS_DIR = 'results/multiple_runs'

# 添加时间戳到结果文件名
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
CSV_FILE = os.path.join(RESULTS_DIR, f'average_results_{timestamp}.csv')
CSV_SUMMARY_FILE = os.path.join(RESULTS_DIR, 'average_results_latest.csv')  # 始终指向最新结果

# 测试模式标志（在实际运行时设为False）
TEST_MODE = False  # 设置为True可以进行快速测试

# 确保结果目录存在
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment(method, seed, dataset_root=None, labeled_count=None):
    """
    运行一次特定方法的实验（使用指定种子）
    
    Args:
        method: 半监督学习方法名称
        seed: 随机种子
        dataset_root: 数据集路径（可选）
        labeled_count: 有标签数据数量（可选）
    Returns:
        test_metrics: 测试集评估指标（包含最佳模型路径）
    """
    print(f"\n=== 开始运行实验: {method}, seed={seed} ===")
    print(f"数据集路径: {dataset_root or '默认路径'}")
    print(f"有标签数据数量: {labeled_count or '默认数量'}")
    
    # 训练模型并获取测试指标
    start_time = time.time()
    
    # 获取脚本所在目录的绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"当前脚本目录: {script_dir}")
    
    # 定义配置文件的绝对路径
    abs_config_path = os.path.join(script_dir, CONFIG_PATH)
    print(f"配置文件绝对路径: {abs_config_path}")
    
    # 定义临时配置文件的绝对路径（每个seed独立一份，避免覆盖）
    abs_temp_config_path = os.path.join(script_dir, f'configs/{method}_seed{seed}.yaml')
    print(f"临时配置文件绝对路径: {abs_temp_config_path}")
    
    # 加载并修改配置文件
    print(f"正在加载和修改配置文件: {abs_config_path}")
    config = load_config(abs_config_path)

    config['training']['method'] = method.split("_")[0]
    config['training']['full_method'] = method
    
    # 设置随机种子到配置中（train_eval.py会读取并使用）
    config['seed'] = seed
    
    # 如果指定了数据集路径，更新配置
    if dataset_root:
        config['dataset']['root_dir'] = dataset_root

    config['dataset']['labeled_ratio'] = float(int(method.split("_")[2]) / 100)
    config['dataset']['unlabeled_ratio'] = float(int(method.split("_")[-1]) / 100)


    print(f"labeled_ratio: {config['dataset']['labeled_ratio']}")
    print(f"unlabeled_ratio: {config['dataset']['unlabeled_ratio']}")

    if method == "deep_virtual_adversarial_self_training":
        config['dataset']['batch_size'] = 50

    config['dataset']['batch_size'] = 50
    
    # 临时保存修改后的配置
    print(f"正在保存临时配置到: {abs_temp_config_path}")
    with open(abs_temp_config_path, 'w') as f:
        yaml.dump(config, f)
    
    # 调用train_eval.py的main函数
    import sys
    original_argv = sys.argv.copy()
    
    # 保存当前工作目录
    original_cwd = os.getcwd()
    print(f"当前工作目录: {original_cwd}")
    
    # 切换到scripts目录，因为train_eval.py在那里
    scripts_dir = os.path.join(script_dir, 'scripts')
    print(f"切换到scripts目录: {scripts_dir}")
    os.chdir(scripts_dir)
    
    
    # 调用main函数，获取返回的测试指标
    print(f"正在调用train_eval_main()函数...")
    test_metrics = train_eval_main(abs_temp_config_path)
    
    # 恢复原始工作目录
    print(f"恢复原始工作目录: {original_cwd}")
    os.chdir(original_cwd)
    
    
    end_time = time.time()
    print(f"实验完成，耗时: {end_time - start_time:.2f}秒")
    print(f"最终指标: {test_metrics}")
    print(f"=== 实验结束: {method}, seed={seed} ===\n")
    
    return test_metrics


def run_method(method, seeds, dataset_root=None, labeled_count=None):
    """
    对特定方法使用多个种子运行多次实验
    
    Args:
        method: 半监督学习方法名称
        seeds: 种子列表
        dataset_root: 数据集路径（可选）
        labeled_count: 有标签数据数量（可选）
    
    Returns:
        avg_metrics: 平均指标
        all_metrics: 所有运行的指标
    """
    
    print(f"\n{'='*80}")
    print(f"Method: {method}")
    if dataset_root:
        print(f"Using dataset root: {dataset_root}")
    if labeled_count is not None:
        print(f"Using labeled count: {labeled_count}")
    print(f"Seeds: {seeds}")
    print(f"{'='*80}")
    
    all_metrics = []
    
    for seed in seeds:
        print(f"\n>>>>> Running with seed={seed} <<<<<")
        test_metrics = run_experiment(method, seed, dataset_root, labeled_count)
        all_metrics.append(test_metrics)
    
    # 计算平均指标
    if all_metrics:
        print(f"\n{'='*80}")
        print(f"Method {method} - 汇总 {len(all_metrics)} 次运行结果:")
        avg_metrics = {}
        for key in all_metrics[0]:
            if key != 'best_model_path':
                values = [m[key] for m in all_metrics if key in m and m[key] is not None]
                if values:
                    avg_val = np.mean(values)
                    std_val = np.std(values)
                    avg_metrics[key] = avg_val
                    print(f"  {key}: 平均={avg_val:.4f}, 标准差={std_val:.4f}, 各次={[f'{v:.4f}' for v in values]}")
        print(f"{'='*80}")
        
        return avg_metrics, all_metrics
    else:
        return {}, []


def main():
   
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description='Run multiple experiments for semi-supervised learning methods')
    parser.add_argument('--test', default=False, help='Run in test mode (only one method, one run)')
    parser.add_argument('--method', type=str, default="None", help='Specific method to run (in test mode)')
    parser.add_argument('--runs', type=int, default=10, help='Number of runs per method')
    parser.add_argument('--seeds', type=str, default=None, help='Comma-separated seed list, e.g. "42,123,456"')
    parser.add_argument('--dataset_root', type=str, help='Dataset root directory path')
    parser.add_argument('--labeled_count', type=int, default=None, help='Number of labeled samples')
    args = parser.parse_args()
    
    # 确定是否使用测试模式
    test_mode = TEST_MODE or args.test
    dataset_root = args.dataset_root
    labeled_count = args.labeled_count
    
    # 确定种子列表
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(',')]
    elif test_mode:
        seeds = [42]  # 测试模式只用一个种子
    else:
        seeds = SEEDS
    
    print(f"使用种子列表: {seeds}")
    print(f"种子数量: {len(seeds)}")
    
    if dataset_root:
        print(f"Using custom dataset root: {dataset_root}")
    if labeled_count is not None:
        print(f"Using labeled count: {labeled_count}")

    # 对每种方法运行多次实验
    for method in METHODS:
        if test_mode and args.method != "None" and args.method != method:
            continue
        run_method(method, seeds, dataset_root, labeled_count)
    
    return 0



if __name__ == '__main__':
    main()