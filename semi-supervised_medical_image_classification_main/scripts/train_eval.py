import os
import sys
import io
import datetime

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import argparse
from tqdm import tqdm
from sklearn.metrics import recall_score, precision_score, f1_score, cohen_kappa_score
import torch.nn.functional as F


# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入模型和方法
from models.vgg import VGG16Backbone
from methods.mean_teacher import MeanTeacher
from methods.mixmatch import MixMatch
from methods.fixmatch import FixMatch
from methods.vat import VAT
from methods.Our import Our
from methods.supervised import Sup
from methods.batch_nuclear_norm import BatchNuclearNorm
from methods.global_latent_mixing import GlobalLatentMixing
from methods.deep_virtual_adversarial_self_training import DeepVirtualAdversarialSelfTraining
from methods.pseudo_label import PseudoLabel
# 导入数据加载器
from datasets.data_loader import get_datasets, get_data_loaders, AugmentationPipeline


import datetime
now = datetime.datetime.now()
fmt1 = now.strftime("%Y-%m-%d-%H-%M-%S")


# 自定义日志重定向类
class LogRedirector:
    def __init__(self, log_file_path):
        self.terminal = sys.stdout
        self.log_file = open(log_file_path, 'a', encoding='utf-8')
        self.log_file.write(f"\n{'='*80}\n")
        self.log_file.write(f"实验开始时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.log_file.write(f"{'='*80}\n")
        self.log_file.flush()
    
    def write(self, message):
        # 过滤掉tqdm进度条相关的控制字符（避免log文件中出现杂乱字符）
        if '\r' in message or '\x1b[' in message:
            # 进度条信息只输出到终端，不写入log文件
            self.terminal.write(message)
        else:
            # 其他信息同时输出到终端和log文件
            self.terminal.write(message)
            self.log_file.write(message)
            self.log_file.flush()  # 立即写入，避免缓冲
    
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
    
    def close(self):
        self.log_file.write(f"\n{'='*80}\n")
        self.log_file.write(f"实验结束时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.log_file.write(f"{'='*80}\n")
        self.log_file.close()

def load_config(config_path):
    """
    加载配置文件
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def set_seed(seed=42):
    """
    固定所有随机种子，确保实验可复现
    """
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def get_model(config):
    """
    根据配置创建模型
    """
    num_classes = config['model']['num_classes']
    method = config["training"]['method']
    pretrained = config['model']['pretrained']
    
    if method == 'mean_teacher':
        model = MeanTeacher(
            num_classes=num_classes,
            pretrained=pretrained
        )
    elif method == 'mixmatch':

        model = MixMatch(
            num_classes=num_classes,
            pretrained=pretrained
        )

    elif method == 'supervised':
        model = Sup(
            num_classes=8,
            pretrained=pretrained
        )

    elif method == 'fixmatch':

        model = FixMatch(
            num_classes=num_classes,
            pretrained=pretrained
        )
    elif method == 'vat':
        model = VAT(
            num_classes=num_classes,
            pretrained=pretrained
        )

    elif method == 'our':
        model = Our(
            num_classes=8,
            pretrained=pretrained
        )
    elif method == 'batch_nuclear_norm':

        model = BatchNuclearNorm(
            num_classes=num_classes,
            pretrained=pretrained
        )
    elif method == 'global_latent_mixing':
        model = GlobalLatentMixing(
            num_classes=num_classes
        )
    elif method == 'deep_virtual_adversarial_self_training':
        model = DeepVirtualAdversarialSelfTraining(
            num_classes=num_classes,
        )
    elif method == 'pseudo_label':
        model = PseudoLabel(
            num_classes=num_classes,
            pretrained=pretrained,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return model

def train_one_epoch(model, data_loaders, optimizer, config, device, epoch):
    """
    训练一个epoch
    """
    method = config['training']['method']
    labeled_loader = data_loaders['labeled']
    unlabeled_loader = data_loaders['unlabeled']
    
    print(f"开始训练第 {epoch+1} 个epoch，使用 {method} 方法...")
    print(f"标记数据批次数量: {len(labeled_loader)}，无标记数据批次数量: {len(unlabeled_loader)}")
    print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
    
    model.train()
    total_loss = 0
    total_supervised_loss = 0
    total_unsupervised_loss = 0
    
    # 获取迭代器
    labeled_iter = iter(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)
    
    # 确定训练的总步数（以无标签数据加载器为准，因为无标记数据数量更多）
    num_batches = len(unlabeled_loader)
    if method == "supervised":
        num_batches = len(labeled_loader)
    
    # 创建数据增强流水线
    img_size = config['dataset']['img_size']
    aug_pipeline = AugmentationPipeline(img_size)
    
    # 使用tqdm进度条
    progress_bar = tqdm(range(num_batches), desc=f'Epoch {epoch+1}/{config["training"]["epochs"]}')
    
    for batch_idx in progress_bar:
        # 梯度清零
        optimizer.zero_grad()
        
        # 手动处理迭代器重置
        try:
            labeled_inputs, labeled_targets = next(labeled_iter)
        except StopIteration:
            labeled_iter = iter(labeled_loader)
            labeled_inputs, labeled_targets = next(labeled_iter)
        
        if method != "supervised":
            try:
                unlabeled_inputs = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                unlabeled_inputs = next(unlabeled_iter)
        
        # 确保数据正确移动到设备
        labeled_inputs = labeled_inputs.to(device)
        labeled_targets = labeled_targets.to(device)
        
        if method != "supervised":
            unlabeled_inputs = unlabeled_inputs.to(device) if isinstance(unlabeled_inputs, torch.Tensor) else [x.to(device) for x in unlabeled_inputs]
            # 转移到设备（避免重复，优化代码）
            if not isinstance(unlabeled_inputs, list):
                unlabeled_inputs = [unlabeled_inputs]
    
        # 根据不同的方法计算损失
        if method == 'mean_teacher':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs
            )
        elif method == 'mixmatch':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs,
            )
        elif method == 'fixmatch':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs
            )
        elif method == 'vat':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs
            )
        elif method == 'batch_nuclear_norm':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs,
            )
        elif method == 'global_latent_mixing':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs,
            )
        elif method == 'deep_virtual_adversarial_self_training':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs
            )
        elif method == 'pseudo_label':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs,
            )
        elif method == 'our':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets,
                unlabeled_inputs=unlabeled_inputs,
            )

        elif method == 'supervised':
            loss_dict = model.get_loss(
                labeled_inputs=labeled_inputs,
                labeled_targets=labeled_targets
            )
        else:
            # 默认的监督学习损失
            criterion = nn.CrossEntropyLoss()
            outputs = model(labeled_inputs)
            total_loss = criterion(outputs, labeled_targets)
            loss_dict = {
                'total_loss': total_loss,
                'supervised_loss': total_loss,
                'unsupervised_loss': torch.tensor(0.0, device=device)
            }

        # 反向传播，每次batch都更新参数
        loss = loss_dict['total_loss']
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if method == 'mean_teacher':
            model.update()

        
        # 累积损失
        total_loss += loss_dict['total_loss'].item()
        total_supervised_loss += loss_dict['supervised_loss'].item()
        
        if 'consistency_loss' in loss_dict:
            total_unsupervised_loss += loss_dict['consistency_loss'].item()
        elif 'unsupervised_loss' in loss_dict:
            total_unsupervised_loss += loss_dict['unsupervised_loss'].item()
        elif 'vat_loss' in loss_dict:
            total_unsupervised_loss += loss_dict['vat_loss'].item()
        
        # 更新进度条显示（只在终端显示，不写入log）
        avg_total_loss = total_loss / (batch_idx + 1)
        avg_sup_loss = total_supervised_loss / (batch_idx + 1)
        avg_unsup_loss = total_unsupervised_loss / (batch_idx + 1)
        
        progress_bar.set_postfix({
            '总损失': f'{avg_total_loss:.4f}',
            '监督损失': f'{avg_sup_loss:.4f}',
            '无监督损失': f'{avg_unsup_loss:.4f}'
        })
    
    progress_bar.close()
    
    # 打印该epoch的平均损失（写入log文件）
    epoch_avg_loss = total_loss / num_batches
    epoch_avg_sup_loss = total_supervised_loss / num_batches
    epoch_avg_unsup_loss = total_unsupervised_loss / num_batches
    print(f"第 {epoch+1} 个epoch训练完成:")
    print(f"  平均总损失: {epoch_avg_loss:.4f}")
    print(f"  平均监督损失: {epoch_avg_sup_loss:.4f}")
    print(f"  平均无监督损失: {epoch_avg_unsup_loss:.4f}")
    
    return {
        'total_loss': epoch_avg_loss,
        'supervised_loss': epoch_avg_sup_loss,
        'unsupervised_loss': epoch_avg_unsup_loss
    }



def cal_acc(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    accuracy = 100 * correct / total if total > 0 else 0.0
    return accuracy


def cal_mPrecision(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    if len(all_preds) > 0 and len(all_targets) > 0:
        mPrecision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    return mPrecision

def cal_mRecall(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    if len(all_preds) > 0 and len(all_targets) > 0:
        mRecall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    return mRecall

def cal_mF1(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    if len(all_preds) > 0 and len(all_targets) > 0:
        mF1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    return mF1

def cal_Kappa(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    if len(all_preds) > 0 and len(all_targets) > 0:
        Kappa = cohen_kappa_score(all_targets, all_preds)
    return Kappa


def cal_Confidence(model, data_loader, device):
    model.eval()
    all_confidence = []
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                outputs = model.student_model(inputs)
            else:
                outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            confidence, _ = torch.max(probs, dim=1).detach().numpy().tolist()
            all_confidence.extend(confidence)
    return np.array(all_confidence).mean()


def evaluate(model, data_loader, device):
    """
    评估模型性能，计算多种评估指标
    返回: 包含accuracy、mPrecision、mRecall、mF1、Kappa的字典
    """
    print("开始评估模型性能...")
    print(f"数据加载器批次数量: {len(data_loader)}")
    
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    # 使用tqdm进度条
    print("正在评估...")
    with torch.no_grad():
        for inputs, targets in tqdm(data_loader, desc='评估进度'):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # 根据不同的方法获取模型输出
            if hasattr(model, 'model'):
                # MixMatch, FixMatch, VAT
                outputs = model.model(inputs)
            elif hasattr(model, 'student_model'):
                # MeanTeacher，使用学生模型进行评估
                outputs = model.student_model(inputs)
            else:
                # 直接使用模型
                outputs = model(inputs)
            
            _, predicted = torch.max(outputs.data, 1)
            
            # 累计准确率相关统计
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            # 保存所有预测和真实标签用于计算其他指标
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    model.train() 
    # 计算准确率
    accuracy = 100 * correct / total if total > 0 else 0.0
    
    # 确保有足够的数据计算其他指标
    if len(all_preds) > 0 and len(all_targets) > 0:
        # 计算宏平均精确率
        mPrecision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # 计算宏平均召回率
        mRecall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # 计算宏平均F1分数
        mF1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # 计算Cohen's Kappa系数
        try:
            Kappa = cohen_kappa_score(all_targets, all_preds)
        except ValueError:
            print("警告: 无法计算Kappa系数，可能是因为类别数不足")
            Kappa = 0.0
    else:
        print("警告: 没有足够的数据计算评估指标")
        mPrecision = 0.0
        mRecall = 0.0
        mF1 = 0.0
        Kappa = 0.0
    
    # 打印评估结果
    print("评估结果:")
    print(f"  准确率: {accuracy:.2f}%")
    print(f"  宏平均精确率: {mPrecision:.4f}")
    print(f"  宏平均召回率: {mRecall:.4f}")
    print(f"  宏平均F1分数: {mF1:.4f}")
    print(f"  Cohen's Kappa系数: {Kappa:.4f}")
    
    # 返回所有评估指标
    return {
        'accuracy': accuracy,
        'mPrecision': mPrecision,
        'mRecall': mRecall,
        'mF1': mF1,
        'Kappa': Kappa
    }


def test(model, data_loader, device):

    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

    accuracy = cal_acc(model, data_loader, device)
    mPrecision = cal_mPrecision(model, data_loader, device)
    mRecall = cal_mRecall(model, data_loader, device)
    mF1 = cal_mF1(model, data_loader, device)
    Kappa = cal_Kappa(model, data_loader, device)
    # confidence = cal_Confidence(model, data_loader, device)

    print("评估结果:")
    print(f"  准确率: {accuracy:.2f}%")
    print(f"  宏平均精确率: {mPrecision:.4f}")
    print(f"  宏平均召回率: {mRecall:.4f}")
    print(f"  宏平均F1分数: {mF1:.4f}")
    print(f"  Cohen's Kappa系数: {Kappa:.4f}")
    # print(f"  confidence: {confidence:.4f}")


    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train()

    return {
        'accuracy': accuracy,
        'mPrecision': mPrecision,
        'mRecall': mRecall,
        'mF1': mF1,
        'Kappa': Kappa,
        # 'confidence': confidence
    }


def train(
    model,
    data_loaders,
    config,
    device,
    run_id=None,
    metric="accuracy"
):
    epochs = config['training']['epochs']
    weight_decay = config['training']['weight_decay']

    patience = 6
    counter = 0
    best_dev_metric = 0.0
    best_epoch = 0

    fixed_lr = 5e-4
    if hasattr(model, 'model'):
        optimizer = optim.Adam(model.model.parameters(), lr=fixed_lr, weight_decay=weight_decay)
    elif hasattr(model, 'student_model'):
        optimizer = optim.Adam(model.student_model.parameters(), lr=fixed_lr, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=fixed_lr, weight_decay=weight_decay)

    train_losses = []
    dev_accuracies = []

    run_id = config.get('run_id', 1)
    save_dir = os.path.join('checkpoints', config['training']['method'])
    os.makedirs(save_dir, exist_ok=True)

    best_model_filename = f'best_model_{config["training"]["method"]}_run{run_id}.pth'
    best_model_path = os.path.join(save_dir, best_model_filename)

    print(f"Starting training with {config['training']['method']} method...")
    print(f"Early stopping patience: {patience}, metric: {metric}")
    print(f"总训练epoch数: {epochs}")
    print(f"优化器: Adam, 学习率: {fixed_lr}, 权重衰减: {weight_decay}")

    for epoch in range(epochs):
        print(f"\n{'='*60}")
        print(f"开始训练第 {epoch+1}/{epochs} 个epoch")
        print(f"{'='*60}")

        train_loss_dict = train_one_epoch(model, data_loaders, optimizer, config, device, epoch)
        train_losses.append(train_loss_dict)

        print(f"\n开始验证第 {epoch+1} 个epoch...")
        dev_metrics = evaluate(model, data_loaders['dev'], device)
        dev_accuracies.append(dev_metrics['accuracy'])

        print(f'\n第 {epoch+1}/{epochs} 个epoch验证结果:')
        print(f'  Accuracy: {dev_metrics["accuracy"]:.2f}%')
        print(f'  mPrecision: {dev_metrics["mPrecision"]:.4f}')
        print(f'  mRecall: {dev_metrics["mRecall"]:.4f}')
        print(f'  mF1: {dev_metrics["mF1"]:.4f}')
        print(f'  Kappa: {dev_metrics["Kappa"]:.4f}')

        current_metric_value = dev_metrics[metric]

        if current_metric_value > best_dev_metric:
            best_dev_metric = current_metric_value
            best_epoch = epoch
            counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_dev_metric': best_dev_metric,
                'metric': metric,
                'method': config['training']['method'],
                'key_metrics': {
                    'accuracy': dev_metrics['accuracy'],
                    'mF1': dev_metrics['mF1']
                }
            }, best_model_path)

            if config['training'].get('save_optimizer', False):
                optimizer_path = best_model_path.replace('.pth', '_optimizer.pth')
                torch.save({
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch
                }, optimizer_path)

            print(f'\n最佳模型已保存到: {best_model_path}')
            print(f'当前最佳 {metric}: {best_dev_metric:.4f} (epoch {best_epoch+1})')
        else:
            counter += 1
            print(f'\n早停计数器: {counter}/{patience}')
            print(f'当前最佳 {metric}: {best_dev_metric:.4f} (epoch {best_epoch+1})')

        if counter >= patience:
            print(f'\n早停触发！连续 {patience} 个epoch没有提升')
            break

    print(f'\n训练完成！')
    print(f'最佳验证 {metric}: {best_dev_metric:.4f} (epoch {best_epoch+1})')

    print(f"\n{'='*60}")
    print("开始评估最佳模型")
    print(f"{'='*60}")
    print(f"最佳模型路径: {best_model_path}")

    checkpoint = torch.load(best_model_path)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"成功加载模型状态，来自epoch {checkpoint.get('epoch', '未知')}")
    else:
        print("警告：检查点文件中未找到model_state_dict")
        print("将评估当前训练状态的模型...")

    print(f"\n开始在测试集上评估...")
    test_metrics = test(model, data_loaders['test'], device)

    print(f'\n测试集最终结果:')
    print(f'  Accuracy: {test_metrics["accuracy"]:.2f}%')
    print(f'  mPrecision: {test_metrics["mPrecision"]:.4f}')
    print(f'  mRecall: {test_metrics["mRecall"]:.4f}')
    print(f'  mF1: {test_metrics["mF1"]:.4f}')
    print(f'  Kappa: {test_metrics["Kappa"]:.4f}')

    import json
    json_result_file_name = f'{config["training"]["method"]}_run_{run_id}.json'
    with open(os.path.join(save_dir, json_result_file_name), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)

    return {
        **test_metrics,
        'best_model_path': best_model_path,
        'best_dev_metric': best_dev_metric,
        'metric': metric
    }


def plot_training_curves(train_losses, dev_accuracies, method):
    pass

def main(configs_path):
    """
    主函数
    
    Returns:
        test_metrics: 测试集评估指标字典
    """
    # 加载配置
    config = load_config(configs_path)
    method_name = config['training']['method']
    
    # 设置随机种子（从配置中读取，默认为42）
    seed = config.get('seed', 42)
    set_seed(seed)
    print(f"已设置随机种子: {seed}")
    
    # 创建全局日志目录和实验日志目录
    log_root_dir = 'checkpoints'
    exp_log_dir = os.path.join(log_root_dir, method_name)
    os.makedirs(exp_log_dir, exist_ok=True)
    
    # 打印全局信息（不写入具体实验log）
    print("=========================================")
    print("半监督学习模型训练和评估脚本开始执行")
    print("=========================================")
    print(f"配置文件路径: {configs_path}")
    print(f"训练方法: {method_name}")
    print("=========================================\n")
    
    # 设置设备
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.get_device_name(0)}")
    
    # 存储所有运行的测试结果
    all_test_metrics = []
    all_best_models = []
    global_timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 运行多次实验，run_id包含seed确保每次运行唯一
    run_id = f"{fmt1}_seed{seed}"
    
    # 为每个实验创建独立的log文件
    log_filename = f'run_{run_id}_{method_name}.log'
    log_file_path = os.path.join(exp_log_dir, log_filename)
    
    # 初始化当前实验的日志重定向器
    log_redirector = LogRedirector(log_file_path)
    sys.stdout = log_redirector
    sys.stderr = log_redirector  # 同时重定向错误输出
    
    try:
        # 打印实验基本信息
        print(f"训练方法: {method_name}")
        print(f"实验日志文件: {log_file_path}")
        print(f"设备: {device}")
        
        
        # 设置当前运行的run_id
        config['run_id'] = run_id
        
        # 加载数据集
        dataset_config = config['dataset']
        print(f"\n加载数据集...")
        print(f"数据集配置: {dataset_config}")
        
        # 同时传递labeled_ratio和labeled_count参数，优先使用labeled_count
        datasets = get_datasets(
            root_dir=dataset_config['root_dir'],
            train_dir=dataset_config['train_dir'],
            dev_dir=dataset_config['dev_dir'],
            test_dir=dataset_config['test_dir'],
            img_size=dataset_config['img_size'],
            labeled_ratio=dataset_config['labeled_ratio'],
            labeled_count=dataset_config.get('labeled_count'),
            seed=seed
        )

        if config["training"]['method']=="fixmatch":
            datasets = get_datasets(
                root_dir=dataset_config['root_dir'],
                train_dir=dataset_config['train_dir'],
                dev_dir=dataset_config['dev_dir'],
                test_dir=dataset_config['test_dir'],
                img_size=dataset_config['img_size'],
                labeled_ratio=dataset_config['labeled_ratio'],
                labeled_count=dataset_config.get('labeled_count'),
                seed=seed
            )


        print(f"数据集加载完成:")
        print(f"  标记训练集大小: {len(datasets['labeled'])}")
        print(f"  无标记训练集大小: {len(datasets['unlabeled'])}")
        print(f"  验证集大小: {len(datasets['dev'])}")
        print(f"  测试集大小: {len(datasets['test'])}")
        
        # 使用num_workers=0避免多进程问题
        batch_size=dataset_config['batch_size']

        data_loaders = get_data_loaders(datasets, batch_size=dataset_config['batch_size'], num_workers=16, seed=seed)
        print(f"\n数据加载器创建完成:")
        print(f"  标记数据加载器批次: {len(data_loaders['labeled'])}")
        print(f"  无标记数据加载器批次: {len(data_loaders['unlabeled'])}")
        print(f"  验证集加载器批次: {len(data_loaders['dev'])}")
        print(f"  测试集加载器批次: {len(data_loaders['test'])}")
        
        # 创建模型
        print(f"\n创建模型: {method_name}")
        model = get_model(config).to(device)
        print(f"模型创建完成，移至设备: {device}")
        
        # 打印模型参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总参数量: {total_params:,}")
        print(f"可训练参数量: {trainable_params:,}")
        
        # 训练模型
        print(f"\n开始训练模型...")
        # train函数返回包含测试指标和最佳模型路径的字典
        train_result = train(model, data_loaders, config, device, run_id)
        
        # 从train_result中提取测试指标和最佳模型路径
        test_metrics = {k: v for k, v in train_result.items() if k != 'best_model_path'}
        best_model_path = train_result.get('best_model_path')
        
        all_test_metrics.append(test_metrics)
        all_best_models.append(best_model_path)
        
        print(f"\n实验 {run_id} 完成！")
        print(f"实验 {run_id} 测试结果: {test_metrics}")
        print(f"实验 {run_id} 最佳模型路径: {best_model_path}")
        
    except Exception as e:
        # 捕获异常并记录到日志
        print(f"\n错误：实验 {run_id} 过程中发生异常！")
        print(f"异常类型: {type(e).__name__}")
        print(f"异常信息: {str(e)}")
        import traceback
        traceback.print_exc()
        raise e
    finally:
        # 恢复stdout和stderr，关闭当前实验的日志文件
        sys.stdout = log_redirector.terminal
        sys.stderr = log_redirector.terminal
        log_redirector.close()
        print(f"\n实验 {run_id} 日志已保存到: {log_file_path}")
        print(f"{'='*80}\n")

    # 计算平均性能（全局汇总，保存到单独的汇总文件）
    if all_test_metrics:
        print("\n" + "="*80)
        print("===== 所有实验平均结果汇总 =====")
        print(f"总运行次数: {len(all_test_metrics)}")
        
        avg_metrics = {}
        std_metrics = {}
        
        # 计算每个指标的平均值和标准差
        for metric_name in all_test_metrics[0].keys():
            metric_values = [m[metric_name] for m in all_test_metrics]
            avg_value = np.mean(metric_values)
            std_value = np.std(metric_values)
            avg_metrics[metric_name] = avg_value
            std_metrics[metric_name] = std_value
            
            print(f"\n  {metric_name}:")
            print(f"    平均值: {avg_value:.4f}")
            print(f"    标准差: {std_value:.4f}")
            print(f"    各次运行值: {[f'{v:.4f}' for v in metric_values]}")
        
        # 保存汇总结果到JSON和log文件
        summary_filename = f'summary_{method_name}'
        

    
    print("\n" + "="*80)
    print("所有实验执行完成！")
    print("="*80)
    
    return all_test_metrics[-1] if all_test_metrics else {
        "accuracy": 0.0, 
        "mPrecision": 0.0, 
        "mRecall": 0.0, 
        "mF1": 0.0, 
        "Kappa": 0.0, 
        "best_model_path": None
    }

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='半监督学习训练脚本')
    parser.add_argument('--config', required=True, help='配置文件路径（YAML格式）')
    return parser.parse_args()

if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()
    
    # 调用main函数并捕获返回值
    test_metrics = main(args.config)
    
    # 打印最终结果（在终端）
    print(f'\n=========================================')
    print(f'最终实验结果 (最后一次运行):')
    print(f'  Accuracy: {test_metrics.get("accuracy", 0.0):.2f}%')
    print(f'  mPrecision: {test_metrics.get("mPrecision", 0.0):.4f}')
    print(f'  mRecall: {test_metrics.get("mRecall", 0.0):.4f}')
    print(f'  mF1: {test_metrics.get("mF1", 0.0):.4f}')
    print(f'  Kappa: {test_metrics.get("Kappa", 0.0):.4f}')
    print(f'  最佳模型路径: {test_metrics.get("best_model_path", "无")}')
    print(f'=========================================')   # 13