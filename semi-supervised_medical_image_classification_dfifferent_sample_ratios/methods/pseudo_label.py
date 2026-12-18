import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone

class PseudoLabel(nn.Module):
    """
    Pseudo-Label伪标签半监督学习方法实现
    论文: Pseudo-Label : The Simple and Efficient Semi-Supervised Learning Method
    
    核心思想: 使用模型对无标签数据的预测作为伪标签，结合温度参数来软化预测概率，
    然后通过一致性损失来优化模型，使模型对无标签数据的预测更加稳定和准确。
    新增：每次仅使用高置信度伪标签样本中的20%进行训练，减少噪声积累。
    """
    def __init__(self, num_classes=8, pretrained=True, temperature=1.0, threshold=0.95, lambda_u=1.0):
        """
        初始化Pseudo-Label模型
        
        Args:
            num_classes: 类别数量
            pretrained: 是否使用预训练权重
            temperature: 温度参数，用于软化无标签数据的预测概率
            threshold: 置信度阈值，只有当预测概率超过该阈值时才纳入候选伪标签
            lambda_u: 无标签损失的权重
            pseudo_sample_ratio: 从高置信度样本中抽取的比例（默认20%）
        """
        super(PseudoLabel, self).__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.threshold = threshold
        self.lambda_u = lambda_u
        self.pseudo_sample_ratio = 0.2 
        
        # 创建backbone模型
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入数据
            
        Returns:
            模型预测结果
        """
        return self.model(x)
    
    def get_pseudo_labels(self, x):
        """
        获取无标签数据的伪标签（含高置信度筛选）
        
        Args:
            x: 无标签输入数据
            
        Returns:
            伪标签、高置信度掩码、高置信度样本索引
        """
        # 在推理模式下获取预测结果
        with torch.no_grad():
            logits = self.model(x)
            
            # 使用温度参数软化预测概率
            softmax_probs = F.softmax(logits / self.temperature, dim=1)
            
            # 获取最大概率和对应的类别
            max_probs, pseudo_labels = torch.max(softmax_probs, dim=1)
            
            # 1. 筛选高置信度样本（概率≥阈值）
            high_conf_mask = (max_probs >= self.threshold).bool()
            high_conf_indices = torch.nonzero(high_conf_mask, as_tuple=True)[0]  # 高置信度样本索引
            
        return pseudo_labels, high_conf_mask, high_conf_indices
    
    def random_sample_pseudo_labels(self, high_conf_indices, total_unlabeled_num):
        """
        从高置信度样本中随机抽取指定比例的样本
        
        Args:
            high_conf_indices: 高置信度样本的索引
            total_unlabeled_num: 无标签数据总数
            
        Returns:
            最终用于训练的伪标签样本掩码（selected_mask）
        """
        selected_mask = torch.zeros(total_unlabeled_num, dtype=torch.float32, device=high_conf_indices.device)
        
        if len(high_conf_indices) == 0:
            return selected_mask  # 无高置信度样本，返回全0掩码
        
        # 2. 计算需要抽取的样本数（高置信度样本数 × 抽样比例）
        num_select = int(self.pseudo_sample_ratio * len(high_conf_indices))
        num_select = max(num_select, 1)  # 至少抽取1个（避免无样本可用）
        
        # 3. 随机抽样高置信度样本
        selected_idx_in_high_conf = torch.randperm(len(high_conf_indices))[:num_select]
        selected_global_indices = high_conf_indices[selected_idx_in_high_conf]
        
        # 4. 标记选中的样本
        selected_mask[selected_global_indices] = 1.0
        
        return selected_mask
    
    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):
        """
        计算总损失（仅用20%高置信度伪标签样本）
        
        Args:
            labeled_inputs: 有标签输入数据
            labeled_targets: 有标签目标标签
            unlabeled_inputs: 无标签输入数据（注：原代码中unlabeled_inputs[0]可能是笔误，保留适配性）
            
        Returns:
            损失字典
        """
        # 适配原代码的unlabeled_inputs格式（若为列表则取第一个元素）
        if isinstance(unlabeled_inputs, (list, tuple)):
            unlabeled_inputs = unlabeled_inputs[0]
        
        # 计算有标签数据的监督损失
        labeled_logits = self.model(labeled_inputs)
        supervised_loss = F.cross_entropy(labeled_logits, labeled_targets)
        
        # 初始化无标签损失和相关统计
        unsupervised_loss = torch.tensor(0.0, device=labeled_inputs.device)
        num_high_conf = 0
        num_selected_pseudo = 0
        
        # 如果有无标签数据且权重大于0，则计算无标签损失
        if unlabeled_inputs is not None and self.lambda_u > 0 and len(unlabeled_inputs) > 0:
            total_unlabeled_num = len(unlabeled_inputs)
            
            # 步骤1：获取高置信度伪标签和索引
            pseudo_labels, high_conf_mask, high_conf_indices = self.get_pseudo_labels(unlabeled_inputs)
            num_high_conf = high_conf_mask.sum().item()
            
            # 步骤2：从高置信度样本中随机抽取20%
            selected_mask = self.random_sample_pseudo_labels(high_conf_indices, total_unlabeled_num)
            num_selected_pseudo = selected_mask.sum().item()
            
            # 步骤3：计算无标签损失（仅用选中的20%伪标签样本）
            if num_selected_pseudo > 0:
                unlabeled_logits = self.model(unlabeled_inputs)
                # 计算交叉熵损失（仅对选中样本生效）
                unlabeled_loss = F.cross_entropy(unlabeled_logits, pseudo_labels, reduction='none')
                masked_loss = unlabeled_loss * selected_mask  # 仅选中样本贡献损失
                unsupervised_loss = masked_loss.sum() / num_selected_pseudo  # 按选中样本数归一化
                unsupervised_loss *= self.lambda_u  # 应用无标签损失权重
        
        # 总损失
        total_loss = supervised_loss + unsupervised_loss
        
        # 新增：返回伪标签相关统计（便于训练监控）
        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'unsupervised_loss': unsupervised_loss
        }
    
    def predict(self, x):
        """
        用于评估的预测方法
        
        Args:
            x: 输入数据
            
        Returns:
            预测的类别
        """
        with torch.no_grad():
            logits = self.model(x)
            _, predicted = torch.max(logits, dim=1)
        return predicted
    
    def get_features(self, x):
        """
        获取中间特征
        
        Args:
            x: 输入数据
            
        Returns:
            特征向量
        """
        # 保存原始的分类器
        original_fc = self.model.fc
        
        # 临时移除分类器
        self.model.fc = nn.Identity()
        
        # 获取特征
        features = self.model(x)
        
        # 恢复原始的分类器
        self.model.fc = original_fc
        
        return features