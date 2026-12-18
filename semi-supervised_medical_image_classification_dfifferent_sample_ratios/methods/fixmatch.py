import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone

class FixMatch(nn.Module):
    """
    FixMatch半监督学习方法实现
    """
    def __init__(self, num_classes=8, pretrained=True, threshold=0.95, lambda_u=1.0, T=1.0):
        super(FixMatch, self).__init__()
        # 模型
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)
        # 置信度阈值
        self.threshold = threshold
        # 无标签损失权重
        self.lambda_u = lambda_u
        # 温度参数（用于伪标签生成）
        self.T = T
        # 类别数
        self.num_classes = num_classes
    
    def forward(self, x):
        """
        前向传播
        """
        return self.model(x)
    
    def get_pseudo_labels(self, weak_augmented, threshold=None):
        """
        生成伪标签
        1. 对弱增强的无标签样本进行预测
        2. 使用温度参数调整概率分布
        3. 应用置信度阈值过滤
        """
        if threshold is None:
            threshold = self.threshold
        
        # 模型预测
        with torch.no_grad():
            logits = self.model(weak_augmented)
            # 使用温度参数
            probs = F.softmax(logits / self.T, dim=1)
        
        # 获取最大概率和对应的类别
        max_probs, pseudo_labels = torch.max(probs, dim=1)
        
        # 掩码：只有当最大概率大于阈值时才使用伪标签
        mask = max_probs.ge(threshold).float()
        
        return pseudo_labels, mask
    
    def get_loss(self, labeled_inputs, labeled_targets,unlabeled_inputs):
        
        # 有标签损失（监督损失）
        labeled_logits = self.model(labeled_inputs)
        supervised_loss = F.cross_entropy(labeled_logits, labeled_targets, reduction='mean')
        
        # 无标签损失（伪标签损失）
        # 1. 生成伪标签
        pseudo_labels, mask = self.get_pseudo_labels(unlabeled_inputs[0])
        
        # 2. 对强增强的样本进行预测
        unlabeled_logits = self.model(unlabeled_inputs[-1])

        
        # 3. 计算伪标签损失（只使用掩码内的样本）
        # 这里使用CrossEntropy损失，但只计算掩码为1的样本
        unsupervised_loss = F.cross_entropy(
            unlabeled_logits, 
            pseudo_labels, 
            reduction='none'
        ) * mask
        
        # 如果没有样本满足阈值条件，unsupervised_loss会是0
        if mask.sum() > 0:
            unsupervised_loss = unsupervised_loss.mean()
        else:
            unsupervised_loss = torch.tensor(0.0, device=labeled_inputs.device)
        

        # 应用权重
        unsupervised_loss *= self.lambda_u
        
        # 总体损失
        total_loss = supervised_loss + unsupervised_loss
        
        # 计算有效伪标签的比例（用于监控）
        pseudo_label_ratio = mask.mean().item()
        

        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'unsupervised_loss': unsupervised_loss,
            'pseudo_label_ratio': pseudo_label_ratio
        }