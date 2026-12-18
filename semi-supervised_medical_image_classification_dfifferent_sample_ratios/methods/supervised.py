import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone

class Sup(nn.Module):

    def __init__(self, num_classes=8, pretrained=True):
        super(Sup, self).__init__()
        # 模型
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)

    def forward(self, x):
        """
        前向传播
        """
        return self.model(x)

        
 
    def get_loss(self, labeled_inputs, labeled_targets):

        # 有标签损失（监督损失）
        labeled_logits = self.model(labeled_inputs)
        supervised_loss = F.cross_entropy(labeled_logits, labeled_targets, reduction='mean')
        # 总体损失
        total_loss = supervised_loss
        
        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'unsupervised_loss': torch.tensor(0.0)
        }