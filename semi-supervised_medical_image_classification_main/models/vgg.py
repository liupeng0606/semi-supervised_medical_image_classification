import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights
from torch.utils.checkpoint import checkpoint_sequential
from torchvision.models import VGG16_BN_Weights
from torchvision import models

class VGG16Backbone(nn.Module):
    """
    VGG16作为backbone的模型，用于半监督学习方法
    """
    def __init__(self, num_classes=8, pretrained=True, use_gradient_checkpoint=False, checkpoint_chunks=2):
        super(VGG16Backbone, self).__init__()
        # 加载预训练的VGG16模型
        if pretrained:
            # self.vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
            self.vgg = models.vgg16_bn(pretrained=True)
        else:
            self.vgg = vgg16_bn(weights=None)
        
        # 替换最后的全连接层以适应目标分类任务
        in_features = self.vgg.classifier[6].in_features
        self.vgg.classifier[6] = nn.Linear(in_features, num_classes)
        
        # 保存特征提取器部分
        self.features = self.vgg.features
        self.avgpool = self.vgg.avgpool
        self.classifier = self.vgg.classifier
        

    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入图像张量
            use_checkpoint: 是否使用梯度检查点技术减少内存使用（覆盖实例设置）
            chunks: 将模型分割成多少块进行检查点计算（覆盖实例设置）
        """

        

        x = self.features(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        

        x = self.classifier(x)
            
        return x
    
    def get_features(self, x, use_checkpoint=None, chunks=None):
        """
        获取特征向量（用于计算一致性损失等）
        
        Args:
            x: 输入图像张量
            use_checkpoint: 是否使用梯度检查点技术减少内存使用（覆盖实例设置）
            chunks: 将模型分割成多少块进行检查点计算（覆盖实例设置）
        """

        x = self.features(x)
            
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        # 返回分类器前的特征
        return x

class VGG16FeatureExtractor(nn.Module):
    """
    仅用于特征提取的VGG16模型
    """
    def __init__(self, pretrained=True):
        super(VGG16FeatureExtractor, self).__init__()
        if pretrained:
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        else:
            vgg = vgg16(weights=None)
        
        # 只保留特征提取部分
        self.features = vgg.features
        self.avgpool = vgg.avgpool
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x