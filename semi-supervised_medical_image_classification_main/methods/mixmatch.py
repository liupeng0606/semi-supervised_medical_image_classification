import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.vgg import VGG16Backbone



class MixMatch(nn.Module):
    """
    MixMatch半监督学习方法实现
    """
    def __init__(self, num_classes=8, pretrained=True, T=0.5, K=2, lam=0.1):
        super(MixMatch, self).__init__()
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)
        self.T = T
        self.K = K
        self.lam = lam
        self.num_classes = num_classes
    
    def sharpen(self, p):
        """
        Sharpen函数，将预测概率分布变得更尖锐
        p: 预测概率分布，形状为 [batch_size, num_classes]
        """
        p = p ** (1 / self.T)
        return p / p.sum(dim=1, keepdim=True)

    def forward(self, x):
        return self.model(x)
    
    def get_guess_label(self, unlabeled_inputs):
        all_predictions = []
        for item in unlabeled_inputs:
            with torch.no_grad():
                logits = self.model(item)
                probs = F.softmax(logits, dim=1)
            all_predictions.append(probs)
        avg_probs = torch.mean(torch.stack(all_predictions), dim=0)
        guess_labels = self.sharpen(avg_probs)
        return guess_labels
    
    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):

        
        supervised_loss = F.cross_entropy(self.model(labeled_inputs), labeled_targets)


        strong_pred = self.model(unlabeled_inputs[-1]) 

        
        mix_unlabeled_targets = self.get_guess_label(unlabeled_inputs)

        unsupervised_kl_loss = F.kl_div(
                    F.log_softmax(strong_pred, dim=-1), 
                    mix_unlabeled_targets.detach(),            
                    reduction='mean',                     
                    log_target=False
                ) 

        total_loss = supervised_loss + self.lam * unsupervised_kl_loss
        
        
        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'unsupervised_loss': unsupervised_kl_loss
        }