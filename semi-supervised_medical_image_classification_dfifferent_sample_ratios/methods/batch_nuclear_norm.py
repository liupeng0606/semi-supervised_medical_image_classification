import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone


class BatchNuclearNorm(nn.Module):

    def __init__(self, 
                 num_classes=8, pretrained=True,
                 xi=1e-6, epsilon=1.0, ip=1, lambda_u=0.1,
                 lambda_nuc=1e-5):
        super(BatchNuclearNorm, self).__init__()
        # 模型
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)
        # 扰动参数（用于数值稳定性）
        self.xi = xi
        # 扰动大小
        self.epsilon = epsilon
        # 幂迭代次数
        self.ip = ip
        # 无标签损失权重
        self.lambda_u = lambda_u
        self.lambda_nuc = lambda_nuc
    
    def forward(self, x):
        print(self.xi, self.lambda_u)
        return self.model(x)


    def get_normalized_perturbation(self, x, logits):
        # 初始化随机扰动（叶子节点，带梯度）
        d = torch.randn_like(x, requires_grad=True)
        
        # 幂迭代法求解最优扰动方向
        for _ in range(self.ip):
            # 归一化扰动（此时d变为非叶子节点）
            d = self.xi * F.normalize(d, p=2, dim=(1, 2, 3))
            # 关键修复：开启梯度并强制保留梯度（非叶子节点需显式保留）
            d.requires_grad_()
            d.retain_grad()  # 强制保留d的梯度，避免被自动释放
            
            # 计算对抗样本的预测
            perturbed_logits = self.model(x + d)
            perturbed_probs = F.softmax(perturbed_logits, dim=1)
            original_probs = F.softmax(logits, dim=1).detach()
            
            # 计算KL散度
            kl_div = F.kl_div(
                torch.log(perturbed_probs + 1e-10), 
                original_probs, 
                reduction='batchmean'
            )
            
            # 反向传播计算梯度（此时d.grad会被保留）
            kl_div.backward(retain_graph=True)  # 保留计算图，避免后续迭代梯度丢失
            
            # 获取梯度作为新的扰动方向（此时d.grad不为None）
            d = d.grad.detach()
            # 清空模型梯度，避免累积
            self.model.zero_grad()
        
        # 最终归一化扰动
        d = F.normalize(d, p=2, dim=(1, 2, 3))
        return d


    def get_vat_loss(self, x):
        """
        计算VAT损失
        """
        # 计算原始样本的预测
        with torch.no_grad():
            logits = self.model(x)
            original_probs = F.softmax(logits, dim=1)
        
        # 获取最优的虚拟对抗扰动
        r_vadv = self.get_normalized_perturbation(x, logits)
        
        # 应用扰动到原始样本，得到对抗样本
        x_adv = x + self.epsilon * r_vadv
        
        # 计算对抗样本的预测
        adv_logits = self.model(x_adv)
        adv_probs = F.softmax(adv_logits, dim=1)
        
        # 计算KL散度作为VAT损失
        vat_loss = F.kl_div(
            torch.log(adv_probs + 1e-10), 
            original_probs, 
            reduction='batchmean'
        )

        _, s, _ = torch.svd(adv_probs + 1e-10)
        nuclear_norm = torch.sum(s)
        
        return vat_loss - self.lambda_nuc * nuclear_norm
    
    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):
        unlabeled_inputs = unlabeled_inputs[0]
        """
        计算VAT的总体损失
        labeled_inputs: 有标签数据输入
        labeled_targets: 有标签数据目标
        unlabeled_inputs: 无标签数据输入
        """
        # 有标签损失（监督损失）
        labeled_logits = self.model(labeled_inputs)
        supervised_loss = F.cross_entropy(labeled_logits, labeled_targets, reduction='mean')
        

        # 无标签损失（VAT损失）
        if unlabeled_inputs is not None and self.lambda_u > 0:
            vat_loss = self.get_vat_loss(unlabeled_inputs)
            vat_loss *= self.lambda_u
        else:
            vat_loss = torch.tensor(0.0, device=labeled_inputs.device)
        
        # 显式删除不再需要的变量以释放内存
        del labeled_inputs, labeled_targets, unlabeled_inputs
        torch.cuda.empty_cache()
        
        # 总体损失
        total_loss = supervised_loss + vat_loss
        
        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'vat_loss': vat_loss
        }