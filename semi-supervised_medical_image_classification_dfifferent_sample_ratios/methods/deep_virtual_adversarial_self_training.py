import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone
import numpy as np

class DeepVirtualAdversarialSelfTraining(nn.Module):
    def __init__(self, num_classes=8, epsilon=1.0,
                 lambda_adv=0.01, lambda_mix=0.2, lambda_cons=1.0, xi=1e-6, eps=1.0, ip=1, alpha=1.0):
        super(DeepVirtualAdversarialSelfTraining, self).__init__()

        self.model = VGG16Backbone(num_classes=num_classes)

        self.lambda_adv = lambda_adv
        self.lambda_cons = lambda_cons
        self.xi = xi
        self.epsilon = epsilon
        self.eps = eps
        self.ip = ip
        self.num_classes = num_classes
        self.alpha = alpha
        self.lambda_mix = lambda_mix

    def forward(self, x):
        logits = self.model(x)
        return logits

    def get_prediction(self, x):
        with torch.no_grad():
            logits = self.model(x)
            return F.softmax(logits, dim=1)

    def get_normalized_perturbation(self, x, logits):
        b, c, h, w = x.shape
        d = torch.randn_like(x)
        d = self.xi * F.normalize(d, p=2, dim=(1, 2, 3))
        original_probs = F.softmax(logits, dim=1).detach()

        for _ in range(self.ip):
            d.requires_grad_(True)
            perturbed_logits = self.model(x + d)
            perturbed_probs = F.softmax(perturbed_logits, dim=1)
            kl_div = F.kl_div(
                torch.log(perturbed_probs + 1e-10),
                original_probs,
                reduction='batchmean'
            )
            grad = torch.autograd.grad(outputs=kl_div, inputs=d)[0]
            d = grad.detach()
            d = self.xi * F.normalize(d, p=2, dim=(1, 2, 3))

        r_vadv = F.normalize(d, p=2, dim=(1, 2, 3))
        return r_vadv


    def mixup_labeled(self, x, y):
        b = x.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        lam = max(lam, 1 - lam)
        idx = torch.randperm(b, device=x.device)
        x_mix = lam * x + (1 - lam) * x[idx]
        y_onehot = F.one_hot(y, num_classes=self.num_classes).float()
        y_mix = lam * y_onehot + (1 - lam) * y_onehot[idx]
        return x_mix, y_mix

    
    def get_vat_loss(self, x):
        logits = self.model(x)
        original_probs = F.softmax(logits, dim=1).detach()
        r_vadv = self.get_normalized_perturbation(x, logits)
        x_adv = x + self.epsilon * r_vadv
        adv_logits = self.model(x_adv)
        adv_probs = F.softmax(adv_logits, dim=1)
        vat_loss = F.kl_div(torch.log(adv_probs + 1e-10), original_probs, reduction='batchmean')
        return vat_loss, logits


    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):
        weak_unlabeled_inputs = unlabeled_inputs[0]
        strong_unlabeled_inputs = unlabeled_inputs[1]

        total_loss = 0.0
        losses = {}

        # 1. 原始有标签样本：普通CE损失
        labeled_logits_raw = self.forward(labeled_inputs)
        loss_ce_raw = F.cross_entropy(labeled_logits_raw, labeled_targets)

        # 2. mixup有标签样本损失
        x_label_mixed, y_label_mixed = self.mixup_labeled(labeled_inputs, labeled_targets)
        labeled_logits_mix = self.forward(x_label_mixed)
        loss_mixup = -(y_label_mixed * F.log_softmax(labeled_logits_mix, dim=1)).sum(dim=1).mean()

        # 监督总损失 = 原始CE + mixup损失
        loss_supervised = loss_ce_raw + self.lambda_mix * loss_mixup
        total_loss += loss_supervised

        losses["supervised_raw_ce"] = loss_ce_raw
        losses["supervised_mixup"] = loss_mixup
        losses['supervised_loss'] = loss_supervised

        loss_vat_unlabeled = torch.tensor(0.0, device=labeled_inputs.device)
        loss_consistency = torch.tensor(0.0, device=labeled_inputs.device)

        if weak_unlabeled_inputs is not None and weak_unlabeled_inputs.size(0) > 0:
            # VAT损失（弱增强）
            loss_vat_unlabeled, _ = self.get_vat_loss(weak_unlabeled_inputs)
            with torch.no_grad():
                p_weak = self.get_prediction(weak_unlabeled_inputs)
            strong_logits = self.forward(strong_unlabeled_inputs)
            p_strong_log = F.log_softmax(strong_logits, dim=1)
            loss_consistency = F.kl_div(p_strong_log, p_weak.detach(), reduction='batchmean')

            total_loss += self.lambda_adv * loss_vat_unlabeled
            total_loss += self.lambda_cons * loss_consistency

        losses['unsupervised_loss'] = loss_vat_unlabeled
        losses['consistency'] = loss_consistency
        losses['total_loss'] = total_loss

        return losses