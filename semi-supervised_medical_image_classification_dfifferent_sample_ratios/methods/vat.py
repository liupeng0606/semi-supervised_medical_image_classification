import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone


class VAT(nn.Module):
    def __init__(self, num_classes=8, pretrained=True, xi=5e-4, epsilon=1.0, ip=1, lambda_u=1.0):
        super(VAT, self).__init__()
        self.model = VGG16Backbone(num_classes=num_classes, pretrained=pretrained)
        self.xi = xi
        self.epsilon = epsilon
        self.ip = ip
        self.lambda_u = lambda_u

    def forward(self, x):
        return self.model(x)

    def get_normalized_perturbation(self, x, logits_detached):

        B = x.size(0)
        d = torch.randn_like(x)

        for _ in range(self.ip):
            d_flat = d.view(B, -1)
            d_flat = F.normalize(d_flat, p=2, dim=1)
            d = d_flat.view_as(x)
            d = self.xi * d

            d.requires_grad_(True)
            perturbed_logits = self.model(x + d)
            perturbed_probs = F.softmax(perturbed_logits, dim=1)
            original_probs = F.softmax(logits_detached, dim=1)

            kl_div = F.kl_div(
                torch.log(perturbed_probs + 1e-10),
                original_probs.detach(),
                reduction='batchmean'
            )
            grad = torch.autograd.grad(kl_div, d, retain_graph=False)[0]
            d = grad.detach()


        d_flat = d.view(B, -1)
        d_flat = F.normalize(d_flat, p=2, dim=1)
        r_vadv = d_flat.view_as(x)
        return r_vadv

    def get_vat_loss(self, x):
        with torch.no_grad():
            logits = self.model(x)
            original_probs = F.softmax(logits, dim=1)

        r_vadv = self.get_normalized_perturbation(x, logits)
        x_adv = x + self.epsilon * r_vadv
        adv_logits = self.model(x_adv)
        adv_probs = F.softmax(adv_logits, dim=1)

        kl_loss = F.kl_div(
            torch.log(adv_probs + 1e-10),
            original_probs,
            reduction='batchmean'
        )
        return kl_loss

    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):
        if isinstance(unlabeled_inputs, (list, tuple)):
            unlabeled_inputs = unlabeled_inputs[0]

        labeled_logits = self.model(labeled_inputs)
        supervised_loss = F.cross_entropy(labeled_logits, labeled_targets, reduction='mean')

        if unlabeled_inputs is not None and self.lambda_u > 0:
            vat_loss = self.get_vat_loss(unlabeled_inputs)
        else:
            vat_loss = torch.tensor(0.0, device=labeled_inputs.device, dtype=labeled_inputs.dtype)

        total_loss = supervised_loss + self.lambda_u * vat_loss

        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'vat_loss': vat_loss
        }