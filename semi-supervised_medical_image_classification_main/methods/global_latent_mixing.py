
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vgg import VGG16Backbone


class GlobalLatentMixing(nn.Module):

    def __init__(
        self,
        num_classes=8,
        lambda_input_mix=0.1,
        lambda_feature_mix=0.1,
        temperature=1.0,
        mix_prob=0.5,
        con_mix=0.2,
        alpha=0.5
    ):
        super().__init__()

        self.lambda_input_mix = lambda_input_mix
        self.lambda_feature_mix = lambda_feature_mix
        self.temperature = temperature
        self.mix_prob = mix_prob
        self.con_mix = con_mix
        self.alpha = alpha

        self.backbone = VGG16Backbone().features

        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        logits = self.classifier(features)

        if self.training:
            return {
                'logits': logits,
                'features': features
            }

        return logits

    def get_loss(self, labeled_inputs, labeled_targets, unlabeled_inputs):
        device = labeled_targets.device
        losses = {}

        labeled_out = self.forward(labeled_inputs)

        sup_loss = F.cross_entropy(
            labeled_out['logits'],
            labeled_targets
        )

        total_loss = sup_loss
        losses['supervised_loss'] = sup_loss

        if unlabeled_inputs is not None and self.training:

            if isinstance(unlabeled_inputs, (list, tuple)):
                weak_u = unlabeled_inputs[0].to(device)
                strong_u = unlabeled_inputs[-1].to(device)
            else:
                weak_u = unlabeled_inputs.to(device)
                strong_u = weak_u

            out_weak = self.forward(weak_u)
            out_strong = self.forward(strong_u)

            with torch.no_grad():
                soft_targets = F.softmax(
                    out_weak['logits'] / self.temperature,
                    dim=1
                )

            cons_loss = F.kl_div(
                F.log_softmax(
                    out_strong['logits'] / self.temperature,
                    dim=1
                ),
                soft_targets,
                reduction='batchmean'
            ) * (self.temperature ** 2)

            input_mix_loss = torch.zeros((), device=device)
            feature_mix_loss = torch.zeros((), device=device)

            if torch.rand(1).item() < self.mix_prob:

                input_mix_loss = self._compute_input_mixup_loss(
                    strong_u,
                    soft_targets
                )

                feature_mix_loss = self._compute_feature_mixup_loss(
                    out_weak['features'],
                    out_strong['features']
                )

            unsupervised_loss = (
                self.con_mix * cons_loss
                + self.lambda_input_mix * input_mix_loss
                + self.lambda_feature_mix * feature_mix_loss
            )

            total_loss = total_loss + unsupervised_loss

            losses['consistency_loss'] = cons_loss
            losses['input_mixup_loss'] = input_mix_loss
            losses['feature_mixup_loss'] = feature_mix_loss
            losses['unsupervised_loss'] = unsupervised_loss

        losses['total_loss'] = total_loss

        return losses

    def _sample_lambda(self):
        if self.alpha <= 0:
            return 1.0

        return torch.distributions.Beta(
            self.alpha,
            self.alpha
        ).sample().item()

    def _compute_input_mixup_loss(self, x, targets):
        lam = self._sample_lambda()

        index = torch.randperm(x.size(0), device=x.device)

        mixed_x = (
            lam * x
            + (1 - lam) * x[index]
        )

        mixed_targets = (
            lam * targets
            + (1 - lam) * targets[index]
        )

        mixed_out = self.forward(mixed_x)

        loss = F.kl_div(
            F.log_softmax(
                mixed_out['logits'] / self.temperature,
                dim=1
            ),
            mixed_targets,
            reduction='batchmean'
        ) * (self.temperature ** 2)

        return loss

    def _compute_feature_mixup_loss(self, f_u1, f_u2):
        lam = self._sample_lambda()

        index = torch.randperm(
            f_u1.size(0),
            device=f_u1.device
        )

        mixed_features = (
            lam * f_u1
            + (1 - lam) * f_u2[index]
        )

        mixed_logits = self.classifier(mixed_features)

        with torch.no_grad():
            p1 = F.softmax(
                self.classifier(f_u1) / self.temperature,
                dim=1
            )

            p2 = F.softmax(
                self.classifier(f_u2[index]) / self.temperature,
                dim=1
            )

            mixed_targets = (
                lam * p1 + (1 - lam) * p2
            )

        loss = F.kl_div(
            F.log_softmax(
                mixed_logits / self.temperature,
                dim=1
            ),
            mixed_targets,
            reduction='batchmean'
        ) * (self.temperature ** 2)

        return loss

    @torch.no_grad()
    def predict(self, x):
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
