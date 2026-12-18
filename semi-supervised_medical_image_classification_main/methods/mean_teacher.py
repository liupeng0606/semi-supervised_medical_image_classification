
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vgg import VGG16Backbone


class MeanTeacher(nn.Module):

    def __init__(
        self,
        num_classes=8,
        pretrained=True,
        alpha=0.99,
        checkpoint_chunks=2,
        cons_loss_mode="prob",
        use_student_eval_bn_for_unlabel=True,
        self_distill_temperature=1.0
    ):
        super().__init__()

        self.student_model = VGG16Backbone(
            num_classes=num_classes,
            pretrained=pretrained,
            checkpoint_chunks=checkpoint_chunks
        )

        self.teacher_model = VGG16Backbone(
            num_classes=num_classes,
            pretrained=pretrained,
            checkpoint_chunks=checkpoint_chunks
        )

        self.alpha = alpha
        self.cons_loss_mode = cons_loss_mode
        self.use_student_eval_bn_for_unlabel = (
            use_student_eval_bn_for_unlabel
        )
        self.self_distill_temperature = self_distill_temperature

        self.teacher_model.load_state_dict(
            self.student_model.state_dict()
        )

        self.teacher_model.requires_grad_(False)
        self.teacher_model.eval()

    def train(self, mode=True):
        super().train(mode)
        self.teacher_model.eval()
        return self

    @torch.no_grad()
    def update(self):

        student_params = dict(
            self.student_model.named_parameters()
        )
        teacher_params = dict(
            self.teacher_model.named_parameters()
        )

        for name, t_param in teacher_params.items():

            s_param = student_params[name]

            t_param.mul_(self.alpha).add_(
                s_param,
                alpha=1.0 - self.alpha
            )

        student_buffers = dict(
            self.student_model.named_buffers()
        )
        teacher_buffers = dict(
            self.teacher_model.named_buffers()
        )

        for name, t_buffer in teacher_buffers.items():

            s_buffer = student_buffers[name]

            t_buffer.copy_(s_buffer)

        self.teacher_model.eval()


    def student_weak_forward(self, weak_augmented):

        if not self.use_student_eval_bn_for_unlabel:
            with torch.no_grad():
                return self.student_model(weak_augmented)

        bn_layers = [
            m for m in self.student_model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
        ]

        bn_states = [m.training for m in bn_layers]

        try:
            for bn in bn_layers:
                bn.eval()
            with torch.no_grad():
                logits = self.student_model(weak_augmented)
        finally:
            for bn, state in zip(bn_layers, bn_states):
                bn.train(state)

        return logits

    def get_consistency_loss(
        self,
        weak_augmented,
        strong_augmented,
        lambda_u=0.5,
        lambda_sd=0.5,
        return_components=False
    ):

        self.teacher_model.eval()

        with torch.no_grad():
            t_logits = self.teacher_model(weak_augmented)

        s_weak_logits = self.student_weak_forward(
            weak_augmented
        )

        s_strong_logits = self.student_model(
            strong_augmented
        )

        if self.cons_loss_mode == "prob":

            t_probs = F.softmax(t_logits.detach(), dim=1)
            s_probs = F.softmax(s_strong_logits, dim=1)

            mt_loss = F.mse_loss(s_probs, t_probs)

        elif self.cons_loss_mode == "logit":

            mt_loss = F.mse_loss(
                s_strong_logits,
                t_logits.detach()
            )

        T = self.self_distill_temperature

        p_student_weak = F.softmax(
            s_weak_logits.detach() / T,
            dim=1
        )

        log_p_student_strong = F.log_softmax(
            s_strong_logits / T,
            dim=1
        )

        sd_loss = F.kl_div(
            log_p_student_strong,
            p_student_weak,
            reduction="batchmean"
        ) * (T ** 2)

        unsupervised_loss = (
            lambda_u * mt_loss
            + lambda_sd * sd_loss
        )

        if return_components:
            return unsupervised_loss, mt_loss, sd_loss

        return unsupervised_loss

    def get_loss(
        self,
        labeled_inputs,
        labeled_targets,
        unlabeled_inputs,
        lambda_u=0.1,
        lambda_sd=1.0
    ):
        logits_sup = self.student_model(labeled_inputs)

        supervised_loss = F.cross_entropy(
            logits_sup,
            labeled_targets
        )

        weak_u = unlabeled_inputs[0]
        strong_u = unlabeled_inputs[-1]

        consistency_loss, mt_loss, sd_loss = (
            self.get_consistency_loss(
                weak_u,
                strong_u,
                lambda_u=lambda_u,
                lambda_sd=lambda_sd,
                return_components=True
            )
        )

        total_loss = supervised_loss + consistency_loss

        return {
            "total_loss": total_loss,
            "supervised_loss": supervised_loss,
            "consistency_loss": consistency_loss
        }
