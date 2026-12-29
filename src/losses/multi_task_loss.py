"""
src/losses/multi_task_loss.py   (Member 3 - Day 5)
==================================================
    L_total = lambda_seg * L_seg + lambda_reg * L_reg
    L_seg   = weighted CE + Dice        (Member 2's CEDiceLoss, ignore_index=255)
    L_reg   = SmoothL1(sigmoid(reg_logit), impervious_fraction)
    lambda_seg = 1.0, lambda_reg = 0.5

SmoothL1 beta = 0.1: the target lives in [0, 1], so the default beta=1 would make the loss
purely quadratic and very weak. beta=0.1 behaves like L1 for errors above 10 percentage points.
Samples with target < 0 (no valid pixel) are ignored by the regression term.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.seg_losses import CEDiceLoss


class MultiTaskLoss(nn.Module):

    def __init__(self, class_weights=None, num_classes=7, ignore_index=255,
                 ce_weight=1.0, dice_weight=1.0, lambda_seg=1.0, lambda_reg=0.5, beta=0.1):
        super().__init__()
        self.seg = CEDiceLoss(class_weights=class_weights, num_classes=num_classes,
                              ignore_index=ignore_index, ce_weight=ce_weight, dice_weight=dice_weight)
        self.lambda_seg = float(lambda_seg)
        self.lambda_reg = float(lambda_reg)
        self.beta = float(beta)

    def forward(self, seg_logits, reg_logit, mask, target):
        l_seg, parts = self.seg(seg_logits.float(), mask)

        valid = target >= 0
        if bool(valid.any()):
            pred = torch.sigmoid(reg_logit.float())[valid]
            l_reg = F.smooth_l1_loss(pred, target[valid].float(), beta=self.beta)
        else:
            l_reg = reg_logit.float().sum() * 0.0

        total = self.lambda_seg * l_seg + self.lambda_reg * l_reg
        return total, {"seg": float(l_seg.detach()), "reg": float(l_reg.detach()),
                       "ce": parts["ce"], "dice": parts["dice"]}
