"""
src/losses/seg_losses.py   (LULC2 v2 - unchanged maths, kept for LULC3 compatibility)
=====================================================================================
    L_seg = ce_weight * WeightedCrossEntropy + dice_weight * SoftDice     (ignore_index = 255)
Dice is averaged over the classes present in the batch. Both terms are computed in float32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes=7, ignore_index=255, smooth=1.0):
        super().__init__()
        self.num_classes, self.ignore_index, self.smooth = num_classes, ignore_index, smooth

    def forward(self, logits, target):
        probs = logits.float().softmax(dim=1)
        valid = target != self.ignore_index
        t = torch.where(valid, target, torch.zeros_like(target))
        onehot = F.one_hot(t, self.num_classes).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        probs, onehot = probs * v, onehot * v
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        card = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (card + self.smooth)
        present = onehot.sum(dims) > 0
        if present.any():
            return (1.0 - dice[present]).mean()
        return logits.sum() * 0.0


class CEDiceLoss(nn.Module):
    """forward() returns (total_loss, {"ce": float, "dice": float})."""

    def __init__(self, class_weights=None, num_classes=7, ignore_index=255, ce_weight=1.0, dice_weight=1.0):
        super().__init__()
        w = torch.as_tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.ce = nn.CrossEntropyLoss(weight=w, ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ignore_index = ignore_index
        self.ce_weight, self.dice_weight = float(ce_weight), float(dice_weight)

    def forward(self, logits, target):
        logits = logits.float()
        if not (target != self.ignore_index).any():
            return logits.sum() * 0.0, {"ce": 0.0, "dice": 0.0}
        ce = self.ce(logits, target)
        dice = self.dice(logits, target) if self.dice_weight > 0 else logits.sum() * 0.0
        total = self.ce_weight * ce + self.dice_weight * dice
        return total, {"ce": float(ce.detach()), "dice": float(dice.detach())}
