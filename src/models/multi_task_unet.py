"""
src/models/multi_task_unet.py   (Member 3 - Day 5)
==================================================
Multi-task U-Net with ONE shared encoder.

    9-ch image -> ResNet-50 encoder (shared, same as Member 2)
                    |-> U-Net decoder + seg head -> (B, 7, H, W) class logits
                    '-> GAP(deepest features) -> FC -> ReLU -> Dropout -> FC -> (B,) logit
                        impervious fraction = sigmoid(logit)

The segmentation branch is Member 2's smp.Unet unchanged, so Member 2's checkpoint
(models/seg_unet_best.pth) can warm-start this model with load_seg_weights().
"""
import torch
import torch.nn as nn

from src.models.seg_unet import build_seg_unet


class MultiTaskUNet(nn.Module):

    def __init__(self, in_channels=9, num_classes=7, encoder_name="resnet50",
                 encoder_weights="imagenet", reg_hidden=256, reg_dropout=0.2):
        super().__init__()
        self.unet = build_seg_unet(in_channels=in_channels, num_classes=num_classes,
                                   encoder_name=encoder_name, encoder_weights=encoder_weights)
        enc_ch = int(self.unet.encoder.out_channels[-1])
        self.reg_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(enc_ch, reg_hidden), nn.ReLU(inplace=True),
            nn.Dropout(reg_dropout),
            nn.Linear(reg_hidden, 1),
        )
        self._decoder_star = None      # smp versions differ: decoder(*feats) vs decoder(feats)

    def _decode(self, feats):
        if self._decoder_star is None:
            try:
                out = self.unet.decoder(*feats)
                self._decoder_star = True
                return out
            except TypeError:
                self._decoder_star = False
        return self.unet.decoder(*feats) if self._decoder_star else self.unet.decoder(feats)

    def forward(self, x):
        feats = self.unet.encoder(x)
        seg_logits = self.unet.segmentation_head(self._decode(feats))
        reg_logit = self.reg_head(feats[-1]).squeeze(1)
        return seg_logits, reg_logit


def multitask_config_dict(cfg):
    return {"in_channels": int(cfg["in_channels"]), "num_classes": int(cfg["num_classes"]),
            "encoder_name": cfg["encoder_name"], "reg_hidden": int(cfg.get("reg_hidden", 256)),
            "reg_dropout": float(cfg.get("reg_dropout", 0.2))}


def build_multi_task_unet(cfg, encoder_weights="imagenet"):
    mc = multitask_config_dict(cfg)
    return MultiTaskUNet(encoder_weights=encoder_weights, **mc)


def load_seg_weights(model, seg_ckpt_path):
    """Warm start: copy Member 2's trained U-Net (encoder+decoder+seg head) into the shared branch.
    Returns the seg checkpoint's preprocessing dict (BOA offset, channels...), which the multi-task
    checkpoint must inherit so that inference uses exactly the same input conversion."""
    from src.common.preprocessing import prep_from_checkpoint
    ck = torch.load(seg_ckpt_path, map_location="cpu", weights_only=False)
    model.unet.load_state_dict(ck["model_state"], strict=True)
    miou = (ck.get("val_metrics") or {}).get("miou")
    print(f"[multi_task_unet] warm-started from {seg_ckpt_path} "
          f"(epoch {int(ck.get('epoch', -1)) + 1}, val mIoU {miou if miou is None else round(miou, 4)})")
    return prep_from_checkpoint(ck)


def load_multitask_model(checkpoint_path, device="cpu"):
    """Rebuild the multi-task model from a checkpoint. Returns (model, ckpt)."""
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    model = MultiTaskUNet(encoder_weights=None, **mc)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return model, ck
