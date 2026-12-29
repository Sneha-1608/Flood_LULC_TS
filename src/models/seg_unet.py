"""
src/models/seg_unet.py   (LULC2 v2)
===================================
U-Net (segmentation_models_pytorch) with an ImageNet ResNet-50 encoder for 7-class LULC.
smp adapts the first convolution to `in_channels` (9 for bands+indices, 6 for the band-only ablation).

v2: load_seg_model() tries torch.load(weights_only=True) first (safe loading, MINOR-3 in the
LULC1 audit) and only falls back to weights_only=False for old v1 checkpoints.
"""
import torch
import torch.nn as nn


def build_seg_unet(in_channels=9, num_classes=7, encoder_name="resnet50",
                   encoder_weights="imagenet", decoder_attention_type=None):
    import segmentation_models_pytorch as smp
    kwargs = dict(encoder_name=encoder_name, in_channels=in_channels, classes=num_classes,
                  activation=None, decoder_attention_type=decoder_attention_type)
    try:
        model = smp.Unet(encoder_weights=encoder_weights, **kwargs)
        if encoder_weights:
            print(f"[seg_unet] {encoder_name} encoder with '{encoder_weights}' weights loaded.")
    except Exception as e:
        if encoder_weights:
            raise RuntimeError(
                f"Could not download '{encoder_weights}' weights for {encoder_name} ({e}). "
                "Refusing to silently train from random init - this would change the paper's method. "
                "Check the internet connection and re-run.") from e
        model = smp.Unet(encoder_weights=None, **kwargs)
    return model


def model_config_dict(cfg):
    channels = cfg.get("channels") or list(range(int(cfg["in_channels"])))
    return {"in_channels": len(channels), "num_classes": int(cfg["num_classes"]),
            "encoder_name": cfg["encoder_name"]}


def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_seg_model(checkpoint_path, device="cpu"):
    """Rebuild the U-Net from a checkpoint saved by train_seg.py. Returns (model, ckpt)."""
    ckpt = safe_torch_load(checkpoint_path)
    mc = ckpt["model_config"]
    model = build_seg_unet(in_channels=mc["in_channels"], num_classes=mc["num_classes"],
                           encoder_name=mc["encoder_name"], encoder_weights=None)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
