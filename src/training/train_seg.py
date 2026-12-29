"""
src/training/train_seg.py   (LULC2 v2)
======================================
U-Net ResNet-50 training on the v2 cache (harmonised reflectance, train-only normalisation,
leakage-free spatial split). Resumable from Drive after Colab disconnects.

v2 fixes
  * SafeMLflow no longer touches mlflow attributes when MLflow is disabled (v1 raised
    AttributeError -> the notebook had to monkey-patch the class)
  * FIXED PROTOCOL: a resumed run must have the same protocol keys (epochs, lr, patience, loss,
    data). v1 raised early_stop_patience from 8 to 100 after early stopping had fired, which
    makes the reported schedule irreproducible. Change keys -> start a new run_name.
  * preprocessing dict (BOA offset, no-data rules, channel subset) and the exact normalisation
    statistics are stored in every checkpoint -> evaluation / inference cannot mismatch.
  * best checkpoint contains only tensors + plain Python types -> loads with weights_only=True
  * optional deterministic cuDNN for the final paper runs; seed list for multi-seed runs

Usage
  python src/training/train_seg.py --config configs/seg_unet_v2_<run>.yaml [--smoke-test] [--fresh]
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from src.datasets.lulc_dataset import (CachedLULCDataset, SegAugment, CLASS_NAMES, CHANNEL_NAMES,
                                       load_norm_stats, worker_init_fn)
from src.common.preprocessing import default_prep
from src.models.seg_unet import build_seg_unet, model_config_dict, count_parameters
from src.losses.seg_losses import CEDiceLoss
from src.training.seg_metrics import ConfusionMatrix, metrics_from_confusion, safe_metric_name

PROTOCOL_KEYS = ["epochs", "lr", "weight_decay", "warmup_epochs", "min_lr_ratio", "batch_size",
                 "ce_weight", "dice_weight", "early_stop_patience", "samples_per_epoch",
                 "spectral_aug_p", "encoder_name", "encoder_weights", "channels", "boa_offset",
                 "class_weights_json", "norm_csv", "drive_cache_dir", "seed", "init_from_ckpt", "region"]


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_class_weights(path, num_classes=7):
    data = json.loads(Path(path).read_text())
    w = data.get("training_weights") or data.get("weights")
    return [float(w[str(i)]) for i in range(num_classes)]


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def lr_lambda_factory(total_epochs, warmup_epochs, min_ratio):
    def fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = min(1.0, (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn


def protocol_of(cfg):
    return {k: cfg.get(k) for k in PROTOCOL_KEYS}


def protocol_hash(cfg):
    return hashlib.sha1(json.dumps(protocol_of(cfg), sort_keys=True, default=str).encode()).hexdigest()[:12]


class SafeMLflow:
    """MLflow wrapper: tracking problems (or MLflow being disabled) never crash training."""

    def __init__(self, enabled, uri, experiment):
        self.ok, self.m = False, None
        if not enabled:
            return
        try:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            import mlflow
            self.m = mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            self.ok = True
        except Exception as e:
            print(f"[mlflow] disabled ({e})")

    def _do(self, fn_name, *a, **k):
        if not self.ok:
            return None
        try:
            return getattr(self.m, fn_name)(*a, **k)
        except Exception as e:
            print(f"[mlflow] warning: {e}")
            return None

    def start(self, run_id=None, run_name=None):
        if not self.ok:
            return None
        try:
            run = self.m.start_run(run_id=run_id) if run_id else self.m.start_run(run_name=run_name)
            return run.info.run_id
        except Exception as e:
            print(f"[mlflow] could not resume run {run_id} ({e}); starting a new run")
            run = self._do("start_run", run_name=run_name)
            return run.info.run_id if run is not None else None

    def log_params(self, d):
        self._do("log_params", {k: str(v)[:400] for k, v in d.items()})

    def log_metrics(self, d, step):
        self._do("log_metrics", {k: float(v) for k, v in d.items()
                                 if isinstance(v, (int, float)) and np.isfinite(v)}, step=step)

    def set_tags(self, d):
        self._do("set_tags", d)

    def log_artifact(self, p):
        self._do("log_artifact", str(p))

    def end(self):
        self._do("end_run")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg, epoch, max_steps=None):
    model.train()
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    sums = {"loss": 0.0, "ce": 0.0, "dice": 0.0}
    n_ok = n_oom = n_nan = 0
    n_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    t0 = time.time()
    for step, (x, y) in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        try:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss, parts = criterion(logits, y)
            if not torch.isfinite(loss):
                n_nan += 1
                if n_nan > 20:
                    raise RuntimeError("More than 20 non-finite losses in one epoch - check the data/normalisation.")
                continue
            scaler.scale(loss).backward()
            if cfg.get("grad_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
        except torch.cuda.OutOfMemoryError:
            n_oom += 1
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"  [OOM] batch skipped at step {step} ({n_oom} so far)")
            if n_oom > int(cfg.get("max_oom_retries", 5)):
                raise RuntimeError("Repeated CUDA OOM. Lower batch_size -> this is a protocol change, "
                                   "so use a new run_name.")
            continue
        sums["loss"] += float(loss.detach())
        sums["ce"] += parts["ce"]
        sums["dice"] += parts["dice"]
        n_ok += 1
        if step % int(cfg.get("log_every", 50)) == 0 or step == n_steps:
            el = time.time() - t0
            print(f"  epoch {epoch + 1} | step {step:5d}/{n_steps} | loss {sums['loss'] / max(n_ok, 1):.4f} "
                  f"(ce {sums['ce'] / max(n_ok, 1):.4f}, dice {sums['dice'] / max(n_ok, 1):.4f}) | "
                  f"{step / el:.2f} it/s | ETA {el / step * (n_steps - step) / 60:.1f} min", flush=True)
    k = max(n_ok, 1)
    return {"train_loss": sums["loss"] / k, "train_ce": sums["ce"] / k, "train_dice": sums["dice"] / k,
            "oom_batches": n_oom, "nan_batches": n_nan}


@torch.no_grad()
def validate(model, loader, criterion, device, cfg, max_steps=None):
    model.eval()
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_index"], device=device)
    loss_sum, n = 0.0, 0
    for step, (x, y) in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss, _ = criterion(logits, y)
        if torch.isfinite(loss):
            loss_sum += float(loss)
            n += 1
        cm.update(logits.argmax(1), y)
    return loss_sum / max(n, 1), cm.numpy()


def _plain(obj):
    """Make an object weights_only-loadable (plain python types only)."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def train(cfg, smoke_test=False, fresh=False):
    set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = not bool(cfg.get("deterministic", False))
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU found - training on CPU will be extremely slow.")

    last_ckpt, best_ckpt, history_csv = Path(cfg["last_ckpt"]), Path(cfg["best_ckpt"]), Path(cfg["history_csv"])
    epochs = int(cfg["epochs"])
    max_train_steps = max_val_steps = None
    mlflow_enabled = bool(cfg.get("mlflow_enabled", True))
    if smoke_test:
        print("=" * 70 + "\nSMOKE TEST: 1 short epoch, throw-away files, no MLflow\n" + "=" * 70)
        last_ckpt = last_ckpt.with_name("_smoke_last.pth")
        best_ckpt = best_ckpt.with_name("_smoke_best.pth")
        history_csv = history_csv.with_name("_smoke_history.csv")
        for p in (last_ckpt, best_ckpt, history_csv):
            p.unlink(missing_ok=True)
        epochs, max_train_steps, max_val_steps, mlflow_enabled = 1, 10, 5, False

    if fresh and last_ckpt.exists():
        backup = last_ckpt.with_name(f"{last_ckpt.stem}_backup_{int(time.time())}.pth")
        shutil.move(str(last_ckpt), str(backup))
        print(f"--fresh: previous last checkpoint moved to {backup.name}")

    mean, std = load_norm_stats(cfg["norm_csv"])
    class_weights = load_class_weights(cfg["class_weights_json"], cfg["num_classes"])
    channels = cfg.get("channels") or list(range(9))
    prep = default_prep(cfg.get("boa_offset", 0.1), channels)

    cache_dir = cfg["local_cache_dir"]
    train_tf = SegAugment(geometric=True, spectral_p=float(cfg.get("spectral_aug_p", 0.5)))
    train_ds = CachedLULCDataset(cache_dir, "train", mean, std, transform=train_tf, channels=channels)
    val_ds = CachedLULCDataset(cache_dir, "val", mean, std, transform=None, channels=channels)
    for ds in (train_ds, val_ds):
        if float(ds.cache_meta.get("boa_offset", -1)) != float(prep["boa_offset"]):
            raise ValueError(f"Cache {cache_dir} was built with boa_offset={ds.cache_meta.get('boa_offset')} "
                             f"but config says {prep['boa_offset']}.")
    print(f"Train samples: {len(train_ds):,} | Val samples: {len(val_ds):,} | channels {[CHANNEL_NAMES[c] for c in channels]}")

    bs, nw = int(cfg["batch_size"]), int(cfg["num_workers"])
    g = torch.Generator()
    g.manual_seed(int(cfg["seed"]))
    common = dict(num_workers=nw, pin_memory=(device.type == "cuda"), worker_init_fn=worker_init_fn)
    if nw > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    spe = cfg.get("samples_per_epoch")
    if spe:
        sampler = RandomSampler(train_ds, replacement=True, num_samples=int(spe), generator=g)
        train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, drop_last=True, **common)
    else:
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True, generator=g, **common)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, **common)

    resume = last_ckpt.exists()
    model = build_seg_unet(in_channels=len(channels), num_classes=cfg["num_classes"],
                           encoder_name=cfg["encoder_name"],
                           encoder_weights=None if resume else cfg["encoder_weights"]).to(device)
    if not resume and cfg.get("init_from_ckpt"):
        # TRANSFER LEARNING: start from a model trained on another region (e.g. Pune) instead of ImageNet only
        src_ck = torch.load(cfg["init_from_ckpt"], map_location="cpu", weights_only=False)
        own = model.state_dict()
        ok = {k: v for k, v in src_ck["model_state"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(ok, strict=False)
        print(f"Initialised {len(ok)}/{len(own)} tensors from {cfg['init_from_ckpt']} "
              f"(region {src_ck.get('cfg', {}).get('region', '?')})")
    total_p, _ = count_parameters(model)
    print(f"U-Net ({cfg['encoder_name']}, {len(channels)} input channels) parameters: {total_p:,}")

    criterion = CEDiceLoss(class_weights=class_weights, num_classes=cfg["num_classes"],
                           ignore_index=cfg["ignore_index"], ce_weight=cfg["ce_weight"],
                           dice_weight=cfg["dice_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(epochs, int(cfg["warmup_epochs"]), float(cfg["min_lr_ratio"])))
    scaler = make_grad_scaler(bool(cfg["amp"]) and device.type == "cuda")

    start_epoch, best_miou, no_improve, run_id, history = 0, -1.0, 0, None, []
    phash = protocol_hash(cfg)
    if resume:
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        old = ck.get("protocol_hash")
        if old is not None and old != phash and not smoke_test and not cfg.get("allow_protocol_change", False):
            diff = {k: (ck["protocol"].get(k), cfg.get(k)) for k in PROTOCOL_KEYS
                    if ck["protocol"].get(k) != cfg.get(k)}
            raise RuntimeError(f"Protocol changed since this run started: {diff}. "
                               "For a paper the schedule must be fixed: set a NEW run_name (new files) "
                               "or revert the config.")
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        try:
            scaler.load_state_dict(ck["scaler_state"])
        except Exception:
            pass
        start_epoch = int(ck["epoch"]) + 1
        best_miou = float(ck.get("best_miou", -1.0))
        no_improve = int(ck.get("epochs_no_improve", 0))
        run_id = ck.get("mlflow_run_id")
        try:
            rng = ck["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if device.type == "cuda" and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        except Exception:
            pass
        if history_csv.exists():
            history = [h for h in pd.read_csv(history_csv).to_dict("records") if int(h["epoch"]) < start_epoch]
        print(f"RESUMING from epoch {start_epoch + 1} (best val mIoU so far {best_miou:.4f})")
        del ck

    if start_epoch >= epochs:
        print(f"Training already finished ({start_epoch}/{epochs} epochs).")
        return
    if no_improve >= int(cfg["early_stop_patience"]) and not smoke_test:
        print("Early stopping already triggered for this run - nothing to do (this is the final model).")
        return

    mlf = SafeMLflow(mlflow_enabled, cfg["mlflow_uri"], cfg["mlflow_experiment"])
    run_id = mlf.start(run_id=run_id, run_name=cfg.get("run_name"))
    if run_id and start_epoch == 0:
        mlf.log_params({
            "bands": ",".join(CHANNEL_NAMES[c] for c in channels), "in_channels": len(channels),
            "num_classes": cfg["num_classes"], "patch_size": cfg["patch_size"],
            "encoder": cfg["encoder_name"], "encoder_weights": cfg["encoder_weights"],
            "lr": cfg["lr"], "batch_size": bs, "epochs": epochs, "weight_decay": cfg["weight_decay"],
            "warmup_epochs": cfg["warmup_epochs"], "early_stop_patience": cfg["early_stop_patience"],
            "loss": f"{cfg['ce_weight']}*weightedCE + {cfg['dice_weight']}*Dice",
            "class_weights": ",".join(f"{w:.3f}" for w in class_weights),
            "augmentation": "hflip,vflip,rot90,spectral(b/c/gain)", "boa_offset": prep["boa_offset"],
            "overlap_buffer_m": cfg.get("overlap_buffer_m"), "train_samples": len(train_ds),
            "val_samples": len(val_ds), "seed": cfg["seed"], "protocol_hash": phash,
        })
        mlf.set_tags({"stage": "lulc2_v2", "run_name": cfg.get("run_name", ""), "region": cfg.get("region", ""),
                      "init_from": str(cfg.get("init_from_ckpt") or "imagenet")})

    model_cfg = model_config_dict(cfg)
    common_ckpt = {"model_config": model_cfg, "norm_mean": mean.tolist(), "norm_std": std.tolist(),
                   "class_names": CLASS_NAMES, "channel_names": [CHANNEL_NAMES[c] for c in channels],
                   "preprocessing": prep, "class_weights": class_weights, "protocol": _plain(protocol_of(cfg)),
                   "protocol_hash": phash, "cfg": _plain(cfg)}
    try:
        for epoch in range(start_epoch, epochs):
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"\n{'=' * 70}\nEpoch {epoch + 1}/{epochs}  (lr {lr_now:.2e})\n{'=' * 70}")
            t_ep = time.time()
            tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, cfg, epoch,
                                 max_steps=max_train_steps)
            val_loss, cm = validate(model, val_loader, criterion, device, cfg, max_steps=max_val_steps)
            vm = metrics_from_confusion(cm, CLASS_NAMES)
            scheduler.step()

            row = {"epoch": epoch, "lr": lr_now, **tr, "val_loss": val_loss, "val_miou": vm["miou"],
                   "val_oa": vm["overall_accuracy"], "val_mean_f1": vm["mean_f1"], "val_kappa": vm["kappa"],
                   "epoch_minutes": (time.time() - t_ep) / 60}
            for name, m in vm["per_class"].items():
                row[f"val_iou_{safe_metric_name(name)}"] = m["iou"]
            history.append(row)
            history_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(history_csv, index=False)

            improved = np.isfinite(vm["miou"]) and vm["miou"] > best_miou
            if improved:
                best_miou, no_improve = vm["miou"], 0
                atomic_torch_save({"epoch": epoch, "model_state": model.state_dict(),
                                   "val_metrics": _plain(vm), **common_ckpt}, best_ckpt)
            else:
                no_improve += 1

            atomic_torch_save({
                "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                "best_miou": best_miou, "epochs_no_improve": no_improve, "mlflow_run_id": run_id,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                **common_ckpt}, last_ckpt)

            mlf.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if improved:
                mlf.set_tags({"best_epoch": str(epoch + 1), "best_val_miou": f"{best_miou:.4f}"})
            print(f"\nEpoch {epoch + 1} done in {row['epoch_minutes']:.1f} min | train {tr['train_loss']:.4f} | "
                  f"val {val_loss:.4f} | val mIoU {vm['miou']:.4f} | OA {vm['overall_accuracy']:.4f} | "
                  f"kappa {vm['kappa']:.4f}{'  <-- NEW BEST (saved)' if improved else ''}")
            print("  per-class IoU: " + ", ".join(f"{n}={m['iou']:.3f}" for n, m in vm["per_class"].items()))
            if no_improve >= int(cfg["early_stop_patience"]) and not smoke_test:
                print(f"\nEarly stopping: no val-mIoU improvement for {no_improve} epochs.")
                break
    finally:
        mlf.end()

    if smoke_test:
        for p in (last_ckpt, best_ckpt, history_csv):
            p.unlink(missing_ok=True)
        print("smoke test OK - throw-away files removed")
        return
    print(f"\nTraining finished. Best val mIoU = {best_miou:.4f}\nBest checkpoint : {best_ckpt}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    train(cfg, smoke_test=args.smoke_test, fresh=args.fresh)


if __name__ == "__main__":
    main()
