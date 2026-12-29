"""
src/training/train_multi_task.py   (Member 3 - v3)
==================================================
Trains the shared-encoder multi-task U-Net (7-class LULC + built-up-fraction regression)
on the LULC2 v2 data (harmonised cache, overlap-excluded split, train-only norm stats).

v3 changes (audit C5): the segmentation branch is frozen only for `freeze_epochs` warm-up epochs
and a checkpoint is only eligible as "best" AFTER the branch has been unfrozen, so the reported
model really is jointly trained (v1 picked epoch 2, i.e. Member 2's weights unchanged).
The checkpoint stores the seg model's preprocessing (BOA offset) for inference.

Built for Colab runtimes that disconnect:
  * a full "last" checkpoint is written atomically to Drive after EVERY epoch
  * re-running the same command resumes from it (model, optimizer, scheduler, scaler, RNG, history)
  * --max-minutes stops cleanly after an epoch when the session budget is nearly used up
  * epochs are short (cfg["mt_samples_per_epoch"] random samples) so little work is lost
  * the first run warm-starts from Member 2's seg_unet_best.pth (much faster convergence)

MLflow : params (bands, patch size, LR, batch size, lambdas), per-epoch train/val loss, mIoU,
         per-class IoU, regression MAE / RMSE / R2.

Usage
-----
  python src/training/train_multi_task.py --config configs/multi_task_config.yaml
  python src/training/train_multi_task.py --config ... --max-minutes 90
  python src/training/train_multi_task.py --config ... --smoke-test
  python src/training/train_multi_task.py --config ... --reset      # DELETE old multi-task training files (no backups) and exit
  python src/training/train_multi_task.py --config ... --fresh      # --reset, then train
  python src/training/train_multi_task.py --config ... --evaluate val test
"""
import argparse
import json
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

from src.datasets.lulc_dataset import SegAugment, CLASS_NAMES, CHANNEL_NAMES, load_norm_stats, worker_init_fn
from src.datasets.multi_task_dataset import MultiTaskLULCDataset
from src.models.seg_unet import count_parameters
from src.models.multi_task_unet import (build_multi_task_unet, multitask_config_dict,
                                        load_seg_weights, load_multitask_model)
from src.losses.multi_task_loss import MultiTaskLoss
from src.training.seg_metrics import ConfusionMatrix, metrics_from_confusion, safe_metric_name
from src.training.train_seg import (atomic_torch_save, set_seed, load_class_weights,
                                    make_grad_scaler, lr_lambda_factory, SafeMLflow)


class NullMLflow:
    """Stand-in used when MLflow is disabled (smoke test) or not importable."""
    def start(self, *a, **k): return None
    def log_params(self, *a, **k): pass
    def log_metrics(self, *a, **k): pass
    def set_tags(self, *a, **k): pass
    def end(self, *a, **k): pass


def reset_training_files(cfg, include_smoke=True):
    """Delete the multi-task checkpoints / history / MLflow experiment (REPLACE, never duplicate)."""
    models_dir = Path(cfg["models_dir"])
    victims = [Path(cfg["last_ckpt"]), Path(cfg["best_ckpt"]), Path(cfg["history_csv"])]
    victims += list(models_dir.glob(Path(cfg["last_ckpt"]).stem + "_backup_*.pth"))
    if include_smoke:
        victims += [models_dir / "_mt_smoke_last.pth", models_dir / "_mt_smoke_best.pth",
                    Path(cfg["reports_dir"]) / "_mt_smoke_history.csv"]
    n = 0
    for f in victims:
        if f.exists():
            f.unlink()
            n += 1
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow_uri"])
        exp = mlflow.get_experiment_by_name(cfg["mlflow_experiment"])
        if exp is not None:
            root = Path(cfg["mlflow_uri"].replace("file://", ""))
            shutil.rmtree(root / str(exp.experiment_id), ignore_errors=True)
            n += 1
    except Exception as e:
        print(f"[reset] MLflow experiment not removed ({e})")
    print(f"[reset] removed {n} old file(s)/folder(s)")


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def regression_metrics(pred_frac, true_frac, seg_frac=None):
    """MAE / RMSE in percentage points of impervious cover, plus R2, and two honest baselines:
       * best constant predictor (the median of the evaluated targets, i.e. an oracle constant)
       * the built-up share read straight from the model's own segmentation map ("seg-derived")
    """
    pred = np.asarray(pred_frac, dtype=np.float64) * 100.0
    true = np.asarray(true_frac, dtype=np.float64) * 100.0
    nan = float("nan")
    if pred.size == 0:
        return {"mae_pct": nan, "rmse_pct": nan, "r2": nan, "n": 0, "mean_true_pct": nan,
                "rel_mae_pct": nan, "mae_const_pct": nan, "mae_segder_pct": nan, "rmse_segder_pct": nan}
    err = pred - true
    ss_tot = float(((true - true.mean()) ** 2).sum())
    r2 = 1.0 - float((err ** 2).sum()) / ss_tot if ss_tot > 1e-12 else nan
    out = {"mae_pct": float(np.abs(err).mean()), "rmse_pct": float(np.sqrt((err ** 2).mean())),
           "r2": r2, "n": int(pred.size), "mean_true_pct": float(true.mean()),
           "rel_mae_pct": float(np.abs(err).mean() / max(true.mean(), 1e-9) * 100.0),
           "mae_const_pct": float(np.abs(true - np.median(true)).mean()),
           "mae_segder_pct": nan, "rmse_segder_pct": nan}
    if seg_frac is not None and len(seg_frac) == len(true):
        e2 = np.asarray(seg_frac, dtype=np.float64) * 100.0 - true
        out["mae_segder_pct"] = float(np.abs(e2).mean())
        out["rmse_segder_pct"] = float(np.sqrt((e2 ** 2).mean()))
    return out


def selection_score(miou, rmse_pct):
    """Best-checkpoint criterion: higher mIoU AND lower regression RMSE (0-1 scale) both help."""
    if not (np.isfinite(miou) and np.isfinite(rmse_pct)):
        return -1e9
    return float(miou) - float(rmse_pct) / 100.0


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def make_loaders(cfg, device, mean, std, splits=("train", "val")):
    cache_dir = cfg["local_cache_dir"]
    bs, nw = int(cfg["batch_size"]), int(cfg["num_workers"])
    common = dict(num_workers=nw, pin_memory=(device.type == "cuda"), worker_init_fn=worker_init_fn)
    if nw > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    kw = dict(builtup_class=cfg["builtup_class"], ignore_index=cfg["ignore_index"])

    out = {}
    if "train" in splits:
        tf = SegAugment(geometric=True, spectral_p=float(cfg.get("spectral_aug_p", 0.5)))
        ds = MultiTaskLULCDataset(cache_dir, "train", mean, std, transform=tf, **kw)
        spe = cfg.get("mt_samples_per_epoch")
        if spe:
            sampler = RandomSampler(ds, replacement=True, num_samples=int(spe))
            out["train"] = DataLoader(ds, batch_size=bs, sampler=sampler, drop_last=True, **common)
        else:
            out["train"] = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, **common)
    for s in splits:
        if s == "train":
            continue
        ds = MultiTaskLULCDataset(cache_dir, s, mean, std, transform=None, **kw)
        out[s] = DataLoader(ds, batch_size=bs * 2, shuffle=False, **common)
    return out


# --------------------------------------------------------------------------------------
# train / validate
# --------------------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg, epoch, max_steps=None,
                    freeze_seg=False):
    model.train()
    if freeze_seg:
        model.unet.eval()                 # frozen branch: no BatchNorm statistics drift either
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    sums = {"loss": 0.0, "seg": 0.0, "reg": 0.0}
    n_ok = n_oom = n_nan = 0
    n_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    t0 = time.time()

    for step, (x, y, t) in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        t = t.to(device, non_blocking=True)
        try:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                seg, reg = model(x)
            loss, parts = criterion(seg, reg, y, t)

            if not torch.isfinite(loss):
                n_nan += 1
                optimizer.zero_grad(set_to_none=True)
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
                raise RuntimeError("Repeated CUDA out-of-memory. Lower CFG['batch_size'] (e.g. 16 -> 8), "
                                   "re-run SETUP and re-run training - it resumes from the last epoch.")
            continue

        sums["loss"] += float(loss.detach())
        sums["seg"] += parts["seg"]
        sums["reg"] += parts["reg"]
        n_ok += 1

        if step % int(cfg.get("log_every", 50)) == 0 or step == n_steps:
            el = time.time() - t0
            k = max(n_ok, 1)
            print(f"  epoch {epoch + 1} | step {step:5d}/{n_steps} | loss {sums['loss'] / k:.4f} "
                  f"(seg {sums['seg'] / k:.4f}, reg {sums['reg'] / k:.4f}) | "
                  f"{step / el:.2f} it/s | ETA {el / step * (n_steps - step) / 60:.1f} min", flush=True)

    if n_nan:
        print(f"  WARNING: {n_nan} non-finite losses skipped this epoch")
    k = max(n_ok, 1)
    return {"train_loss": sums["loss"] / k, "train_seg_loss": sums["seg"] / k,
            "train_reg_loss": sums["reg"] / k, "oom_batches": n_oom}


@torch.no_grad()
def validate(model, loader, criterion, device, cfg, max_steps=None, return_preds=False):
    model.eval()
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    cm = ConfusionMatrix(cfg["num_classes"], cfg["ignore_index"], device=device)
    loss_sum, n = 0.0, 0
    preds, tgts, segf = [], [], []
    bu, ig = int(cfg["builtup_class"]), int(cfg["ignore_index"])
    for step, (x, y, t) in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        t = t.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            seg, reg = model(x)
        loss, _ = criterion(seg, reg, y, t)
        if torch.isfinite(loss):
            loss_sum += float(loss)
            n += 1
        cls = seg.argmax(1)
        cm.update(cls, y)
        v = t >= 0
        valid_px = y != ig
        n_valid = valid_px.flatten(1).sum(1).clamp(min=1).float()
        sf = ((cls == bu) & valid_px).flatten(1).sum(1).float() / n_valid     # built-up share of the predicted map
        preds.append(torch.sigmoid(reg.float())[v].cpu())
        tgts.append(t[v].cpu())
        segf.append(sf[v].cpu())

    p = torch.cat(preds).numpy() if preds else np.zeros(0)
    g = torch.cat(tgts).numpy() if tgts else np.zeros(0)
    sfa = torch.cat(segf).numpy() if segf else np.zeros(0)
    out = (loss_sum / max(n, 1), cm.numpy(), regression_metrics(p, g, sfa))
    return out + ((p, g, sfa),) if return_preds else out


# --------------------------------------------------------------------------------------
# training driver
# --------------------------------------------------------------------------------------
def train(cfg, smoke_test=False, fresh=False, max_minutes=None):
    session_start = time.time()
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU found - training on CPU will be extremely slow.")

    models_dir, reports_dir = Path(cfg["models_dir"]), Path(cfg["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt, best_ckpt = Path(cfg["last_ckpt"]), Path(cfg["best_ckpt"])
    history_csv = Path(cfg["history_csv"])
    epochs = int(cfg["epochs"])
    max_train_steps = max_val_steps = None
    mlflow_enabled = bool(cfg.get("mlflow_enabled", True))

    if smoke_test:
        print("=" * 70 + "\nSMOKE TEST: 1 short epoch, separate files, no MLflow\n" + "=" * 70)
        last_ckpt = models_dir / "_mt_smoke_last.pth"
        best_ckpt = models_dir / "_mt_smoke_best.pth"
        history_csv = reports_dir / "_mt_smoke_history.csv"
        for p in (last_ckpt, best_ckpt, history_csv):
            if p.exists():
                p.unlink()
        epochs, max_train_steps, max_val_steps = 1, 10, 5
        mlflow_enabled = False
        cfg = dict(cfg, mt_samples_per_epoch=None)

    if fresh and not smoke_test:
        reset_training_files(cfg)

    mean, std = load_norm_stats(cfg["norm_csv"])
    class_weights = load_class_weights(cfg["class_weights_json"], cfg["num_classes"])
    loaders = make_loaders(cfg, device, mean, std, splits=("train", "val"))
    train_loader, val_loader = loaders["train"], loaders["val"]
    print(f"Train samples/epoch: {len(train_loader) * int(cfg['batch_size']):,} "
          f"(pool {len(train_loader.dataset):,}) | Val samples: {len(val_loader.dataset):,}")

    # ---- model ------------------------------------------------------------------
    resume = last_ckpt.exists()
    seg_ckpt = Path(cfg["init_from_seg"]) if cfg.get("init_from_seg") else None
    warm = (not resume) and seg_ckpt is not None and seg_ckpt.exists()
    model = build_multi_task_unet(
        cfg, encoder_weights=None if (resume or warm) else cfg["encoder_weights"]).to(device)
    from src.common.preprocessing import default_prep
    prep = default_prep(float(cfg.get("boa_offset", 0.1)))
    if warm:
        prep = load_seg_weights(model, seg_ckpt)
    elif not resume:
        print("No Member-2 checkpoint found -> starting from ImageNet encoder weights.")
    total_p, train_p = count_parameters(model)
    print(f"Multi-task U-Net ({cfg['encoder_name']}) parameters: {total_p:,} (trainable {train_p:,})")

    criterion = MultiTaskLoss(class_weights=class_weights, num_classes=cfg["num_classes"],
                              ignore_index=cfg["ignore_index"], ce_weight=cfg["ce_weight"],
                              dice_weight=cfg["dice_weight"], lambda_seg=cfg["lambda_seg"],
                              lambda_reg=cfg["lambda_reg"], beta=cfg["smoothl1_beta"]).to(device)
    lr_seg, lr_reg = float(cfg["lr_seg"]), float(cfg["lr_reg"])
    optimizer = torch.optim.AdamW([
        {"params": model.unet.parameters(), "lr": lr_seg},          # pretrained segmentation branch: gentle
        {"params": model.reg_head.parameters(), "lr": lr_reg},      # new regression head: faster
    ], weight_decay=float(cfg["weight_decay"]))
    freeze_epochs = 0 if smoke_test else int(cfg.get("freeze_epochs", 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(epochs, int(cfg["warmup_epochs"]), float(cfg["min_lr_ratio"])))
    scaler = make_grad_scaler(bool(cfg["amp"]) and device.type == "cuda")

    start_epoch, best_score, no_improve, run_id = 0, -1e9, 0, None
    history = []
    if resume:
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        prep = ck.get("preprocessing", prep)
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        try:
            scaler.load_state_dict(ck["scaler_state"])
        except Exception:
            pass
        for g, base in zip(optimizer.param_groups, (lr_seg, lr_reg)):
            g["initial_lr"] = base
        scheduler.base_lrs = [lr_seg, lr_reg]
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck.get("best_score", -1e9))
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
            history = [h for h in pd.read_csv(history_csv).to_dict("records")
                       if int(h["epoch"]) < start_epoch]
        print(f"RESUMING from epoch {start_epoch + 1}/{epochs} (best score so far {best_score:.4f})")
        del ck

    if start_epoch >= epochs:
        print(f"Training already finished ({start_epoch}/{epochs} epochs). "
              "Increase CFG['epochs'] to train longer.")
        return
    if no_improve >= int(cfg["early_stop_patience"]) and not smoke_test:
        print("Early stopping was already triggered earlier. Use --fresh or raise 'early_stop_patience'.")
        return

    # ---- MLflow -----------------------------------------------------------------
    mlf = SafeMLflow(mlflow_enabled, cfg["mlflow_uri"], cfg["mlflow_experiment"])
    if mlf.m is None:                      # disabled (smoke test) or mlflow missing -> no-op logger
        mlf = NullMLflow()
    run_id = mlf.start(run_id=run_id, run_name=cfg.get("mlflow_run_name", "multitask_unet"))
    if run_id and start_epoch == 0:
        mlf.log_params({
            "bands": ",".join(CHANNEL_NAMES), "in_channels": cfg["in_channels"],
            "num_classes": cfg["num_classes"], "patch_size": cfg["patch_size"],
            "encoder": cfg["encoder_name"], "warm_start_from_seg": bool(warm),
            "lr_seg": lr_seg, "lr_reg": lr_reg, "freeze_epochs": freeze_epochs,
            "batch_size": cfg["batch_size"], "epochs": epochs,
            "weight_decay": cfg["weight_decay"], "lambda_seg": cfg["lambda_seg"],
            "lambda_reg": cfg["lambda_reg"], "smoothl1_beta": cfg["smoothl1_beta"],
            "reg_head": f"GAP-FC{cfg['reg_hidden']}-FC1-sigmoid",
            "class_weights": ",".join(f"{w:.3f}" for w in class_weights),
            "samples_per_epoch": cfg.get("mt_samples_per_epoch") or len(train_loader.dataset),
            "amp": cfg["amp"],
        })
        mlf.set_tags({"member": "M3", "stage": "day5_multitask", "best_checkpoint": str(best_ckpt)})

    model_cfg = multitask_config_dict(cfg)
    budget = None if max_minutes is None else float(max_minutes) * 60.0
    stopped_for_budget = False
    last_epoch_secs = 0.0
    try:
        for epoch in range(start_epoch, epochs):
            lr_now = optimizer.param_groups[0]["lr"]
            frozen = epoch < freeze_epochs
            for prm in model.unet.parameters():
                prm.requires_grad = not frozen
            print(f"\n{'=' * 70}\nEpoch {epoch + 1}/{epochs}  (lr seg {lr_now:.2e})"
                  f"{'  [segmentation branch FROZEN - training regression head only]' if frozen else ''}\n{'=' * 70}")
            t_ep = time.time()

            tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                 device, cfg, epoch, max_steps=max_train_steps, freeze_seg=frozen)
            val_loss, cm, reg = validate(model, val_loader, criterion, device, cfg, max_steps=max_val_steps)
            vm = metrics_from_confusion(cm, CLASS_NAMES)
            scheduler.step()
            score = selection_score(vm["miou"], reg["rmse_pct"])

            row = {"epoch": epoch, "lr": lr_now, **tr, "val_loss": val_loss,
                   "val_miou": vm["miou"], "val_oa": vm["overall_accuracy"],
                   "val_mean_f1": vm["mean_f1"], "val_mae_pct": reg["mae_pct"],
                   "val_rmse_pct": reg["rmse_pct"], "val_r2": reg["r2"], "val_mae_const_pct": reg["mae_const_pct"],
                   "val_mae_segder_pct": reg["mae_segder_pct"], "score": score,
                   "epoch_minutes": (time.time() - t_ep) / 60}
            for name, m in vm["per_class"].items():
                row[f"val_iou_{safe_metric_name(name)}"] = m["iou"]
            history.append(row)
            history_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(history_csv, index=False)

            eligible = smoke_test or epoch >= freeze_epochs        # audit C5: only jointly trained epochs
            improved = eligible and score > best_score
            if improved:
                best_score, no_improve = score, 0
                atomic_torch_save({
                    "epoch": epoch, "model_state": model.state_dict(), "model_config": model_cfg,
                    "norm_mean": mean.tolist(), "norm_std": std.tolist(),
                    "class_names": CLASS_NAMES, "channel_names": CHANNEL_NAMES,
                    "val_metrics": vm, "val_regression": reg, "score": score, "cfg": cfg,
                    "preprocessing": prep, "init_from": str(seg_ckpt) if seg_ckpt else None,
                    "jointly_trained": bool(epoch >= freeze_epochs),
                }, best_ckpt)
            elif eligible:
                no_improve += 1

            atomic_torch_save({
                "epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(), "best_score": best_score,
                "epochs_no_improve": no_improve, "mlflow_run_id": run_id, "model_config": model_cfg,
                "norm_mean": mean.tolist(), "norm_std": std.tolist(),
                "class_names": CLASS_NAMES, "channel_names": CHANNEL_NAMES, "cfg": cfg, "preprocessing": prep,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
            }, last_ckpt)

            mlf.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if improved:
                mlf.set_tags({"best_epoch": str(epoch + 1), "best_score": f"{best_score:.4f}"})

            print(f"\nEpoch {epoch + 1} done in {row['epoch_minutes']:.1f} min | train {tr['train_loss']:.4f} "
                  f"| val {val_loss:.4f} | mIoU {vm['miou']:.4f} | OA {vm['overall_accuracy']:.4f} | "
                  f"MAE {reg['mae_pct']:.2f} pp | RMSE {reg['rmse_pct']:.2f} pp | R2 {reg['r2']:.3f}"
                  f"{'  <-- NEW BEST (saved)' if improved else ''}"
                  f"{'  (warm-up epoch: not eligible as best)' if not eligible else ''}")
            print("  per-class IoU: " + ", ".join(f"{n}={m['iou']:.3f}" for n, m in vm["per_class"].items()))

            if no_improve >= int(cfg["early_stop_patience"]) and not smoke_test:
                print(f"\nEarly stopping: no improvement for {no_improve} epochs.")
                break

            last_epoch_secs = time.time() - t_ep
            if budget is not None and epoch + 1 < epochs:
                if (time.time() - session_start) + 1.2 * last_epoch_secs > budget:
                    stopped_for_budget = True
                    print(f"\nTime budget ({max_minutes} min) almost used. Progress is saved; "
                          "run this cell again (after a restart if needed) to continue.")
                    break
    finally:
        mlf.end()

    if stopped_for_budget:
        print(f"PAUSED at epoch {len(history)}/{epochs}. Best score so far {best_score:.4f}")
    else:
        print(f"\nTraining finished. Best score = {best_score:.4f}")
    print(f"Best checkpoint : {best_ckpt}\nLast checkpoint : {last_ckpt}")
    if smoke_test:                        # throw-away files must not pile up on Drive
        for f in (last_ckpt, best_ckpt, history_csv):
            if f.exists():
                f.unlink()
        print("smoke-test files removed")


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
def evaluate_checkpoint(cfg, split="val", checkpoint=None, reports_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint or cfg["best_ckpt"]
    model, ck = load_multitask_model(ckpt_path, device=device)
    mean = np.asarray(ck["norm_mean"], np.float32)
    std = np.asarray(ck["norm_std"], np.float32)
    loaders = make_loaders(cfg, device, mean, std, splits=(split,))
    class_weights = load_class_weights(cfg["class_weights_json"], cfg["num_classes"])
    criterion = MultiTaskLoss(class_weights=class_weights, num_classes=cfg["num_classes"],
                              ignore_index=cfg["ignore_index"], lambda_seg=cfg["lambda_seg"],
                              lambda_reg=cfg["lambda_reg"], beta=cfg["smoothl1_beta"]).to(device)
    val_loss, cm, reg, (p, g, sfa) = validate(model, loaders[split], criterion, device, cfg, return_preds=True)
    vm = metrics_from_confusion(cm, CLASS_NAMES)

    rdir = Path(reports_dir or cfg["reports_dir"])
    rdir.mkdir(parents=True, exist_ok=True)
    rows = [{"class": n, **m} for n, m in vm["per_class"].items()]
    pd.DataFrame(rows).to_csv(rdir / f"multitask_metrics_{split}.csv", index=False)
    pd.DataFrame({"true_pct": g * 100, "pred_pct": p * 100, "seg_derived_pct": sfa * 100}).to_csv(
        rdir / f"multitask_reg_pred_{split}.csv", index=False)
    (rdir / f"multitask_regression_{split}.json").write_text(json.dumps(reg, indent=2))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(rdir / f"multitask_confusion_{split}.csv")
    return {"split": split, "epoch": int(ck["epoch"]) + 1, "loss": val_loss, "seg": vm, "reg": reg}


def format_eval(res):
    seg, reg = res["seg"], res["reg"]
    lines = [f"=== {res['split'].upper()}  (checkpoint epoch {res['epoch']}) ===",
             f"Segmentation : mIoU {seg['miou']:.4f} | overall acc {seg['overall_accuracy']:.4f} | "
             f"mean F1 {seg['mean_f1']:.4f}",
             "Per-class IoU: " + ", ".join(f"{n} {m['iou']:.3f}" for n, m in seg["per_class"].items()),
             f"Built-up fraction (WorldCover target, cache subset): MAE {reg['mae_pct']:.2f} pp | RMSE {reg['rmse_pct']:.2f} pp | "
             f"R2 {reg['r2']:.3f} | n={reg['n']:,} patches",
             f"  context     : mean target {reg['mean_true_pct']:.2f}% -> relative MAE {reg['rel_mae_pct']:.0f}% of the mean",
             f"  baselines   : best constant MAE {reg['mae_const_pct']:.2f} pp | "
             f"built-up share from the model's own seg map MAE {reg['mae_segder_pct']:.2f} pp "
             f"(RMSE {reg['rmse_segder_pct']:.2f} pp)", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/multi_task_config.yaml"))
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="delete old multi-task training files, then train")
    ap.add_argument("--reset", action="store_true", help="only delete old multi-task training files and exit")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--evaluate", nargs="+", default=None, metavar="SPLIT",
                    help="evaluate best checkpoint on these splits (val test) instead of training")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.reset:
        reset_training_files(cfg)
        return

    if args.evaluate:
        texts = []
        for split in args.evaluate:
            res = evaluate_checkpoint(cfg, split)
            txt = format_eval(res)
            print(txt)
            texts.append(txt)
        out = Path(cfg["reports_dir"]) / "multitask_metrics.txt"
        out.write_text(f"Checkpoint: {cfg['best_ckpt']}\n\n" + "\n".join(texts))
        print("saved ->", out)
        return

    train(cfg, smoke_test=args.smoke_test, fresh=args.fresh, max_minutes=args.max_minutes)


if __name__ == "__main__":
    main()
