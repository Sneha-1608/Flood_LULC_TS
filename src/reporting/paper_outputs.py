"""
src/reporting/paper_outputs.py   (LULC2 v2)
==========================================
Paper-ready tables (CSV + LaTeX booktabs) and figures (PDF vector + PNG 300 dpi) for IGARSS.
All numbers are read from saved result files - nothing is typed by hand.
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
CLASS_COLORS = ["#419BDF", "#397D49", "#DFC35A", "#88B053", "#E49635", "#C4281B", "#A59B8F"]


def _fmt_ci(d, scale=100.0, nd=1):
    return f"{d['value'] * scale:.{nd}f} [{d['ci_low'] * scale:.{nd}f}, {d['ci_high'] * scale:.{nd}f}]"


def main_results_table(summary, model_labels, out_csv, out_tex):
    """Overall metrics with 95% block-bootstrap CIs (in %) for every model in summary['models']."""
    rows = []
    for key, label in model_labels.items():
        b = summary["models"][key]["bootstrap"]
        rows.append({"Model": label, "OA": _fmt_ci(b["overall_accuracy"]), "mIoU": _fmt_ci(b["miou"]),
                     "mean F1": _fmt_ci(b["mean_f1"]), "Kappa (x100)": _fmt_ci(b["kappa"])})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    tex = df.to_latex(index=False, escape=True, column_format="l" + "c" * (len(df.columns) - 1),
                      caption=(f"Test-set accuracy (\\%) on all {summary['n_patches']:,} patches of the held-out tiles; "
                               f"95\\% spatial block-bootstrap intervals ({summary['n_blocks']} blocks)."),
                      label="tab:main")
    Path(out_tex).write_text(tex)
    return df


def per_class_table(summary, key, out_csv, out_tex):
    m = summary["models"][key]
    b = m["bootstrap"]
    rows = []
    for c in CLASS_NAMES:
        pc = m["per_class"][c]
        rows.append({"Class": c, "IoU": _fmt_ci(b[f"iou_{c}"]), "F1": f"{100 * pc['f1']:.1f}",
                     "UA (precision)": f"{100 * pc['users_acc']:.1f}", "PA (recall)": f"{100 * pc['producers_acc']:.1f}",
                     "Ref. pixels (M)": f"{pc['support_pixels'] / 1e6:.2f}"})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    Path(out_tex).write_text(df.to_latex(index=False, escape=True, column_format="lccccc",
                                         caption="Per-class test accuracy (\\%) of the proposed model; IoU with 95\\% block-bootstrap interval.",
                                         label="tab:perclass"))
    return df


def paired_table(summary, reference, labels, out_csv):
    rows = []
    for key, d in summary.get(f"paired_vs_{reference}", {}).items():
        for metric in ["miou", "overall_accuracy", "mean_f1", "kappa"]:
            x = d[metric]
            rows.append({"Model": labels.get(key, key), "vs": labels.get(reference, reference), "metric": metric,
                         "delta_pp": 100 * x["delta"], "ci_low_pp": 100 * x["ci_low"],
                         "ci_high_pp": 100 * x["ci_high"], "p_value": x["p_value"]})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def per_date_table(summary, key, out_csv):
    rows = [{"date": d, "OA": 100 * m["overall_accuracy"], "mIoU": 100 * m["miou"], "kappa": m["kappa"],
             **{f"IoU {c}": 100 * m["per_class"][c]["iou"] for c in CLASS_NAMES}}
            for d, m in summary["models"][key]["per_date"].items()]
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"date": "mean +- std", "OA": f"{df['OA'].mean():.1f} +- {df['OA'].std():.1f}",
                       "mIoU": f"{df['mIoU'].mean():.1f} +- {df['mIoU'].std():.1f}"}
    df.to_csv(out_csv, index=False)
    return df


def plot_confusion(cm, out_base, title=""):
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, np.float64)
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(rn)):
        for j in range(len(rn)):
            ax.text(j, i, f"{rn[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if rn[i, j] > 0.55 else "black")
    ax.set_xticks(range(7), CLASS_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(7), CLASS_NAMES, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Reference (WorldCover)", fontsize=8)
    if title:
        ax.set_title(title, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)


def plot_iou_bars(summary, model_labels, out_base):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    k = len(model_labels)
    w = 0.8 / k
    x = np.arange(len(CLASS_NAMES))
    for i, (key, label) in enumerate(model_labels.items()):
        b = summary["models"][key]["bootstrap"]
        v = np.array([b[f"iou_{c}"]["value"] for c in CLASS_NAMES])
        lo = v - np.array([b[f"iou_{c}"]["ci_low"] for c in CLASS_NAMES])
        hi = np.array([b[f"iou_{c}"]["ci_high"] for c in CLASS_NAMES]) - v
        ax.bar(x + (i - (k - 1) / 2) * w, v, w, yerr=[lo, hi], capsize=2, label=f"{label} (mIoU {b['miou']['value']:.3f})")
    ax.set_xticks(x, CLASS_NAMES, fontsize=7)
    ax.set_ylabel("IoU", fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)


def environment_manifest(out_json, extra=None):
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version, "platform": platform.platform()}
    for mod in ["numpy", "pandas", "torch", "torchvision", "segmentation_models_pytorch", "albumentations",
                "rasterio", "sklearn", "mlflow"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            cwd=Path(out_json).parent).stdout.strip() or None
    except Exception:
        info["git_commit"] = None
    info.update(extra or {})
    Path(out_json).write_text(json.dumps(info, indent=2, default=str))
    return info
