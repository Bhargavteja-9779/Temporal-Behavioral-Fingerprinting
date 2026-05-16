"""visualization.py
=========================================================================
All publication-quality plotting. Matplotlib only; high-DPI PNG output.
=========================================================================
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve, auc,
)

from utils import ensure_dir


# =========================================================================
# Style
# =========================================================================
def set_style(dpi: int = 200, font_size: int = 11) -> None:
    plt.rcParams.update({
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "figure.autolayout": True,
    })


# =========================================================================
# Training curves
# =========================================================================
def plot_training_curves(
    history: Dict[str, List[float]], out_path: str | os.PathLike, title: str = "Training",
) -> str:
    set_style()
    keys = [k for k in ["train_loss", "val_loss"] if k in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # Loss
    ax = axes[0]
    for k in keys:
        ax.plot(history[k], label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title(f"{title} — Loss"); ax.legend()
    # Metric
    ax = axes[1]
    for k in ["val_f1", "val_acc", "val_roc_auc"]:
        if k in history:
            ax.plot(history[k], label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("metric"); ax.set_title(f"{title} — Metrics"); ax.legend()
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# ROC / PR curves
# =========================================================================
def plot_roc_curve(
    y_true: np.ndarray, y_score: np.ndarray, out_path: str | os.PathLike, label: str = "model",
) -> str:
    set_style()
    y_score = np.nan_to_num(
        y_score,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    y_score = np.clip(y_score, 0.0, 1.0)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    a = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"{label} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend()
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


def plot_pr_curve(
    y_true: np.ndarray, y_score: np.ndarray, out_path: str | os.PathLike, label: str = "model",
) -> str:
    set_style()
    y_score = np.nan_to_num(
        y_score,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    y_score = np.clip(y_score, 0.0, 1.0)

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    a = auc(rec, prec)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"{label} (AUC={a:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve"); ax.legend()
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Confusion matrix
# =========================================================================
def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: str | os.PathLike,
    labels: Sequence[str] = ("benign", "malicious"),
) -> str:
    set_style()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Model comparison heatmap
# =========================================================================
def plot_model_comparison_heatmap(
    results: Dict[str, Dict[str, float]],
    metrics: Sequence[str],
    out_path: str | os.PathLike,
) -> str:
    set_style()
    models = list(results.keys())
    M = np.zeros((len(models), len(metrics)))
    for i, m in enumerate(models):
        for j, metric in enumerate(metrics):
            M[i, j] = results[m].get(metric, float("nan"))
    fig, ax = plt.subplots(figsize=(1.0 + 1.2 * len(metrics), 0.5 + 0.45 * len(models)))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels(metrics, rotation=45, ha="right")
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.3f}" if not np.isnan(v) else "—",
                    ha="center", va="center",
                    color="white" if v < (np.nanmedian(M) if not np.isnan(M).all() else 0.5) else "black",
                    fontsize=8)
    ax.set_title("Model Comparison")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Ablation bars
# =========================================================================
def plot_ablation_bar(
    values: Dict[str, float],
    out_path: str | os.PathLike, title: str = "Ablation", ylabel: str = "F1",
    errors: Optional[Dict[str, float]] = None,
) -> str:
    set_style()
    keys = list(values.keys())
    vals = [values[k] for k in keys]
    errs = [errors[k] for k in keys] if errors else None
    fig, ax = plt.subplots(figsize=(0.8 + 0.7 * len(keys), 4))
    bars = ax.bar(range(len(keys)), vals, yerr=errs, capsize=4, color="#3b6ea5")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=30, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Delayed activation / retention curves
# =========================================================================
def plot_delayed_activation_curve(
    truncation_lengths: Sequence[int],
    f1_scores: Sequence[float],
    out_path: str | os.PathLike,
) -> str:
    set_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(truncation_lengths, f1_scores, marker="o", linewidth=2)
    ax.set_xlabel("Sequence truncation (events)"); ax.set_ylabel("F1")
    ax.set_title("Detection F1 vs. observation window length")
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


def plot_retention_curve(
    thresholds: Sequence[float], precisions: Sequence[float], recalls: Sequence[float],
    out_path: str | os.PathLike,
) -> str:
    set_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(thresholds, precisions, label="precision", marker="o")
    ax.plot(thresholds, recalls, label="recall", marker="s")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Metric")
    ax.set_title("Precision/Recall retention"); ax.legend()
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Attention visualization
# =========================================================================
def plot_attention_heatmap(
    attn: np.ndarray, tokens: Optional[np.ndarray], out_path: str | os.PathLike,
    title: str = "Attention",
) -> str:
    set_style()
    if attn.ndim == 1:
        attn = attn[None, :]
    fig, ax = plt.subplots(figsize=(min(12, 0.04 * attn.shape[1] + 4), 2.8))
    im = ax.imshow(attn, cmap="magma", aspect="auto")
    ax.set_yticks([]); ax.set_xlabel("event position")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Feature importance
# =========================================================================
def plot_feature_importance(
    names: Sequence[str], importances: Sequence[float], out_path: str | os.PathLike,
    top_k: int = 20, title: str = "Feature Importance",
) -> str:
    set_style()
    order = np.argsort(importances)[::-1][:top_k]
    sel_names = [names[i] for i in order]
    sel_vals = [importances[i] for i in order]
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(sel_names) + 1))
    ax.barh(range(len(sel_names)), sel_vals[::-1], color="#3b6ea5")
    ax.set_yticks(range(len(sel_names))); ax.set_yticklabels(sel_names[::-1])
    ax.set_xlabel("importance"); ax.set_title(title)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Drift plot
# =========================================================================
def plot_drift_curve(
    windows: Sequence[str], scores: Sequence[float], out_path: str | os.PathLike,
    title: str = "Temporal Drift", ylabel: str = "F1",
) -> str:
    set_style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(windows)), scores, marker="o", linewidth=2)
    ax.set_xticks(range(len(windows))); ax.set_xticklabels(windows, rotation=30, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Significance plot
# =========================================================================
def plot_significance_panel(
    comparisons: List[Dict[str, Any]], out_path: str | os.PathLike,
) -> str:
    """Bar chart of -log10(p-value) for each pairwise comparison."""
    set_style()
    labels = [c["label"] for c in comparisons]
    ps = [max(1e-12, float(c.get("p", 1.0))) for c in comparisons]
    log_ps = [-np.log10(p) for p in ps]
    fig, ax = plt.subplots(figsize=(0.8 + 0.6 * len(labels), 4))
    ax.bar(range(len(labels)), log_ps, color="#a5563b")
    ax.axhline(-np.log10(0.05), linestyle="--", color="black", alpha=0.6, label="p=0.05")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("-log10(p)"); ax.set_title("Statistical Significance")
    ax.legend()
    p = Path(out_path); ensure_dir(p.parent)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return str(p)


# =========================================================================
# Training GIF
# =========================================================================
def make_training_gif(
    snapshot_pngs: Sequence[str], out_path: str | os.PathLike, duration_ms: int = 300,
) -> Optional[str]:
    if not snapshot_pngs:
        return None
    try:
        from PIL import Image
    except Exception:
        return None
    frames = [Image.open(p).convert("RGB") for p in snapshot_pngs]
    if not frames:
        return None
    p = Path(out_path); ensure_dir(p.parent)
    frames[0].save(p, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0, format="GIF")
    return str(p)