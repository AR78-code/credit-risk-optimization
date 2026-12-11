"""Shared plotting helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from .calibration import reliability_curve


def roc_pr_curves(y, preds: dict, path: Path, title: str):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, lw=1.3, label=name)
        prec, rec, _ = precision_recall_curve(y, p)
        a2.plot(rec, prec, lw=1.3, label=name)
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC - {title}")
    a2.axhline(np.mean(y), color="k", ls="--", lw=0.8, label="prevalence")
    a2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall - {title}")
    a1.legend(fontsize=7); a2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def reliability_diagram(y, preds: dict, path: Path, title: str, n_bins: int = 15):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    hi = 0.0
    for name, p in preds.items():
        rc = reliability_curve(y, p, n_bins)
        a1.plot(rc["mean_pred"], rc["observed"], "o-", ms=3, lw=1.2, label=name)
        a2.hist(p, bins=60, histtype="step", label=name, density=True)
        hi = max(hi, rc["mean_pred"].max(), rc["observed"].max())
    a1.plot([0, hi], [0, hi], "k--", lw=0.8)
    a1.set(xlabel="Mean predicted probability (equal-frequency bins)",
           ylabel="Observed event rate", title=f"Reliability - {title}")
    a2.set(xlabel="Predicted probability", ylabel="density", title="Score distribution")
    a1.legend(fontsize=7); a2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def threshold_panels(curves: dict, marks: dict, path: Path, title: str):
    """curves: {label: threshold_curve DataFrame}; marks: {label: threshold} vertical lines."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    spec = [("net_profit", "Simulated net profit"), ("decision_cost", "Simulated decision cost"),
            ("approval_rate", "Approval rate"), ("adverse_rate_approved",
                                                 "Adverse-event rate among approved")]
    for ax, (col, lab) in zip(axes.ravel(), spec):
        for name, c in curves.items():
            ax.plot(c["threshold"], c[col], lw=1.3, label=name)
        for name, t in marks.items():
            ax.axvline(t, ls="--", lw=0.8, color="grey")
            ax.text(t, ax.get_ylim()[1], f" {name}", fontsize=6, va="top", rotation=90)
        ax.set(xlabel="Approval threshold on P(adverse event)", ylabel=lab)
        ax.set_xlim(0, 0.6)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
