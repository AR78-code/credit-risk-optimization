"""Evaluation metrics and bootstrap confidence intervals (all computed from saved predictions)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)

EPS = 1e-7


def average_precision(y, p) -> float:
    """Average Precision (step-wise sum over recall increments; NOT trapezoidal PR-AUC)."""
    return float(average_precision_score(y, p))


def roc_auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def pr_auc_trapezoid(y, p) -> float:
    """Trapezoidal area under the PR curve (reported separately from Average Precision)."""
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision))


def expected_calibration_error(y, p, n_bins: int = 15) -> float:
    """ECE with equal-frequency bins: sum_b (n_b/n) * |mean(p_b) - mean(y_b)|."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def probabilistic_metrics(y, p) -> dict:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": expected_calibration_error(y, p), "mean_pred": float(p.mean()),
            "observed_rate": float(np.mean(y))}


def classification_metrics(y, p, threshold) -> dict:
    """Positive class = adverse payment event; predicted positive = p >= threshold (reject)."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": (tp + tn) / len(y),
            "precision": precision, "recall": recall, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0}


def all_metrics(y, p, threshold: float = 0.5) -> dict:
    out = {"n": len(y), "roc_auc": np.nan, "average_precision": np.nan, "pr_auc_trapezoid": np.nan}
    if len(np.unique(y)) == 2 and len(np.unique(p)) > 1:
        out.update(roc_auc=roc_auc(y, p), average_precision=average_precision(y, p),
                   pr_auc_trapezoid=pr_auc_trapezoid(y, p))
    elif len(np.unique(y)) == 2:  # constant predictor: AUC 0.5, AP = prevalence by definition
        out.update(roc_auc=0.5, average_precision=float(np.mean(y)),
                   pr_auc_trapezoid=float(np.mean(y)))
    out.update(probabilistic_metrics(y, p))
    out.update({f"{k}@{threshold:g}": v for k, v in classification_metrics(y, p, threshold).items()})
    return out


def bootstrap_indices(n: int, n_boot: int, seed: int, y=None) -> np.ndarray:
    """Row-resampling indices (n_boot x n). Resampling is stratified on y when given, so
    every replicate keeps both classes (needed for AUC/AP) and the observed prevalence."""
    rng = np.random.default_rng(seed)
    if y is None:
        return rng.integers(0, n, size=(n_boot, n))
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.hstack([pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))],
                      neg[rng.integers(0, len(neg), size=(n_boot, len(neg)))]])


def bootstrap_metric(stat_fn, idx: np.ndarray) -> np.ndarray:
    return np.array([stat_fn(b) for b in idx])


def summarize_bootstrap(point: float, samples: np.ndarray, alpha: float = 0.05) -> dict:
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi),
            "boot_std": float(np.std(samples, ddof=1))}


def metric_table(rows: dict) -> pd.DataFrame:
    """{name: metrics dict} -> DataFrame with a 'model' column."""
    return pd.DataFrame([{"model": k, **v} for k, v in rows.items()])
