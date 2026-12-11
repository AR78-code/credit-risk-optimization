"""Post-hoc probability calibration fitted only on out-of-sample predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .metrics import all_metrics
from .stacking import logit

CALIBRATION_METHODS = ("uncalibrated", "platt", "isotonic")


class Calibrator:
    """method: 'uncalibrated' (identity), 'platt' (logistic on log-odds), 'isotonic'."""

    def __init__(self, method: str):
        if method not in CALIBRATION_METHODS:
            raise ValueError(method)
        self.method = method

    def fit(self, p, y):
        p, y = np.asarray(p), np.asarray(y)
        if self.method == "platt":
            # Platt scaling on the log-odds of the score; alpha=0 -> no shrinkage of a,b.
            self.model_ = LogisticRegression(alpha=0.0, solver="lbfgs", max_iter=1000)
            self.model_.fit(logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.model_.fit(p, y)
        return self

    def predict(self, p):
        p = np.asarray(p, dtype=np.float64)
        if self.method == "platt":
            return self.model_.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return np.clip(self.model_.predict(p), 1e-6, 1 - 1e-6)
        return p


def crossfit_calibrated(p, y, method: str, n_folds: int, seed: int) -> np.ndarray:
    """Each row is calibrated by a calibrator fitted on the other folds (no in-sample fit)."""
    p, y = np.asarray(p), np.asarray(y)
    out = np.empty(len(p))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 200)
    for tr, va in skf.split(p.reshape(-1, 1), y):
        out[va] = Calibrator(method).fit(p[tr], y[tr]).predict(p[va])
    return out


def compare_calibration(p, y, n_folds: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rows, preds = [], {}
    for method in CALIBRATION_METHODS:
        q = crossfit_calibrated(p, y, method, n_folds, seed)
        preds[method] = q
        m = all_metrics(y, q)
        rows.append({"method": method, **{k: m[k] for k in
                     ("brier", "log_loss", "ece", "average_precision", "roc_auc", "mean_pred")}})
    return pd.DataFrame(rows), preds


def reliability_curve(y, p, n_bins: int = 15) -> pd.DataFrame:
    """Equal-frequency bins: mean predicted vs observed event rate."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="stable")
    rows = [{"mean_pred": p[b].mean(), "observed": y[b].mean(), "n": len(b)}
            for b in np.array_split(order, n_bins) if len(b)]
    return pd.DataFrame(rows)
