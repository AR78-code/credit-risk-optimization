"""Out-of-fold stacking with a regularized logistic-regression meta-model."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .metrics import average_precision


def logit(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def meta_features(base_probs: np.ndarray) -> np.ndarray:
    """Base-model probabilities on the log-odds scale (n x k)."""
    return logit(base_probs)


def simple_average(base_probs: np.ndarray) -> np.ndarray:
    return np.asarray(base_probs).mean(axis=1)


def _meta_model(alpha: float, seed: int) -> LogisticRegression:
    return LogisticRegression(alpha=alpha, l1_ratio=0.0, solver="lbfgs", max_iter=1000,
                              random_state=seed)


def select_meta_alpha(oof_probs: np.ndarray, y: np.ndarray, alphas, n_folds: int,
                      seed: int) -> tuple[float, dict]:
    """Choose the meta-model L2 strength by inner CV (AP) on the OOF base predictions."""
    Z = meta_features(oof_probs)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 100)
    scores = {}
    for a in alphas:
        aps = []
        for tr, va in skf.split(Z, y):
            m = _meta_model(a, seed).fit(Z[tr], y[tr])
            aps.append(average_precision(y[va], m.predict_proba(Z[va])[:, 1]))
        scores[a] = float(np.mean(aps))
    return max(scores, key=scores.get), scores


def fit_meta(oof_probs: np.ndarray, y: np.ndarray, alpha: float, seed: int) -> LogisticRegression:
    """Meta-model trained only on genuinely out-of-fold base predictions."""
    return _meta_model(alpha, seed).fit(meta_features(oof_probs), y)


def predict_meta(meta: LogisticRegression, base_probs: np.ndarray) -> np.ndarray:
    return meta.predict_proba(meta_features(base_probs))[:, 1]


def meta_oof(oof_probs: np.ndarray, y: np.ndarray, folds: np.ndarray, alpha: float,
             seed: int) -> np.ndarray:
    """Second-level OOF: stacked predictions for each training row from a meta-model that
    did not see that row, so the stack can be compared fairly with base-model OOF scores."""
    out = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        out[va] = predict_meta(fit_meta(oof_probs[tr], y[tr], alpha, seed), oof_probs[va])
    return out
