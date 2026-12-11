"""Model construction, bounded hyperparameter search and out-of-fold training."""
from __future__ import annotations

import itertools
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .metrics import average_precision, roc_auc
from .preprocessing import make_linear_preprocessor, make_tree_preprocessor


def resolve_pos_weight(setting, y) -> float:
    """Positive-class weight relative to negatives (weight 1).
    'none' -> 1, 'balanced' -> n_neg / n_pos of the fitting data, number -> number."""
    if setting in (None, "none", 1, 1.0):
        return 1.0
    if setting == "balanced":
        y = np.asarray(y)
        return float((y == 0).sum() / max((y == 1).sum(), 1))
    return float(setting)


class EarlyStoppedLGBM(BaseEstimator, ClassifierMixin):
    """LightGBM with early stopping on an internal stratified split of the *fitting* data.

    The early-stopping set never overlaps the fold being predicted, so OOF predictions
    stay genuinely out-of-sample."""

    def __init__(self, params=None, pos_weight=1.0, categorical_features=None, max_rounds=5000,
                 early_stopping_rounds=100, es_fraction=0.1, random_state=0, n_jobs=4):
        self.params = params
        self.pos_weight = pos_weight
        self.categorical_features = categorical_features
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.es_fraction = es_fraction
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y)
        X_fit, X_es, y_fit, y_es = train_test_split(
            X, y, test_size=self.es_fraction, stratify=y, random_state=self.random_state)
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.max_rounds, scale_pos_weight=self.pos_weight, metric="binary_logloss",
            random_state=self.random_state, n_jobs=self.n_jobs, verbose=-1, **(self.params or {}))
        cats = [c for c in (self.categorical_features or []) if c in X.columns]
        # Early stopping monitors the same (class-weighted) log-loss the model is trained on.
        # Monitoring unweighted AP on a small set stopped weighted models after a handful of
        # rounds, leaving fold models on inconsistent probability scales.
        es_weight = np.where(y_es == 1, self.pos_weight, 1.0)
        self.model_.fit(
            X_fit, y_fit, eval_set=[(X_es, y_es)], eval_sample_weight=[es_weight],
            eval_metric="binary_logloss", categorical_feature=cats or "auto",
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, first_metric_only=True,
                                          verbose=False)])
        self.best_iteration_ = int(self.model_.best_iteration_ or self.max_rounds)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X, num_iteration=self.best_iteration_)

    def predict_raw(self, X):
        return self.model_.predict(X, raw_score=True, num_iteration=self.best_iteration_)


def build_model(family: str, params: dict, pos_weight: float, num_cols, cat_cols, seed: int,
                n_jobs: int, lgbm_settings: dict | None = None) -> Pipeline:
    params = dict(params)
    class_weight = None if pos_weight == 1.0 else {0: 1.0, 1: pos_weight}
    if family == "logreg":
        # sklearn >= 1.10 API: alpha = 1/C, l1_ratio=1 -> L1, 0 -> L2; alpha=0 -> unpenalized.
        penalty = params.pop("penalty")
        l1_ratio = 1.0 if penalty == "l1" else 0.0
        alpha = 0.0 if penalty == "none" else params.pop("alpha")
        # newton-cd (sklearn >= 1.10) is ~80x faster than saga for L1 here at equal AP.
        solver = "newton-cd" if penalty == "l1" else "lbfgs"
        est = LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, solver=solver,
                                 max_iter=params.pop("max_iter", 1000), tol=params.pop("tol", 1e-4),
                                 class_weight=class_weight, random_state=seed)
        return Pipeline([("prep", make_linear_preprocessor(num_cols, cat_cols)), ("clf", est)])
    if family == "rf":
        est = RandomForestClassifier(class_weight=class_weight, random_state=seed, n_jobs=n_jobs,
                                     **params)
        return Pipeline([("prep", make_tree_preprocessor(num_cols, cat_cols)), ("clf", est)])
    if family == "lgbm":
        settings = lgbm_settings or {}
        est = EarlyStoppedLGBM(params=params, pos_weight=pos_weight, categorical_features=cat_cols,
                               random_state=seed, n_jobs=n_jobs, **settings)
        return Pipeline([("prep", make_tree_preprocessor(num_cols, cat_cols)), ("clf", est)])
    raise ValueError(f"Unknown model family: {family}")


def sample_configs(space: dict, n_iter: int | None, seed: int) -> list[dict]:
    """Uniformly sample up to n_iter distinct configurations from a discrete grid."""
    keys = sorted(space)
    grid = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    if n_iter is None or n_iter >= len(grid):
        return grid
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(grid), size=n_iter, replace=False)
    return [grid[i] for i in sorted(pick)]


def _fit_quietly(model, X, y):
    """Fit while counting (not hiding) convergence warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    return sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def tune_family(family: str, fixed: dict, space: dict, n_iter, X: pd.DataFrame, y: np.ndarray,
                num_cols, cat_cols, n_folds: int, seed: int, n_jobs: int,
                lgbm_settings=None, log=print) -> tuple[pd.DataFrame, dict]:
    """Stratified K-fold search on the tuning partition; selection metric = Average Precision."""
    configs = sample_configs(space, n_iter, seed)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for i, cfg in enumerate(configs):
        params = {**fixed, **cfg}
        aps, aucs, times, iters, conv = [], [], [], [], 0
        for tr, va in skf.split(X, y):
            model = build_model(family, params, 1.0, num_cols, cat_cols, seed, n_jobs, lgbm_settings)
            t0 = time.perf_counter()
            conv += _fit_quietly(model, X.iloc[tr], y[tr])
            times.append(time.perf_counter() - t0)
            p = model.predict_proba(X.iloc[va])[:, 1]
            aps.append(average_precision(y[va], p))
            aucs.append(roc_auc(y[va], p))
            if family == "lgbm":
                iters.append(model.named_steps["clf"].best_iteration_)
        row = {"family": family, **{f"param_{k}": v for k, v in cfg.items()},
               "cv_ap_mean": np.mean(aps), "cv_ap_std": np.std(aps, ddof=1),
               "cv_auc_mean": np.mean(aucs), "fit_seconds_mean": np.mean(times),
               "convergence_warnings": conv}
        if iters:
            row["best_iteration_mean"] = float(np.mean(iters))
        rows.append(row)
        log(f"  [{family} {i + 1}/{len(configs)}] {cfg} -> AP {row['cv_ap_mean']:.4f}")
    results = pd.DataFrame(rows).sort_values("cv_ap_mean", ascending=False).reset_index(drop=True)
    best_cfg = configs[int(np.argmax([r["cv_ap_mean"] for r in rows]))]
    return results, {**fixed, **best_cfg}


def run_oof(family: str, params: dict, pos_weight_setting, X: pd.DataFrame, y: np.ndarray,
            folds: np.ndarray, eval_sets: dict, num_cols, cat_cols, seed: int, n_jobs: int,
            lgbm_settings=None) -> dict:
    """K-fold training: OOF predictions on X, and fold-averaged predictions on each eval set.

    The same fold models produce both, so OOF, policy and test predictions come from models
    trained on the same amount of data with identical hyperparameters."""
    n_folds = int(folds.max()) + 1
    oof = np.full(len(y), np.nan)
    eval_preds = {name: np.zeros(len(Xe)) for name, Xe in eval_sets.items()}
    fold_rows, models = [], []
    for k in range(n_folds):
        tr, va = folds != k, folds == k
        w = resolve_pos_weight(pos_weight_setting, y[tr])
        model = build_model(family, params, w, num_cols, cat_cols, seed + k, n_jobs, lgbm_settings)
        t0 = time.perf_counter()
        conv = _fit_quietly(model, X.loc[tr], y[tr])
        fit_s = time.perf_counter() - t0
        oof[va] = model.predict_proba(X.loc[va])[:, 1]
        for name, Xe in eval_sets.items():
            eval_preds[name] += model.predict_proba(Xe)[:, 1] / n_folds
        row = {"fold": k, "pos_weight": w, "fit_seconds": fit_s, "convergence_warnings": conv,
               "ap": average_precision(y[va], oof[va]), "roc_auc": roc_auc(y[va], oof[va])}
        if family == "lgbm":
            row["best_iteration"] = model.named_steps["clf"].best_iteration_
        fold_rows.append(row)
        models.append(model)
    assert not np.isnan(oof).any(), "Every training row must receive exactly one OOF prediction."
    return {"oof": oof, "eval": eval_preds, "folds": pd.DataFrame(fold_rows), "models": models}
