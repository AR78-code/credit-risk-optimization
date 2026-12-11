"""SHAP attributions for the LightGBM base model and logistic-regression coefficients.

What is explained: the mean of the K fold LightGBM models' raw scores (log-odds, before
fold-probability averaging, stacking and calibration). TreeSHAP values are additive, so
averaging per-model SHAP values gives exact attributions of that mean log-odds score.
This is NOT an explanation of the calibrated stacked ensemble. SHAP values are
associational attributions of the model output, not causal effects.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def lgbm_fold_shap(fold_pipelines: list, X_raw: pd.DataFrame) -> tuple[shap.Explanation, np.ndarray]:
    """Average TreeSHAP (log-odds) over fold models; returns Explanation and mean raw score."""
    vals, base, raw = None, 0.0, 0.0
    Xt = None
    for pipe in fold_pipelines:
        Xt = pipe.named_steps["prep"].transform(X_raw)
        clf = pipe.named_steps["clf"]
        explainer = shap.TreeExplainer(clf.model_.booster_)
        with warnings.catch_warnings():  # list-output notice; additivity is checked below
            warnings.simplefilter("ignore", UserWarning)
            sv = explainer.shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else sv
        k = len(fold_pipelines)
        vals = sv / k if vals is None else vals + sv / k
        base += float(np.ravel(explainer.expected_value)[-1]) / k
        raw = raw + clf.predict_raw(Xt) / k
    expl = shap.Explanation(values=vals, base_values=np.full(len(Xt), base),
                            data=Xt.to_numpy(dtype=np.float64), feature_names=list(Xt.columns))
    # Additivity check: base + sum(SHAP) must reproduce the averaged raw score.
    max_err = float(np.max(np.abs(base + vals.sum(axis=1) - raw)))
    return expl, np.array([max_err])


def save_shap_plots(expl: shap.Explanation, fig_dir: Path, n_dependence: int = 4) -> pd.DataFrame:
    fig_dir.mkdir(parents=True, exist_ok=True)
    importance = pd.DataFrame({"feature": expl.feature_names,
                               "mean_abs_shap_logodds": np.abs(expl.values).mean(axis=0)})
    importance = importance.sort_values("mean_abs_shap_logodds", ascending=False)

    plt.figure()
    shap.plots.bar(expl, max_display=20, show=False)
    plt.title("LightGBM (fold-avg log-odds): mean |SHAP|")
    plt.tight_layout(); plt.savefig(fig_dir / "shap_global_bar.png", dpi=130); plt.close("all")

    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.title("LightGBM SHAP beeswarm (log-odds)")
    plt.tight_layout(); plt.savefig(fig_dir / "shap_beeswarm.png", dpi=130); plt.close("all")

    for feat in importance["feature"].head(n_dependence):
        plt.figure()
        shap.plots.scatter(expl[:, feat], color=expl, show=False)
        plt.title(f"SHAP dependence: {feat} (log-odds)")
        plt.tight_layout(); plt.savefig(fig_dir / f"shap_dependence_{feat}.png", dpi=130)
        plt.close("all")
    return importance


def save_local_explanations(expl: shap.Explanation, cases: pd.DataFrame, fig_dir: Path,
                            top_k: int = 8) -> pd.DataFrame:
    """cases: rows with 'pos' (row position in expl) and 'case' label. Saves waterfalls and
    a table of the top contributing features per case."""
    rows = []
    for _, c in cases.iterrows():
        e = expl[int(c["pos"])]
        plt.figure()
        shap.plots.waterfall(e, max_display=12, show=False)
        plt.title(f"{c['case']} (log-odds)")
        plt.tight_layout(); plt.savefig(fig_dir / f"shap_local_{c['case']}.png", dpi=130)
        plt.close("all")
        order = np.argsort(-np.abs(e.values))[:top_k]
        for rank, j in enumerate(order):
            rows.append({"case": c["case"], "rank": rank + 1, "feature": e.feature_names[j],
                         "feature_value": e.data[j], "shap_logodds": e.values[j]})
    return pd.DataFrame(rows)


def logreg_coefficients(pipe) -> pd.DataFrame:
    """Coefficients on standardized features (log-odds change per 1 SD / per indicator)."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_.ravel()
    return (pd.DataFrame({"feature": names, "coef": coef, "abs_coef": np.abs(coef)})
            .sort_values("abs_coef", ascending=False).reset_index(drop=True))
