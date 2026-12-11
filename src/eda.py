"""Exploratory data analysis. Label-dependent statistics use development rows only, so the
held-out test labels cannot influence preprocessing or modelling choices."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

from .data import ID_COL, TARGET
from .features import DAYS_EMPLOYED_SENTINEL, ENGINEERED_FEATURES


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_eda(raw: pd.DataFrame, clean_dev: pd.DataFrame, fig_dir: Path, tab_dir: Path) -> dict:
    """raw: full uncleaned table (label-free structure checks + overall prevalence).
    clean_dev: cleaned + engineered development rows (label-dependent analysis)."""
    fig_dir.mkdir(parents=True, exist_ok=True); tab_dir.mkdir(parents=True, exist_ok=True)
    y = clean_dev[TARGET].to_numpy()
    num_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])
                and c not in (ID_COL, TARGET)]
    cat_cols = [c for c in raw.columns if c not in num_cols and c not in (ID_COL, TARGET)]

    miss = raw.drop(columns=[TARGET]).isna().mean().sort_values(ascending=False)
    row_missing = raw.drop(columns=[ID_COL, TARGET]).isna().sum(axis=1)
    stats = {
        "n_rows": int(len(raw)), "n_columns": int(raw.shape[1]),
        "n_numeric_features": len(num_cols), "n_categorical_features": len(cat_cols),
        "n_positive": int(raw[TARGET].sum()), "positive_rate": float(raw[TARGET].mean()),
        "duplicate_ids": int(raw[ID_COL].duplicated().sum()),
        "duplicate_rows_excluding_id": int(raw.drop(columns=[ID_COL]).duplicated().sum()),
        "columns_with_missing": int((miss > 0).sum()),
        "columns_missing_over_50pct": int((miss > 0.5).sum()),
        "median_missing_per_row": float(row_missing.median()),
        "days_employed_sentinel_rows": int((raw["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum()),
        "sentinel_rows_with_org_xna": int(((raw["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL)
                                           & (raw["ORGANIZATION_TYPE"] == "XNA")).sum()),
        "code_gender_xna_rows": int((raw["CODE_GENDER"] == "XNA").sum()),
        "family_status_unknown_rows": int((raw["NAME_FAMILY_STATUS"] == "Unknown").sum()),
        "max_income": float(raw["AMT_INCOME_TOTAL"].max()),
        "income_p99_9": float(raw["AMT_INCOME_TOTAL"].quantile(0.999)),
        "eda_label_rows_dev_only": int(len(clean_dev)),
        "dev_positive_rate": float(y.mean()),
        "chronological_field_available": False,
    }
    miss.rename("missing_fraction").to_csv(tab_dir / "eda_missing_by_column.csv")
    raw.drop(columns=[ID_COL, TARGET]).describe(include="all").T.to_csv(tab_dir / "eda_summary_statistics.csv")

    # Univariate ROC-AUC per numeric feature on dev rows (NaN -> median, direction-free):
    # a leakage screen -- a single feature with near-perfect AUC would be suspicious.
    uni = []
    for c in [c for c in clean_dev.columns if pd.api.types.is_numeric_dtype(clean_dev[c])
              and c != TARGET]:
        x = clean_dev[c].astype(float)
        x = x.fillna(x.median())
        if x.nunique() < 2:
            continue
        a = roc_auc_score(y, x)
        uni.append({"feature": c, "univariate_auc": max(a, 1 - a), "direction": "+" if a >= .5 else "-",
                    "missing_fraction": float(clean_dev[c].isna().mean())})
    uni = pd.DataFrame(uni).sort_values("univariate_auc", ascending=False)
    uni.to_csv(tab_dir / "eda_univariate_auc.csv", index=False)
    stats["max_univariate_auc"] = float(uni["univariate_auc"].iloc[0])
    stats["max_univariate_auc_feature"] = str(uni["feature"].iloc[0])
    stats["id_univariate_auc"] = float(uni.loc[uni.feature == ID_COL, "univariate_auc"].iloc[0]) \
        if (uni.feature == ID_COL).any() else None

    # Missingness vs target (dev rows).
    dev_missing = clean_dev.drop(columns=[ID_COL, TARGET]).isna().sum(axis=1)
    bins = pd.cut(dev_missing, [-1, 0, 10, 30, 50, 70, 200])
    miss_target = clean_dev.groupby(bins, observed=True)[TARGET].agg(["mean", "size"])
    miss_target.to_csv(tab_dir / "eda_default_rate_by_missing_count.csv")

    # ---- plots ----
    fig, ax = plt.subplots(figsize=(4, 3))
    raw[TARGET].value_counts().sort_index().plot.bar(ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_title(f"TARGET balance (positive rate {stats['positive_rate']:.2%})")
    ax.set_xlabel("TARGET"); ax.set_ylabel("applications")
    _save(fig, fig_dir / "eda_target_balance.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    miss.head(30).iloc[::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Top-30 columns by missing fraction"); ax.set_xlabel("missing fraction")
    _save(fig, fig_dir / "eda_missing_top30.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(row_missing, bins=60, color="#4C72B0")
    ax.set_title("Missing values per application"); ax.set_xlabel("missing features")
    _save(fig, fig_dir / "eda_missing_per_row.png")

    # Co-missingness (correlation of missing indicators) for the 25 most-missing columns.
    top_miss = miss[miss > 0].head(25).index
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(raw[top_miss].isna().astype(float).corr(), cmap="viridis", ax=ax,
                xticklabels=True, yticklabels=True)
    ax.set_title("Missingness pattern: correlation of missing indicators")
    ax.tick_params(labelsize=6)
    _save(fig, fig_dir / "eda_missingness_correlation.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(raw["DAYS_EMPLOYED"], bins=80, color="#4C72B0")
    ax.set_title("Raw DAYS_EMPLOYED (spike = 365243 sentinel)")
    _save(fig, fig_dir / "eda_days_employed_raw.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    uni.head(20).iloc[::-1].plot.barh(x="feature", y="univariate_auc", ax=ax, legend=False,
                                      color="#4C72B0")
    ax.set_xlim(0.5, max(0.75, uni["univariate_auc"].max() + 0.02))
    ax.set_title("Univariate ROC-AUC (dev rows)")
    _save(fig, fig_dir / "eda_univariate_auc_top20.png")

    dist_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED",
                 "AMT_CREDIT"] + ENGINEERED_FEATURES
    dist_cols = [c for c in dist_cols if c in clean_dev.columns]
    ncol = 4; nrow = int(np.ceil(len(dist_cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    for ax, c in zip(axes.ravel(), dist_cols):
        x = clean_dev[c].astype(float)
        lo, hi = x.quantile([0.005, 0.995])
        for t, color in ((0, "#4C72B0"), (1, "#DD8452")):
            ax.hist(x[(y == t) & x.between(lo, hi)], bins=50, density=True, alpha=0.55,
                    color=color, label=f"TARGET={t}")
        ax.set_title(c, fontsize=9)
    for ax in axes.ravel()[len(dist_cols):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7)
    _save(fig, fig_dir / "eda_distributions_by_target.png")

    cat_show = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
                "NAME_FAMILY_STATUS", "OCCUPATION_TYPE"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rows = []
    for ax, c in zip(axes.ravel(), cat_show):
        g = clean_dev.groupby(clean_dev[c].fillna("MISSING"))[TARGET].agg(["mean", "size"])
        g = g[g["size"] >= 100].sort_values("mean")
        ax.barh(g.index.astype(str), g["mean"], color="#4C72B0")
        ax.set_title(f"Default rate by {c} (n>=100)", fontsize=9); ax.tick_params(labelsize=7)
        rows += [{"feature": c, "level": k, "default_rate": v["mean"], "n": int(v["size"])}
                 for k, v in g.iterrows()]
    _save(fig, fig_dir / "eda_default_rate_by_category.png")
    pd.DataFrame(rows).to_csv(tab_dir / "eda_default_rate_by_category.csv", index=False)

    top_num = [f for f in uni["feature"].head(15) if f != ID_COL]
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(clean_dev[top_num + [TARGET]].astype(float).corr(), cmap="coolwarm", center=0,
                ax=ax, xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7); ax.set_title("Correlation: top univariate features + TARGET")
    _save(fig, fig_dir / "eda_correlation_top_features.png")

    with open(tab_dir / "dataset_statistics.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    return stats
