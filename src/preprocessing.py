"""Model-specific preprocessing. Every transformer is fitted inside a Pipeline, so its
statistics are learned only from the training partition / training fold it is fitted on."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# Heavily right-skewed monetary amounts: log1p before scaling for the linear model.
LOG_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]


def split_column_types(df: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str]]:
    cat = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in columns if c not in cat]
    return num, cat


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to [q_low, q_high] quantiles learned on the fitting data (NaN kept)."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        with np.errstate(all="ignore"):
            self.low_ = np.nanquantile(X, self.lower, axis=0)
            self.high_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.clip(X, self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def make_linear_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Winsorize -> median impute (+ missingness indicators) -> standardize; one-hot categoricals.

    Unknown categories at inference map to all-zero one-hot rows; levels with < 50
    training rows are grouped as 'infrequent' to avoid unstable coefficients.
    """
    log_cols = [c for c in LOG_COLUMNS if c in num_cols]
    other_num = [c for c in num_cols if c not in log_cols]
    numeric = Pipeline([
        ("winsor", Winsorizer(0.001, 0.999)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    logged = Pipeline([
        ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                 sparse_output=False, dtype=np.float32)),
    ])
    return ColumnTransformer(
        [("num", numeric, other_num), ("log", logged, log_cols), ("cat", categorical, cat_cols)],
        verbose_feature_names_out=False,
    )


def make_tree_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Trees: numeric features pass through with NaN (handled natively by LightGBM and
    sklearn >= 1.4 forests); categoricals are integer-coded, unknown/missing -> NaN."""
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                             encoded_missing_value=np.nan, dtype=np.float32)
    ct = ColumnTransformer(
        [("num", "passthrough", num_cols), ("cat", ordinal, cat_cols)],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct
