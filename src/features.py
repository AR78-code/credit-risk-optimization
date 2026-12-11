"""Dataset-specific cleaning and a small set of interpretable engineered features."""
from __future__ import annotations

import numpy as np
import pandas as pd

# DAYS_EMPLOYED = 365243 (~1000 years) is a placeholder used for pensioners /
# unemployed applicants (verified in EDA: it co-occurs with ORGANIZATION_TYPE == 'XNA').
DAYS_EMPLOYED_SENTINEL = 365243

# Placeholder categories that denote "unknown" rather than a real level.
CATEGORICAL_UNKNOWN_TOKENS = {"CODE_GENDER": ["XNA"], "NAME_FAMILY_STATUS": ["Unknown"]}

ENGINEERED_FEATURES = [
    "CREDIT_TO_INCOME",      # AMT_CREDIT / AMT_INCOME_TOTAL
    "ANNUITY_TO_INCOME",     # AMT_ANNUITY / AMT_INCOME_TOTAL
    "CREDIT_TO_GOODS",       # AMT_CREDIT / AMT_GOODS_PRICE
    "ANNUITY_TO_CREDIT",     # AMT_ANNUITY / AMT_CREDIT (repayment rate, ~1/term)
    "EMPLOYED_TO_AGE",       # DAYS_EMPLOYED / DAYS_BIRTH (share of life employed)
]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Replace verified sentinel values with missing values and add an anomaly flag.

    Row-wise only (no statistics are learned), so it is safe to apply before splitting.
    """
    df = df.copy()
    # Use plain object dtype for text columns (pandas >= 3 defaults to 'str') so sklearn
    # encoders/imputers see a uniform representation with np.nan for missing.
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    anomalous = df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
    df["DAYS_EMPLOYED_ANOM"] = anomalous.astype(np.int8)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].astype(np.float32)
    df.loc[anomalous, "DAYS_EMPLOYED"] = np.nan
    for col, tokens in CATEGORICAL_UNKNOWN_TOKENS.items():
        if col in df.columns:
            df.loc[df[col].isin(tokens), col] = np.nan
    return df


def safe_divide(num, den) -> np.ndarray:
    """Element-wise division returning NaN where the denominator is 0/NaN or result is inf."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full(num.shape, np.nan)
    ok = np.isfinite(num) & np.isfinite(den) & (den != 0)
    out[ok] = num[ok] / den[ok]
    out[~np.isfinite(out)] = np.nan
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratio features. Expects clean_raw() to have been applied (sentinel -> NaN)."""
    df = df.copy()
    df["CREDIT_TO_INCOME"] = safe_divide(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_TO_INCOME"] = safe_divide(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TO_GOODS"] = safe_divide(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["ANNUITY_TO_CREDIT"] = safe_divide(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    # Both DAYS_* are negative (days before application) so the ratio is positive.
    df["EMPLOYED_TO_AGE"] = safe_divide(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])
    for col in ENGINEERED_FEATURES:
        df[col] = df[col].astype(np.float32)
    return df


def feature_columns(df: pd.DataFrame, use_engineered: bool) -> list[str]:
    """Predictive columns: drops the identifier and target (and engineered cols if disabled)."""
    drop = {"SK_ID_CURR", "TARGET"}
    if not use_engineered:
        drop |= set(ENGINEERED_FEATURES)
    return [c for c in df.columns if c not in drop]
