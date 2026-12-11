"""Data loading and leakage-safe splitting for the Home Credit application table."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
RAW_FILENAME = "application_train.csv"


def find_raw_file(raw_dir: Path) -> Path:
    """Locate application_train.csv (plain, zipped, or inside the full competition zip)."""
    raw_dir = Path(raw_dir)
    candidates = [raw_dir / RAW_FILENAME, raw_dir / f"{RAW_FILENAME}.zip",
                  raw_dir / "home-credit-default-risk.zip"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{RAW_FILENAME} not found in {raw_dir}. Download it from "
        "https://www.kaggle.com/competitions/home-credit-default-risk/data (see README)."
    )


def load_application_train(raw_dir: Path) -> pd.DataFrame:
    path = find_raw_file(raw_dir)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            member = next(n for n in zf.namelist() if n.endswith(RAW_FILENAME))
            with zf.open(member) as fh:
                df = pd.read_csv(fh)
    else:
        df = pd.read_csv(path)
    if TARGET not in df.columns or ID_COL not in df.columns:
        raise ValueError("Unexpected schema: TARGET / SK_ID_CURR missing.")
    # Downcast floats to float32 to halve memory; precision is ample for these features.
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype(np.float32)
    return df


def stratified_subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Quick-mode subsample (stratified on TARGET). n=None keeps the full table."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    sub, _ = train_test_split(df, train_size=n, stratify=df[TARGET], random_state=seed)
    return sub.reset_index(drop=True)


def make_splits(y: np.ndarray, test_frac: float, tune_frac: float, policy_frac: float,
                n_folds: int, seed: int) -> dict:
    """Partition row positions into disjoint, stratified sets.

    test   : final held-out evaluation only (never used for any selection).
    tune   : hyperparameter search only (keeps tuning out of the OOF predictions).
    train  : K-fold out-of-fold training of base models and the stacking meta-model.
    policy : calibrator fitting / calibration-method selection / threshold selection.
    Fractions are of the full table; train receives the remainder.
    """
    y = np.asarray(y)
    idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(idx, test_size=test_frac, stratify=y, random_state=seed)
    dev_frac = 1.0 - test_frac
    rest_idx, policy_idx = train_test_split(
        dev_idx, test_size=policy_frac / dev_frac, stratify=y[dev_idx], random_state=seed + 1)
    rest_frac = dev_frac - policy_frac
    train_idx, tune_idx = train_test_split(
        rest_idx, test_size=tune_frac / rest_frac, stratify=y[rest_idx], random_state=seed + 2)

    folds = np.full(len(train_idx), -1, dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(train_idx)), y[train_idx])):
        folds[va] = k
    return {
        "train": train_idx,  # order matches train_folds
        "tune": tune_idx, "policy": policy_idx, "test": test_idx, "train_folds": folds,
    }


def check_splits_disjoint(splits: dict, n: int) -> None:
    parts = [splits[k] for k in ("train", "tune", "policy", "test")]
    allidx = np.concatenate(parts)
    if len(allidx) != n or len(np.unique(allidx)) != n:
        raise AssertionError("Splits are not a disjoint partition of all rows.")


def save_splits(splits: dict, ids: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "split_indices.npz", **splits)
    rows = []
    for name in ("train", "tune", "policy", "test"):
        part = pd.DataFrame({ID_COL: ids[splits[name]], "partition": name})
        if name == "train":
            part["fold"] = splits["train_folds"]
        rows.append(part)
    pd.concat(rows).to_csv(out_dir / "split_ids.csv", index=False)


def load_splits(out_dir: Path) -> dict:
    with np.load(out_dir / "split_indices.npz") as z:
        return {k: z[k] for k in z.files}
