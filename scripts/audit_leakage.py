"""Post-run leakage / protocol audit over saved artifacts.

Usage: python scripts/audit_leakage.py --output-dir outputs
Writes <output-dir>/tables/leakage_audit.json and exits non-zero if any check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import ENGINEERED_FEATURES  # noqa: E402


def main(out: Path) -> int:
    checks = {}
    ids = pd.read_csv(out / "splits" / "split_ids.csv")
    parts = {k: set(v) for k, v in ids.groupby("partition")["SK_ID_CURR"]}
    names = ["train", "tune", "policy", "test"]
    checks["partitions_disjoint"] = all(not (parts[a] & parts[b]) for i, a in enumerate(names)
                                        for b in names[i + 1:])
    checks["ids_unique"] = bool(ids["SK_ID_CURR"].is_unique)
    tr = ids[ids.partition == "train"]
    checks["each_train_row_in_exactly_one_fold"] = bool(tr["fold"].notna().all()
                                                       and tr["SK_ID_CURR"].is_unique)

    # Every OOF vector covers the train partition exactly once (no NaN, right length).
    n_train = len(tr)
    oof_ok = True
    for f in sorted((out / "predictions" / "dev").glob("*.joblib")):
        rec = joblib.load(f)
        oof_ok &= len(rec["oof"]) == n_train and not np.isnan(rec["oof"]).any()
    checks["oof_complete_for_all_variants"] = bool(oof_ok)

    # Sealed test predictions carry no labels, and match the test partition ids.
    test_ids = set(ids.loc[ids.partition == "test", "SK_ID_CURR"])
    sealed_ok = True
    for f in (out / "predictions" / "test_sealed").glob("*.parquet"):
        t = pd.read_parquet(f)
        sealed_ok &= "TARGET" not in t.columns and set(t["SK_ID_CURR"]) == test_ids
    checks["sealed_test_predictions_unlabelled"] = bool(sealed_ok)

    # Selections were frozen before any test-set table was written.
    frozen = out / "frozen_selection.json"
    test_tab = out / "tables" / "test_model_comparison.csv"
    checks["selection_frozen_before_test_evaluation"] = bool(
        frozen.exists() and test_tab.exists() and frozen.stat().st_mtime <= test_tab.stat().st_mtime)
    sel = json.loads(frozen.read_text())
    checks["thresholds_selected_on"] = "policy partition (cross-fitted calibrated probabilities)"
    checks["final_model"] = sel["final_model"]

    # Tuning CV row counts correspond to the tuning partition only.
    split = json.loads((out / "tables" / "split_summary.json").read_text())
    checks["tuning_partition_size"] = split["sizes"]["tune"]["n"]

    # Identifier / target never used as predictive features.
    coefs = pd.read_csv(out / "tables" / "logreg_coefficients.csv")
    shap_imp = pd.read_csv(out / "tables" / "shap_global_importance.csv")
    feats = set(coefs["feature"]) | set(shap_imp["feature"])
    checks["id_and_target_not_features"] = not ({"SK_ID_CURR", "TARGET"} & feats)
    checks["engineered_features_present"] = all(f in feats for f in ENGINEERED_FEATURES)

    # Univariate leakage screen from EDA (dev rows only).
    stats = json.loads((out / "tables" / "dataset_statistics.json").read_text())
    checks["max_univariate_auc"] = stats["max_univariate_auc"]
    checks["max_univariate_auc_feature"] = stats["max_univariate_auc_feature"]
    checks["no_single_feature_near_perfect"] = stats["max_univariate_auc"] < 0.9

    (out / "tables" / "leakage_audit.json").write_text(json.dumps(checks, indent=2, default=str))
    print(json.dumps(checks, indent=2, default=str))
    bools = [v for v in checks.values() if isinstance(v, bool)]
    return 0 if all(bools) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="outputs")
    sys.exit(main(ROOT / ap.parse_args().output_dir))
