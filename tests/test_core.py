"""Unit tests for critical functionality (small synthetic fixtures; no real-data results)."""
import numpy as np
import pandas as pd
import pytest

from src import economics as eco
from src.calibration import Calibrator, crossfit_calibrated
from src.data import check_splits_disjoint, make_splits
from src.features import add_engineered_features, clean_raw, feature_columns, safe_divide
from src.metrics import all_metrics, classification_metrics, roc_auc
from src.models import run_oof
from src.preprocessing import Winsorizer, make_linear_preprocessor, make_tree_preprocessor
from src.stacking import fit_meta, logit, meta_oof, predict_meta


# ------------------------------------------------------------------ splitting
def test_splits_disjoint_stratified_and_reproducible():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.08).astype(int)
    s1 = make_splits(y, 0.2, 0.15, 0.2, 5, seed=42)
    s2 = make_splits(y, 0.2, 0.15, 0.2, 5, seed=42)
    check_splits_disjoint(s1, len(y))
    for k in ("train", "tune", "policy", "test"):
        np.testing.assert_array_equal(s1[k], s2[k])
        assert abs(y[s1[k]].mean() - y.mean()) < 0.005
    assert abs(len(s1["test"]) / len(y) - 0.20) < 0.002
    assert abs(len(s1["policy"]) / len(y) - 0.20) < 0.002
    assert abs(len(s1["tune"]) / len(y) - 0.15) < 0.002
    folds = s1["train_folds"]
    assert len(folds) == len(s1["train"]) and set(folds) == set(range(5))
    rates = [y[s1["train"]][folds == k].mean() for k in range(5)]
    assert np.ptp(rates) < 0.01


# ------------------------------------------------------------------ features
def _toy_frame():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4], "TARGET": [0, 1, 0, 0],
        "DAYS_EMPLOYED": [-1000, 365243, -500, 0], "DAYS_BIRTH": [-10000, -20000, -15000, -12000],
        "AMT_CREDIT": [100.0, 200.0, 300.0, 400.0], "AMT_INCOME_TOTAL": [50.0, 0.0, 100.0, np.nan],
        "AMT_ANNUITY": [10.0, 20.0, np.nan, 40.0], "AMT_GOODS_PRICE": [90.0, 200.0, 0.0, 400.0],
        "CODE_GENDER": ["F", "XNA", "M", "F"], "NAME_FAMILY_STATUS": ["Married", "Unknown", "Single", "Married"],
    })


def test_sentinel_and_unknown_handling():
    df = clean_raw(_toy_frame())
    assert np.isnan(df.loc[1, "DAYS_EMPLOYED"]) and df["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0, 0]
    assert pd.isna(df.loc[1, "CODE_GENDER"]) and pd.isna(df.loc[1, "NAME_FAMILY_STATUS"])
    assert df.loc[0, "CODE_GENDER"] == "F"


def test_engineered_ratios_and_invalid_values():
    df = add_engineered_features(clean_raw(_toy_frame()))
    assert df.loc[0, "CREDIT_TO_INCOME"] == pytest.approx(2.0)
    assert np.isnan(df.loc[1, "CREDIT_TO_INCOME"])          # income 0 -> NaN, not inf
    assert np.isnan(df.loc[3, "CREDIT_TO_INCOME"])          # income NaN -> NaN
    assert np.isnan(df.loc[2, "CREDIT_TO_GOODS"])           # goods price 0 -> NaN
    assert np.isnan(df.loc[1, "EMPLOYED_TO_AGE"])           # sentinel removed first
    assert df.loc[0, "EMPLOYED_TO_AGE"] == pytest.approx(0.1)
    assert df.loc[0, "ANNUITY_TO_CREDIT"] == pytest.approx(0.1)
    num_cols = df.select_dtypes("number").columns.drop(["SK_ID_CURR", "TARGET"])
    assert np.isfinite(df[num_cols].to_numpy(dtype=float)[~np.isnan(df[num_cols].to_numpy(dtype=float))]).all()
    assert "SK_ID_CURR" not in feature_columns(df, True) and "TARGET" not in feature_columns(df, True)
    assert "CREDIT_TO_INCOME" not in feature_columns(df, False)


def test_safe_divide():
    out = safe_divide([1, 1, np.nan, 1], [2, 0, 1, np.inf])
    # any non-finite input or zero denominator is treated as invalid -> NaN
    assert out[0] == 0.5 and np.isnan(out[1:]).all()


# ------------------------------------------------------------------ preprocessing
def test_preprocessors_handle_unknown_categories_and_fit_only_on_train():
    tr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0] * 30, "c": ["x", "y", "x", np.nan] * 30})
    te = pd.DataFrame({"a": [100.0, np.nan], "c": ["NEW_LEVEL", "y"]})
    lin = make_linear_preprocessor(["a"], ["c"]).fit(tr)
    out = lin.transform(te)
    assert np.isfinite(out).all()
    tree = make_tree_preprocessor(["a"], ["c"]).fit(tr)
    t_out = tree.transform(te)
    assert np.isnan(t_out["c"].iloc[0])                     # unknown category -> missing
    w = Winsorizer(0.0, 0.75).fit(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))
    assert w.transform(np.array([[100.0]]))[0, 0] == pytest.approx(4.0)   # train quantile


# ------------------------------------------------------------------ OOF predictions
def test_oof_predictions_are_out_of_fold():
    """On pure-noise labels a memorizing model has near-perfect in-sample AUC; genuine OOF
    predictions must stay near chance. Leakage would inflate OOF AUC."""
    rng = np.random.default_rng(1)
    n = 1500
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    y = (rng.random(n) < 0.3).astype(int)
    folds = np.arange(n) % 3
    params = {"n_estimators": 50, "min_samples_leaf": 1, "max_features": None}
    res = run_oof("rf", params, "none", X, y, folds, {"other": X.iloc[:10]}, list(X.columns), [],
                  seed=0, n_jobs=2)
    assert not np.isnan(res["oof"]).any()
    insample = res["models"][0].predict_proba(X[folds != 0])[:, 1]
    assert roc_auc(y[folds != 0], insample) > 0.95
    assert abs(roc_auc(y, res["oof"]) - 0.5) < 0.06
    assert res["eval"]["other"].shape == (10,)


def test_meta_oof_and_stacking():
    rng = np.random.default_rng(2)
    n = 3000
    y = (rng.random(n) < 0.2).astype(int)
    P = np.column_stack([np.clip(0.2 + 0.3 * (y - 0.2) + rng.normal(0, s, n), 0.01, 0.99)
                         for s in (0.1, 0.2, 0.3)])
    folds = np.arange(n) % 5
    st = meta_oof(P, y, folds, alpha=1.0, seed=0)
    assert not np.isnan(st).any() and ((st > 0) & (st < 1)).all()
    meta = fit_meta(P, y, 1.0, 0)
    assert meta.coef_[0, 0] > meta.coef_[0, 2]              # most informative base gets most weight
    assert predict_meta(meta, P).shape == (n,)
    np.testing.assert_allclose(1 / (1 + np.exp(-logit([0.2, 0.7]))), [0.2, 0.7])


# ------------------------------------------------------------------ calibration
def test_platt_fixes_known_miscalibration_and_isotonic_is_monotone():
    rng = np.random.default_rng(3)
    true_p = rng.uniform(0.01, 0.4, 20000)
    y = (rng.random(20000) < true_p).astype(int)
    distorted = 1 / (1 + np.exp(-(logit(true_p) * 0.5 + 1.5)))   # overconfident & shifted up
    q = crossfit_calibrated(distorted, y, "platt", 5, 0)
    assert np.mean((q - y) ** 2) < np.mean((distorted - y) ** 2)
    assert abs(q.mean() - y.mean()) < 0.005
    iso = Calibrator("isotonic").fit(distorted, y)
    grid = np.linspace(0.01, 0.99, 50)
    out = iso.predict(grid)
    assert (np.diff(out) >= -1e-12).all() and (out >= 0).all() and (out <= 1).all()
    assert np.array_equal(Calibrator("uncalibrated").fit(distorted, y).predict(distorted), distorted)


# ------------------------------------------------------------------ economics
def test_evaluate_policy_hand_computed():
    y = np.array([0, 0, 1, 1, 0])
    approved = np.array([True, False, True, False, True])
    G = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    L = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    r = eco.evaluate_policy(y, approved, G, L)
    assert r["net_profit"] == 10 + 50 - 300
    assert r["gross_default_loss"] == 300
    assert r["opportunity_cost"] == 20
    assert r["decision_cost"] == 320
    assert r["oracle_profit"] == 80
    assert r["net_profit"] == pytest.approx(r["oracle_profit"] - r["decision_cost"])
    assert r["approval_rate"] == 0.6 and r["adverse_rate_approved"] == pytest.approx(1 / 3)


def test_scenarios_and_theoretical_threshold():
    amt = np.array([1e5, 5e5, 2e6])
    G, L = eco.payoffs(eco.Scenario("A", "constant", gain=1000, loss=9000), amt)
    np.testing.assert_allclose(eco.theoretical_threshold(G, L), 0.1)
    G, L = eco.payoffs(eco.Scenario("B", "proportional", gain_frac=0.1, loss_frac=0.5), amt)
    t = eco.theoretical_threshold(G, L)
    np.testing.assert_allclose(t, 0.1 / 0.6)                 # proportional -> constant threshold
    G, L = eco.payoffs(eco.Scenario("C", "proportional_fixed_cost", gain_frac=0.1, loss_frac=0.5,
                                    fixed_cost=20000), amt)
    t = eco.theoretical_threshold(G, L)
    assert np.all(np.diff(t) > 0)                            # fixed cost -> size-dependent threshold
    assert eco.approve([0.05, 0.1, 0.2], 0.1).tolist() == [True, False, False]


def test_threshold_curve_matches_direct_evaluation():
    rng = np.random.default_rng(4)
    n = 2000
    p = rng.random(n); y = (rng.random(n) < p * 0.3).astype(int)
    G = rng.uniform(1, 10, n); L = rng.uniform(5, 50, n)
    grid = np.array([0.0, 0.05, 0.1, 0.33, 0.5, 1.0, 1.01])
    curve = eco.threshold_curve(y, p, G, L, grid)
    for t, row in zip(grid, curve.itertuples()):
        d = eco.evaluate_policy(y, eco.approve(p, t), G, L)
        assert row.net_profit == pytest.approx(d["net_profit"])
        assert row.decision_cost == pytest.approx(d["decision_cost"])
        assert row.approval_rate == pytest.approx(d["approval_rate"])


def test_empirical_threshold_recovers_theoretical_with_calibrated_probs():
    rng = np.random.default_rng(5)
    n = 400000
    p = rng.beta(1, 8, n)
    y = (rng.random(n) < p).astype(int)
    G, L = np.full(n, 1000.0), np.full(n, 9000.0)
    best, curve = eco.optimize_threshold(y, p, G, L, np.round(np.arange(0.01, 0.5, 0.0025), 4))
    assert abs(best - 0.1) < 0.02
    assert curve.net_profit.max() >= eco.evaluate_policy(y, eco.approve(p, 0.1), G, L)["net_profit"]


# ------------------------------------------------------------------ metrics
def test_classification_metrics_and_constant_predictor():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.3])
    m = classification_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == pytest.approx(1 / 3)
    c = all_metrics(y, np.full(5, 0.4))
    assert c["roc_auc"] == 0.5 and c["average_precision"] == pytest.approx(0.4)
