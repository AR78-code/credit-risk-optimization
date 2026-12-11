"""End-to-end experiment pipeline.

Partitions (stratified, fixed seed; see data.make_splits):
  tune   -> hyperparameter search only
  train  -> K-fold OOF base models + stacking meta-model (CV results)
  policy -> calibration-method selection, calibrator fit, threshold selection (dev holdout)
  test   -> evaluated once, after all selections are frozen to frozen_selection.json
Test-set predictions are written to a separate 'sealed' folder during training and the
test labels are only read in `evaluate_test`, after the freeze file exists.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import calibration as cal
from . import economics as eco
from . import interpretability as interp
from .data import (ID_COL, TARGET, check_splits_disjoint, load_application_train, load_splits,
                   make_splits, save_splits, stratified_subsample)
from .eda import run_eda
from .features import add_engineered_features, clean_raw, feature_columns
from .metrics import (all_metrics, average_precision, bootstrap_indices, metric_table,
                      probabilistic_metrics, roc_auc, summarize_bootstrap)
from .models import build_model, run_oof, tune_family
from .plots import reliability_diagram, roc_pr_curves, threshold_panels
from .preprocessing import split_column_types
from .stacking import fit_meta, meta_oof, predict_meta, select_meta_alpha, simple_average

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- utilities
class Ctx:
    """Holds config, paths, data partitions and a logger for one run."""

    def __init__(self, cfg_path: str, force: tuple = ()):
        with open(cfg_path) as fh:
            self.cfg = yaml.safe_load(fh)
        self.force = set(force)
        self.out = ROOT / self.cfg["output_dir"]
        self.dirs = {k: self.out / k for k in ("figures", "tables", "predictions", "models", "logs")}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        (self.dirs["predictions"] / "dev").mkdir(exist_ok=True)
        (self.dirs["predictions"] / "test_sealed").mkdir(exist_ok=True)
        self.seed = int(self.cfg["seed"])
        self.n_jobs = int(self.cfg["n_jobs"])
        self.log_path = self.dirs["logs"] / "run.log"

    def log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(line + "\n")

    def table(self, name):
        return self.dirs["tables"] / name

    def fig(self, name):
        return self.dirs["figures"] / name


def _json_dump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)


def save_environment(ctx: Ctx):
    import lightgbm, scipy, shap, sklearn
    versions = {"python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                "lightgbm": lightgbm.__version__, "shap": shap.__version__, "scipy": scipy.__version__}
    _json_dump({"versions": versions, "config": ctx.cfg}, ctx.dirs["logs"] / "environment_and_config.json")


# --------------------------------------------------------------------------- stage 1: data
def prepare_data(ctx: Ctx):
    raw = load_application_train(ROOT / ctx.cfg["raw_dir"])
    raw = stratified_subsample(raw, ctx.cfg.get("sample_size"), ctx.seed)
    df = add_engineered_features(clean_raw(raw))
    sp = ctx.cfg["split"]
    split_dir = ctx.out / "splits"
    if (split_dir / "split_indices.npz").exists() and "splits" not in ctx.force:
        splits = load_splits(split_dir)
    else:
        splits = make_splits(df[TARGET].to_numpy(), sp["test_frac"], sp["tune_frac"],
                             sp["policy_frac"], sp["n_folds"], ctx.seed)
        save_splits(splits, df[ID_COL].to_numpy(), split_dir)
    check_splits_disjoint(splits, len(df))
    ctx.raw, ctx.df, ctx.splits = raw, df, splits
    ctx.feats_fe = feature_columns(df, use_engineered=True)
    ctx.feats_base = feature_columns(df, use_engineered=False)
    part = {k: df.iloc[splits[k]].reset_index(drop=True) for k in ("train", "tune", "policy", "test")}
    ctx.part = part
    # Labels for development partitions only; test labels are read in evaluate_test().
    ctx.y = {k: part[k][TARGET].to_numpy() for k in ("train", "tune", "policy")}
    ctx.folds = splits["train_folds"]
    sizes = {k: {"n": len(v), "positives": int(v[TARGET].sum()) if k != "test" else None}
             for k, v in part.items()}
    _json_dump({"mode": ctx.cfg["mode"], "n_rows_used": len(df), "sizes": sizes,
                "n_folds": int(ctx.folds.max()) + 1, "seed": ctx.seed},
               ctx.table("split_summary.json"))
    ctx.log(f"Data: {len(df)} rows; partitions " + ", ".join(f"{k}={len(v)}" for k, v in part.items()))


def stage_eda(ctx: Ctx):
    if ctx.table("dataset_statistics.json").exists() and "eda" not in ctx.force:
        return
    dev_idx = np.concatenate([ctx.splits[k] for k in ("train", "tune", "policy")])
    stats = run_eda(ctx.raw, ctx.df.iloc[dev_idx], ctx.dirs["figures"], ctx.dirs["tables"])
    ctx.log(f"EDA done: positive rate {stats['positive_rate']:.4f}")


# --------------------------------------------------------------------------- stage 2: tuning
def stage_tuning(ctx: Ctx) -> dict:
    path = ctx.table("selected_hyperparameters.json")
    if path.exists() and "tuning" not in ctx.force:
        with open(path) as fh:
            return json.load(fh)
    tc = ctx.cfg["tuning"]
    X = ctx.part["tune"][ctx.feats_fe]
    y = ctx.y["tune"]
    num, cat = split_column_types(X, ctx.feats_fe)
    selected, all_results = {}, []
    for name, spec in tc["families"].items():
        ctx.log(f"Tuning {name} on tune partition (n={len(y)}, {tc['n_folds']}-fold CV, metric=AP)")
        t0 = time.perf_counter()
        res, best = tune_family(spec["family"], spec.get("fixed", {}), spec["space"], spec.get("n_iter"),
                                X, y, num, cat, tc["n_folds"], ctx.seed, ctx.n_jobs,
                                ctx.cfg.get("lgbm_settings"), log=ctx.log)
        res.insert(0, "search", name)
        res["search_total_seconds"] = time.perf_counter() - t0
        all_results.append(res)
        selected[name] = best
    pd.concat(all_results, ignore_index=True).to_csv(ctx.table("tuning_cv_results.csv"), index=False)
    _json_dump(selected, path)
    return selected


# --------------------------------------------------------------------------- stage 3: OOF variants
def variant_specs(hp: dict) -> dict:
    """name -> (family, params, positive-class weight setting, use engineered features)."""
    lr_std = {"penalty": "none", "max_iter": 2000}
    return {
        "lr_standard": ("logreg", lr_std, "none", True),
        "lr_l1": ("logreg", hp["logreg_l1"], "none", True),
        "lr_l2": ("logreg", hp["logreg_l2"], "none", True),
        "lr_l2_w3": ("logreg", hp["logreg_l2"], 3.0, True),
        "lr_l2_balanced": ("logreg", hp["logreg_l2"], "balanced", True),
        "lr_l2_noFE": ("logreg", hp["logreg_l2"], "none", False),
        "rf": ("rf", hp["rf"], "none", True),
        "rf_w3": ("rf", hp["rf"], 3.0, True),
        "rf_balanced": ("rf", hp["rf"], "balanced", True),
        "lgbm": ("lgbm", hp["lgbm"], "none", True),
        "lgbm_w3": ("lgbm", hp["lgbm"], 3.0, True),
        "lgbm_balanced": ("lgbm", hp["lgbm"], "balanced", True),
        "lgbm_noFE": ("lgbm", hp["lgbm"], "none", False),
    }


def stage_oof(ctx: Ctx, hp: dict):
    ctx.specs = variant_specs(hp)
    ctx.dev_preds = {}
    for name, (family, params, w, use_fe) in ctx.specs.items():
        dev_path = ctx.dirs["predictions"] / "dev" / f"{name}.joblib"
        test_path = ctx.dirs["predictions"] / "test_sealed" / f"{name}.parquet"
        if dev_path.exists() and test_path.exists() and "oof" not in ctx.force:
            ctx.dev_preds[name] = joblib.load(dev_path)
            continue
        feats = ctx.feats_fe if use_fe else ctx.feats_base
        num, cat = split_column_types(ctx.part["train"], feats)
        ctx.log(f"OOF training {name} ({family}, pos_weight={w}, FE={use_fe})")
        res = run_oof(family, params, w, ctx.part["train"][feats], ctx.y["train"], ctx.folds,
                      {"policy": ctx.part["policy"][feats], "test": ctx.part["test"][feats]},
                      num, cat, ctx.seed, ctx.n_jobs, ctx.cfg.get("lgbm_settings"))
        rec = {"oof": res["oof"], "policy": res["eval"]["policy"], "folds": res["folds"]}
        joblib.dump(rec, dev_path)
        pd.DataFrame({ID_COL: ctx.part["test"][ID_COL].to_numpy(), "pred": res["eval"]["test"]}) \
            .to_parquet(test_path, index=False)
        joblib.dump(res["models"], ctx.dirs["models"] / f"{name}_fold_models.joblib", compress=3)
        ctx.dev_preds[name] = rec
        f = res["folds"]
        ctx.log(f"  {name}: OOF AP {average_precision(ctx.y['train'], res['oof']):.4f}, "
                f"AUC {roc_auc(ctx.y['train'], res['oof']):.4f}, fit {f.fit_seconds.sum():.0f}s total")


def stage_dev_tables(ctx: Ctx):
    """CV (train OOF) and dev-holdout (policy) metrics for every variant + trivial baselines."""
    yt, yp = ctx.y["train"], ctx.y["policy"]
    prev = yt.mean()
    rows = []
    trivial = {"majority_class": 0.0, "prevalence_constant": prev}
    for name, c in trivial.items():
        for part, y in (("train_oof_cv", yt), ("policy_dev", yp)):
            rows.append({"model": name, "partition": part, **all_metrics(y, np.full(len(y), c))})
    for name, rec in ctx.dev_preds.items():
        rows.append({"model": name, "partition": "train_oof_cv", **all_metrics(yt, rec["oof"])})
        rows.append({"model": name, "partition": "policy_dev", **all_metrics(yp, rec["policy"])})
    tab = pd.DataFrame(rows)
    tab.to_csv(ctx.table("dev_model_comparison.csv"), index=False)
    # per-fold CV results and training times
    folds = []
    for name, rec in ctx.dev_preds.items():
        f = rec["folds"].copy(); f.insert(0, "model", name); folds.append(f)
    folds = pd.concat(folds, ignore_index=True)
    folds.to_csv(ctx.table("cv_fold_results.csv"), index=False)
    agg = folds.groupby("model").agg(cv_ap_mean=("ap", "mean"), cv_ap_std=("ap", "std"),
                                     cv_auc_mean=("roc_auc", "mean"), cv_auc_std=("roc_auc", "std"),
                                     fit_seconds_total=("fit_seconds", "sum"),
                                     fit_seconds_per_fold=("fit_seconds", "mean"),
                                     convergence_warnings=("convergence_warnings", "sum"))
    agg.reset_index().to_csv(ctx.table("cv_summary_and_training_times.csv"), index=False)
    ctx.dev_table = tab
    return tab


def pick_family_variants(ctx: Ctx) -> dict:
    """Per family, the variant with the highest train-OOF Average Precision."""
    yt = ctx.y["train"]
    groups = {"logreg": ["lr_l1", "lr_l2", "lr_l2_w3", "lr_l2_balanced"],
              "rf": ["rf", "rf_w3", "rf_balanced"], "lgbm": ["lgbm", "lgbm_w3", "lgbm_balanced"]}
    return {fam: max(names, key=lambda n: average_precision(yt, ctx.dev_preds[n]["oof"]))
            for fam, names in groups.items()}


# --------------------------------------------------------------------------- stage 4: class weights
def stage_class_weighting(ctx: Ctx):
    """Effect of positive-class weighting on discrimination, probabilities and simulated
    economics (Scenario A), on the policy (dev) partition."""
    yp = ctx.y["policy"]
    scen = eco.Scenario.from_dict(ctx.cfg["scenarios"]["A_constant"])
    G, L = eco.payoffs(scen, ctx.part["policy"]["AMT_CREDIT"].to_numpy())
    t_theory = float(eco.theoretical_threshold(G[:1], L[:1])[0])
    rows = []
    for fam, names in {"logreg": ["lr_l2", "lr_l2_w3", "lr_l2_balanced"],
                       "rf": ["rf", "rf_w3", "rf_balanced"],
                       "lgbm": ["lgbm", "lgbm_w3", "lgbm_balanced"]}.items():
        for n in names:
            rec = ctx.dev_preds[n]
            p = rec["policy"]
            m = all_metrics(yp, p, 0.5)
            p_cal = cal.crossfit_calibrated(p, yp, "platt", ctx.cfg["calibration_folds"], ctx.seed)
            e_raw = eco.evaluate_policy(yp, eco.approve(p, t_theory), G, L)
            e_cal = eco.evaluate_policy(yp, eco.approve(p_cal, t_theory), G, L)
            rows.append({"family": fam, "variant": n, "pos_weight": float(rec["folds"]["pos_weight"].mean()),
                         "oof_ap": average_precision(ctx.y["train"], rec["oof"]),
                         "oof_auc": roc_auc(ctx.y["train"], rec["oof"]),
                         **{k: m[k] for k in ("average_precision", "roc_auc", "brier", "log_loss", "ece",
                                              "mean_pred", "precision@0.5", "recall@0.5", "fp@0.5",
                                              "fn@0.5")},
                         "brier_after_platt_crossfit": probabilistic_metrics(yp, p_cal)["brier"],
                         "scenA_cost_raw_t0.1": e_raw["decision_cost"],
                         "scenA_profit_raw_t0.1": e_raw["net_profit"],
                         "scenA_approval_raw_t0.1": e_raw["approval_rate"],
                         "scenA_cost_platt_t0.1": e_cal["decision_cost"],
                         "scenA_profit_platt_t0.1": e_cal["net_profit"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(ctx.table("class_weighting_experiments_dev.csv"), index=False)
    fig_preds = {n: ctx.dev_preds[n]["policy"] for n in ("lgbm", "lgbm_w3", "lgbm_balanced")}
    reliability_diagram(yp, fig_preds, ctx.fig("reliability_class_weighting_lgbm_dev.png"),
                        "LightGBM class weights (policy/dev, uncalibrated)")


# --------------------------------------------------------------------------- stage 5: stacking
def stage_stacking(ctx: Ctx) -> dict:
    yt, yp = ctx.y["train"], ctx.y["policy"]
    fam = pick_family_variants(ctx)
    bases = [fam["logreg"], fam["rf"], fam["lgbm"]]
    P_oof = np.column_stack([ctx.dev_preds[b]["oof"] for b in bases])
    P_pol = np.column_stack([ctx.dev_preds[b]["policy"] for b in bases])
    alpha, alpha_scores = select_meta_alpha(P_oof, yt, ctx.cfg["meta_alphas"], 5, ctx.seed)
    meta = fit_meta(P_oof, yt, alpha, ctx.seed)
    stack_oof = meta_oof(P_oof, yt, ctx.folds, alpha, ctx.seed)
    cands_oof = {**{b: ctx.dev_preds[b]["oof"] for b in bases},
                 "average": simple_average(P_oof), "stack": stack_oof}
    cands_pol = {**{b: ctx.dev_preds[b]["policy"] for b in bases},
                 "average": simple_average(P_pol), "stack": predict_meta(meta, P_pol)}
    rows = []
    for n in cands_oof:
        rows.append({"model": n, "partition": "train_oof_cv", **all_metrics(yt, cands_oof[n])})
        rows.append({"model": n, "partition": "policy_dev", **all_metrics(yp, cands_pol[n])})
    tab = pd.DataFrame(rows)
    # Paired bootstrap on the policy partition: stack minus best single base model (AP).
    best_single = max(bases, key=lambda b: average_precision(yt, ctx.dev_preds[b]["oof"]))
    idx = bootstrap_indices(len(yp), ctx.cfg["bootstrap"]["n_boot_dev"], ctx.seed, yp)
    d = np.array([average_precision(yp[i], cands_pol["stack"][i]) -
                  average_precision(yp[i], cands_pol[best_single][i]) for i in idx])
    point = average_precision(yp, cands_pol["stack"]) - average_precision(yp, cands_pol[best_single])
    final = max(cands_oof, key=lambda n: average_precision(yt, cands_oof[n]))
    info = {"base_models": bases, "family_choice": fam, "meta_alpha": alpha,
            "meta_alpha_cv_ap": alpha_scores, "meta_coef_logodds": meta.coef_.ravel().tolist(),
            "meta_intercept": float(meta.intercept_[0]), "best_single_base": best_single,
            "selected_model": final, "selection_rule": "max train-OOF Average Precision",
            "stack_minus_best_single_ap_policy": summarize_bootstrap(point, d)}
    tab.to_csv(ctx.table("stacking_comparison.csv"), index=False)
    _json_dump(info, ctx.table("stacking_info.json"))
    roc_pr_curves(yp, cands_pol, ctx.fig("roc_pr_dev_candidates.png"), "policy/dev partition")
    ctx.stack = {"meta": meta, "bases": bases, "cands_pol": cands_pol, "info": info}
    ctx.log(f"Stacking: bases={bases}, meta alpha={alpha}, selected final model = {final}")
    return info


# --------------------------------------------------------------------------- stage 6: calibration
def stage_calibration(ctx: Ctx) -> dict:
    yp = ctx.y["policy"]
    nf = ctx.cfg["calibration_folds"]
    cands = dict(ctx.stack["cands_pol"])
    for extra in ("lgbm_balanced", "rf_balanced", "lr_l2_balanced", "lr_standard"):
        cands.setdefault(extra, ctx.dev_preds[extra]["policy"])
    rows, crossfit = [], {}
    for name, p in cands.items():
        tab, preds = cal.compare_calibration(p, yp, nf, ctx.seed)
        tab.insert(0, "model", name)
        rows.append(tab)
        crossfit[name] = preds
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(ctx.table("calibration_comparison_dev_crossfit.csv"), index=False)
    final = ctx.stack["info"]["selected_model"]
    sub = tab[tab.model == final].set_index("method")
    # Lowest cross-fitted Brier; prefer the simpler method if within 1e-6.
    order = {"uncalibrated": 0, "platt": 1, "isotonic": 2}
    best_brier = sub["brier"].min()
    method = min((m for m in sub.index if sub.loc[m, "brier"] <= best_brier + 1e-6), key=order.get)
    for name in {final, "lgbm_balanced", ctx.stack["info"]["family_choice"]["lgbm"], "lr_standard"}:
        reliability_diagram(yp, crossfit[name], ctx.fig(f"reliability_dev_{name}.png"),
                            f"{name} (policy/dev, cross-fitted calibrators)")
    ctx.calib = {"method": method, "crossfit": crossfit,
                 "calibrator": cal.Calibrator(method).fit(cands[final], yp), "cands_pol": cands}
    ctx.log(f"Calibration for {final}: selected {method} (cross-fitted Brier {best_brier:.5f})")
    return {"final_model": final, "method": method, "crossfit_brier": sub["brier"].to_dict()}


# --------------------------------------------------------------------------- stage 7: decision policies
def scenario_payoffs(ctx: Ctx, part: str, scen: eco.Scenario):
    return eco.payoffs(scen, ctx.part[part]["AMT_CREDIT"].to_numpy())


def threshold_grid(ctx: Ctx) -> np.ndarray:
    g = ctx.cfg["threshold_grid"]
    return np.round(np.arange(g["start"], g["stop"] + 1e-12, g["step"]), 6)


def stage_policy_selection(ctx: Ctx) -> dict:
    """Thresholds are selected on the policy partition using cross-fitted calibrated
    probabilities (each row calibrated by a calibrator not fitted on it)."""
    yp = ctx.y["policy"]
    final = ctx.stack["info"]["selected_model"]
    p_final = ctx.calib["crossfit"][final][ctx.calib["method"]]
    p_lr = ctx.dev_preds["lr_standard"]["policy"]       # baseline: uncalibrated standard LR
    grid = threshold_grid(ctx)
    policies, rows = {}, []
    for key, sdict in ctx.cfg["scenarios"].items():
        scen = eco.Scenario.from_dict(sdict)
        G, L = scenario_payoffs(ctx, "policy", scen)
        t_theory_i = eco.theoretical_threshold(G, L)
        applicant_specific = bool(np.ptp(t_theory_i) > 1e-12)
        t_emp, curve = eco.optimize_threshold(yp, p_final, G, L, grid)
        t_emp_lr, curve_lr = eco.optimize_threshold(yp, p_lr, G, L, grid)
        pol = {"approve_all": np.inf, "reject_all": -np.inf, "threshold_0.5": 0.5,
               "theoretical": t_theory_i if applicant_specific else float(t_theory_i[0]),
               "empirical_dev": t_emp}
        tab = eco.policy_table(yp, p_final, G, L, pol)
        tab.insert(0, "model", final)
        tab_lr = eco.policy_table(yp, p_lr, G, L, {
            "threshold_0.5": 0.5,
            "theoretical": t_theory_i if applicant_specific else float(t_theory_i[0]),
            "empirical_dev": t_emp_lr})
        tab_lr.insert(0, "model", "lr_standard (uncalibrated)")
        both = pd.concat([tab, tab_lr]); both.insert(0, "scenario", key)
        rows.append(both)
        policies[key] = {"scenario": sdict, "applicant_specific_theoretical": applicant_specific,
                         "theoretical_threshold": None if applicant_specific else float(t_theory_i[0]),
                         "theoretical_threshold_range_dev": [float(t_theory_i.min()), float(t_theory_i.max())],
                         "empirical_threshold": t_emp, "baseline_lr_empirical_threshold": t_emp_lr}
        curve.to_csv(ctx.table(f"threshold_curve_dev_{key}.csv"), index=False)
        marks = {"0.5": 0.5, "empirical": t_emp}
        if not applicant_specific:
            marks["theoretical"] = float(t_theory_i[0])
        threshold_panels({f"{final} (calibrated)": curve, "lr_standard (uncal.)": curve_lr}, marks,
                         ctx.fig(f"threshold_curves_dev_{key}.png"),
                         f"Simulated economics vs threshold - {key} (policy/dev partition)")
    pd.concat(rows, ignore_index=True).to_csv(ctx.table("policy_comparison_dev.csv"), index=False)
    ctx.policies = policies
    return policies


def freeze(ctx: Ctx, cal_info: dict, policies: dict):
    frozen = {"final_model": ctx.stack["info"]["selected_model"], "stacking": ctx.stack["info"],
              "calibration": cal_info, "policies": policies,
              "primary_baseline": "lr_standard (unpenalized LR, same preprocessing, uncalibrated)",
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _json_dump(frozen, ctx.out / "frozen_selection.json")
    bundle = {"bases": ctx.stack["bases"], "meta": ctx.stack["meta"], "calibrator": ctx.calib["calibrator"],
              "final_model": frozen["final_model"], "policies": policies,
              "base_fold_model_files": {b: f"{b}_fold_models.joblib" for b in ctx.stack["bases"]}}
    joblib.dump(bundle, ctx.dirs["models"] / "final_decision_bundle.joblib")
    ctx.frozen = frozen
    ctx.log("Selections frozen -> frozen_selection.json (test set not yet used)")


# --------------------------------------------------------------------------- stage 8: test evaluation
def load_test(ctx: Ctx) -> tuple[np.ndarray, dict]:
    assert (ctx.out / "frozen_selection.json").exists(), "Freeze selections before touching test labels."
    y_test = ctx.part["test"][TARGET].to_numpy()
    ids = ctx.part["test"][ID_COL].to_numpy()
    preds = {}
    for name in ctx.specs:
        t = pd.read_parquet(ctx.dirs["predictions"] / "test_sealed" / f"{name}.parquet")
        assert (t[ID_COL].to_numpy() == ids).all()
        preds[name] = t["pred"].to_numpy()
    bases = ctx.stack["bases"]
    P = np.column_stack([preds[b] for b in bases])
    preds["average"] = simple_average(P)
    preds["stack"] = predict_meta(ctx.stack["meta"], P)
    final = ctx.frozen["final_model"]
    preds["FINAL"] = ctx.calib["calibrator"].predict(preds[final])
    return y_test, preds


def evaluate_test(ctx: Ctx) -> dict:
    y, preds = load_test(ctx)
    ctx.y_test, ctx.test_preds = y, preds
    final = ctx.frozen["final_model"]
    prev = ctx.y["train"].mean()
    rows = {"majority_class": all_metrics(y, np.zeros(len(y))),
            "prevalence_constant": all_metrics(y, np.full(len(y), prev))}
    rows.update({n: all_metrics(y, p) for n, p in preds.items()})
    tab = metric_table(rows)
    tab.to_csv(ctx.table("test_model_comparison.csv"), index=False)
    pd.DataFrame({ID_COL: ctx.part["test"][ID_COL], "TARGET": y,
                  **{f"pred_{k}": v for k, v in preds.items()}}) \
        .to_parquet(ctx.dirs["predictions"] / "test_predictions_all_models.parquet", index=False)
    roc_pr_curves(y, {k: preds[k] for k in ("lr_standard", "lr_l2", ctx.stack["bases"][1],
                                            ctx.stack["bases"][2], "stack", "FINAL")
                      if k in preds}, ctx.fig("roc_pr_test.png"), "held-out test")

    # Calibration on test: calibrators fitted on the full policy partition, applied to test.
    yp = ctx.y["policy"]
    cal_rows, rel = [], {}
    for name in [final, ctx.stack["bases"][2], "lgbm_balanced", "lr_standard", "stack"]:
        p_pol = ctx.calib["cands_pol"][name]
        for method in cal.CALIBRATION_METHODS:
            q = cal.Calibrator(method).fit(p_pol, yp).predict(preds[name])
            m = all_metrics(y, q)
            cal_rows.append({"model": name, "method": method, **{k: m[k] for k in
                            ("brier", "log_loss", "ece", "average_precision", "roc_auc", "mean_pred")}})
            if name == final:
                rel[method] = q
    pd.DataFrame(cal_rows).drop_duplicates(["model", "method"]) \
        .to_csv(ctx.table("calibration_comparison_test.csv"), index=False)
    reliability_diagram(y, rel, ctx.fig("reliability_test_final.png"), f"{final} on held-out test")

    # Decision policies on test.
    pol_rows = []
    p_fin, p_lr = preds["FINAL"], preds["lr_standard"]
    for key, info in ctx.policies.items():
        scen = eco.Scenario.from_dict(info["scenario"])
        G, L = scenario_payoffs(ctx, "test", scen)
        t_th = eco.theoretical_threshold(G, L)
        t_th = t_th if info["applicant_specific_theoretical"] else float(t_th[0])
        t1 = eco.policy_table(y, p_fin, G, L, {"approve_all": np.inf, "reject_all": -np.inf,
                                                "threshold_0.5": 0.5, "theoretical": t_th,
                                                "empirical_dev": info["empirical_threshold"]})
        t1.insert(0, "model", "FINAL")
        t2 = eco.policy_table(y, p_lr, G, L, {"threshold_0.5": 0.5, "theoretical": t_th,
                                              "empirical_dev": info["baseline_lr_empirical_threshold"]})
        t2.insert(0, "model", "lr_standard (uncalibrated)")
        t = pd.concat([t1, t2]); t.insert(0, "scenario", key); pol_rows.append(t)
        grid = threshold_grid(ctx)
        threshold_panels({"FINAL": eco.threshold_curve(y, p_fin, G, L, grid),
                          "lr_standard (uncal.)": eco.threshold_curve(y, p_lr, G, L, grid)},
                         {"empirical(dev)": info["empirical_threshold"]},
                         ctx.fig(f"threshold_curves_test_{key}.png"),
                         f"Simulated economics vs threshold - {key} (held-out test)")
    pol = pd.concat(pol_rows, ignore_index=True)
    pol.to_csv(ctx.table("policy_comparison_test.csv"), index=False)
    # Classification metrics of the final model at the frozen Scenario A empirical threshold.
    tA = ctx.policies["A_constant"]["empirical_threshold"]
    cls = {"FINAL@0.5": all_metrics(y, p_fin, 0.5), f"FINAL@{tA:g}(A empirical)": all_metrics(y, p_fin, tA),
           "lr_standard@0.5": all_metrics(y, p_lr, 0.5)}
    metric_table(cls).to_csv(ctx.table("test_classification_metrics.csv"), index=False)
    return {"test_table": tab, "policy_table": pol}


def stage_bootstrap(ctx: Ctx):
    y, preds = ctx.y_test, ctx.test_preds
    nb = ctx.cfg["bootstrap"]["n_boot"]
    idx = bootstrap_indices(len(y), nb, ctx.seed + 7, y)
    final = ctx.frozen["final_model"]
    best_single = ctx.stack["info"]["best_single_base"]
    scen = eco.Scenario.from_dict(ctx.cfg["scenarios"]["A_constant"])
    G, L = scenario_payoffs(ctx, "test", scen)
    a_fin = eco.approve(preds["FINAL"], ctx.policies["A_constant"]["empirical_threshold"])
    a_lr = eco.approve(preds["lr_standard"], float(eco.theoretical_threshold(G[:1], L[:1])[0]))
    yb = y.astype(bool)

    def cost(a, i):
        return float(np.where(a[i] & yb[i], L[i], 0).sum() + np.where(~a[i] & ~yb[i], G[i], 0).sum())

    def profit(a, i):
        return float(np.where(a[i] & ~yb[i], G[i], 0).sum() - np.where(a[i] & yb[i], L[i], 0).sum())

    models = {"FINAL": preds["FINAL"], "lr_standard": preds["lr_standard"],
              best_single: preds[best_single]}
    fns = {"average_precision": average_precision, "roc_auc": roc_auc,
           "brier": lambda yy, pp: float(np.mean((pp - yy) ** 2))}
    boot = {(m, f): np.array([fn(y[i], p[i]) for i in idx]) for m, p in models.items()
            for f, fn in fns.items()}
    rows = []
    for (m, f), s in boot.items():
        rows.append({"model": m, "metric": f, **summarize_bootstrap(fns[f](y, models[m]), s)})
    all_i = np.arange(len(y))
    for label, a in (("FINAL A-empirical policy", a_fin), ("lr_standard A-theoretical(0.1) policy", a_lr)):
        rows.append({"model": label, "metric": "scenA_decision_cost",
                     **summarize_bootstrap(cost(a, all_i), np.array([cost(a, i) for i in idx]))})
        rows.append({"model": label, "metric": "scenA_net_profit",
                     **summarize_bootstrap(profit(a, all_i), np.array([profit(a, i) for i in idx]))})
    pd.DataFrame(rows).to_csv(ctx.table("bootstrap_ci_test.csv"), index=False)

    # Paired comparisons (same resampled rows for both models).
    prow = []
    for base in ("lr_standard", "lr_l2", "stack"):
        if base == final:
            continue
        if (base, "average_precision") not in boot:
            for f, fn in fns.items():
                boot[(base, f)] = np.array([fn(y[i], preds[base][i]) for i in idx])
            models[base] = preds[base]
        for f, fn in fns.items():
            diff = boot[("FINAL", f)] - boot[(base, f)]
            pt_f, pt_b = fn(y, models["FINAL"]), fn(y, models[base])
            rel = (boot[("FINAL", f)] / boot[(base, f)] - 1) * 100
            prow.append({"comparison": f"FINAL ({final}) - {base}", "metric": f,
                         "final": pt_f, "baseline": pt_b, "abs_diff": pt_f - pt_b,
                         "abs_ci_low": np.percentile(diff, 2.5), "abs_ci_high": np.percentile(diff, 97.5),
                         "rel_change_pct": (pt_f / pt_b - 1) * 100,
                         "rel_ci_low": np.percentile(rel, 2.5), "rel_ci_high": np.percentile(rel, 97.5),
                         "frac_boot_final_better": float(np.mean(diff < 0) if f == "brier" else np.mean(diff > 0))})
    # Economic paired comparisons (Scenario A, simulated). Lower decision cost is better.
    t_th = float(eco.theoretical_threshold(G[:1], L[:1])[0])
    pols = {"FINAL A-empirical": a_fin,
            "FINAL A-theoretical(0.1)": eco.approve(preds["FINAL"], t_th),
            "FINAL @0.5": eco.approve(preds["FINAL"], 0.5),
            "lr_standard A-theoretical(0.1)": a_lr,
            "approve_all": np.ones(len(y), dtype=bool)}
    econ_pairs = [("FINAL A-empirical", "lr_standard A-theoretical(0.1)", "model + threshold procedure"),
                  ("FINAL A-theoretical(0.1)", "lr_standard A-theoretical(0.1)", "model only (same rule)"),
                  ("FINAL A-empirical", "FINAL @0.5", "threshold only (same model)"),
                  ("FINAL A-empirical", "approve_all", "screening vs no screening")]
    cboot = {k: np.array([cost(a, i) for i in idx]) for k, a in pols.items()}
    for a_name, b_name, what in econ_pairs:
        ca, cb = cost(pols[a_name], all_i), cost(pols[b_name], all_i)
        d, r = cboot[a_name] - cboot[b_name], (cboot[a_name] / cboot[b_name] - 1) * 100
        prow.append({"comparison": f"{a_name} - {b_name} [{what}]", "metric": "scenA_decision_cost",
                     "final": ca, "baseline": cb, "abs_diff": ca - cb,
                     "abs_ci_low": np.percentile(d, 2.5), "abs_ci_high": np.percentile(d, 97.5),
                     "rel_change_pct": (ca / cb - 1) * 100,
                     "rel_ci_low": np.percentile(r, 2.5), "rel_ci_high": np.percentile(r, 97.5),
                     "frac_boot_final_better": float(np.mean(d < 0))})
    pd.DataFrame(prow).to_csv(ctx.table("paired_bootstrap_test.csv"), index=False)
    ctx.log(f"Bootstrap ({nb} stratified resamples) done")


def stage_sensitivity(ctx: Ctx):
    """Scenario-B style proportional payoffs over a grid of hypothetical margins/losses.
    Thresholds: theoretical g/(g+l), and empirical chosen on the policy partition."""
    s = ctx.cfg["sensitivity"]
    yp, y = ctx.y["policy"], ctx.y_test
    final = ctx.frozen["final_model"]
    p_pol = ctx.calib["crossfit"][final][ctx.calib["method"]]
    p_test = ctx.test_preds["FINAL"]
    grid = threshold_grid(ctx)
    rows = []
    for g in s["gain_fracs"]:
        for l in s["loss_fracs"]:
            scen = eco.Scenario("sens", "proportional", gain_frac=g, loss_frac=l)
            Gp, Lp = scenario_payoffs(ctx, "policy", scen)
            Gt, Lt = scenario_payoffs(ctx, "test", scen)
            t_th = g / (g + l)
            t_emp, _ = eco.optimize_threshold(yp, p_pol, Gp, Lp, grid)
            for pname, thr in (("approve_all", np.inf), ("theoretical", t_th), ("empirical_dev", t_emp),
                               ("threshold_0.5", 0.5)):
                r = eco.evaluate_policy(y, eco.approve(p_test, thr), Gt, Lt)
                rows.append({"gain_frac": g, "loss_frac": l, "policy": pname,
                             "threshold": thr if np.isfinite(thr) else np.nan, **r})
    tab = pd.DataFrame(rows)
    tab.to_csv(ctx.table("sensitivity_payoffs_test.csv"), index=False)
    piv = tab[tab.policy == "theoretical"].pivot(index="loss_frac", columns="gain_frac", values="net_profit")
    base = tab[tab.policy == "approve_all"].pivot(index="loss_frac", columns="gain_frac", values="net_profit")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    import seaborn as sns
    sns.heatmap((piv - base) / 1e6, annot=True, fmt=".0f", cmap="Greens", ax=axes[0])
    axes[0].set_title("Simulated profit gain vs approve-all\n(theoretical threshold, millions; test)")
    appr = tab[tab.policy == "theoretical"].pivot(index="loss_frac", columns="gain_frac", values="approval_rate")
    sns.heatmap(appr, annot=True, fmt=".2f", cmap="Blues", ax=axes[1])
    axes[1].set_title("Approval rate (theoretical threshold; test)")
    fig.tight_layout(); fig.savefig(ctx.fig("sensitivity_payoff_grid_test.png"), dpi=130); plt.close(fig)


def stage_ablation(ctx: Ctx):
    """Controlled comparisons. Discrimination/probability metrics on train-OOF (CV), policy
    (dev) and test; economics = Scenario A cost at the theoretical threshold after Platt
    calibration fitted on the policy partition (same treatment for every variant); in the
    calibration group the economics use each calibration method's own probabilities."""
    y, yp, yt = ctx.y_test, ctx.y["policy"], ctx.y["train"]
    scen = eco.Scenario.from_dict(ctx.cfg["scenarios"]["A_constant"])
    G, L = scenario_payoffs(ctx, "test", scen)
    t = float(eco.theoretical_threshold(G[:1], L[:1])[0])
    final = ctx.frozen["final_model"]
    pol = dict(ctx.calib["cands_pol"])
    for n, rec in ctx.dev_preds.items():
        pol.setdefault(n, rec["policy"])
    oof = {n: rec["oof"] for n, rec in ctx.dev_preds.items()}
    st = ctx.stack
    P = np.column_stack([oof[b] for b in st["bases"]])
    oof["average"] = simple_average(P)
    oof["stack"] = meta_oof(P, yt, ctx.folds, st["info"]["meta_alpha"], ctx.seed)

    def row(group, variant, name, p_test_override=None, platt=True):
        p_test = ctx.test_preds[name] if p_test_override is None else p_test_override
        mt = all_metrics(y, p_test)
        q = cal.Calibrator("platt").fit(pol[name], yp).predict(ctx.test_preds[name]) if platt else p_test
        e = eco.evaluate_policy(y, eco.approve(q, t), G, L)
        return {"ablation": group, "variant": variant,
                "cv_oof_ap": average_precision(yt, oof[name]) if name in oof else np.nan,
                "dev_policy_ap": average_precision(yp, pol[name]),
                "test_ap": mt["average_precision"], "test_auc": mt["roc_auc"], "test_brier": mt["brier"],
                "test_ece": mt["ece"], "test_scenA_cost_t0.1": e["decision_cost"],
                "test_scenA_profit_t0.1": e["net_profit"]}

    fam = st["info"]["family_choice"]
    rows = [row("1 feature engineering", "LightGBM without engineered ratios", "lgbm_noFE"),
            row("1 feature engineering", "LightGBM with engineered ratios", "lgbm"),
            row("1 feature engineering", "L2-LR without engineered ratios", "lr_l2_noFE"),
            row("1 feature engineering", "L2-LR with engineered ratios", "lr_l2"),
            row("2 regularization", "LR unpenalized", "lr_standard"),
            row("2 regularization", "LR L1 (tuned)", "lr_l1"),
            row("2 regularization", "LR L2 (tuned)", "lr_l2")]
    for fam_name, names in {"LR-L2": ["lr_l2", "lr_l2_w3", "lr_l2_balanced"], "RF": ["rf", "rf_w3", "rf_balanced"],
                            "LightGBM": ["lgbm", "lgbm_w3", "lgbm_balanced"]}.items():
        for n in names:
            rows.append(row("3 class weighting", f"{fam_name}: {n}", n))
    for n in st["bases"] + ["average", "stack"]:
        rows.append(row("4 stacking", n, n))
    # 5 calibration of the final model: metrics with each calibrator (fitted on policy).
    for method in cal.CALIBRATION_METHODS:
        q = cal.Calibrator(method).fit(pol[final], yp).predict(ctx.test_preds[final])
        mt = all_metrics(y, q)
        e = eco.evaluate_policy(y, eco.approve(q, t), G, L)
        rows.append({"ablation": "5 calibration", "variant": f"{final} + {method}",
                     "dev_policy_brier_crossfit": probabilistic_metrics(
                         yp, ctx.calib["crossfit"][final][method])["brier"],
                     "test_ap": mt["average_precision"], "test_auc": mt["roc_auc"], "test_brier": mt["brier"],
                     "test_ece": mt["ece"], "test_scenA_cost_t0.1": e["decision_cost"],
                     "test_scenA_profit_t0.1": e["net_profit"]})
    tab = pd.DataFrame(rows)
    # 6 thresholds: pulled from the policy comparison (final model, Scenario A and B).
    pol_test = pd.read_csv(ctx.table("policy_comparison_test.csv"))
    thr = pol_test[(pol_test.model == "FINAL") &
                   pol_test.policy.isin(["threshold_0.5", "theoretical", "empirical_dev"])]
    thr = thr.assign(ablation="6 decision threshold",
                     variant=thr.scenario + ": " + thr.policy)[["ablation", "variant", "threshold", "net_profit",
                                                                "decision_cost", "approval_rate",
                                                                "adverse_rate_approved"]]
    tab = pd.concat([tab, thr.rename(columns={"net_profit": "test_net_profit",
                                              "decision_cost": "test_decision_cost"})], ignore_index=True)
    tab.to_csv(ctx.table("ablation_results.csv"), index=False)


# --------------------------------------------------------------------------- stage 9: interpretability
def stage_interpretability(ctx: Ctx):
    y = ctx.y_test
    lgbm_name = ctx.stack["info"]["family_choice"]["lgbm"]
    models = joblib.load(ctx.dirs["models"] / f"{lgbm_name}_fold_models.joblib")
    n = min(ctx.cfg["shap_sample"], len(y))
    rng = np.random.default_rng(ctx.seed)
    pos = np.sort(rng.choice(len(y), size=n, replace=False))
    Xs = ctx.part["test"].iloc[pos][ctx.feats_fe]
    expl, err = interp.lgbm_fold_shap(models, Xs)
    imp = interp.save_shap_plots(expl, ctx.dirs["figures"])
    imp.to_csv(ctx.table("shap_global_importance.csv"), index=False)

    p = ctx.test_preds[lgbm_name][pos]
    ys = y[pos]
    cases = []
    order = np.argsort(p)
    cases.append(("typical_median_risk", order[len(order) // 2]))
    cases.append(("high_risk_true_positive", int(np.flatnonzero(ys == 1)[np.argmax(p[ys == 1])])))
    cases.append(("low_risk_true_negative", int(np.flatnonzero(ys == 0)[np.argmin(p[ys == 0])])))
    cases.append(("confident_false_negative", int(np.flatnonzero(ys == 1)[np.argmin(p[ys == 1])])))
    cases.append(("confident_false_positive", int(np.flatnonzero(ys == 0)[np.argmax(p[ys == 0])])))
    cdf = pd.DataFrame(cases, columns=["case", "pos"])
    local = interp.save_local_explanations(expl, cdf, ctx.dirs["figures"])
    meta = cdf.assign(SK_ID_CURR=ctx.part["test"][ID_COL].to_numpy()[pos[cdf.pos]], TARGET=ys[cdf.pos],
                      lgbm_prob=p[cdf.pos], final_prob=ctx.test_preds["FINAL"][pos[cdf.pos]])
    local = local.merge(meta.drop(columns="pos"), on="case")
    local.to_csv(ctx.table("shap_local_explanations.csv"), index=False)

    # LR coefficients (refit on the full train partition, standardized features).
    coefs = {}
    num, cat = split_column_types(ctx.part["train"], ctx.feats_fe)
    for name in ("lr_l1", "lr_l2"):
        fam, params, w, _ = ctx.specs[name]
        pipe = build_model(fam, params, 1.0, num, cat, ctx.seed, ctx.n_jobs)
        pipe.fit(ctx.part["train"][ctx.feats_fe], ctx.y["train"])
        c = interp.logreg_coefficients(pipe); c.insert(0, "model", name); coefs[name] = c
        joblib.dump(pipe, ctx.dirs["models"] / f"{name}_full_train.joblib", compress=3)
    allc = pd.concat(coefs.values(), ignore_index=True)
    allc.to_csv(ctx.table("logreg_coefficients.csv"), index=False)
    top = coefs["lr_l2"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.coef, color=np.where(top.coef > 0, "#DD8452", "#4C72B0"))
    ax.set_title("L2-LR: largest standardized coefficients (log-odds per SD)")
    ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(ctx.fig("logreg_top_coefficients.png"), dpi=130)
    plt.close(fig)
    _json_dump({"explained_model": f"{lgbm_name}: mean of {len(models)} fold LightGBM models",
                "output_space": "raw log-odds (before probability averaging, stacking, calibration)",
                "n_rows_explained": n, "rows_source": "random subset of held-out test",
                "additivity_max_abs_error": float(err[0]),
                "l1_nonzero_coefs": int((coefs["lr_l1"].coef.abs() > 0).sum()),
                "l1_total_coefs": int(len(coefs["lr_l1"]))}, ctx.table("interpretability_info.json"))


# --------------------------------------------------------------------------- stage 10: failure analysis
def _group_metrics(y, p, approved, groups: pd.Series, gname: str, min_pos: int) -> list:
    out = []
    for level, idx in groups.groupby(groups, observed=True).groups.items():
        i = np.asarray(groups.index.get_indexer(idx))
        yy, pp, aa = y[i], p[i], approved[i]
        npos = int(yy.sum())
        ok = npos >= min_pos and (len(yy) - npos) >= min_pos
        out.append({"grouping": gname, "group": str(level), "n": len(yy), "positives": npos,
                    "prevalence": yy.mean(), "mean_pred": pp.mean(),
                    "calib_ratio_obs_over_pred": yy.mean() / pp.mean(),
                    "roc_auc": roc_auc(yy, pp) if ok else np.nan,
                    "average_precision": average_precision(yy, pp) if ok else np.nan,
                    "brier": float(np.mean((pp - yy) ** 2)), "approval_rate": aa.mean(),
                    "adverse_rate_approved": yy[aa].mean() if aa.any() else np.nan,
                    "reliable_n": ok})
    return out


def stage_failure_analysis(ctx: Ctx):
    """Descriptive analysis on the test set. Nothing here feeds back into the model."""
    y = ctx.y_test
    T = ctx.part["test"].reset_index(drop=True)
    p = ctx.test_preds["FINAL"]
    t = ctx.policies["A_constant"]["empirical_threshold"]
    approved = eco.approve(p, t)
    min_pos = ctx.cfg.get("failure_min_positives", 50)
    miss_cnt = T[ctx.feats_base].isna().sum(axis=1)
    age = (-T["DAYS_BIRTH"] / 365.25)
    groupings = {
        "missing_features_quintile": pd.qcut(miss_cnt.rank(method="first"), 5, labels=False),
        "income_quintile": pd.qcut(T["AMT_INCOME_TOTAL"].rank(method="first"), 5, labels=False),
        "loan_size_quintile": pd.qcut(T["AMT_CREDIT"].rank(method="first"), 5, labels=False),
        "CODE_GENDER": T["CODE_GENDER"].fillna("missing"),
        "age_band": pd.cut(age, [0, 30, 40, 50, 60, 120], labels=["<30", "30-40", "40-50", "50-60", "60+"]),
        "NAME_CONTRACT_TYPE": T["NAME_CONTRACT_TYPE"],
        "NAME_INCOME_TYPE": T["NAME_INCOME_TYPE"],
        "NAME_EDUCATION_TYPE": T["NAME_EDUCATION_TYPE"],
        "DAYS_EMPLOYED_ANOM": T["DAYS_EMPLOYED_ANOM"],
        "EXT_SOURCE_1_missing": T["EXT_SOURCE_1"].isna(),
    }
    rows = []
    for g, s in groupings.items():
        rows += _group_metrics(y, p, approved, s.reset_index(drop=True), g, min_pos)
    sub = pd.DataFrame(rows)
    sub.to_csv(ctx.table("failure_subgroup_metrics_test.csv"), index=False)

    # Where components hurt: per-subgroup deltas.
    lg = ctx.stack["info"]["family_choice"]["lgbm"]
    final = ctx.frozen["final_model"]
    comps = {"stack_vs_best_lgbm_auc": (ctx.test_preds["stack"], ctx.test_preds[lg], "auc"),
             "lgbm_balanced_vs_lgbm_auc": (ctx.test_preds["lgbm_balanced"], ctx.test_preds["lgbm"], "auc"),
             "platt_vs_uncalibrated_brier": (cal.Calibrator("platt").fit(
                 ctx.calib["cands_pol"][final], ctx.y["policy"]).predict(ctx.test_preds[final]),
                 ctx.test_preds[final], "brier")}
    drows = []
    for g, s in groupings.items():
        s = s.reset_index(drop=True)
        for level, idx in s.groupby(s, observed=True).groups.items():
            i = np.asarray(idx)
            yy = y[i]
            if yy.sum() < min_pos:
                continue
            r = {"grouping": g, "group": str(level), "n": len(i), "positives": int(yy.sum())}
            for cname, (a, b, kind) in comps.items():
                if kind == "auc":
                    r[cname] = roc_auc(yy, a[i]) - roc_auc(yy, b[i])
                else:
                    r[cname] = float(np.mean((a[i] - yy) ** 2) - np.mean((b[i] - yy) ** 2))
            drows.append(r)
    pd.DataFrame(drows).to_csv(ctx.table("failure_component_deltas_test.csv"), index=False)

    # Error profiles and examples.
    cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "AMT_CREDIT",
            "AMT_INCOME_TOTAL", "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "DAYS_EMPLOYED"]
    outcome = np.select([approved & (y == 1), ~approved & (y == 0), approved & (y == 0)],
                        ["approved_adverse(FN)", "rejected_good(FP)", "approved_good(TN)"],
                        "rejected_adverse(TP)")
    prof = T[cols].assign(outcome=outcome, final_prob=p, missing_count=miss_cnt)
    prof.groupby("outcome").agg(["mean", "median"]).T.to_csv(ctx.table("failure_error_profiles_test.csv"))
    pd.Series(outcome).value_counts().rename("n").to_csv(ctx.table("failure_outcome_counts_test.csv"))
    ex_cols = [ID_COL, "TARGET"] + cols
    fn = T.assign(final_prob=p)[(y == 1)].nsmallest(20, "final_prob")[ex_cols + ["final_prob"]]
    fp = T.assign(final_prob=p)[(y == 0)].nlargest(20, "final_prob")[ex_cols + ["final_prob"]]
    pd.concat([fn.assign(case="confident_FN"), fp.assign(case="confident_FP")]) \
        .to_csv(ctx.table("failure_high_confidence_errors_test.csv"), index=False)
    near = np.abs(p - t) < ctx.cfg.get("near_threshold_band", 0.02)
    near_tab = {"threshold": t, "band": ctx.cfg.get("near_threshold_band", 0.02),
                "n_near": int(near.sum()), "share_of_applicants": float(near.mean()),
                "adverse_rate_near": float(y[near].mean()) if near.any() else None,
                "mean_pred_near": float(p[near].mean()) if near.any() else None}
    _json_dump(near_tab, ctx.table("failure_near_threshold_test.json"))

    # Plot: subgroup AUC and calibration ratio.
    plot_g = sub[sub.grouping.isin(["income_quintile", "loan_size_quintile", "missing_features_quintile",
                                    "age_band", "CODE_GENDER"]) & sub.reliable_n]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    lab = plot_g.grouping + ": " + plot_g.group
    axes[0].barh(lab, plot_g.roc_auc, color="#4C72B0"); axes[0].set_xlim(0.6, 0.85)
    axes[0].set_title("ROC-AUC by subgroup (test, final model)")
    axes[1].barh(lab, plot_g.calib_ratio_obs_over_pred, color="#DD8452")
    axes[1].axvline(1, color="k", lw=0.8); axes[1].set_title("Observed / mean predicted rate")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(ctx.fig("failure_subgroups_test.png"), dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- driver
def run(cfg_path: str, force: tuple = ()):
    ctx = Ctx(cfg_path, force)
    ctx.log(f"=== Run start: mode={ctx.cfg['mode']} config={cfg_path} ===")
    t0 = time.perf_counter()
    save_environment(ctx)
    prepare_data(ctx)
    stage_eda(ctx)
    hp = stage_tuning(ctx)
    stage_oof(ctx, hp)
    stage_dev_tables(ctx)
    stage_class_weighting(ctx)
    stage_stacking(ctx)
    cal_info = stage_calibration(ctx)
    policies = stage_policy_selection(ctx)
    freeze(ctx, cal_info, policies)
    # ---- test set used below this line only ----
    evaluate_test(ctx)
    stage_bootstrap(ctx)
    stage_sensitivity(ctx)
    stage_ablation(ctx)
    stage_interpretability(ctx)
    stage_failure_analysis(ctx)
    ctx.log(f"=== Run complete in {(time.perf_counter() - t0) / 60:.1f} min ===")
    return ctx
