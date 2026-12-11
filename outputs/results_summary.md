# Results summary — Interpretable Credit Risk Modelling and Cost-Sensitive Lending Optimization

All numbers are produced by `python scripts/run_experiments.py --config configs/full.yaml` (full mode, seed 42)
and are read from `outputs/tables/`. Quick-mode results (`outputs/quick_mode/`, 30K-row subsample) are for
pipeline verification only and are not reported here. All monetary figures are **simulated** under
hypothetical payoff assumptions.

## 1. Data
- Home Credit Default Risk, `application_train.csv`: **307,511 applications × 122 columns** (104 numeric, 16 categorical
  features after removing `SK_ID_CURR` and `TARGET`). Only the primary application table is used.
- `TARGET = 1` (payment difficulties) for **24,825 rows (8.07%)**. The definition used is from the competition's
  column description: 1 = client had a late payment of more than X days on at least one of the first Y instalments,
  0 = all other cases. It was not checked against a local copy of `HomeCredit_columns_description.csv`, because the
  Kaggle pages could not be fetched. The target is a payment-difficulty flag, not a confirmed loss of principal.
- No duplicate IDs or duplicate rows. 67 columns have missing values (41 are >50% missing, mostly building-information
  fields that are missing together). The median applicant has 36 missing fields.
- Verified sentinel: `DAYS_EMPLOYED = 365243` on 55,374 rows. These are exactly the rows with `ORGANIZATION_TYPE = 'XNA'`
  (pensioners/unemployed). The value is replaced with NaN and an indicator `DAYS_EMPLOYED_ANOM` is added.
  `CODE_GENDER = 'XNA'` (4 rows) and `NAME_FAMILY_STATUS = 'Unknown'` (2 rows) are set to missing.
- Leakage screen (development rows only): the strongest single feature is EXT_SOURCE_2 with univariate AUC 0.655. No feature
  comes close to being a perfect predictor. `SK_ID_CURR` has AUC 0.502 and is dropped. The external scores
  (EXT_SOURCE_1/2/3) are assumed to be available at application time; the data cannot verify this.
- There is no application date, so splits are **stratified random**. **Temporal generalization is not established.**

## 2. Experimental protocol
| Partition | Rows (pos.) | Used for |
|---|---|---|
| tune (15%) | 46,127 (3,724) | Hyperparameter search only: 3-fold stratified CV, selection metric = Average Precision |
| train (45%) | 138,379 (11,171) | 5-fold stratified OOF base models, stacking meta-model, model selection by OOF AP |
| policy (20%) | 61,502 (4,965) | Calibration-method selection (5-fold cross-fitted), calibrator fit, threshold selection |
| test (20%) | 61,503 (4,965) | Evaluated once, after `outputs/frozen_selection.json` was written |

- Every transformer (imputation, winsorization, scaling, encoding) is fitted inside a pipeline on each training fold.
  LightGBM early stopping uses an inner 10% split of the training fold, never the OOF fold.
- Policy and test predictions are the average of the same 5 fold models that produce the OOF predictions (one
  consistent inference procedure). The stacking meta-model is trained on OOF predictions only. Its own CV score comes
  from second-level OOF predictions.
- Calibrators are only fitted on out-of-sample (policy) predictions. Thresholds are chosen on cross-fitted calibrated
  policy predictions.
- Split IDs: `outputs/splits/split_ids.csv`. Automated checks (`scripts/audit_leakage.py` →
  `tables/leakage_audit.json`): partitions are disjoint, OOF predictions are complete, sealed test predictions carry no
  labels, and selections were frozen before test evaluation. All checks pass.
- **Search-space change (disclosed).** In the first full run, the best LightGBM/RF settings sat on the edges of the
  grid on the tuning partition. The grid was widened once, before any test metric had been looked at. Run 1's test
  tables were never inspected and are archived in `outputs_archive/`. The wider search did not improve CV AP
  (best tuning-CV AP 0.2283 vs 0.2287 in run 1; CV std ≈ 0.005).

## 3. Preprocessing and models
- Logistic regression: signed log1p on the 4 monetary amounts → winsorize (0.1/99.9 percentiles, learned on the
  training fold) → median imputation with missingness indicators → standardization. Categoricals are one-hot encoded;
  levels with fewer than 50 rows become "infrequent", and unknown levels at inference are ignored (312 features).
  Trees: numeric features are used raw with NaN; categoricals are integer-coded with unknown/missing → NaN
  (LightGBM native categoricals).
- Engineered ratios: CREDIT_TO_INCOME, ANNUITY_TO_INCOME, CREDIT_TO_GOODS, ANNUITY_TO_CREDIT, EMPLOYED_TO_AGE.
  Division by zero, NaN or inf gives NaN.
- Selected hyperparameters (`tables/selected_hyperparameters.json`):
  - L2-LR: alpha = 100 (C = 0.01).
  - L1-LR: alpha = 30.
  - RF: 500 trees, max_depth 20, min_samples_leaf 50, max_features sqrt, max_samples 0.5.
  - LightGBM: lr 0.05, num_leaves 7, min_child_samples 300, colsample 0.1, subsample 0.9, λ1 = 1, λ2 = 10, with early
    stopping.
- Runtime: the full pipeline takes ~26 min on an Apple M4 CPU. Fit time per fold: LightGBM ~7 s, L2-LR ~4 s, L1-LR ~29 s,
  RF ~23 s (`tables/cv_summary_and_training_times.csv`).
- **Final model: LightGBM (unweighted), uncalibrated, with a Scenario-A threshold of 0.1025.** It had the highest
  train-OOF AP. Calibration was not applied because cross-fitted Brier on the policy partition was lowest without it
  (uncalibrated 0.067489, Platt 0.067491, isotonic 0.067511).

## 4. Main results (held-out test, n = 61,503; 95% stratified-bootstrap CIs, 1,000 resamples)
| Model | AP | ROC-AUC | Brier | Log loss |
|---|---|---|---|---|
| Majority class (p = 0) | 0.0807 | 0.500 | 0.0807 | 1.301 |
| Constant prevalence | 0.0807 | 0.500 | 0.0742 | 0.281 |
| **Standard LR (primary baseline)** | 0.2385 [0.2288, 0.2492] | 0.7521 [0.7451, 0.7586] | 0.0681 | 0.2477 |
| L1-LR / L2-LR | 0.2389 / 0.2392 | 0.7510 / 0.7520 | 0.0681 / 0.0681 | 0.2479 / 0.2477 |
| Random Forest | 0.2334 | 0.7475 | 0.0692 | 0.2524 |
| Simple average (LR+RF+LGBM) | 0.2523 | 0.7612 | 0.0677 | 0.2459 |
| OOF stack (LR meta-model) | 0.2577 | 0.7662 | 0.0672 | 0.2434 |
| **LightGBM (final)** | **0.2582 [0.2478, 0.2692]** | **0.7668 [0.7597, 0.7732]** | **0.0671 [0.0667, 0.0676]** | 0.2433 |

Paired bootstrap, final model vs standard LR (`tables/paired_bootstrap_test.csv`):
- **AP +0.0197 (+8.3%, 95% CI +6.3% to +10.2%).**
- ROC-AUC +0.0147 (+2.0%, CI +1.6% to +2.3%).
- **Brier −0.0010 (−1.4%, CI −1.6% to −1.2%).** The final model is better in all 1,000 resamples for each metric.
- Trapezoidal PR-AUC is reported separately (`pr_auc_trapezoid`); it differs from AP by less than 0.0002 here.

Development results agree. Train-OOF AP: LightGBM 0.2453 vs standard LR 0.2278. Fold mean ± std:
0.2458 ± 0.0090 vs 0.2284 ± 0.0079.

## 5. Ablations (`tables/ablation_results.csv`; test AP unless stated)
- **Feature engineering:** helps.
  - LightGBM: 0.2460 → 0.2582 (+5.0%; train-OOF 0.2346 → 0.2453).
  - L2-LR: 0.2337 → 0.2392.
  - Two engineered ratios rank 4th and 5th in SHAP importance (ANNUITY_TO_CREDIT, CREDIT_TO_GOODS).
- **Regularization:** **no meaningful gain.** Unpenalized LR 0.2385, L1 0.2389, L2 0.2392. With 138K rows and 312
  features, regularization barely matters. L1 keeps 106 of 312 coefficients non-zero at a similar score.
- **Class weighting:** **did not improve anything.**
  - For every family, AP is the same or lower with weights. LightGBM: unweighted 0.2582, weight 3 0.2573,
    balanced (11.4) 0.2547. RF: 0.2334 / 0.2327 / 0.2281.
  - Probabilities are badly distorted: LightGBM-balanced Brier 0.188 and ECE 0.322, with a mean prediction of 0.40
    against a true rate of 0.081.
  - On the policy partition at the 0.1 threshold, simulated Scenario-A decision cost rises from 30.0M (unweighted) to
    40.3M (weight 3) and 54.7M (balanced).
  - Platt recalibration restores weighted models: LightGBM-balanced test Brier 0.0672, cost close to unweighted. So
    weighting adds a recalibration step without improving ranking. At a 0.5 cutoff, weighting raises recall at the
    cost of many more false positives, but that is better done by moving the decision threshold.
- **Stacking:** **no improvement over LightGBM alone.**
  - The meta-model gives LightGBM most of the weight (log-odds coefficients LR 0.04, RF 0.16, LGBM 0.88). On the policy partition, stack − LightGBM AP is −0.0003
    (CI −0.0009 to +0.0002).
  - Stack AP 0.2577 vs LightGBM 0.2582; paired difference −0.0006 (CI −0.0011 to 0.0000, stack worse in 97.7% of
    resamples).
  - Simple averaging is worse (0.2523) because the weaker LR and RF dilute LightGBM.
- **Calibration:** **not needed for the final model,** which is already well calibrated (test ECE 0.0035, mean
  prediction 0.0803 vs rate 0.0807).
  - Platt leaves Brier unchanged (0.06711 vs 0.06713).
  - Isotonic lowers AP (0.2481), because its step function creates ties in the scores.
  - Calibration matters only for class-weighted models (see above).
- **Decision threshold:** the biggest effect in the project (see §6).

## 6. Simulated lending economics
Expected profit = (1 − p)G − pL. The applicant is approved if p < G/(G + L); rejected applicants pay 0. Decision cost
(regret vs an oracle) = Σ L over approved adverse events + Σ G over rejected good applicants. The identity
net profit = oracle profit − decision cost is checked in the tests. All payoffs are hypothetical; only `AMT_CREDIT` is
taken from the data.

**Scenarios:**
- **A (constant):** G = 1,000, L = 9,000, theoretical threshold 0.10.
- **B (proportional):** G = 0.10·AMT_CREDIT, L = 0.50·AMT_CREDIT. The threshold is the same for everyone (1/6),
  because the ratio G/L doesn't depend on loan size.
- **C:** B plus a fixed 20,000 collection cost per adverse event. Only here do thresholds genuinely differ between
  applicants: 0.096–0.165, higher for larger loans.

**Scenario A on test**, final model unless stated (`tables/policy_comparison_test.csv`):

| Policy | Threshold | Net profit | Default losses | Opportunity cost | Decision cost | Approval | Adverse rate (approved) |
|---|---|---|---|---|---|---|---|
| Approve all | – | 11.85M | 44.69M | 0 | 44.69M | 100% | 8.07% |
| Reject all | – | 0 | 0 | 56.54M | 56.54M | 0% | – |
| Fixed 0.5 cutoff | 0.5 | 12.81M | 43.65M | 0.08M | 43.73M | 99.7% | 7.91% |
| Theoretical | 0.10 | 26.34M | 17.64M | 12.56M | 30.20M | 74.7% | 4.27% |
| **Empirical (chosen on policy partition)** | 0.1025 | **26.42M** [25.79, 27.04] | 18.03M | 12.10M | **30.12M** [29.50, 30.74] | 75.5% | 4.31% |
| Standard LR, theoretical | 0.10 | 25.22M | 18.23M | 13.08M | 31.32M | 74.0% | 4.45% |

Paired bootstrap of the change in simulated decision cost, Scenario A:
- **Model + threshold procedure** (final empirical policy vs standard LR at 0.1): **−3.8% (CI −5.0% to −2.6%).**
- **Model only** (both models at threshold 0.1): −3.6% (CI −4.8% to −2.4%).
- **Threshold only** (final model, empirical threshold vs fixed 0.5 cutoff): **−31.1% (CI −32.5% to −29.7%).**
  Net profit roughly doubles, from 12.81M to 26.42M.
- **Screening vs approve-all:** −32.6% (CI −34.0% to −31.2%).

**Other scenarios and sensitivity:**
- The empirical threshold (0.1025) is almost identical to the theoretical one (0.10), as expected when probabilities
  are well calibrated. Optimizing on data added nothing. In Scenario B it was slightly worse on test than the
  theoretical 1/6 (2.229B vs 2.236B): the empirical threshold overfit the policy partition a little.
- In Scenario C, applicant-specific theoretical thresholds were not better than one global empirical threshold
  (2.169B vs 2.172B).
- Sensitivity grid: margin 5–30% × loss 25–100% of the loan (`tables/sensitivity_payoffs_test.csv`,
  `figures/sensitivity_payoff_grid_test.png`). Screening adds the most value when losses are large relative to
  margins. With a 5% margin and 100% loss, approve-all makes −1,076M while the theoretical threshold makes +427M.
  With a 30% margin and 25% loss (threshold ≈ 0.55), screening adds almost nothing.

## 7. Interpretability
- **TreeSHAP** explains the mean log-odds output of the 5 fold LightGBM models (the final model, before probability
  averaging). It was computed on 5,000 random test rows; the additivity error is below 1e-13. It is **not** an
  explanation of the stacked ensemble.
- Top features: EXT_SOURCE_3, EXT_SOURCE_2, EXT_SOURCE_1, ANNUITY_TO_CREDIT, CREDIT_TO_GOODS, CODE_GENDER,
  NAME_EDUCATION_TYPE. Higher external scores lower predicted risk.
- Colours for categorical features in the beeswarm reflect arbitrary integer codes. SHAP values describe associations
  in the model, not causal effects.
- Local waterfalls cover 5 cases: median risk, confident true positive/negative, and the most confident false
  negative (p = 0.012) and false positive (p = 0.70). The confident errors are driven mainly by the EXT_SOURCE scores.
- L1 and L2 LR coefficients on standardized features (`tables/logreg_coefficients.csv`) give the same top signals
  (EXT_SOURCE_3/2, annuity and credit amounts, ANNUITY_TO_CREDIT).

## 8. Failure analysis (test; descriptive only, no feedback into the model)
- At the Scenario-A threshold: 2,962 adverse events rejected and 2,003 approved (recall 59.7%), with 12,095 good
  applicants rejected (FPR 21.4%, precision 19.7%). At a 0.5 cutoff, recall is only 2.3%. Accuracy there (91.98%) is
  barely above the majority class (91.93%), which shows why accuracy is uninformative at an 8% base rate.
- 13.1% of applicants fall within ±0.02 of the threshold. Their observed adverse rate (10.3%) matches the mean
  prediction (10.0%), so these decisions are close calls by construction.
- Weakest discrimination: applicants aged 60+ (AUC 0.721), pensioners and the DAYS_EMPLOYED sentinel group
  (0.735–0.736), and the most-missing-data quintile (0.748 vs 0.777 for the least-missing).
- Calibration by subgroup (observed/predicted rate) stays within 0.94–1.05 for all groups with at least 50 positives.
- Disparities: approval rates are 67.0% for men vs 79.9% for women (adverse-event rates 10.2% vs 7.0%) and 57.4% for
  under-30s vs 90.9% for 60+. `CODE_GENDER` is a model input (#6 by SHAP). These are fairness concerns that would
  need legal review and fairness-constrained evaluation before any real use.
- Component effects within subgroups are tiny:
  - stack − LightGBM AUC: −0.0014 to +0.0018.
  - balanced − unweighted AUC: −0.0025 (under-30s) to +0.0022.
  - Platt − uncalibrated Brier: within ±0.00006.
- Groups with fewer than 50 positives (e.g. Unemployed n = 5) are flagged as unreliable.

## 9. Limitations
- Selection bias: the data only contains approved loans. Outcomes for rejected applicants are unknown, so policy
  results describe re-ranking of past approvals, not real approval decisions.
- Random splits: no temporal validation, so possible distribution shift over time is untested. Only the main
  application table is used (bureau and previous-application history are ignored).
- The target is "payment difficulties", not loss, and the economics are illustrative. There are no real interest
  rates, recovery rates or bank profits.
- The calibration and threshold choices rest on a single 61.5K-row policy partition. Bootstrap CIs cover test-sample
  noise but not split-to-split variation.
- Hyperparameters for weighted variants and for the no-feature-engineering variants reuse the unweighted /
  feature-engineered tuning (a controlled comparison, but not separately optimal).
- Fairness concerns are noted in §8. No mitigation was attempted.
