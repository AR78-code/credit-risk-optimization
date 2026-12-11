# Interpretable Credit Risk Modelling and Cost-Sensitive Lending Optimization

This project predicts payment difficulties on the Home Credit `application_train.csv` table (307,511 labelled
applications) and turns the predicted probabilities into approve/reject decisions under simulated payoff
assumptions. It compares logistic regression (unpenalized, L1, L2), Random Forest, LightGBM, simple averaging and
out-of-fold stacking. It also tests class weighting and probability calibration, and explains the final model with
SHAP. Everything runs on CPU.

## Data
1. Sign in at kaggle.com and accept the rules at
   https://www.kaggle.com/competitions/home-credit-default-risk/rules.
2. Download `application_train.csv` from the competition's Data tab and place it at `data/raw/application_train.csv`.
   A `.zip` of the file, or the full competition zip, in the same folder also works.

Only `application_train.csv` is used. `application_test.csv` has no labels and is never used for evaluation.

## Setup
```bash
python3.13 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```

## Run
```bash
.venv/bin/python scripts/run_experiments.py --config configs/quick.yaml
```
```bash
.venv/bin/python scripts/run_experiments.py --config configs/full.yaml
```
```bash
.venv/bin/python scripts/audit_leakage.py --output-dir outputs
```
```bash
.venv/bin/python -m pytest -q tests
```
- **Quick mode:** a 30K-row subsample with small search budgets, ~1 min, written to `outputs/quick_mode/`. Use it only
  to check the pipeline runs.
- **Full mode:** all rows, ~26 min on an Apple M4, written to `outputs/`.
- **Resuming:** stages whose results are saved (splits, EDA, tuning, OOF training) are reused on the next run. Use
  `--force tuning oof` to recompute them.

## Structure
```
configs/            quick.yaml, full.yaml (splits, search spaces, payoff scenarios)
src/data.py         loading, stratified partitioning, split persistence
src/features.py     sentinel handling, engineered ratios
src/preprocessing.py  linear / tree preprocessing pipelines
src/models.py       model builders, bounded search, out-of-fold training
src/stacking.py     OOF meta-model, averaging
src/calibration.py  Platt / isotonic, cross-fitted evaluation
src/economics.py    payoffs, policies, threshold optimization
src/metrics.py      discrimination / calibration / classification metrics, bootstrap
src/interpretability.py  TreeSHAP, LR coefficients
src/eda.py, src/plots.py, src/pipeline.py (stage orchestration)
scripts/            run_experiments.py, audit_leakage.py
tests/              unit tests (splits, OOF leakage, features, economics, thresholds, calibration, metrics)
outputs/            tables/ (CSV/JSON), figures/, predictions/, models/, splits/, logs/,
                    results_summary.md, final_cv_description.md, frozen_selection.json
```

## Protocol
The data is split into four stratified partitions with seed 42:
- **tune (15%):** hyperparameter search only.
- **train (45%):** 5-fold out-of-fold training of the base models and the stacking meta-model.
- **policy (20%):** calibration choice and threshold selection.
- **test (20%):** evaluated once, after the model, calibration and thresholds have been frozen to
  `outputs/frozen_selection.json`.

## Main results (held-out test, n = 61,503)
| Model | Average Precision | ROC-AUC | Brier |
|---|---|---|---|
| Constant prevalence | 0.081 | 0.500 | 0.0742 |
| Logistic regression (baseline) | 0.239 | 0.752 | 0.0681 |
| OOF stack (LR + RF + LightGBM) | 0.258 | 0.766 | 0.0672 |
| **LightGBM (selected)** | **0.258** | **0.767** | **0.0671** |

- **Against the baseline:** LightGBM's Average Precision is 8.3% higher than logistic regression (95% paired-bootstrap
  CI +6.3% to +10.2%), and its Brier score is 1.4% lower.
- **What didn't help:** stacking, class weighting, regularization and post-hoc calibration gave no improvement.
  Class weighting badly distorted the probabilities.
- **Threshold choice:** in the simulated constant-payoff scenario, the expected-profit threshold (≈ 0.10) cuts
  simulated decision cost by 31% relative to a 0.5 cutoff, and by 3.8% relative to the baseline model's own
  cost-optimal policy.

Details are in `outputs/results_summary.md`.

## Limitations
- Approved-loan data only (selection bias, no outcomes for rejected applicants).
- Random rather than temporal splits.
- The target is a payment-difficulty flag, not a loss.
- Hypothetical payoffs.
- Main application table only.
- Gender and age disparities in approval rates are not mitigated.
