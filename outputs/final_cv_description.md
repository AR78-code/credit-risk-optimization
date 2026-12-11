## Version 1 — comprehensive technical

**Interpretable Credit Risk Modelling and Cost-Sensitive Lending Optimization**
- Built a leakage-safe credit default pipeline on 307K Home Credit loan applications: separate tuning, out-of-fold training, calibration/policy and held-out test partitions; L1/L2-regularized Logistic Regression, Random Forest, LightGBM and an out-of-fold stacked ensemble; engineered affordability ratios.
- Ran controlled ablations of class weighting, OOF stacking and Platt/isotonic calibration. LightGBM improved held-out Average Precision by 8.3% (0.239 → 0.258, 95% bootstrap CI +6.3–10.2%) and Brier score by 1.4% over a logistic-regression baseline. Stacking and class weighting gave no gain; predictions explained with TreeSHAP.
- Optimized expected-profit approval thresholds under simulated payoff scenarios. Simulated decision cost fell 31% vs a 0.5 cutoff and 3.8% vs the baseline model's cost-optimal policy (paired bootstrap CIs), with sensitivity analysis over margin and loss assumptions.

## Version 2 — reduced complexity

**Interpretable Credit Risk Modelling and Cost-Sensitive Lending Optimization**
- Developed a credit default model on 307K loan applications. LightGBM raised held-out Average Precision by 8.3% (0.239 → 0.258) and ROC-AUC from 0.752 to 0.767 over a logistic-regression baseline.
- Used leakage-safe out-of-fold validation and calibration analysis. Showed that class weighting distorted probabilities (Brier 0.067 → 0.188) and that stacking added no gain, so the simpler model was selected; risk drivers explained with SHAP.
- Optimized risk-adjusted approval thresholds from expected profit, cutting simulated lending decision cost by 31% relative to a default 0.5 probability cutoff.

---
*Notes (not part of the CV text):* all figures are held-out test results (61,503 applications) from
`outputs/tables/`. "Logistic-regression baseline" = unpenalized LR with the same preprocessing. Decision cost is
simulated regret under hypothetical payoffs (gain 1,000 per good loan, loss 9,000 per adverse event), not real money.
The 31% figure compares thresholds on the same model; the model-only economic gain over the baseline is 3.6–3.8%.
