"""Simulated lending economics: payoffs, decision policies, threshold optimization.

All monetary quantities are HYPOTHETICAL. Only AMT_CREDIT (actual dataset feature) enters
the loan-size-dependent scenarios; margins, loss fractions and fixed costs are assumptions.
TARGET=1 denotes payment difficulties, not necessarily a full loss of principal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str                      # 'constant' | 'proportional' | 'proportional_fixed_cost'
    gain: float = 0.0              # constant: gain per good loan (monetary units)
    loss: float = 0.0              # constant: loss per adverse event
    gain_frac: float = 0.0         # proportional: net margin as fraction of AMT_CREDIT
    loss_frac: float = 0.0         # proportional: loss as fraction of AMT_CREDIT
    fixed_cost: float = 0.0        # extra fixed collection cost per adverse event

    @staticmethod
    def from_dict(d: dict) -> "Scenario":
        return Scenario(**d)


def payoffs(s: Scenario, amt_credit) -> tuple[np.ndarray, np.ndarray]:
    """Per-applicant gain G_i (good loan approved) and loss L_i (adverse event approved)."""
    amt = np.asarray(amt_credit, dtype=np.float64)
    if s.kind == "constant":
        return np.full(amt.shape, s.gain), np.full(amt.shape, s.loss)
    if s.kind == "proportional":
        return s.gain_frac * amt, s.loss_frac * amt
    if s.kind == "proportional_fixed_cost":
        return s.gain_frac * amt, s.loss_frac * amt + s.fixed_cost
    raise ValueError(s.kind)


def theoretical_threshold(G, L) -> np.ndarray:
    """Expected profit (1-p)G - pL > 0  <=>  p < G / (G + L)."""
    G, L = np.asarray(G, dtype=np.float64), np.asarray(L, dtype=np.float64)
    return G / (G + L)


def approve(p, threshold) -> np.ndarray:
    """Approve when estimated adverse-event probability is strictly below the threshold."""
    return np.asarray(p) < np.asarray(threshold)


def evaluate_policy(y, approved, G, L) -> dict:
    """Simulated outcomes of a set of approve/reject decisions.

    net profit       = sum_approved [(1-y)G - yL]
    gross default loss = sum_approved yL
    opportunity cost = sum_rejected (1-y)G          (good applicants turned away)
    decision cost    = gross default loss + opportunity cost  (regret vs. an oracle)
    Identity: net profit = oracle profit - decision cost, oracle profit = sum (1-y)G.
    """
    y = np.asarray(y).astype(bool)
    a = np.asarray(approved).astype(bool)
    G, L = np.asarray(G, dtype=np.float64), np.asarray(L, dtype=np.float64)
    gain = float(G[a & ~y].sum())
    default_loss = float(L[a & y].sum())
    opportunity = float(G[~a & ~y].sum())
    n_app = int(a.sum())
    return {
        "net_profit": gain - default_loss,
        "gross_default_loss": default_loss,
        "opportunity_cost": opportunity,
        "decision_cost": default_loss + opportunity,
        "oracle_profit": float(G[~y].sum()),
        "profit_per_applicant": (gain - default_loss) / len(y),
        "approval_rate": n_app / len(y),
        "n_approved": n_app,
        "adverse_rate_approved": float(y[a].mean()) if n_app else np.nan,
    }


def threshold_curve(y, p, G, L, thresholds) -> pd.DataFrame:
    """evaluate_policy for many global thresholds at once via sorting + cumulative sums."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=np.float64)
    G, L = np.asarray(G, dtype=np.float64), np.asarray(L, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ps, ys, Gs, Ls = p[order], y[order], G[order], L[order]
    cum_gain = np.concatenate([[0], np.cumsum(np.where(~ys, Gs, 0.0))])
    cum_loss = np.concatenate([[0], np.cumsum(np.where(ys, Ls, 0.0))])
    cum_bad = np.concatenate([[0], np.cumsum(ys)])
    total_good_gain = cum_gain[-1]
    n_app = np.searchsorted(ps, np.asarray(thresholds), side="left")  # count of p < t
    gain, loss = cum_gain[n_app], cum_loss[n_app]
    with np.errstate(invalid="ignore", divide="ignore"):
        bad_rate = np.where(n_app > 0, cum_bad[n_app] / n_app, np.nan)
    return pd.DataFrame({
        "threshold": thresholds, "net_profit": gain - loss, "gross_default_loss": loss,
        "opportunity_cost": total_good_gain - gain, "decision_cost": loss + total_good_gain - gain,
        "profit_per_applicant": (gain - loss) / len(y), "approval_rate": n_app / len(y),
        "adverse_rate_approved": bad_rate,
    })


def optimize_threshold(y, p, G, L, grid) -> tuple[float, pd.DataFrame]:
    """Global threshold maximizing simulated net profit on the given (validation) data.
    Ties are broken by the smallest threshold (most conservative policy)."""
    curve = threshold_curve(y, p, G, L, grid)
    best = curve["threshold"].iloc[int(np.argmax(curve["net_profit"].to_numpy()))]
    return float(best), curve


def policy_table(y, p, G, L, policies: dict) -> pd.DataFrame:
    """policies: {name: threshold (scalar or per-applicant array)}. +inf approves all."""
    rows = []
    for name, thr in policies.items():
        res = evaluate_policy(y, approve(p, thr), G, L)
        t = np.asarray(thr)
        rows.append({"policy": name, "threshold": float(t) if t.ndim == 0 else np.nan, **res})
    return pd.DataFrame(rows)
