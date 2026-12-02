"""Conditional recalibration on a side variable z (added after the Study 2 diagnosis and peer feedback).

The frozen policies recalibrate the score marginally: p -> g(p). Here the matured window is also used to estimate
P(y | p, z) for one side variable z -- the event's amount (key "A") or an uncertainty signal (key "u") -- and the
UNCHANGED single threshold / per-event Chow band of src/policies/amount_policies.py is applied to that estimate.
Two specifications:
  param   logit P(y | p, z) = a * logit g(p) + b + c * q(z),   q(z) = window percentile rank of z minus 1/2.
          Three parameters, ridge-shrunk toward (1, 0, 0), i.e. toward the marginal map g when the window is thin.
  strat   isotonic regression within the five window quintiles of z (the Study 2 post-hoc specification); a stratum
          with fewer than 20 positives or 20 negatives keeps the marginal map.
Labels are read only through AmountTable.window (the maturity-asserting accessor).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.calibration.recal import Identity, fit_map, logit, sigmoid
from src.policies import amount_policies as AP

RIDGE, K_STRATA = 1e-2, 5


def _q(z_ref_sorted: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Percentile rank of z in the window (mid-rank for ties), minus 1/2."""
    n = max(len(z_ref_sorted), 1)
    return (np.searchsorted(z_ref_sorted, z, "left") + np.searchsorted(z_ref_sorted, z, "right")) / (2.0 * n) - 0.5


def fit_param(pg: np.ndarray, q: np.ndarray, y: np.ndarray, min_pos: int = 20, min_neg: int = 20):
    """Ridge-regularised Newton for (a, b, c). Returns None when the window is too thin or the fit is not usable."""
    y = np.asarray(y, dtype=np.float64)
    if (y == 1).sum() < min_pos or (y == 0).sum() < min_neg:
        return None
    X = np.column_stack([logit(pg), np.ones(len(pg)), q])
    th, prior = np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    w = 1.0 / len(y)
    for _ in range(50):
        s = sigmoid(X @ th)
        grad = w * (X.T @ (s - y)) + RIDGE * (th - prior)
        H = w * (X.T * (s * (1 - s))) @ X + RIDGE * np.eye(3)
        step = np.linalg.solve(H, grad)
        th = th - step
        if np.abs(step).sum() < 1e-9:
            break
    if not np.isfinite(th).all() or th[0] <= 0:
        return None
    return th


def cond_p(mode: str, zkey: str, win: dict, cur: dict, g) -> np.ndarray:
    """Estimate of P(y | p, z) for the current events; equals g(p) whenever the conditional map cannot be fitted."""
    pc = np.asarray(g(cur["p"]), dtype=np.float64).copy()
    if len(win["p"]) == 0:
        return pc
    zw, zc = np.asarray(win[zkey], dtype=np.float64), np.asarray(cur[zkey], dtype=np.float64)
    if mode == "param":
        ref = np.sort(zw)
        th = fit_param(g(win["p"]), _q(ref, zw), win["y"])
        if th is not None:
            pc = sigmoid(th[0] * logit(pc) + th[1] + th[2] * _q(ref, zc))
        return np.clip(pc, 1e-4, 1 - 1e-4)
    if mode == "strat":
        edges = np.quantile(zw, np.linspace(0, 1, K_STRATA + 1)[1:-1])
        bw, bc = np.searchsorted(edges, zw, side="right"), np.searchsorted(edges, zc, side="right")
        for k in range(K_STRATA):
            m = bw == k
            gk = fit_map("isotonic", win["p"][m], win["y"][m]) if m.any() else None
            if gk is not None:
                pc[bc == k] = gk(cur["p"][bc == k])
        return pc
    raise ValueError(mode)


def run_cond(tab: AP.AmountTable, periods, cells: list[AP.AmountCosts], hp: dict, zkey: str, mode: str, suffix: str) -> pd.DataFrame:
    """pi1 and pi2 applied to the conditional estimate. Output columns match AP.run_suite; policies are named pi1<suffix>, pi2<suffix>."""
    rows = []
    for seed in tab.seeds:
        g_prev = Identity()
        for t in periods:
            cur = tab.current(seed, t)
            if len(cur["p"]) == 0:
                continue
            win = tab.window(seed, t, hp["W"])
            g = (fit_map(hp["calib"], win["p"], win["y"]) if len(win["p"]) else None) or g_prev
            g_prev = g
            pc, y, A = cond_p(mode, zkey, win, cur, g), cur["y"], cur["A"]
            for c in cells:
                a, b, _ = AP.band(A, c)
                ca, cr, cb = AP.action_costs(y, A, c)
                for name, act in (("pi1", np.where(pc >= c.m / (1 + c.m), AP.BLOCK, AP.APPROVE)), ("pi2", AP._acts(pc, a, b))):
                    cst = np.where(act == AP.APPROVE, ca, np.where(act == AP.REVIEW, cr, cb))
                    rows.append((seed, t, name + suffix, c.key(), len(y), float(cst.sum()), int((act == AP.REVIEW).sum()), int((act == AP.BLOCK).sum()),
                                 int(((act == AP.APPROVE) & (y == 1)).sum()), int(((act == AP.BLOCK) & (y == 0)).sum()), int(y.sum()),
                                 float(A[(act == AP.APPROVE) & (y == 1)].sum()), float(A[y == 1].sum())))
    return pd.DataFrame(rows, columns=["seed", "period", "policy", "cost", "n", "cost_sum", "n_review", "n_block", "n_fn", "n_fp", "n_pos",
                                       "amt_missed", "amt_illicit"])
