"""Power and type-I error of the conditional-information diagnostics (simulation; no dataset is touched).

Data-generating process (score, side signal, label):
    logit p0 ~ N(mu, 1.5^2)         mu set so that the base rate is 0.2 %, 2 % or 10 % (the three studies' regimes)
    e ~ N(0, 1)                      the part of the signal that is independent of the score
    u = p0 (1 - p0) exp(0.5 e)       an "ensemble-variance-like" signal: tied to the score AND carrying e
    y ~ Bernoulli( sigmoid(logit p0 + gamma * e) )
gamma = 0 is the null of Proposition 1: u depends on the score but carries no label information beyond it.
The score handed to every diagnostic is the marginally calibrated one, p = P(y | p0) (Gauss-Hermite quadrature).
For each gamma the TRUE quantities are computed on a 500,000-event sample:
    Delta_u = E | P(y | p, u) - P(y | p) |                         (the population functional)
    V       = Bayes cost given p  -  Bayes cost given (p, u)       (primary cost cell; the decision value of u)
and the bound of Proposition 1, V <= (C_FN + C_FP) / 2 * Delta_u, is checked.
Diagnostics compared at the 5 % level: the stratified trend test and the half-split Delta_hat of
src/evaluation/condtest.py, and the pre-registered CE_u of src/evaluation/metrics.py (rejection = raw value above the
95th percentile of its global-permutation null).
python -m experiments.ce_power  ->  results/ce_power.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import brentq

from src.evaluation.condtest import cond_info_test
from src.evaluation.metrics import PRIMARY, ce_u_raw
from src.utils import ROOT

GAMMAS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
NS = [2_000, 10_000, 50_000, 200_000]
BASES = {"0.2%": 0.002, "2%": 0.02, "10%": 0.10}
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()
SD = 1.5


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def eta_p(lp: np.ndarray, gamma: float) -> np.ndarray:
    """P(y | p0) = E_e sigmoid(lp + gamma e)."""
    return (sig(lp[:, None] + gamma * GH_X[None, :]) * GH_W[None, :]).sum(1)


def mu_for(rate: float) -> float:
    return brentq(lambda m: (sig(m + SD * GH_X) * GH_W).sum() - rate, -15, 5)


def draw(n: int, mu: float, gamma: float, rng):
    lp = rng.normal(mu, SD, n)
    e = rng.standard_normal(n)
    p0 = sig(lp)
    y = (rng.random(n) < sig(lp + gamma * e)).astype(np.float64)
    return eta_p(lp, gamma), p0 * (1 - p0) * np.exp(0.5 * e), y, sig(lp + gamma * e)


def bayes(eta: np.ndarray) -> np.ndarray:
    c = PRIMARY
    return np.minimum(np.minimum(eta * c.C_FN, c.c_r + (1 - c.rho) * eta * c.C_FN), (1 - eta) * c.C_FP)


def truth(mu: float, gamma: float) -> dict:
    p, _, _, epu = draw(500_000, mu, gamma, np.random.default_rng(123))
    delta = float(np.abs(epu - p).mean())
    v = float(bayes(p).mean() - bayes(epu).mean())
    return dict(delta=delta, value_per_1000=1000 * v, value_rel=v / float(bayes(p).mean()), bound_per_1000=1000 * 0.5 * (PRIMARY.C_FN + PRIMARY.C_FP) * delta)


def one(n: int, mu: float, gamma: float, seed: int, old: bool) -> dict:
    rng = np.random.default_rng(seed)
    p, u, y, _ = draw(n, mu, gamma, rng)
    t = cond_info_test(p, u, y, K=20, B=100, seed=seed)
    r = dict(p_trend=t["p_trend"], p_delta=t["p_delta"], delta_hat=t["delta"], rej_old=np.nan, ce_old=np.nan)
    if old:
        raw = ce_u_raw(p, u, y)
        if np.isfinite(raw):
            null = np.array([ce_u_raw(p, u[rng.permutation(n)], y) for _ in range(40)])
            r.update(rej_old=float(raw > np.quantile(null, 0.95)), ce_old=float(raw - null.mean()))
    return r


def main(reps: int = 200) -> dict:
    out = {"gammas": GAMMAS, "ns": NS, "reps": reps, "cells": []}
    for base, rate in BASES.items():
        mu = mu_for(rate)
        for gamma in GAMMAS:
            tr = truth(mu, gamma)
            assert tr["value_per_1000"] <= tr["bound_per_1000"] + 1e-9 and tr["value_per_1000"] >= -1e-6
            for n in NS:
                k = reps if n < 200_000 else reps // 2
                rs = Parallel(n_jobs=4)(delayed(one)(n, mu, gamma, 10_000 * i + n % 997, n <= 10_000) for i in range(k))
                ok = [r for r in rs if np.isfinite(r["p_trend"])]
                cell = dict(base=base, rate=rate, gamma=gamma, n=n, reps=k, usable=len(ok), **{f"true_{a}": b for a, b in tr.items()},
                            power_trend=float(np.mean([r["p_trend"] < 0.05 for r in ok])) if ok else None,
                            power_delta=float(np.mean([r["p_delta"] < 0.05 for r in ok])) if ok else None,
                            mean_delta_hat=float(np.mean([r["delta_hat"] for r in ok])) if ok else None,
                            power_old=float(np.nanmean([r["rej_old"] for r in rs])) if any(np.isfinite(r["rej_old"]) for r in rs) else None,
                            mean_ce_old=float(np.nanmean([r["ce_old"] for r in rs])) if any(np.isfinite(r["ce_old"]) for r in rs) else None)
                out["cells"].append(cell)
                print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in cell.items() if a not in ("rate", "reps")}, flush=True)
    (ROOT / "results" / "ce_power.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
