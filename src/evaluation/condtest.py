"""Conditional-information test for a side variable z (an uncertainty signal, an amount, ...) given a score p.

Population quantity (binary y):   Delta_z = E | P(y=1 | p, z) - P(y=1 | p) |.
Delta_z = 0  <=>  y is conditionally independent of z given p. Proposition 1 bounds the decision value of z by
(C_FN + C_FP) / 2 * Delta_z, so Delta_z > 0 is NECESSARY (not sufficient) for z to lower the Bayes cost.

Estimation on a labelled evaluation sample (evaluation only; never used by a policy):
  1. g = isotonic regression of y on p (so the test does not confuse miscalibration of p with information in z);
  2. K equal-mass strata of p; within each stratum the centred, scaled mid-rank r of z, with its linear dependence on
     the within-stratum rank of p removed (sum of r over a stratum = 0, and r is orthogonal to the rank of p there);
  3. trend statistic  S = sum_i (y_i - g_i) r_i,  Var_0(S) = sum_i g_i (1 - g_i) r_i^2,  z = S / sqrt(Var_0)
     (a stratified score test against monotone dependence on z; residuals remove the within-stratum drift of p);
  4. effect size: half-split estimate  Delta_hat = sum_s (n_s / n) * |D_s| / 2,  D_s = mean residual of the upper-z half
     minus mean residual of the lower-z half of stratum s. Its finite-sample bias is removed, and a p-value obtained,
     from B parametric-null draws y* ~ Bernoulli(g).
Delta_hat estimates a coarsened functional (two z-halves, K p-strata) and is therefore a LOWER estimate of Delta_z:
dependence that changes sign inside a half, or is confined to a small z-region, is attenuated. Power and type-I error
are characterised by simulation in experiments/ce_power.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression


def _layout(p: np.ndarray, z: np.ndarray, K: int):
    n = len(p)
    stratum = np.empty(n, dtype=np.int32)
    stratum[np.argsort(p, kind="stable")] = (np.arange(n) * K) // n
    s = pd.Series(z)
    rank = s.groupby(stratum).rank(method="average").to_numpy()
    ns = np.bincount(stratum, minlength=K).astype(np.float64)
    r = (rank - (ns[stratum] + 1) / 2.0) / ns[stratum]
    # orthogonalise against the within-stratum rank of p: z usually co-varies with p (an ensemble's variance peaks
    # at mid-range scores), and what is left of that inside a stratum must not be read as information in z
    rp = (pd.Series(p).groupby(stratum).rank(method="average").to_numpy() - (ns[stratum] + 1) / 2.0) / ns[stratum]
    beta = np.bincount(stratum, weights=r * rp, minlength=K) / np.maximum(np.bincount(stratum, weights=rp * rp, minlength=K), 1e-12)
    r = r - beta[stratum] * rp
    return stratum, r, ns


def _delta(res: np.ndarray, cell: np.ndarray, ncell: np.ndarray, ns: np.ndarray, K: int) -> float:
    m = np.bincount(cell, weights=res, minlength=2 * K) / np.maximum(ncell, 1)
    d = m[1::2] - m[0::2]
    ok = (ncell[1::2] > 0) & (ncell[0::2] > 0)
    return float((ns[ok] * np.abs(d[ok])).sum() / (2.0 * ns.sum()))


def cond_info_test(p, z, y, K: int = 20, B: int = 200, seed: int = 0) -> dict:
    p, z, y = (np.asarray(a, dtype=np.float64) for a in (p, z, y))
    n, npos = len(p), int(y.sum())
    out = dict(n=n, n_pos=npos, K=K, delta_raw=np.nan, delta=np.nan, p_delta=np.nan, z=np.nan, p_trend=np.nan)
    if n < 40 * K or npos < 20 or n - npos < 20:
        return out
    g = np.clip(IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y).predict(p), 1e-6, 1 - 1e-6)
    stratum, r, ns = _layout(p, z, K)
    var = float((g * (1 - g) * r * r).sum())
    S = float(((y - g) * r).sum())
    if var > 0:
        out["z"] = S / np.sqrt(var)
        out["p_trend"] = float(2 * st.norm.sf(abs(out["z"])))
    cell = 2 * stratum + (r > 0)
    ncell = np.bincount(cell, minlength=2 * K).astype(np.float64)
    raw = _delta(y - g, cell, ncell, ns, K)
    rng = np.random.default_rng(seed)
    null = np.array([_delta((rng.random(n) < g) - g, cell, ncell, ns, K) for _ in range(B)])
    out.update(delta_raw=raw, delta=float(raw - null.mean()), p_delta=float((1 + (null >= raw).sum()) / (B + 1)))
    return out
