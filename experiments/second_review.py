"""SECOND-REVIEW, EXPLORATORY (not pre-registered): analyses requested by the second round of reviews. Every test era
used here had already been analysed, so nothing in this file is confirmatory. No frozen file is modified; the frozen
band, recalibrator, maturity accessor and bootstrap are imported unchanged.

    python -m experiments.second_review flex <elliptic|bitcoinheist|creditcard>
        Flexible conditional recalibration (R1 c4; R2 c2) and, on the card data, amount-aware fixed-budget keys (R1 c3).
        A penalised spline-logistic correction of the isotonic map, fitted on every out-of-sample matured event that the
        current origin's score table holds (Wc to Wc + R - 1 periods), for four specifications that share window,
        recalibrator and penalty:  {p}  |  {p, z}  |  {p, A}  |  {p, A, z}.   The per-event band is applied to each.
    python -m experiments.second_review info        conditional-information test given score AND amount (R2 c2, c5)
    python -m experiments.second_review jointcal    joint score x amount calibration, decision-region disagreement (R2 c6)
    python -m experiments.second_review boot        sensitivity of headline intervals to the resampling scheme (R1 c5)
Outputs: results/second_review/*.json (+ per-period parquet for flex).
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import SplineTransformer

from src.calibration.recal import Identity, fit_map, logit, sigmoid
from src.data.maturity import window_mask
from src.evaluation.metrics import PRIMARY as P1
from src.policies import amount_policies as AP
from src.policies.cond_policies import _q
from src.stats import inference as I
from src.utils import ROOT, log_test_touch

OUT = ROOT / "results" / "second_review"
SC = ROOT / "results" / "scores"
LAMBDAS = (1e-4, 1e-3, 1e-2)
NEG_CAP = 30_000          # negatives kept per window fit (all positives kept; case-control weights restore the intercept)


def _hp() -> dict:
    from experiments.study2 import layer_hp
    return layer_hp()


# ------------------------------------------------------------------------------------------------ streams
def load_stream(name: str):
    """(score table with signal columns, amount array, D, periods, cost cell, signal map, seeds)."""
    if name == "elliptic":
        d = SC / "elliptic"
        df = pd.read_parquet(d / "xgb_F_all_D2_W4_R5__test.parquet")
        for col, f in (("u_mlp", "mlp_F_all_D2_W4_R5__test"), ("u_mcd", "mcd_F_all_D2_W4_R5__test"), ("u_evi", "x_evidential__test"), ("u_energy", "x_energy__test")):
            df = df.merge(pd.read_parquet(d / f"{f}.parquet", columns=["seed", "origin", "rid", "u"]).rename(columns={"u": col}), on=["seed", "origin", "rid"], how="left")
        A = np.full(int(df.rid.max()) + 1, P1.C_FN)
        sig = {"u": "ens", "u_mlp": "mlp", "u_mcd": "mcd", "u_evi": "evi", "u_energy": "energy"}
        return df, A, 2, range(35, 50), AP.AmountCosts(P1.c_r, P1.C_FP / P1.C_FN), sig, tuple(range(10)), False
    if name == "bitcoinheist":
        from src.data import bitcoinheist as BH
        d, seeds = SC / "bitcoinheist", (0, 1)
        flt = [("seed", "in", list(seeds))]
        df = pd.read_parquet(d / "xgb__test.parquet", filters=flt)
        for col, f in (("u_mlp", "mlp__test"), ("u_evi", "x_evidential__test"), ("u_energy", "x_energy__test")):
            df = df.merge(pd.read_parquet(d / f"{f}.parquet", columns=["seed", "origin", "rid", "u"], filters=flt).rename(columns={"u": col}),
                          on=["seed", "origin", "rid"], how="left")
        df = df.merge(pd.read_parquet(d / "novelty__test.parquet"), on=["origin", "rid"], how="left")
        A = BH.load_dataset().extra["amount"]
        sig = {"u": "ens", "u_mlp": "mlp", "u_evi": "evi", "u_energy": "energy", "u_if": "if", "u_maha": "maha", "u_knn": "knn"}
        return df, A, 2, range(52, 91), AP.AmountCosts(0.25, 0.25), sig, seeds, True
    if name == "creditcard":
        from experiments import study3 as S3
        from src.data import creditcard as CC
        df = S3.primary_with_signals()
        return df, CC.load_dataset().extra["amount"], 2, range(24, 48), S3.PRIMARY, dict(S3.SIGNALS), tuple(range(10)), True
    raise ValueError(name)


class Tab:
    """Per (seed, origin) arrays of every needed column; labels are read only through window_mask (maturity-asserting)."""

    def __init__(self, df: pd.DataFrame, A: np.ndarray, D: int, cols: list[str]):
        self.D, self.g = D, {}
        for (s, o), g in df.groupby(["seed", "origin"], sort=True):
            g = g.sort_values(["period", "rid"], kind="stable")
            d = {c: g[c].to_numpy() for c in ["rid", "period", "y", "p"] + cols}
            d["A"] = A[d["rid"]]
            self.g[(int(s), int(o))] = d
        self.origins = sorted({k[1] for k in self.g})

    def grp(self, seed, t):
        return self.g[(seed, max(o for o in self.origins if o <= t))]

    def cur(self, seed, t):
        g = self.grp(seed, t)
        m = g["period"] == t
        return {k: v[m] for k, v in g.items()}

    def win(self, seed, t, W):
        g = self.grp(seed, t)
        m = window_mask(g["period"], t, self.D, W)
        return {k: v[m] for k, v in g.items()}


# ------------------------------------------------------------------------------------------------ flexible recalibrator
_B7 = SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="constant").fit(np.array([[-0.5], [0.5]]))
_B4 = SplineTransformer(n_knots=3, degree=2, knots="uniform", extrapolation="constant").fit(np.array([[-0.5], [0.5]]))


def _b7(q):
    return _B7.transform(q[:, None])


def _tens(q1, q2):
    a, b = _B4.transform(q1[:, None]), _B4.transform(q2[:, None])
    return (a[:, :, None] * b[:, None, :]).reshape(len(q1), -1)


def design(spec: str, qp, qA=None, qz=None) -> np.ndarray:
    """spec in {'p', 'pz', 'pA', 'pAz'}: intercept + s(p) [+ s(A) + s(p)xs(A)] [+ s(z) + s(p)xs(z)] [+ s(A)xs(z)]."""
    cols = [np.ones((len(qp), 1)), _b7(qp)]
    if "A" in spec:
        cols += [_b7(qA), _tens(qp, qA)]
    if "z" in spec:
        cols += [_b7(qz), _tens(qp, qz)]
    if "A" in spec and "z" in spec:
        cols.append(_tens(qA, qz))
    return np.hstack(cols)


def ridge_logit(X, y, off, w, lam, beta0=None, iters=30):
    """min  sum w * logloss(y, off + X b) / sum w  +  lam/2 * ||b[1:]||^2   (Newton; intercept unpenalised)."""
    pen = np.full(X.shape[1], lam)
    pen[0] = 1e-8
    b = np.zeros(X.shape[1]) if beta0 is None else beta0.copy()
    W = w / w.sum()
    for _ in range(iters):
        s = sigmoid(off + X @ b)
        grad = X.T @ (W * (s - y)) + pen * b
        H = (X * (W * s * (1 - s))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, grad)
        mx = np.abs(step).max()
        if mx > 5.0:                                   # damp the first steps on near-separable windows
            step *= 5.0 / mx
        b -= step
        if np.abs(step).max() < 1e-7:
            break
    return b


def _wll(y, eta, w):
    e = np.clip(eta, 1e-9, 1 - 1e-9)
    return float(-(w * (y * np.log(e) + (1 - y) * np.log(1 - e))).sum() / w.sum())


class Flex:
    """Fits one specification on a matured window; lambda chosen by 3-fold CV once per (seed, origin, spec, signal)."""

    def __init__(self, rng):
        self.rng, self.lam_cache = rng, {}

    def fit_predict(self, key, spec, win, cur, g, zcol=None):
        y = win["y"].astype(np.float64)
        npos, nneg = int(y.sum()), int(len(y) - y.sum())
        pc = np.clip(g(cur["p"]), 1e-4, 1 - 1e-4)
        if npos < 20 or nneg < 20:
            return pc
        refs = {k: np.sort(win[k]) for k in (["p", "A"] + ([zcol] if zcol else []))}
        feats = lambda d: design(spec, _q(refs["p"], d["p"]), _q(refs["A"], d["A"]) if "A" in spec else None,  # noqa: E731
                                 _q(refs[zcol], d[zcol]) if "z" in spec else None)
        neg = np.flatnonzero(y == 0)
        keep = np.concatenate([np.flatnonzero(y == 1), self.rng.choice(neg, size=min(NEG_CAP, len(neg)), replace=False)])
        w = np.where(y[keep] == 1, 1.0, len(neg) / min(NEG_CAP, len(neg)))
        Xw = feats({k: v[keep] for k, v in win.items()})
        ow = logit(np.clip(g(win["p"][keep]), 1e-4, 1 - 1e-4))
        yk = y[keep]
        lam = self.lam_cache.get(key)
        if lam is None:
            folds = self.rng.integers(0, 3, len(keep))
            score = []
            for lm in LAMBDAS:
                ll = 0.0
                for f in range(3):
                    tr, te = folds != f, folds == f
                    if yk[tr].sum() < 10 or yk[te].sum() < 3:
                        ll = np.inf
                        break
                    b = ridge_logit(Xw[tr], yk[tr], ow[tr], w[tr], lm)
                    ll += _wll(yk[te], sigmoid(ow[te] + Xw[te] @ b), w[te]) * w[te].sum()
                score.append(ll)
            lam = LAMBDAS[int(np.argmin(score))] if np.isfinite(score).any() else LAMBDAS[-1]
            self.lam_cache[key] = lam
        b = ridge_logit(Xw, yk, ow, w, lam)
        return np.clip(sigmoid(logit(pc) + feats(cur) @ b), 1e-6, 1 - 1e-6)


def _row(seed, t, pol, act, cur, c, top):
    y, A = cur["y"], cur["A"]
    ca, cr, cb = AP.action_costs(y, A, c)
    cst = np.where(act == AP.APPROVE, ca, np.where(act == AP.REVIEW, cr, cb))
    return (seed, t, pol, len(y), float(cst.sum()), int((act == AP.REVIEW).sum()), int(((act == AP.APPROVE) & (y == 1)).sum()), int(y.sum()),
            float(A[(act == AP.APPROVE) & (y == 1)].sum()), float(A[y == 1].sum()), int(top.sum()), float(cst[top].sum()))


ROWCOLS = ["seed", "period", "policy", "n", "cost_sum", "n_review", "n_fn", "n_pos", "amt_missed", "amt_illicit", "n_top", "cost_top"]


def flex(name: str) -> None:
    log_test_touch(f"second_review:flex:{name}", "second-review exploratory analysis on an already-analysed test era")
    df, A, D, per, c, sig, seeds, amt = load_stream(name)
    hp = _hp()
    tab = Tab(df, A, D, list(sig))
    del df
    c0 = [tab.cur(seeds[0], t) for t in per]
    top_thr = float(np.quantile(np.concatenate([x["A"] for x in c0]), 0.9)) if amt else np.inf
    specs = ["p"] + [f"pz:{col}" for col in sig] + (["pA"] + [f"pAz:{col}" for col in sig] if amt else [])
    rows, budget_ev = [], []
    t0 = time.time()
    for seed in seeds:
        fx, g_prev = Flex(np.random.default_rng(seed)), Identity()
        for t in per:
            cur = tab.cur(seed, t)
            if len(cur["p"]) == 0:
                continue
            w3, wb = tab.win(seed, t, hp["W"]), tab.win(seed, t, 99)
            g3 = (fit_map(hp["calib"], w3["p"], w3["y"]) if len(w3["p"]) else None) or g_prev           # the frozen pi2 recalibration
            g_prev = g3
            gb = (fit_map("isotonic", wb["p"], wb["y"]) if len(wb["p"]) else None) or g3                # isotonic on the full window
            a, b, _ = AP.band(cur["A"], c)
            top = cur["A"] >= top_thr
            pc = g3(cur["p"])
            rows.append(_row(seed, t, "pi1", np.where(pc >= c.m / (1 + c.m), AP.BLOCK, AP.APPROVE), cur, c, top))
            rows.append(_row(seed, t, "pi2", AP._acts(pc, a, b), cur, c, top))
            org = max(o for o in tab.origins if o <= t)
            est = {}
            for sp in specs:
                base, _, col = sp.partition(":")
                est[sp] = fx.fit_predict((org, sp), base, wb, cur, gb, col or None)
                tag = sig[col] if col else ""
                rows.append(_row(seed, t, f"f_{base}" + (f"_{tag}" if tag else ""), AP._acts(est[sp], a, b), cur, c, top))
            if name == "creditcard":
                budget_ev.append(dict(seed=seed, t=t, y=cur["y"], A=cur["A"], pc=pc, eta_p=est["p"], **{f"eta_{col}": est[f"pz:{col}"] for col in sig},
                                      **{col: cur[col] for col in sig}))
        print(f"[flex {name}] seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows, columns=ROWCOLS)
    if budget_ev:
        res = pd.concat([res, budget_rows(budget_ev, c, sig, top_thr)], ignore_index=True)
    res.to_parquet(OUT / f"flex__{name}.parquet", index=False)
    print("saved", name, len(res), flush=True)


def budget_rows(evs, c, sig, top_thr, k=(0.01, 0.05)) -> pd.DataFrame:
    """Fixed-budget deferral with amount-aware keys: single threshold on the frozen calibrated score decides; the top-k% of
    each period by a key are reviewed. Keys: value on the frozen score (the pre-registered control), value on the flexible
    {p} estimate, value on the flexible {p, z} estimate (signal-conditional score), u * A, and u alone (for reference)."""
    rows = []
    for e in evs:
        y, A, pc = e["y"], e["A"], e["pc"]
        base = np.where(pc >= c.m / (1 + c.m), AP.BLOCK, AP.APPROVE)
        ev = lambda q: np.minimum(q * A, (1 - q) * c.m * A)  # noqa: E731
        keys = {"value": ev(pc), "value_flexp": ev(e["eta_p"])}
        for col, tag in sig.items():
            keys[f"valuez_{tag}"] = ev(e[f"eta_{col}"])
            keys[f"uA_{tag}"] = e[col] * A
            keys[f"u_{tag}"] = e[col]
        cur = {"y": y, "A": A}
        for kk in k:
            nrev = int(np.ceil(kk * len(y)))
            for tag, key in keys.items():
                act = base.copy()
                act[np.argsort(-key, kind="stable")[:nrev]] = AP.REVIEW
                rows.append(_row(e["seed"], e["t"], f"bud{kk:g}_{tag}", act, cur, c, A >= top_thr))
    return pd.DataFrame(rows, columns=ROWCOLS)


# ------------------------------------------------------------------------------------------------ comparisons
def _pp(res, pol, top=False):
    d = res[res.policy == pol].groupby("period")[["n", "cost_sum", "n_review", "n_fn", "n_pos", "amt_missed", "amt_illicit", "n_top", "cost_top"]].mean()
    if top:
        d = d.assign(n=d.n_top, cost_sum=d.cost_top)
    return d


def cmp(res, ctrl, new, B=2000, top=False) -> dict:
    a, b = _pp(res, ctrl, top), _pp(res, new, top)
    r = I.block_bootstrap_gain(a.cost_sum.to_numpy(), b.cost_sum.to_numpy(), a.n.to_numpy(), L=2, B=B, seed=0)
    return dict(est=float(r["est"]), lo=float(r["lo"]), hi=float(r["hi"]), rel=float(r["rel"]), p=float(r["p"]),
                cost_ctrl=float(1000 * a.cost_sum.sum() / a.n.sum()), cost_new=float(1000 * b.cost_sum.sum() / b.n.sum()),
                reviews_new=float(1000 * b.n_review.sum() / b.n.sum()), missed_cases_new=float(b.n_fn.sum() / max(b.n_pos.sum(), 1)),
                missed_value_new=float(b.amt_missed.sum() / max(b.amt_illicit.sum(), 1e-12)))


def flex_summary() -> dict:
    out = {}
    for name in ("elliptic", "bitcoinheist", "creditcard"):
        f = OUT / f"flex__{name}.parquet"
        if not f.exists():
            continue
        res = pd.read_parquet(f)
        tags = sorted({p.split("_", 2)[2] for p in res.policy.unique() if p.startswith("f_pz_")})
        amt = (res.policy == "f_pA").any()
        o = {"flex_p_vs_pi2": cmp(res, "pi2", "f_p"), "pz_vs_p": {}, "pz_vs_pi2": {}}
        for tg in tags:
            o["pz_vs_p"][tg] = cmp(res, "f_p", f"f_pz_{tg}")
            o["pz_vs_pi2"][tg] = cmp(res, "pi2", f"f_pz_{tg}")
        o["holm_pz_vs_p"] = {k: v[0] for k, v in I.holm({t: o["pz_vs_p"][t]["p"] for t in tags}).items()}
        if amt:
            o["flex_pA_vs_pi2"] = cmp(res, "pi2", "f_pA")
            o["flex_pA_vs_p"] = cmp(res, "f_p", "f_pA")
            o["pAz_vs_pA"] = {tg: cmp(res, "f_pA", f"f_pAz_{tg}") for tg in tags}
            o["pAz_vs_pA_top"] = {tg: cmp(res, "f_pA", f"f_pAz_{tg}", top=True) for tg in tags}
            o["holm_pAz_vs_pA"] = {k: v[0] for k, v in I.holm({t: o["pAz_vs_pA"][t]["p"] for t in tags}).items()}
        if name == "creditcard":
            bud = {}
            for kk in ("0.01", "0.05"):
                d = {"value_flexp_vs_value": cmp(res, f"bud{kk}_value", f"bud{kk}_value_flexp")}
                for tg in tags:
                    d[tg] = dict(u_vs_value=cmp(res, f"bud{kk}_value", f"bud{kk}_u_{tg}"), uA_vs_value=cmp(res, f"bud{kk}_value", f"bud{kk}_uA_{tg}"),
                                 valuez_vs_value=cmp(res, f"bud{kk}_value", f"bud{kk}_valuez_{tg}"),
                                 valuez_vs_value_flexp=cmp(res, f"bud{kk}_value_flexp", f"bud{kk}_valuez_{tg}"))
                d["holm_uA"] = {k: v[0] for k, v in I.holm({t: d[t]["uA_vs_value"]["p"] for t in tags}).items()}
                d["holm_valuez"] = {k: v[0] for k, v in I.holm({t: d[t]["valuez_vs_value"]["p"] for t in tags}).items()}
                d["value"] = cmp(res, "pi1", f"bud{kk}_value")
                bud[kk] = d
            o["budget"] = bud
        out[name] = o
    (OUT / "flex_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ info given (p, A)
def cond_info_pA(p, A, z, y, Kp=10, KA=5, B=100, seed=0) -> dict:
    """Test of y independent of z given (p, A). g = isotonic in p within KA amount strata (estimate of P(y | p, A)); strata
    = KA amount strata x Kp score strata; r = within-stratum centred rank of z with its linear dependence on the
    within-stratum ranks of p AND of A removed. Unweighted statistic and amount-weighted statistic sum A (y - g) r, the
    latter targeting Proposition 3 (information weighted by what is at stake)."""
    p, A, z, y = (np.asarray(v, dtype=np.float64) for v in (p, A, z, y))
    n, npos, K = len(p), int(y.sum()), Kp * KA
    out = dict(n=n, n_pos=npos, z=np.nan, p_trend=np.nan, zA=np.nan, p_trendA=np.nan, delta=np.nan, p_delta=np.nan)
    if n < 40 * K or npos < 20 or n - npos < 20:
        return out
    sa = np.empty(n, dtype=np.int64)
    sa[np.argsort(A, kind="stable")] = (np.arange(n) * KA) // n
    g, sp = np.empty(n), np.empty(n, dtype=np.int64)
    for a in range(KA):
        m = np.flatnonzero(sa == a)
        g[m] = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[m], y[m]).predict(p[m])
        sp[m[np.argsort(p[m], kind="stable")]] = (np.arange(len(m)) * Kp) // len(m)
    g = np.clip(g, 1e-6, 1 - 1e-6)
    s = sa * Kp + sp
    ns = np.bincount(s, minlength=K).astype(np.float64)
    def crank(v):
        return (pd.Series(v).groupby(s).rank(method="average").to_numpy() - (ns[s] + 1) / 2.0) / ns[s]
    r, rp, rA = crank(z), crank(p), crank(A)
    for k in range(K):                                              # remove within-stratum linear dependence on ranks of p and A
        m = s == k
        Xk = np.column_stack([rp[m], rA[m]])
        if m.sum() > 3:
            r[m] = r[m] - Xk @ np.linalg.lstsq(Xk, r[m], rcond=None)[0]
    for wt, zk, pk in ((np.ones(n), "z", "p_trend"), (A, "zA", "p_trendA")):
        var = float((wt * wt * g * (1 - g) * r * r).sum())
        if var > 0:
            out[zk] = float((wt * (y - g) * r).sum() / np.sqrt(var))
            out[pk] = float(2 * st.norm.sf(abs(out[zk])))
    cell = 2 * s + (r > 0)
    nc = np.bincount(cell, minlength=2 * K).astype(np.float64)

    def dlt(res):
        mm = np.bincount(cell, weights=res, minlength=2 * K) / np.maximum(nc, 1)
        d = mm[1::2] - mm[0::2]
        ok = (nc[1::2] > 0) & (nc[0::2] > 0)
        return float((ns[ok] * np.abs(d[ok])).sum() / (2.0 * ns.sum()))
    raw = dlt(y - g)
    rng = np.random.default_rng(seed)
    null = np.array([dlt((rng.random(n) < g) - g) for _ in range(B)])
    out.update(delta=float(raw - null.mean()), p_delta=float((1 + (null >= raw).sum()) / (B + 1)))
    return out


def _events(tab: Tab, seed, per, hp):
    """Per-event frozen walk-forward recalibrated score (what pi2 used), with label, amount and signals (evaluation only)."""
    g_prev, out = Identity(), []
    for t in per:
        cur = tab.cur(seed, t)
        w3 = tab.win(seed, t, hp["W"])
        g = (fit_map(hp["calib"], w3["p"], w3["y"]) if len(w3["p"]) else None) or g_prev
        g_prev = g
        out.append(pd.DataFrame({**{k: v for k, v in cur.items() if k not in ("p",)}, "pc": g(cur["p"])}))
    return pd.concat(out, ignore_index=True)


def info() -> dict:
    from src.evaluation.condtest import cond_info_test
    log_test_touch("second_review:info", "second-review exploratory: conditional-information test given score and amount")
    hp, out = _hp(), {}
    for name in ("creditcard", "bitcoinheist"):
        df, A, D, per, c, sig, seeds, _ = load_stream(name)
        tab = Tab(df, A, D, list(sig))
        del df
        rs = {tag: [] for tag in sig.values()}
        rs_top, rs_p = {tag: [] for tag in sig.values()}, {tag: [] for tag in sig.values()}
        amt_only = []
        for seed in seeds:
            ev = _events(tab, seed, per, hp)
            thr = np.quantile(ev.A, 0.9)
            tp = ev[ev.A >= thr]
            amt_only.append(cond_info_test(ev.pc.to_numpy(), ev.A.to_numpy(), ev.y.to_numpy(), seed=seed, B=100))
            for col, tag in sig.items():
                rs[tag].append(cond_info_pA(ev.pc, ev.A, ev[col], ev.y, seed=seed))
                rs_p[tag].append(cond_info_test(ev.pc.to_numpy(), ev[col].to_numpy(), ev.y.to_numpy(), seed=seed, B=100))
                rs_top[tag].append(cond_info_pA(tp.pc, tp.A, tp[col], tp.y, Kp=5, KA=2, seed=seed))
            print(f"[info {name}] seed {seed}", flush=True)

        def summ(lst):
            t = pd.DataFrame(lst)
            o = dict(n=int(t.n.iloc[0]), n_pos=int(t.n_pos.iloc[0]))
            for k in ("z", "zA", "delta"):
                if k in t:
                    o[k] = float(t[k].mean())
            for k in ("p_trend", "p_trendA", "p_delta"):
                if k in t:
                    o[k + "_median"] = float(t[k].median())
                    o[k + "_share_below_05"] = float((t[k] < 0.05).mean())
            return o
        out[name] = dict(seeds=len(seeds), amount_given_p=summ(amt_only),
                         signals={tag: dict(given_pA=summ(rs[tag]), given_p=summ(rs_p[tag]), top_decile_given_pA=summ(rs_top[tag])) for tag in sig.values()})
        del tab
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "info.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ joint calibration
def _regions(q, a, b):
    return np.where(q < a, 0, np.where(q >= b, 2, 1))


def _cells(A, pc, KA, Kp, base=None):
    n = len(A)
    sa = np.empty(n, dtype=np.int64)
    sa[np.argsort(A, kind="stable")] = (np.arange(n) * KA) // n
    sp = np.empty(n, dtype=np.int64)
    for a in range(KA):
        m = np.flatnonzero(sa == a)
        sp[m[np.argsort(pc[m], kind="stable")]] = (np.arange(len(m)) * Kp) // len(m)
    return sa * Kp + sp


def _gap(y, pc, A, cell, K):
    nc = np.bincount(cell, minlength=K).astype(np.float64)
    rate = np.bincount(cell, weights=y, minlength=K) / np.maximum(nc, 1)
    mp = np.bincount(cell, weights=pc, minlength=K) / np.maximum(nc, 1)
    mA = np.bincount(cell, weights=A, minlength=K) / np.maximum(nc, 1)
    w = nc / nc.sum() * mA * (mp - rate)
    return float(np.abs(w).sum()), float(w[w > 0].sum()), float(-w[w < 0].sum()), rate - mp


def jointcal_stream(ev: pd.DataFrame, c: AP.AmountCosts, rng, B=100) -> dict:
    y, pc, A = ev.y.to_numpy().astype(np.float64), ev.pc.to_numpy(), ev.A.to_numpy()
    n = len(y)
    a, b, _ = AP.band(A, c)
    ca = lambda q: q * A  # noqa: E731
    lossmat = lambda q: np.stack([ca(q), np.full(n, c.c_r) + (1 - c.rho) * q * A, (1 - q) * c.m * A], 1)  # noqa: E731
    act_p = _regions(pc, a, b)
    thr = np.quantile(A, 0.9)
    lp = logit(np.clip(pc, 1e-6, 1 - 1e-6))
    near = np.zeros(n, dtype=bool)
    for th in (a, b):
        ok = (th > 0) & (th < 1)
        near |= ok & (np.abs(lp - logit(np.clip(th, 1e-6, 1 - 1e-6))) < 1.0)
    subsets = {"all": (np.ones(n, dtype=bool), 10, 10), "near_threshold": (near, 5, 5), "top_amount_decile": (A >= thr, 1, 10)}
    cells = {nm: _cells(A[m], pc[m], KA, Kp) for nm, (m, KA, Kp) in subsets.items() if m.sum() >= 40 * KA * Kp}

    def stats(yy):
        o = {}
        for nm, (m, KA, Kp) in subsets.items():
            if nm not in cells:
                continue
            cell = cells[nm]
            W, Wo, Wu, dev = _gap(yy[m], pc[m], A[m], cell, KA * Kp)
            o[nm] = dict(W=1000 * W, W_over=1000 * Wo, W_under=1000 * Wu)
            if nm == "all":
                eta = np.clip(pc + dev[cell], 0, 1)
                act_eta = _regions(eta, a, b)
                L = lossmat(eta)
                diff = act_eta != act_p
                regret = L[np.arange(n), act_p] - L.min(1)
                o[nm].update(share_diff=float(diff.mean()), share_diff_amount=float(A[diff].sum() / A.sum()), regret=float(1000 * regret.mean()))
        return o
    obs = stats(y)
    nulls = [stats((rng.random(n) < pc).astype(np.float64)) for _ in range(B)]
    out = {}
    for nm, d in obs.items():
        out[nm] = {}
        for k, v in d.items():
            nv = np.array([x[nm][k] for x in nulls])
            out[nm][k] = dict(obs=v, null_mean=float(nv.mean()), excess=float(v - nv.mean()), p=float((1 + (nv >= v).sum()) / (B + 1)))
    out["n"], out["n_near"], out["n_top"], out["n_pos"] = n, int(near.sum()), int((A >= thr).sum()), int(y.sum())
    return out


def jointcal() -> dict:
    from experiments import study2 as S2
    from experiments import study3 as S3
    from src.data import bitcoinheist as BH
    from src.data import creditcard as CC
    log_test_touch("second_review:jointcal", "second-review exploratory: joint score x amount calibration")
    hp, out = _hp(), {}
    bhA = BH.load_dataset().extra["amount"]
    streams = [("bitcoinheist_dev", lambda s: pd.read_parquet(SC / "bitcoinheist" / "xgb__dev.parquet", filters=[("seed", "==", s)]), bhA, range(36, 48), S2.PRIMARY, (0, 1)),
               ("bitcoinheist_test", lambda s: pd.read_parquet(SC / "bitcoinheist" / "xgb__test.parquet", filters=[("seed", "==", s)]), bhA, range(52, 91), S2.PRIMARY, (0, 1, 2, 3, 4)),
               ("creditcard_test", lambda s: pd.read_parquet(S3.spath(S3.primary()), filters=[("seed", "==", s)]), CC.load_dataset().extra["amount"], range(24, 48), S3.PRIMARY, tuple(range(10)))]
    for name, rd, A, per, c, seeds in streams:
        res, costs = [], []
        for s in seeds:
            tab = Tab(rd(s), A, 2, [])
            ev = _events(tab, s, per, hp)
            res.append(jointcal_stream(ev, c, np.random.default_rng(s)))
            pc, y, Ai = ev.pc.to_numpy(), ev.y.to_numpy(), ev.A.to_numpy()
            ca, cr, cb = AP.action_costs(y, Ai, c)
            costs.append(1000 * np.where(pc >= c.m / (1 + c.m), cb, ca).mean())
            print(f"[jointcal {name}] seed {s}", flush=True)
            del tab, ev
        agg = {}
        for nm in ("all", "near_threshold", "top_amount_decile"):
            if all(nm in r for r in res):
                agg[nm] = {k: {kk: float(np.mean([r[nm][k][kk] for r in res])) if kk != "p" else float(np.median([r[nm][k][kk] for r in res]))
                               for kk in ("obs", "null_mean", "excess", "p")} for k in res[0][nm]}
        agg.update(seeds=len(seeds), cost_pi1=float(np.mean(costs)), n=res[0]["n"], n_near=res[0]["n_near"], n_top=res[0]["n_top"], n_pos=res[0]["n_pos"])
        out[name] = agg
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jointcal.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ resampling sensitivity
def stationary_gain(cb, cn, n, mean_L=2.0, B=5000, seed=0):
    rng, T = np.random.default_rng(seed), len(n)
    g = np.empty(B)
    for i in range(B):
        ix, t = [], int(rng.integers(T))
        while len(ix) < T:
            ix.append(t)
            t = int(rng.integers(T)) if rng.random() < 1.0 / mean_L else (t + 1) % T
        ix = np.array(ix)
        g[i] = 1000 * (cb[ix].sum() - cn[ix].sum()) / n[ix].sum()
    lo, hi = np.quantile(g, [0.025, 0.975])
    return dict(lo=float(lo), hi=float(hi), p=float(max(2 * min((g <= 0).mean(), (g >= 0).mean()), 1.0 / B)))


def signflip(cb, cn, n_mc=200_000, seed=0):
    d = cb - cn
    T, obs = len(d), abs(d.sum())
    if T <= 20:
        S = np.array(list(itertools.product((-1.0, 1.0), repeat=T)))
    else:
        S = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_mc, T))
    stat = np.abs(S @ d)
    return dict(p=float((stat >= obs - 1e-12).mean()), min_p=float(2.0 / 2 ** T) if T <= 20 else None, T=T)


def boot() -> dict:
    log_test_touch("second_review:boot", "second-review exploratory: resampling sensitivity of reported intervals")
    el = pd.read_parquet(ROOT / "results" / "policy" / "elliptic" / "xgb_F_all_D2_W4_R5__test.parquet")
    el = el[el.variant == "base"]
    s2 = pd.read_parquet(ROOT / "results" / "study2" / "policy__xgb.parquet")
    s3 = pd.read_parquet(ROOT / "results" / "study3" / "policy__rf.parquet")
    k1, k2, k3 = P1.key(), AP.AmountCosts(0.25, 0.25).key(), AP.AmountCosts(3.0, 0.25).key()
    comps = [("Study 1 band vs single threshold, whole era", el, k1, "pi1", "pi2", (35, 49)), ("Study 1 band vs single threshold, T1", el, k1, "pi1", "pi2", (35, 42)),
             ("Study 1 band vs single threshold, T2", el, k1, "pi1", "pi2", (43, 49)), ("H1a: MAD vs band, T2", el, k1, "pi2", "pi4", (43, 49)),
             ("S2-H1: band vs single threshold", s2, k2, "pi1", "pi2", (52, 90)), ("S2-H3: MAD vs band", s2, k2, "pi2", "pi4", (52, 90)),
             ("S3-H1: band vs single threshold", s3, k3, "pi1", "pi2", (24, 47)), ("S3-H4: amount-conditional band vs band", s3, k3, "pi2", "pi2_cA", (24, 47)),
             ("S3-H5: learned deferral vs band", s3, k3, "pi2", "l2d", (24, 47)), ("S3-H7: variance ranking vs value ranking (5%)", s3, k3, "bud0.05_value", "bud0.05_ens", (24, 47))]
    rows = []
    for lab, df, key, ctrl, new, (lo, hi) in comps:
        pp = lambda p: df[(df.policy == p) & (df.cost == key) & df.period.between(lo, hi)].groupby("period")[["n", "cost_sum"]].mean()  # noqa: E731
        a, b = pp(ctrl), pp(new)
        idx = a.index.intersection(b.index)
        cb, cn, n = a.loc[idx].cost_sum.to_numpy(), b.loc[idx].cost_sum.to_numpy(), a.loc[idx].n.to_numpy()
        r = dict(comparison=lab, T=len(n), est=float(1000 * (cb.sum() - cn.sum()) / n.sum()), rel=float((cb.sum() - cn.sum()) / cb.sum()))
        for L in (1, 2, 3, 4):
            m = I.block_bootstrap_gain(cb, cn, n, L=L, B=5000, seed=0)
            r[f"mbb{L}"] = dict(lo=float(m["lo"]), hi=float(m["hi"]), p=float(m["p"]))
        r["stationary2"] = stationary_gain(cb, cn, n)
        r["signflip"] = signflip(cb, cn)
        r["wilcoxon_p"] = I.wilcoxon_periods(cb, cn, n)["p"]
        rows.append(r)
        print(lab, round(r["est"], 2), {k: (round(v["lo"], 1), round(v["hi"], 1), round(v["p"], 3)) for k, v in r.items() if isinstance(v, dict) and "lo" in v},
              "signflip p", round(r["signflip"]["p"], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "boot.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "flex":
        flex(sys.argv[2])
    elif cmd == "flexsum":
        print(json.dumps(flex_summary(), indent=1)[:20000])
    elif cmd == "info":
        info()
    elif cmd == "jointcal":
        print(json.dumps(jointcal(), indent=1))
    elif cmd == "boot":
        boot()
