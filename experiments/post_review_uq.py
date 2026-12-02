"""POST-REVIEW, EXPLORATORY (not pre-registered): further uncertainty estimators and learned deferral on the test eras
of Studies 1 and 2, which had already been analysed. The pre-registered version of this comparison is Study 3.

    python -m experiments.post_review_uq score elliptic|bitcoinheist     evidential, energy and learned-deferral tables
    python -m experiments.post_review_uq analyze                         -> results/post_review_uq.json
Every side signal is attached to the PRIMARY scorer's cached score table and evaluated four ways against the unchanged
Chow band: as a window-estimated review cap (pi3) with its permuted control, as the conditioning variable of the
parametric conditional recalibration, as the ranking key of 5% fixed-budget deferral against the uncertainty-free
ranking by expected review value, and by the conditional-information test. Decision-layer settings are the frozen ones.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import yaml

from src.calibration.recal import Identity, fit_map
from src.evaluation.condtest import cond_info_test
from src.evaluation.metrics import PRIMARY as P1
from src.models.uq_extra import fit_predict_l2d, fit_predict_twohead
from src.policies import amount_policies as AP
from src.policies import cond_policies as CP
from src.stats import inference as I
from src.training.wf_extra import run_extra
from src.utils import ROOT, log_test_touch

SC = ROOT / "results" / "scores"
CFGS = {
    "elliptic": dict(D=2, Wc=4, R=5, era=(35, 49), seeds=tuple(range(10)), blocks={"T1": (35, 42), "T2": (43, 49), "ALL": (35, 49)},
                     cell=AP.AmountCosts(P1.c_r, P1.C_FP / P1.C_FN), primary="xgb_F_all_D2_W4_R5__test",
                     others={"u_mlp": "mlp_F_all_D2_W4_R5__test", "u_mcd": "mcd_F_all_D2_W4_R5__test"}),
    "bitcoinheist": dict(D=2, Wc=3, R=6, era=(52, 90), seeds=(0, 1), blocks={"T1": (52, 64), "T2": (65, 90), "ALL": (52, 90)},
                         cell=AP.AmountCosts(0.25, 0.25), primary="xgb__test", others={"u_mlp": "mlp__test"}),
}
TAGS = {"u": "ens", "u_mlp": "mlp", "u_mcd": "mcd", "u_evi": "evi", "u_energy": "energy", "u_if": "if", "u_maha": "maha", "u_knn": "knn"}


def load(name: str):
    if name == "elliptic":
        from src.data.dataset import load_elliptic_dataset
        ds = load_elliptic_dataset()
        hp = dict(yaml.safe_load((ROOT / "configs" / "models" / "elliptic__mlp__F_all.yaml").read_text())["hp"])
        return ds, np.full(ds.n, P1.C_FN), hp
    from src.data import bitcoinheist as BH
    ds = BH.load_dataset()
    hp = dict(yaml.safe_load((ROOT / "configs" / "study2" / "models" / "mlp.yaml").read_text())["hp"])
    return ds, ds.extra["amount"], hp


def score(name: str) -> None:
    c = CFGS[name]
    ds, A, hp = load(name)
    if "widths" in hp:
        hp["widths"] = tuple(hp["widths"])
    log_test_touch(f"post_review_uq:score:{name}", "post-review exploratory: extra uncertainty models on an already-analysed test era")
    cols = ds.sets["F_all"]
    X = ds.X[:, cols]
    kw = dict(D=c["D"], Wc=c["Wc"], R=c["R"], era=c["era"], seeds=c["seeds"])
    for kind in ("evidential", "energy"):
        def fit(rtr, rpr, seed, kind=kind):
            p, u = fit_predict_twohead(X[rtr], ds.y[rtr], ds.period[rtr], X[rpr], seed, hp, kind)
            return {"p": p, "u": u}
        run_extra(ds, fit=fit, tag=f"{name}:{kind}", **kw).to_parquet(SC / name / f"x_{kind}__test.parquet", index=False)

    def fit_l(rtr, rpr, seed):
        cost = np.column_stack(AP.action_costs(ds.y[rtr], A[rtr], c["cell"]))
        return {"act": fit_predict_l2d(X[rtr], cost, ds.y[rtr], ds.period[rtr], X[rpr], seed, hp)}
    run_extra(ds, fit=fit_l, tag=f"{name}:l2d", **kw).to_parquet(SC / name / "x_l2d__test.parquet", index=False)


def _current(df, lo, hi):
    cur = df[df.period >= df.origin]
    return cur[(cur.groupby(["seed", "period"]).origin.transform("max") == cur.origin) & cur.period.between(lo, hi)]


def _perm(df, col):
    out = df.copy()
    out[col] = out.groupby(["seed", "origin"])[col].transform(lambda s_: s_.sample(frac=1.0, random_state=17).to_numpy())  # shuffle-ok
    return out


def _events(tab, seed, periods, hp):
    g_prev, out = Identity(), []
    for t in periods:
        g = tab.groups[(seed, tab.origin_for(t))]
        m = g["period"] == t
        win = tab.window(seed, t, hp["W"])
        gm = (fit_map(hp["calib"], win["p"], win["y"]) if len(win["p"]) else None) or g_prev
        g_prev = gm
        out.append(pd.DataFrame({"rid": g["rid"][m], "period": t, "y": g["y"][m], "pc": gm(g["p"][m]), "A": g["A"][m]}))
    return pd.concat(out, ignore_index=True)


def _budget(ev: pd.DataFrame, sig: dict, c: AP.AmountCosts, seed: int, k: float = 0.05) -> list:
    rows, rng = [], np.random.default_rng(1000 + seed)
    for t, g in ev.groupby("period"):
        y, Ai, pc = g.y.to_numpy(), g.A.to_numpy(), g.pc.to_numpy()
        ca, cr, cb = AP.action_costs(y, Ai, c)
        base = np.where(pc >= c.m / (1 + c.m), AP.BLOCK, AP.APPROVE)
        keys = {tag: g[col].to_numpy() for col, tag in sig.items()}
        keys["value"], keys["rand"] = np.minimum(pc * Ai, (1 - pc) * c.m * Ai), rng.random(len(g))
        nrev = int(np.ceil(k * len(g)))
        for tag, key in keys.items():
            act = base.copy()
            act[np.argsort(-key, kind="stable")[:nrev]] = AP.REVIEW
            cst = np.where(act == AP.APPROVE, ca, np.where(act == AP.REVIEW, cr, cb))
            rows.append((seed, t, f"bud_{tag}", len(y), float(cst.sum()), int((act == AP.REVIEW).sum()), int(((act == AP.APPROVE) & (y == 1)).sum()), int(y.sum())))
    return rows


def _cmp(res, ctrl, new, lo, hi, B=2000):
    pp = lambda p: res[(res.policy == p) & res.period.between(lo, hi)].groupby("period")[["n", "cost_sum", "n_review", "n_fn", "n_pos"]].mean()  # noqa: E731
    a, b = pp(ctrl), pp(new)
    r = I.block_bootstrap_gain(a.cost_sum.to_numpy(), b.cost_sum.to_numpy(), a.n.to_numpy(), L=2, B=B, seed=0)
    return dict(est=float(r["est"]), lo=float(r["lo"]), hi=float(r["hi"]), rel=float(r["rel"]), p=float(r["p"]), cost_ctrl=float(1000 * a.cost_sum.sum() / a.n.sum()),
                cost_new=float(1000 * b.cost_sum.sum() / b.n.sum()), reviews_new=float(1000 * b.n_review.sum() / b.n.sum()),
                missed_share_new=float(b.n_fn.sum() / max(b.n_pos.sum(), 1)), tost=I.tost_noninferiority(a.cost_sum, b.cost_sum, a.n))


def analyze_one(name: str, hp: dict) -> dict:
    c = CFGS[name]
    ds, A, _ = load(name)
    lo, hi = c["era"]
    per, cell = range(lo, hi + 1), c["cell"]
    df = pd.read_parquet(SC / name / f"{c['primary']}.parquet")
    df = df[df.seed.isin(c["seeds"])]
    src = dict(c["others"], u_evi="x_evidential__test", u_energy="x_energy__test")
    for col, tab in src.items():
        aux = pd.read_parquet(SC / name / f"{tab}.parquet", columns=["seed", "origin", "rid", "u"]).rename(columns={"u": col})
        df = df.merge(aux, on=["seed", "origin", "rid"], how="left")
    if name == "bitcoinheist":
        df = df.merge(pd.read_parquet(SC / name / "novelty__test.parquet"), on=["origin", "rid"], how="left")
    sig = {col: TAGS[col] for col in df.columns if col in TAGS}
    assert df[list(sig)].notna().all().all()
    T = lambda d, col="u": AP.AmountTable(d, A, c["D"], ucol=col)  # noqa: E731
    cols = ["seed", "period", "policy", "n", "cost_sum", "n_review", "n_fn", "n_pos"]
    parts = [AP.run_suite(T(df), per, ["pi1", "pi2"], [cell], hp)[cols]]
    for col, tag in sig.items():
        parts.append(AP.run_suite(T(df, col), per, ["pi3"], [cell], hp, f"_{tag}")[cols])
        parts.append(AP.run_suite(T(_perm(df, col), col), per, ["pi3"], [cell], hp, f"_{tag}_rand")[cols])
        r = CP.run_cond(T(df, col), per, [cell], hp, "u", "param", f"_c_{tag}")
        parts.append(r[r.policy.str.startswith("pi2")][cols])
    cur = _current(df, lo, hi)
    bud, tests = [], {tag: [] for tag in sig.values()}
    for seed in c["seeds"]:
        ev = _events(T(df), seed, per, hp).merge(cur[cur.seed == seed][["rid"] + list(sig)], on="rid")
        bud += _budget(ev, sig, cell, seed)
        for col, tag in sig.items():
            tests[tag].append(cond_info_test(ev.pc.to_numpy(), ev[col].to_numpy(), ev.y.to_numpy(), seed=seed, B=100))
    parts.append(pd.DataFrame(bud, columns=["seed", "period", "policy", "n", "cost_sum", "n_review", "n_fn", "n_pos"]))
    l2d = _current(pd.read_parquet(SC / name / "x_l2d__test.parquet"), lo, hi)
    ca, cr, cb = AP.action_costs(l2d.y.to_numpy(), A[l2d.rid.to_numpy()], cell)
    act, y = l2d.act.to_numpy(), l2d.y.to_numpy()
    l2d = l2d.assign(n=1, cost_sum=np.where(act == 0, ca, np.where(act == 1, cr, cb)), n_review=act == 1, n_fn=(act == 0) & (y == 1), n_pos=y)
    parts.append(l2d.groupby(["seed", "period"])[["n", "cost_sum", "n_review", "n_fn", "n_pos"]].sum().reset_index().assign(policy="l2d"))
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(ROOT / "results" / f"post_review_uq__{name}.parquet", index=False)
    out = {"seeds": len(c["seeds"]), "blocks": {}}
    for b, (l, h) in c["blocks"].items():
        o = {"pi2_vs_pi1": _cmp(res, "pi1", "pi2", l, h), "l2d_vs_pi2": _cmp(res, "pi2", "l2d", l, h), "l2d_vs_pi1": _cmp(res, "pi1", "l2d", l, h),
             "budget_value_vs_pi1": _cmp(res, "pi1", "bud_value", l, h), "budget_value_vs_random": _cmp(res, "bud_rand", "bud_value", l, h), "signals": {}}
        for tag in sig.values():
            o["signals"][tag] = dict(cap_vs_pi2=_cmp(res, "pi2", f"pi3_{tag}", l, h), cap_vs_random=_cmp(res, f"pi3_{tag}_rand", f"pi3_{tag}", l, h),
                                     cond_vs_pi2=_cmp(res, "pi2", f"pi2_c_{tag}", l, h), budget_vs_value=_cmp(res, "bud_value", f"bud_{tag}", l, h),
                                     budget_vs_random=_cmp(res, "bud_rand", f"bud_{tag}", l, h))
        out["blocks"][b] = o
    for tag, ts in tests.items():
        tt = pd.DataFrame(ts)
        out.setdefault("info", {})[tag] = dict(delta=float(tt.delta.mean()), z=float(tt.z.mean()), p_trend_median=float(tt.p_trend.median()),
                                               share_seeds_p_below_05=float((tt.p_trend < 0.05).mean()), n=int(tt.n.iloc[0]), n_pos=int(tt.n_pos.iloc[0]))
    return out


def analyze() -> dict:
    from experiments.study2 import layer_hp
    hp = layer_hp()
    log_test_touch("post_review_uq:analyze", "post-review exploratory analysis of extra uncertainty signals")
    out = {name: analyze_one(name, hp) for name in CFGS if (SC / name / "x_l2d__test.parquet").exists()}
    (ROOT / "results" / "post_review_uq.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for name, o in out.items():
        for b, ob in o["blocks"].items():
            print(name, b, "l2d vs pi2", round(ob["l2d_vs_pi2"]["est"], 2), [round(ob["l2d_vs_pi2"][k], 2) for k in ("lo", "hi")])
            for tag, r in ob["signals"].items():
                print(f"  {tag:7s} cap {r['cap_vs_pi2']['est']:8.2f} [{r['cap_vs_pi2']['lo']:8.2f},{r['cap_vs_pi2']['hi']:8.2f}] cond {r['cond_vs_pi2']['est']:8.2f} [{r['cond_vs_pi2']['lo']:8.2f},{r['cond_vs_pi2']['hi']:8.2f}]"
                      f" budget-vs-value {r['budget_vs_value']['est']:8.2f} [{r['budget_vs_value']['lo']:8.2f},{r['budget_vs_value']['hi']:8.2f}]  z={o['info'][tag]['z']:.2f}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        analyze()
