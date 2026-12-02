"""POST-REVIEW, EXPLORATORY (not pre-registered): is the Study 2 reversal -- the per-event review band costing MORE
than a single threshold -- an artefact of a weak scorer?

The stream, the decision layer and the cost model are held fixed and only the quality of the score is changed:
  degrade   logit p  ->  logit p + sigma * eps,  eps ~ N(0, 1) fixed per event      (label-free; lowers ranking quality)
  sharpen   logit p  ->  logit p + kappa * (2y - 1)                                   (ORACLE: injects the label; raises it)
The sharpened scores use test labels by construction. They are not a method, only a counterfactual: "how good would the
score have to be on this stream for the band to pay?". Every level goes through the unchanged walk-forward
recalibration and the unchanged policies (pi1 single threshold, pi2 Chow band, pi2_cA band on the amount-conditional
estimate). Streams: Elliptic test era (scalar costs, written as a constant amount), BitcoinHeist dev dry-run periods
(where the scorer is strong) and BitcoinHeist test era (where it is weak).
python -m experiments.scorer_strength  ->  results/scorer_strength.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments import study2 as S2
from src.calibration.recal import logit, sigmoid
from src.evaluation.condtest import cond_info_test
from src.policies import amount_policies as AP
from src.policies import cond_policies as CP
from src.stats import inference as I
from src.utils import ROOT, log_test_touch

LEVELS = [("degrade", s) for s in (4.0, 3.0, 2.0, 1.0, 0.5)] + [("base", 0.0)] + [("sharpen", k) for k in (0.5, 1.0, 2.0, 3.0)]


def perturb(df: pd.DataFrame, kind: str, v: float) -> pd.DataFrame:
    if kind == "base":
        return df
    out = df.copy()
    lp = logit(out["p"].to_numpy(dtype=np.float64))
    if kind == "degrade":      # noise is a function of the event id, so every origin / seed sees the same perturbation
        eps = np.random.default_rng(7).standard_normal(int(out["rid"].max()) + 1)[out["rid"].to_numpy()]
        lp = lp + v * eps
    else:
        lp = lp + v * (2.0 * out["y"].to_numpy() - 1.0)
    out["p"] = sigmoid(lp)
    return out


def _cmp(res, ctrl, new, cost, B=1000):
    pp = lambda p: res[(res.policy == p) & (res.cost == cost)].groupby("period")[["n", "cost_sum", "n_review"]].mean()  # noqa: E731
    a, b = pp(ctrl), pp(new)
    r = I.block_bootstrap_gain(a.cost_sum.to_numpy(), b.cost_sum.to_numpy(), a.n.to_numpy(), L=2, B=B, seed=0)
    return dict(est=float(r["est"]), lo=float(r["lo"]), hi=float(r["hi"]), rel=float(r["rel"]), cost_ctrl=float(1000 * a.cost_sum.sum() / a.n.sum()),
                cost_new=float(1000 * b.cost_sum.sum() / b.n.sum()), reviews_new=float(1000 * b.n_review.sum() / b.n.sum()))


def sweep(name: str, df: pd.DataFrame, A: np.ndarray, D: int, periods, cell: AP.AmountCosts, hp: dict, amount_varies: bool) -> list[dict]:
    rows = []
    for kind, v in LEVELS:
        d = perturb(df, kind, v)
        tab = AP.AmountTable(d, A, D)
        res = [AP.run_suite(tab, periods, ["pi1", "pi2"], [cell], hp)]
        if amount_varies:
            res.append(CP.run_cond(tab, periods, [cell], hp, "A", "param", "_cA"))
        res = pd.concat(res, ignore_index=True)
        cur = d[(d.period >= d.origin)]
        cur = cur[(cur.groupby(["seed", "period"]).origin.transform("max") == cur.origin) & cur.period.isin(list(periods))]
        ap = float(cur.groupby("seed").apply(lambda g: average_precision_score(g.y, g.p), include_groups=False).mean())
        r = dict(stream=name, kind=kind, level=v, auprc=ap, band_vs_single=_cmp(res, "pi1", "pi2", cell.key()))
        if amount_varies:
            r["cond_band_vs_single"] = _cmp(res, "pi1", "pi2_cA", cell.key())
            r["cond_band_vs_band"] = _cmp(res, "pi2", "pi2_cA", cell.key())
            c0 = cur[cur.seed == cur.seed.min()]
            t = cond_info_test(c0.p.to_numpy(), A[c0.rid.to_numpy()], c0.y.to_numpy(), B=100)
            r["info_amount"] = dict(delta=t["delta"], z=t["z"], p_trend=t["p_trend"])
        rows.append(r)
        b = r["band_vs_single"]
        print(f"{name:18s} {kind:8s} {v:3.1f} AUPRC={ap:.3f} band-vs-single {b['est']:9.2f} [{b['lo']:9.2f},{b['hi']:9.2f}] ({100 * b['rel']:6.1f}%)"
              + (f"  cond {r['cond_band_vs_single']['est']:9.2f} ({100 * r['cond_band_vs_single']['rel']:6.1f}%)" if amount_varies else ""), flush=True)
    return rows


def main() -> dict:
    from src.data import bitcoinheist as BH
    from src.evaluation.metrics import PRIMARY as P1

    hp = S2.layer_hp()
    log_test_touch("scorer_strength", "post-review exploratory: score-quality sweep on cached Study 1 / Study 2 test scores")
    out = {"levels": [list(lv) for lv in LEVELS], "streams": {}}
    # Elliptic, scalar costs as a constant amount: approve illicit = A = C_FN, block legitimate = m A = C_FP
    el = pd.read_parquet(ROOT / "results" / "scores" / "elliptic" / "xgb_F_all_D2_W4_R5__test.parquet")
    A1 = np.full(int(el.rid.max()) + 1, P1.C_FN)
    out["streams"]["elliptic_test"] = sweep("elliptic_test", el, A1, 2, range(35, 50), AP.AmountCosts(P1.c_r, P1.C_FP / P1.C_FN), hp, False)
    ds = BH.load_dataset()
    A2 = ds.extra["amount"]
    dev = pd.read_parquet(ROOT / "results" / "scores" / "bitcoinheist" / "xgb__dev.parquet")
    out["streams"]["bitcoinheist_dev"] = sweep("bitcoinheist_dev", dev, A2, S2.S["D"], range(36, 48), S2.PRIMARY, hp, True)
    te = pd.read_parquet(S2.spath("xgb"))
    te = te[te.seed.isin([0, 1])]
    out["streams"]["bitcoinheist_test"] = sweep("bitcoinheist_test", te, A2, S2.S["D"], range(52, 91), S2.PRIMARY, hp, True)
    (ROOT / "results" / "scorer_strength.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
