"""POST-REVIEW, EXPLORATORY (not pre-registered): the amount-weighted calibration gap, the quantity that Proposition 1
puts in the bound for amount-based costs, on the three amount-based streams.

For a walk-forward recalibrated score p (exactly the one the Chow band used) and amount A,
    W = E[ A * | P(y | p, A) - p | ]     is estimated within 20 equal-mass amount strata s as
    W_hat = sum_s (n_s / n) * mean(A in s) * | fraud rate in s - mean p in s |,
and split into the part where the score OVERSTATES the risk (mean p above the rate; the band then reviews or blocks
too much) and the part where it understates it. W_hat is compared with the single threshold's cost and with what
the band saved or lost against it. Strata ignore p, so W_hat is a lower estimate of W.
python -m experiments.amount_calibration  ->  results/amount_calibration.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments import study2 as S2
from experiments import study3 as S3
from experiments.post_review_uq import _events
from src.policies import amount_policies as AP
from src.utils import ROOT, log_test_touch

K = 20


def gap(ev: pd.DataFrame) -> dict:
    order = np.argsort(ev.A.to_numpy(), kind="stable")
    st = np.empty(len(ev), dtype=int)
    st[order] = (np.arange(len(ev)) * K) // len(ev)
    g = ev.assign(st=st).groupby("st").agg(n=("y", "size"), A=("A", "mean"), rate=("y", "mean"), p=("pc", "mean"))
    w = g.n / g.n.sum() * g.A * (g.p - g.rate)
    top = g.iloc[-1]
    return dict(W=float(w.abs().sum()), W_over=float(w[w > 0].sum()), W_under=float(-w[w < 0].sum()), top_stratum_mean_amount=float(top.A),
                top_stratum_rate=float(top.rate), top_stratum_mean_p=float(top.p), top_stratum_share_of_W=float(abs(w.iloc[-1]) / max(w.abs().sum(), 1e-12)))


def stream(name, df, A, D, periods, cell, hp) -> dict:
    tab = AP.AmountTable(df, A, D)
    res = AP.run_suite(tab, periods, ["pi1", "pi2"], [cell], hp)
    c = res.groupby("policy")[["cost_sum", "n"]].sum()
    c1, c2 = (float(1000 * c.loc[p, "cost_sum"] / c.loc[p, "n"]) for p in ("pi1", "pi2"))
    gs = pd.DataFrame([gap(_events(tab, s_, periods, hp)) for s_ in tab.seeds]).mean().to_dict()
    out = dict(stream=name, seeds=len(tab.seeds), cost_pi1=c1, cost_pi2=c2, band_saving_rel=(c1 - c2) / c1, **{k: 1000 * v if k.startswith("W") else v for k, v in gs.items()})
    out.update(W_over_rel_pi1=out["W_over"] / c1, W_rel_pi1=out["W"] / c1, bound_over_rel_pi1=(1 + cell.m) * out["W_over"] / c1)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    return out


def main() -> dict:
    from src.data import bitcoinheist as BH
    from src.data import creditcard as CC
    hp = S2.layer_hp()
    log_test_touch("amount_calibration", "post-review exploratory: amount-weighted calibration gap on Study 2 / Study 3 test scores")
    bh = BH.load_dataset()
    rows = [stream("bitcoinheist_dev", pd.read_parquet(ROOT / "results" / "scores" / "bitcoinheist" / "xgb__dev.parquet"), bh.extra["amount"], 2, range(36, 48), S2.PRIMARY, hp),
            stream("bitcoinheist_test", pd.read_parquet(S2.spath("xgb")), bh.extra["amount"], 2, range(52, 91), S2.PRIMARY, hp)]
    cc = CC.load_dataset()
    rows.append(stream("creditcard_test", pd.read_parquet(S3.spath(S3.primary())), cc.extra["amount"], 2, range(24, 48), S3.PRIMARY, hp))
    out = {"strata": K, "streams": rows}
    (ROOT / "results" / "amount_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
