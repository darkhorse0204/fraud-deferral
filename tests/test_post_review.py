"""Modules added after peer feedback: conditional recalibration, the conditional-information test, the extra
walk-forward driver, the credit-card data layer and the extra uncertainty models."""
import numpy as np
import pandas as pd
import pytest

from src.data import creditcard as CC
from src.data.dataset import Dataset
from src.evaluation.condtest import cond_info_test
from src.policies import amount_policies as AP
from src.policies import cond_policies as CP
from src.training.wf_extra import run_extra

HP = dict(calib="isotonic", W=3, lam=0.0, eps=0.5)


def _table(seed=0, n_per=1500, periods=range(1, 17), amount_effect=0.0):
    """Score p is calibrated marginally; with amount_effect != 0 the true risk also depends on the amount."""
    rng = np.random.default_rng(seed)
    n = n_per * len(periods)
    A = rng.lognormal(1.0, 1.2, n)
    rows, k = [], 0
    for t in periods:
        p = rng.beta(0.6, 5, n_per)
        z = (np.log(A[k:k + n_per]) - 1.0) / 1.2
        true = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + amount_effect * z)))
        rows.append(pd.DataFrame({"origin": 1, "seed": 0, "rid": np.arange(k, k + n_per), "period": t, "y": (rng.random(n_per) < true).astype(int),
                                  "p": p, "u": rng.random(n_per)}))
        k += n_per
    return pd.concat(rows, ignore_index=True), A


def _cost(res, pol):
    return res[res.policy == pol].cost_sum.sum()


def test_conditional_band_helps_only_when_amount_is_informative():
    c = AP.AmountCosts(0.25, 0.25)
    df, A = _table(0, amount_effect=-1.2)
    tab = AP.AmountTable(df, A, 2)
    base = AP.run_suite(tab, range(6, 17), ["pi2"], [c], HP)
    cond = CP.run_cond(tab, range(6, 17), [c], HP, "A", "param", "_cA")
    assert _cost(cond, "pi2_cA") < 0.97 * _cost(base, "pi2")          # amount carries label information -> cheaper
    df0, A0 = _table(1, amount_effect=0.0)
    tab0 = AP.AmountTable(df0, A0, 2)
    base0 = AP.run_suite(tab0, range(6, 17), ["pi2"], [c], HP)
    cond0 = CP.run_cond(tab0, range(6, 17), [c], HP, "A", "param", "_cA")
    assert abs(_cost(cond0, "pi2_cA") / _cost(base0, "pi2") - 1) < 0.03   # no information -> shrinks to the marginal band


@pytest.mark.parametrize("mode", ["param", "strat"])
def test_conditional_policies_never_read_immature_labels(mode):
    df, A = _table(2, amount_effect=-1.0)
    D, t = 2, 12
    df2 = df.copy()
    imm = df2["period"] >= t - D
    df2.loc[imm, "y"] = 1 - df2.loc[imm, "y"]
    c = AP.AmountCosts(0.25, 0.25)
    r1 = CP.run_cond(AP.AmountTable(df, A, D), [t], [c], HP, "A", mode, "_c")
    r2 = CP.run_cond(AP.AmountTable(df2, A, D), [t], [c], HP, "A", mode, "_c")
    assert (r1[["n_review", "n_block"]].to_numpy() == r2[["n_review", "n_block"]].to_numpy()).all()


def test_thin_window_falls_back_to_marginal_map():
    df, A = _table(3, n_per=40)
    tab = AP.AmountTable(df, A, 2)
    c = AP.AmountCosts(0.25, 0.25)
    base = AP.run_suite(tab, range(6, 17), ["pi1", "pi2"], [c], HP)
    cond = CP.run_cond(tab, range(6, 17), [c], HP, "A", "param", "")
    assert _cost(cond, "pi2") == pytest.approx(_cost(base, "pi2")) and _cost(cond, "pi1") == pytest.approx(_cost(base, "pi1"))


def _sim(n, gamma, rng):
    lp = rng.normal(-3.0, 1.5, n)
    p = 1 / (1 + np.exp(-lp))
    e = rng.standard_normal(n)
    return p, p * (1 - p) * np.exp(0.5 * e), (rng.random(n) < 1 / (1 + np.exp(-(lp + gamma * e)))).astype(float)


def test_cond_info_test_controls_type_one_error_and_has_power():
    rng = np.random.default_rng(0)
    null = [cond_info_test(*_sim(8000, 0.0, rng), B=50, seed=i)["p_trend"] < 0.05 for i in range(120)]
    alt = [cond_info_test(*_sim(8000, 0.6, rng), B=50, seed=i) for i in range(20)]
    assert np.mean(null) < 0.12                                   # nominal 5%; the signal is strongly tied to the score
    assert np.mean([r["p_trend"] < 0.05 for r in alt]) > 0.9 and np.mean([r["delta"] for r in alt]) > 0


def test_cond_info_test_refuses_thin_samples():
    r = cond_info_test(np.linspace(0.01, 0.9, 200), np.arange(200.0), np.r_[np.ones(5), np.zeros(195)])
    assert np.isnan(r["p_trend"]) and np.isnan(r["delta"])


def test_run_extra_trains_only_on_matured_periods():
    n_per, T = 50, 30
    period = np.repeat(np.arange(T), n_per).astype(np.int16)
    ds = Dataset("toy", np.zeros((len(period), 2), np.float32), period, np.zeros(len(period), np.int8), ["a", "b"], {"F_all": np.arange(2)})
    seen = []

    def fit(rtr, rpr, seed):
        seen.append((int(ds.period[rtr].max()), int(ds.period[rpr].min()), int(ds.period[rpr].max())))
        return {"p": np.zeros(len(rpr), np.float32)}
    D, Wc, R = 2, 3, 6
    df = run_extra(ds, D, Wc, R, (12, 29), (0,), fit, verbose=False)
    for tau, (tr_max, pr_min, pr_max) in zip((12, 18, 24), seen):
        assert tr_max == tau - D - 1 - Wc and tr_max + D < tau and pr_min == tr_max + 1 and pr_max == tau + R - 1
    assert set(df.origin) == {12, 18, 24}


def test_creditcard_periods_and_split():
    assert CC.period_of(np.array([0, 3599, 3600, 86399, 86400, 172792])).tolist() == [0, 0, 1, 23, 24, 47]
    assert CC.SPLIT["dev"][1] + 1 == CC.SPLIT["test"][0]


def test_uq_extra_models_run_and_return_valid_outputs():
    torch = pytest.importorskip("torch")
    from src.models.uq_extra import fit_predict_l2d, fit_predict_twohead
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * X[:, 0] - 2)))).astype(np.int8)
    per = np.repeat(np.arange(10), n // 10)
    hp = dict(widths=(32, 16), epochs=8, bs=256)
    for kind in ("evidential", "energy"):
        p, u = fit_predict_twohead(X[:2400], y[:2400], per[:2400], X[2400:], 0, hp, kind)
        assert p.shape == (600,) and np.isfinite(p).all() and np.isfinite(u).all() and (p >= 0).all() and (p <= 1).all()
        assert np.corrcoef(p, X[2400:, 0])[0, 1] > 0.5                 # it learned the signal
    cost = np.column_stack([y * 30.0, np.full(n, 1.0), (1 - y) * 5.0])
    act = fit_predict_l2d(X[:2400], cost[:2400], y[:2400], per[:2400], X[2400:], 0, hp)
    assert set(np.unique(act)) <= {0, 1, 2}
    realised = cost[2400:][np.arange(600), act].mean()
    assert realised < min(cost[2400:, 0].mean(), cost[2400:, 2].mean())   # cheaper than approve-all and block-all
