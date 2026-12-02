"""Study 3 (separately pre-registered): European card transactions with real amounts (ULB / Worldline).

    python -m experiments.study3 tune <scorer>     dev-era (day 1) random search, EQUAL budget (8 trials) per family
    python -m experiments.study3 lock              freeze the plan (hashes of configs/study3 AND of every source file used)
    python -m experiments.study3 score <name>      score tables: lr rf xgb mlp | mcd evidential energy | l2d | novelty
    python -m experiments.study3 policies          decision policies on the cached scores
    python -m experiments.study3 analyze           inference -> results/analysis_study3.json
`--dev` runs the identical pipeline on day-1 periods only (dry run before the lock); without the lock, day 2 is refused.
Decision-layer settings are NOT tuned here: they are the ones frozen in Study 1 (configs/policies/policy_hp.yaml).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration.recal import Identity, fit_map
from src.data import creditcard as CC
from src.evaluation.condtest import cond_info_test
from src.policies import amount_policies as AP
from src.policies import cond_policies as CP
from src.stats import inference as I
from src.training.tune import DEFAULTS, sample_hp
from src.training.walkforward import WF, run
from src.training.wf_extra import run_extra
from src.utils import ROOT, log_test_touch

S = dict(D=2, Wc=3, R=6, dev_origins=(12, 18), dev_era=(0, 23), test_era=(24, 47), seeds=tuple(range(10)),
         scorers=("lr", "rf", "xgb", "mlp"), aux=("mcd", "evidential", "energy"), budget=8, origins=None)
CELLS = [AP.AmountCosts(cr, m) for cr in (1.0, 3.0, 10.0) for m in (0.05, 0.25, 1.0)]     # c_r in EUR
PRIMARY = AP.AmountCosts(3.0, 0.25)
CFG, SC, RES = ROOT / "configs" / "study3", ROOT / "results" / "scores" / "creditcard", ROOT / "results" / "study3"
LOCK = ROOT / "results" / "PREREG_LOCK_STUDY3.txt"
FROZEN_CODE = ["src/policies/amount_policies.py", "src/policies/policies.py", "src/policies/cond_policies.py", "src/calibration/recal.py",
               "src/data/maturity.py", "src/data/creditcard.py", "src/training/walkforward.py", "src/training/wf_extra.py", "src/models/tabular.py",
               "src/models/nn.py", "src/models/uq_extra.py", "src/evaluation/condtest.py", "src/stats/inference.py", "experiments/study3.py",
               "configs/policies/policy_hp.yaml"]
# side signals evaluated on the PRIMARY scorer's score: column -> (source table, short tag)
SIGNALS = {"u": "ens", "u_mlp": "mlp", "u_mcd": "mcd", "u_evi": "evi", "u_energy": "energy", "u_if": "if", "u_maha": "maha", "u_knn": "knn"}
TAG = "test"


def spath(name: str):
    return SC / f"{name}__{TAG}.parquet"


def use_dev() -> None:
    global TAG, RES
    TAG, RES = "dev", ROOT / "results" / "study3_dev"
    S.update(test_era=(12, 23), origins=(12, 18), seeds=(0, 1, 2))


def data():
    return CC.load_dataset(dev_only=(TAG == "dev"))


def layer_hp() -> dict:
    h = yaml.safe_load((ROOT / "configs" / "policies" / "policy_hp.yaml").read_text())["elliptic"]
    return dict(calib=h["calib"], W=int(h["W"]), lam=float(h["lam"]), eps=np.inf if h["eps"] == "inf" else float(h["eps"]))


# ------------------------------------------------------------------------------------------------ tuning
def tune(scorer: str) -> None:
    ds = CC.load_dataset(dev_only=True)
    rng = np.random.default_rng(2025)
    trials = []
    for i in range(S["budget"]):
        hp = dict(DEFAULTS[scorer]) if i == 0 else sample_hp(scorer, rng)
        t0 = time.time()
        df = run(ds, WF(scorer, "F_all", S["D"], S["Wc"], S["R"], S["dev_era"], (0,), hp, origins=S["dev_origins"]), verbose=False)
        aps = [average_precision_score(d.y, d.p) for tau in S["dev_origins"]
               for d in [df[(df.origin == tau) & (df.period >= tau) & (df.period <= tau + S["R"] - 1)]] if d.y.sum() > 0]
        trials.append(dict(trial=i, hp=hp, dev_auprc=float(np.mean(aps)), secs=round(time.time() - t0, 1)))
        print(f"[study3 tune {scorer}] trial {i} AUPRC={trials[-1]['dev_auprc']:.4f} ({trials[-1]['secs']}s)", flush=True)
    best = max(trials, key=lambda t: t["dev_auprc"])
    (CFG / "models").mkdir(parents=True, exist_ok=True)
    (CFG / "models" / f"{scorer}.yaml").write_text(yaml.safe_dump({"scorer": scorer, "dev_auprc": best["dev_auprc"],
                                                                    "hp": json.loads(json.dumps(best["hp"], default=list))}, sort_keys=True), encoding="utf-8")
    (ROOT / "results" / "tuning" / f"study3__{scorer}.json").write_text(json.dumps(trials, indent=1, default=list), encoding="utf-8")
    print("BEST", scorer, best["dev_auprc"], flush=True)


def tuned(scorer: str) -> dict:
    """mcd / evidential / energy / l2d reuse the tuned MLP architecture and optimiser (no separate search)."""
    src = scorer if scorer in S["scorers"] else "mlp"
    hp = dict(yaml.safe_load((CFG / "models" / f"{src}.yaml").read_text())["hp"])
    if "widths" in hp:
        hp["widths"] = tuple(hp["widths"])
    if scorer in ("xgb", "mlp"):
        hp["M"] = 5
    if scorer == "mcd":
        hp["drop"] = 0.2
    return hp


def primary() -> str:
    best = {s: yaml.safe_load((CFG / "models" / f"{s}.yaml").read_text())["dev_auprc"] for s in ("rf", "xgb", "mlp")}
    return max(best, key=best.get)


# ------------------------------------------------------------------------------------------------ lock
def digest() -> dict:
    out = {}
    for f in sorted(CFG.rglob("*")):
        if f.is_file():
            out[str(f.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for rel in FROZEN_CODE:
        out[rel] = hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def lock(verify: bool = False) -> None:
    now = digest()
    if verify:
        rec = json.loads(LOCK.read_text())["files"]
        bad = [k for k in set(rec) | set(now) if rec.get(k) != now.get(k)]
        sys.exit(f"STUDY 3 FROZEN FILES CHANGED: {bad}") if bad else print("study-3 lock verified:", len(rec), "files unchanged")
        return
    if LOCK.exists():
        sys.exit("already locked")
    need = [CFG / "preregistration_study3.yaml", CFG / "split.json"] + [CFG / "models" / f"{s}.yaml" for s in S["scorers"]]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        sys.exit(f"cannot lock, missing {miss}")
    LOCK.write_text(json.dumps({"locked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "raw_sha256": CC.verify_raw(), "files": now}, indent=1))
    print("STUDY 3 LOCKED", len(now), "files")


def _gate(what: str) -> None:
    if TAG == "test":
        if not LOCK.exists():
            sys.exit("REFUSED: Study 3 test era (day 2) is locked until `python -m experiments.study3 lock`.")
        log_test_touch(f"study3:{what}", "Study 3 test-era computation from frozen configs")


# ------------------------------------------------------------------------------------------------ scoring
def _l2d_costs(y, A, c: AP.AmountCosts) -> np.ndarray:
    return np.column_stack(AP.action_costs(y, A, c))


def score(name: str) -> None:
    _gate(f"scores:{name}")
    ds = data()
    SC.mkdir(parents=True, exist_ok=True)
    kw = dict(D=S["D"], Wc=S["Wc"], R=S["R"], era=S["test_era"], seeds=S["seeds"], explicit_origins=S["origins"], tag=name)
    if name in S["scorers"] or name == "mcd":
        df = run(ds, WF(name, "F_all", S["D"], S["Wc"], S["R"], S["test_era"], S["seeds"], tuned(name), origins=S["origins"]), verbose=True)
    elif name in ("evidential", "energy"):
        from src.models.uq_extra import fit_predict_twohead
        hp = tuned(name)

        def fit(rtr, rpr, seed):
            p, u = fit_predict_twohead(ds.X[rtr], ds.y[rtr], ds.period[rtr], ds.X[rpr], seed, hp, name)
            return {"p": p, "u": u}
        df = run_extra(ds, fit=fit, **kw)
    elif name == "l2d":
        from src.models.uq_extra import fit_predict_l2d
        hp, A = tuned(name), ds.extra["amount"]

        def fit(rtr, rpr, seed):
            return {"act": fit_predict_l2d(ds.X[rtr], _l2d_costs(ds.y[rtr], A[rtr], PRIMARY), ds.y[rtr], ds.period[rtr], ds.X[rpr], seed, hp)}
        df = run_extra(ds, fit=fit, **kw)
    elif name == "novelty":
        df = novelty(ds)
    else:
        raise ValueError(name)
    df.to_parquet(spath(name), index=False)
    print("saved", name, len(df), flush=True)


def novelty(ds) -> pd.DataFrame:
    """Three unsupervised signals fitted on the FEATURES of the scorer's training periods only (no labels):
    isolation forest (200 trees); Mahalanobis distance; mean distance to the 10 nearest of 50,000 pool events."""
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors
    from src.training.wf_extra import origins

    parts = []
    for tau in origins(S["test_era"], S["R"], S["origins"]):
        cut = tau - S["D"] - 1 - S["Wc"]
        pool = np.flatnonzero(ds.period <= cut)
        rid = ds.rows(cut + 1, min(tau + S["R"] - 1, S["test_era"][1]))
        mu, sd = ds.X[pool].mean(0), ds.X[pool].std(0) + 1e-9
        Zp, Zq = (ds.X[pool] - mu) / sd, (ds.X[rid] - mu) / sd
        u_if = -IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(ds.X[pool]).score_samples(ds.X[rid])
        cov = np.cov(Zp, rowvar=False) + 1e-6 * np.eye(Zp.shape[1])
        u_maha = np.sqrt(np.einsum("ij,jk,ik->i", Zq, np.linalg.inv(cov), Zq))
        sub = np.random.default_rng(0).choice(len(Zp), size=min(50_000, len(Zp)), replace=False)
        u_knn = NearestNeighbors(n_neighbors=10).fit(Zp[sub]).kneighbors(Zq)[0].mean(1)
        parts.append(pd.DataFrame({"origin": np.int16(tau), "rid": rid.astype(np.int32), "u_if": u_if, "u_maha": u_maha, "u_knn": u_knn}))
        print("novelty origin", tau, len(rid), flush=True)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------ policies
def _perm(df, col):
    out = df.copy()
    out[col] = out.groupby(["seed", "origin"])[col].transform(lambda s_: s_.sample(frac=1.0, random_state=17).to_numpy())  # shuffle-ok
    return out


def primary_with_signals() -> pd.DataFrame:
    """The primary scorer's table with every side signal attached as a column."""
    df = pd.read_parquet(spath(primary()))
    for nm, col in (("mlp", "u_mlp"), ("mcd", "u_mcd"), ("evidential", "u_evi"), ("energy", "u_energy")):
        if nm == primary():
            df[col] = df["u"]
            continue
        aux = pd.read_parquet(spath(nm), columns=["seed", "origin", "rid", "u"]).rename(columns={"u": col})
        df = df.merge(aux, on=["seed", "origin", "rid"], how="left")
    df = df.merge(pd.read_parquet(spath("novelty")), on=["origin", "rid"], how="left")
    assert df[list(SIGNALS)].notna().all().all()
    return df


def _only2(d):
    return d[d.policy.str.startswith("pi2")]


def _periods():
    return range(S["test_era"][0], S["test_era"][1] + 1)


def policies() -> None:
    _gate("policies")
    ds = data()
    A, hp, per = ds.extra["amount"], layer_hp(), _periods()
    RES.mkdir(parents=True, exist_ok=True)
    ps = primary()
    full = primary_with_signals()
    T = lambda d, col="u": AP.AmountTable(d, A, S["D"], ucol=col)  # noqa: E731
    parts = [AP.run_suite(T(full), per, ["pi1", "pi2", "pi3", "pi4", "pi4_nodelta", "pi7"], CELLS, hp),
             AP.run_suite(T(_perm(full, "u")), per, ["pi3", "pi4"], CELLS, hp, "_randu"),
             CP.run_cond(T(full), per, CELLS, hp, "A", "param", "_cA"), CP.run_cond(T(full), per, CELLS, hp, "A", "strat", "_sA")]
    for col, tag in SIGNALS.items():
        cells = CELLS if col == "u" else [PRIMARY]
        if col != "u":
            parts.append(AP.run_suite(T(full, col), per, ["pi3"], cells, hp, f"_{tag}"))
            parts.append(AP.run_suite(T(_perm(full, col), col), per, ["pi3"], cells, hp, f"_{tag}_rand"))
        parts.append(CP.run_cond(T(full, col), per, cells, hp, "u", "param", f"_c_{tag}").pipe(_only2))
        parts.append(CP.run_cond(T(_perm(full, col), col), per, cells, hp, "u", "param", f"_c_{tag}_rand").pipe(_only2))
    # learned deferral: realised cost of its own actions (primary cell)
    l2d = pd.read_parquet(spath("l2d"))
    l2d = l2d[(l2d.period >= l2d.origin)]
    l2d = l2d[l2d.groupby(["seed", "period"]).origin.transform("max") == l2d.origin]
    ca, cr, cb = AP.action_costs(l2d.y.to_numpy(), A[l2d.rid.to_numpy()], PRIMARY)
    act, y, Ai = l2d.act.to_numpy(), l2d.y.to_numpy(), A[l2d.rid.to_numpy()]
    l2d = l2d.assign(cost_sum=np.where(act == 0, ca, np.where(act == 1, cr, cb)), n_review=act == 1, n_block=act == 2, n_fn=(act == 0) & (y == 1),
                     n_fp=(act == 2) & (y == 0), n_pos=y, amt_missed=Ai * ((act == 0) & (y == 1)), amt_illicit=Ai * y, n=1)
    agg = l2d[l2d.period.isin(list(per))].groupby(["seed", "period"])[["n", "cost_sum", "n_review", "n_block", "n_fn", "n_fp", "n_pos", "amt_missed", "amt_illicit"]].sum().reset_index()
    parts.append(agg.assign(policy="l2d", cost=PRIMARY.key()))
    parts.append(budget(full, A, hp))
    pd.concat(parts, ignore_index=True).assign(scorer=ps).to_parquet(RES / f"policy__{ps}.parquet", index=False)
    print("policies", ps, flush=True)
    for sc in [s for s in S["scorers"] + S["aux"] if s != ps]:
        df = pd.read_parquet(spath(sc))
        parts = [AP.run_suite(T(df), per, ["pi1", "pi2", "pi3", "pi4"], [PRIMARY], hp), AP.run_suite(T(_perm(df, "u")), per, ["pi3"], [PRIMARY], hp, "_randu"),
                 CP.run_cond(T(df), per, [PRIMARY], hp, "A", "param", "_cA")]
        pd.concat(parts, ignore_index=True).assign(scorer=sc).to_parquet(RES / f"policy__{sc}.parquet", index=False)
        print("policies", sc, flush=True)


BUDGETS = (0.01, 0.05)


def budget(full: pd.DataFrame, A: np.ndarray, hp: dict) -> pd.DataFrame:
    """Fixed-budget deferral (the design of the uncertainty-deferral literature): the single threshold pi1 decides, and
    the k% of each period's events that rank highest on a key are sent to review instead. Keys: every side signal;
    the expected value of a review under the calibrated score, min(p A, (1 - p) m A) (the uncertainty-free control);
    and a random key. Nothing is fitted; ranking uses current-period scores only (no labels)."""
    c, rows = PRIMARY, []
    cur = full[full.period >= full.origin]
    cur = cur[cur.groupby(["seed", "period"]).origin.transform("max") == cur.origin]
    for seed in S["seeds"]:
        ev = calibrated_events(full, A, hp, seed).merge(cur[cur.seed == seed][["rid"] + list(SIGNALS)], on="rid")
        rng = np.random.default_rng(1000 + seed)
        for t, g in ev.groupby("period"):
            y, Ai, pc = g.y.to_numpy(), g.A.to_numpy(), g.pc.to_numpy()
            ca, cr, cb = AP.action_costs(y, Ai, c)
            base = np.where(pc >= c.m / (1 + c.m), AP.BLOCK, AP.APPROVE)
            keys = {tag: g[col].to_numpy() for col, tag in SIGNALS.items()}
            keys["value"] = np.minimum(pc * Ai, (1 - pc) * c.m * Ai)
            keys["rand"] = rng.random(len(g))
            for k in BUDGETS:
                nrev = int(np.ceil(k * len(g)))
                for tag, key in keys.items():
                    act = base.copy()
                    act[np.argsort(-key, kind="stable")[:nrev]] = AP.REVIEW
                    cst = np.where(act == AP.APPROVE, ca, np.where(act == AP.REVIEW, cr, cb))
                    rows.append((seed, t, f"bud{k:g}_{tag}", c.key(), len(y), float(cst.sum()), int((act == AP.REVIEW).sum()), int((act == AP.BLOCK).sum()),
                                 int(((act == AP.APPROVE) & (y == 1)).sum()), int(((act == AP.BLOCK) & (y == 0)).sum()), int(y.sum()),
                                 float(Ai[(act == AP.APPROVE) & (y == 1)].sum()), float(Ai[y == 1].sum())))
    return pd.DataFrame(rows, columns=["seed", "period", "policy", "cost", "n", "cost_sum", "n_review", "n_block", "n_fn", "n_fp", "n_pos", "amt_missed", "amt_illicit"])


# ------------------------------------------------------------------------------------------------ analysis
COLS = ["n", "cost_sum", "n_review", "n_fn", "n_pos", "amt_missed", "amt_illicit"]


def _pp(df, pol, cost):
    return df[(df.policy == pol) & (df.cost == cost)].groupby("period")[COLS].mean()


def _cmp(df, ctrl, new, cost, B=5000):
    a, b = _pp(df, ctrl, cost), _pp(df, new, cost)
    assert len(a) == len(b) and len(a) > 0, (ctrl, new, cost)
    r = I.block_bootstrap_gain(a.cost_sum.to_numpy(), b.cost_sum.to_numpy(), a.n.to_numpy(), L=2, B=B, seed=0)
    r.update(I.effect_sizes(a.cost_sum, b.cost_sum, a.n))
    r.update(cost_ctrl=1000 * a.cost_sum.sum() / a.n.sum(), cost_new=1000 * b.cost_sum.sum() / b.n.sum(),
             review_ctrl=1000 * a.n_review.sum() / a.n.sum(), review_new=1000 * b.n_review.sum() / b.n.sum(),
             missed_amt_share_new=b.amt_missed.sum() / max(b.amt_illicit.sum(), 1e-12), missed_share_new=b.n_fn.sum() / max(b.n_pos.sum(), 1))
    r["tost"] = I.tost_noninferiority(a.cost_sum, b.cost_sum, a.n)
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}


def calibrated_events(df: pd.DataFrame, A: np.ndarray, hp: dict, seed: int) -> pd.DataFrame:
    """Per-event walk-forward recalibrated score (exactly what pi2 used), with labels, for EVALUATION-ONLY diagnostics."""
    tab = AP.AmountTable(df[df.seed == seed], A, S["D"])
    g_prev, out = Identity(), []
    for t in _periods():
        g = tab.groups[(seed, tab.origin_for(t))]
        m = g["period"] == t
        win = tab.window(seed, t, hp["W"])
        gm = (fit_map(hp["calib"], win["p"], win["y"]) if len(win["p"]) else None) or g_prev
        g_prev = gm
        out.append(pd.DataFrame({"rid": g["rid"][m], "period": t, "y": g["y"][m], "pc": gm(g["p"][m]), "A": g["A"][m]}))
    return pd.concat(out, ignore_index=True)


def analyze() -> dict:
    _gate("analyze")
    ds = data()
    A, hp, ps, pk = ds.extra["amount"], layer_hp(), primary(), PRIMARY.key()
    df = pd.read_parquet(RES / f"policy__{ps}.parquet")
    out = {"primary_scorer": ps, "primary_cell": pk, "era": list(S["test_era"]), "seeds": len(S["seeds"])}
    conf = {"S3H1_pi2_vs_pi1": _cmp(df, "pi1", "pi2", pk), "S3H2_pi3_vs_pi2": _cmp(df, "pi2", "pi3", pk), "S3H3_pi4_vs_pi2": _cmp(df, "pi2", "pi4", pk),
            "S3H4_cA_vs_pi2": _cmp(df, "pi2", "pi2_cA", pk), "S3H5_l2d_vs_pi2": _cmp(df, "pi2", "l2d", pk),
            "sA_vs_pi2": _cmp(df, "pi2", "pi2_sA", pk), "cA_vs_pi1": _cmp(df, "pi1", "pi2_cA", pk), "pi1cA_vs_pi1": _cmp(df, "pi1", "pi1_cA", pk),
            "pi3_vs_randu": _cmp(df, "pi3_randu", "pi3", pk), "pi4_vs_nodelta": _cmp(df, "pi4_nodelta", "pi4", pk), "pi7_vs_pi2": _cmp(df, "pi2", "pi7", pk),
            "l2d_vs_pi1": _cmp(df, "pi1", "l2d", pk)}
    full = primary_with_signals()
    cur = full[full.period >= full.origin]
    cur = cur[cur.groupby(["seed", "period"]).origin.transform("max") == cur.origin]
    cur = cur[cur.period.between(*S["test_era"])]
    sig, evs = {}, {s_: calibrated_events(full, A, hp, s_) for s_ in S["seeds"]}
    for col, tag in SIGNALS.items():
        cap, ctl = ("pi3", "pi3_randu") if col == "u" else (f"pi3_{tag}", f"pi3_{tag}_rand")
        r = dict(cap_vs_pi2=_cmp(df, "pi2", cap, pk), cap_vs_random=_cmp(df, ctl, cap, pk), cond_vs_pi2=_cmp(df, "pi2", f"pi2_c_{tag}", pk),
                 cond_vs_random=_cmp(df, f"pi2_c_{tag}_rand", f"pi2_c_{tag}", pk))
        tests = []
        for seed in S["seeds"]:
            ev = evs[seed].merge(cur[cur.seed == seed][["rid", col]], on="rid")
            tests.append(cond_info_test(ev.pc.to_numpy(), ev[col].to_numpy(), ev.y.to_numpy(), seed=seed))
        tt = pd.DataFrame(tests)
        r["info"] = dict(delta=float(tt.delta.mean()), delta_raw=float(tt.delta_raw.mean()), z=float(tt.z.mean()), p_delta_median=float(tt.p_delta.median()),
                         p_trend_median=float(tt.p_trend.median()), share_seeds_p_trend_below_05=float((tt.p_trend < 0.05).mean()))
        c0 = cur[cur.seed == S["seeds"][0]]
        r["auroc_for_fraud"] = float(roc_auc_score(c0.y, c0[col])) if 0 < c0.y.sum() < len(c0) else None
        sig[tag] = r
    out["signals"] = sig
    bud = {}
    for k in BUDGETS:
        d = {tag: dict(vs_value=_cmp(df, f"bud{k:g}_value", f"bud{k:g}_{tag}", pk), vs_random=_cmp(df, f"bud{k:g}_rand", f"bud{k:g}_{tag}", pk),
                       vs_pi1=_cmp(df, "pi1", f"bud{k:g}_{tag}", pk)) for tag in SIGNALS.values()}
        d["value"] = dict(vs_random=_cmp(df, f"bud{k:g}_rand", f"bud{k:g}_value", pk), vs_pi1=_cmp(df, "pi1", f"bud{k:g}_value", pk), vs_pi2=_cmp(df, "pi2", f"bud{k:g}_value", pk))
        d["rand"] = dict(vs_pi1=_cmp(df, "pi1", f"bud{k:g}_rand", pk))
        bud[f"{k:g}"] = d
    out["budget"] = bud
    tests = [cond_info_test(ev.pc.to_numpy(), ev.A.to_numpy(), ev.y.to_numpy(), seed=s_) for s_ in S["seeds"] for ev in [evs[s_]]]
    tt = pd.DataFrame(tests)
    out["info_amount"] = dict(delta=float(tt.delta.mean()), delta_raw=float(tt.delta_raw.mean()), z=float(tt.z.mean()), p_delta_median=float(tt.p_delta.median()),
                              p_trend_median=float(tt.p_trend.median()), share_seeds_p_trend_below_05=float((tt.p_trend < 0.05).mean()))
    out["confirmatory"] = conf
    fam = {"S3H1_pi2_vs_pi1": conf["S3H1_pi2_vs_pi1"]["p"], "S3H3_pi4_vs_pi2": conf["S3H3_pi4_vs_pi2"]["p"], "S3H4_cA_vs_pi2": conf["S3H4_cA_vs_pi2"]["p"],
           "S3H5_l2d_vs_pi2": conf["S3H5_l2d_vs_pi2"]["p"]}
    fam.update({f"S3H6_{t}": sig[t]["cap_vs_pi2"]["p"] for t in SIGNALS.values() if t != "ens"})
    fam["S3H7_ens_vs_value_5pct"] = bud["0.05"]["ens"]["vs_value"]["p"]
    out["holm"] = {k: dict(p=fam[k], p_adj=v[0], reject=bool(v[1])) for k, v in I.holm(fam).items()}
    out["grid"] = [dict(c_r=c.c_r, m=c.m, cost_pi1=_cmp(df, "pi1", "pi2", c.key(), B=200)["cost_ctrl"], cost_pi2=_cmp(df, "pi1", "pi2", c.key(), B=200)["cost_new"],
                        **{f"{nm}_{k}": _cmp(df, a_, b_, c.key(), B=1000)[k] for nm, a_, b_ in (("pi2_vs_pi1", "pi1", "pi2"), ("pi3", "pi2", "pi3"), ("pi4", "pi2", "pi4"),
                                                                                           ("cA", "pi2", "pi2_cA"), ("sA", "pi2", "pi2_sA"), ("cu", "pi2", "pi2_c_ens"))
                           for k in ("est", "lo", "hi", "rel")}) for c in CELLS]
    out["series"] = [dict(policy=p, period=int(t), cost_per_1000=1000 * r.cost_sum / r.n, reviews_per_1000=1000 * r.n_review / r.n)
                     for p in ("pi1", "pi2", "pi3", "pi4", "pi2_cA", "l2d", "pi7") for t, r in _pp(df, p, pk).iterrows()]
    rows = []
    for s in S["scorers"] + S["aux"]:
        d = pd.read_parquet(RES / f"policy__{s}.parquet")
        raw = pd.read_parquet(spath(s))
        c_ = raw[raw.period >= raw.origin]
        c_ = c_[(c_.groupby(["seed", "period"]).origin.transform("max") == c_.origin) & c_.period.between(*S["test_era"])]
        ap = c_.groupby("seed").apply(lambda g: average_precision_score(g.y, g.p), include_groups=False)
        r1, r3, r4, rc = _cmp(d, "pi1", "pi2", pk, B=1000), _cmp(d, "pi2", "pi3", pk, B=1000), _cmp(d, "pi2", "pi4", pk, B=1000), _cmp(d, "pi2", "pi2_cA", pk, B=1000)
        rows.append(dict(scorer=s, auprc=float(ap.mean()), auprc_sd=float(ap.std()), cost_pi1=r1["cost_ctrl"], cost_pi2=r1["cost_new"], gain_pi2_vs_pi1=r1["est"],
                         gain_pi2_vs_pi1_lo=r1["lo"], gain_pi2_vs_pi1_hi=r1["hi"], gain_pi3=r3["est"], gain_pi3_lo=r3["lo"], gain_pi3_hi=r3["hi"],
                         gain_pi4=r4["est"], gain_pi4_lo=r4["lo"], gain_pi4_hi=r4["hi"], gain_cA=rc["est"], gain_cA_lo=rc["lo"], gain_cA_hi=rc["hi"]))
    out["scorers"] = rows
    c0 = cur[cur.seed == S["seeds"][0]]
    out["data"] = dict(n=int(len(c0)), n_pos=int(c0.y.sum()), amount_total=float(A[c0.rid].sum()), amount_fraud=float(A[c0.rid][c0.y.to_numpy() == 1].sum()),
                       per_period=[dict(period=int(p), n=int(len(g)), n_pos=int(g.y.sum())) for p, g in c0.groupby("period")])
    ev = evs[S["seeds"][0]].copy()
    ev["bin"] = pd.cut(ev.A, [0, 5, 25, 100, 500, np.inf], right=False)
    out["by_amount"] = [dict(amount=str(b), share=float(len(g) / len(ev)), fraud_rate=float(g.y.mean()), mean_calibrated_p=float(g.pc.mean()), n_pos=int(g.y.sum()))
                        for b, g in ev.groupby("bin", observed=True)]
    (ROOT / "results" / ("analysis_study3.json" if TAG == "test" else "analysis_study3_dev.json")).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def _show(o: dict) -> None:
    print("primary", o["primary_scorer"], o["data"]["n"], "events", o["data"]["n_pos"], "frauds")
    for k, v in o["confirmatory"].items():
        print(f"{k:20s} gain={v['est']:9.2f} [{v['lo']:9.2f},{v['hi']:9.2f}] rel={100 * v['rel']:6.2f}% p={v['p']:.4f}  cost {v['cost_ctrl']:.1f}->{v['cost_new']:.1f} rev/1k {v['review_new']:.1f} tost={v['tost']['p']:.3f}")
    for t, r in o["signals"].items():
        print(f"{t:7s} cap {r['cap_vs_pi2']['est']:7.2f} [{r['cap_vs_pi2']['lo']:7.2f},{r['cap_vs_pi2']['hi']:7.2f}]  cond {r['cond_vs_pi2']['est']:7.2f} [{r['cond_vs_pi2']['lo']:7.2f},{r['cond_vs_pi2']['hi']:7.2f}]"
              f"  delta={r['info']['delta']:.5f} z={r['info']['z']:.2f} p={r['info']['p_trend_median']:.3f} auroc={r['auroc_for_fraud']}")
    print("amount info", o["info_amount"])
    for k, d in o["budget"].items():
        for tag, r in d.items():
            v = r.get("vs_value") or r.get("vs_random") or r["vs_pi1"]
            print(f"budget {k} {tag:7s} cost {r['vs_pi1']['cost_new']:8.1f} missed-amount share {r['vs_pi1']['missed_amt_share_new']:.3f} missed share {r['vs_pi1']['missed_share_new']:.3f}"
                  f"  vs value/random {v['est']:8.2f} [{v['lo']:8.2f},{v['hi']:8.2f}]")
    print(pd.DataFrame(o["scorers"]).round(3).to_string(index=False))
    print(pd.DataFrame(o["by_amount"]).round(5).to_string(index=False))
    print(json.dumps(o["holm"], indent=1))


if __name__ == "__main__":
    if "--dev" in sys.argv:
        sys.argv.remove("--dev")
        use_dev()
    cmd = sys.argv[1]
    if cmd == "tune":
        tune(sys.argv[2])
    elif cmd == "lock":
        lock(verify="--verify" in sys.argv)
    elif cmd == "score":
        for nm in sys.argv[2:]:
            score(nm)
    elif cmd == "policies":
        policies()
    elif cmd == "analyze":
        _show(analyze())
