"""Emit paper/numbers3.tex: macros for Study 3 (prefix T) and the post-review analyses (prefix R).
Verdict words are derived from the confidence intervals and tests, so the text cannot disagree with the statistics.
    python -m experiments.make_numbers3
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import yaml

from src.utils import ROOT

R = ROOT / "results"
OUT = ROOT / "paper" / "numbers3.tex"
TG = {"ens": "Ens", "mlp": "Mlp", "mcd": "Mcd", "evi": "Evi", "energy": "Energy", "if": "If", "maha": "Maha", "knn": "Knn", "value": "Value", "rand": "Rand"}
SCN = {"lr": "Lr", "rf": "Rf", "xgb": "Xgb", "mlp": "Mlp", "mcd": "Mcd", "evidential": "Evi", "energy": "Energy"}
BN = {"T1": "TOne", "T2": "TTwo", "ALL": "All"}
lines: list[str] = []


def emit(name, val):
    assert name.isalpha(), name
    lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def f(x, d=1):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    s = f"{x:,.{d}f}"
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def word(r):
    return "cheaper" if r["lo"] > 0 else ("more expensive" if r["hi"] < 0 else "indistinguishable")


def pt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def cmp(name, r, d=1):
    emit(f"{name}Est", f(r["est"], d)); emit(f"{name}Lo", f(r["lo"], d)); emit(f"{name}Hi", f(r["hi"], d)); emit(f"{name}Rel", f(100 * r["rel"]))
    emit(f"{name}AbsRel", f(abs(100 * r["rel"]))); emit(f"{name}Word", word(r))
    for k, n in (("cost_ctrl", "CostCtrl"), ("cost_new", "CostNew")):
        if k in r:
            emit(f"{name}{n}", f(r[k], d))
    if "p" in r:
        emit(f"{name}P", f(r["p"], 3))
    for k, n in (("review_new", "Rev"), ("reviews_new", "Rev")):
        if k in r:
            emit(f"{name}{n}", f(r[k], 1))
    if "missed_amt_share_new" in r:
        emit(f"{name}MissAmt", f(100 * r["missed_amt_share_new"]))
    if "missed_share_new" in r:
        emit(f"{name}Miss", f(100 * r["missed_share_new"]))
    if isinstance(r.get("tost"), dict) and r["tost"].get("p") == r["tost"].get("p"):
        emit(f"{name}TostP", pt(r["tost"]["p"])); emit(f"{name}Equiv", "established" if r["tost"]["equivalent"] else "not established")


def study3():
    p = R / "analysis_study3.json"
    if not p.exists():
        return
    a = json.loads(p.read_text())
    emit("TPrimary", {"xgb": "XGB-ens", "rf": "RF", "mlp": "MLP-ens"}[a["primary_scorer"]])
    emit("TEvents", f"{a['data']['n']:,}"); emit("TFrauds", f"{a['data']['n_pos']:,}"); emit("TSeeds", str(a["seeds"]))
    emit("TAmountFraudShare", f(100 * a["data"]["amount_fraud"] / a["data"]["amount_total"], 2))
    c, h = a["confirmatory"], a["holm"]
    names = {"S3H1_pi2_vs_pi1": "THOne", "S3H2_pi3_vs_pi2": "THTwo", "S3H3_pi4_vs_pi2": "THThree", "S3H4_cA_vs_pi2": "THFour", "S3H5_l2d_vs_pi2": "THFive",
             "sA_vs_pi2": "TSA", "cA_vs_pi1": "TCAvsOne", "pi1cA_vs_pi1": "TOneCA", "pi3_vs_randu": "TThreeRU", "pi4_vs_nodelta": "TFourND", "pi7_vs_pi2": "TSeven",
             "l2d_vs_pi1": "TLvsOne"}
    for k, n in names.items():
        cmp(n, c[k])
        if k in h:
            emit(f"{n}Holm", f(h[k]["p_adj"], 3))
    emit("THSevenHolm", f(h["S3H7_ens_vs_value_5pct"]["p_adj"], 3))
    for tag, r in a["signals"].items():
        T = TG[tag]
        cmp(f"TCap{T}", r["cap_vs_pi2"], 2); cmp(f"TCapRand{T}", r["cap_vs_random"], 2); cmp(f"TCond{T}", r["cond_vs_pi2"], 2)
        emit(f"TInfo{T}Z", f(r["info"]["z"], 2)); emit(f"TInfo{T}P", f(r["info"]["p_trend_median"], 3)); emit(f"TInfo{T}Delta", f(1e4 * r["info"]["delta"], 2))
        emit(f"TAuroc{T}", f(r["auroc_for_fraud"], 2))
        if f"S3H6_{tag}" in h:
            emit(f"TCap{T}Holm", f(h[f"S3H6_{tag}"]["p_adj"], 3))
    emit("TInfoAmountZ", f(a["info_amount"]["z"], 2)); emit("TInfoAmountP", f(a["info_amount"]["p_trend_median"], 3)); emit("TInfoAmountDelta", f(1e4 * a["info_amount"]["delta"], 2))
    emit("TSignalsInformative", str(sum(r["info"]["p_trend_median"] < 0.05 for r in a["signals"].values())))
    emit("TCapsCheaper", str(sum(r["cap_vs_pi2"]["lo"] > 0 for r in a["signals"].values())))
    emit("TCondCheaper", str(sum(r["cond_vs_pi2"]["lo"] > 0 for r in a["signals"].values())))
    for k, kn in (("0.01", "One"), ("0.05", "Five")):
        for tag, r in a["budget"][k].items():
            T = TG[tag]
            cmp(f"TBud{kn}{T}", r["vs_pi1"])
            if "vs_value" in r:
                cmp(f"TBud{kn}{T}VsVal", r["vs_value"])
            if "vs_random" in r:
                cmp(f"TBud{kn}{T}VsRand", r["vs_random"])
        emit(f"TBud{kn}SignalsWorse", str(sum(r["vs_value"]["hi"] < 0 for t, r in a["budget"][k].items() if "vs_value" in r)))
        cmp(f"TBud{kn}ValueVsBand", a["budget"][k]["value"]["vs_pi2"])
    pol = pd.read_parquet(R / "study3" / f"policy__{a['primary_scorer']}.parquet")
    p1 = pol[(pol.policy == "pi1") & (pol.cost == a["primary_cell"])].groupby("period")[["n_fn", "n_pos", "amt_missed", "amt_illicit"]].mean().sum()
    emit("TPiOneMiss", f(100 * p1.n_fn / p1.n_pos)); emit("TPiOneMissAmt", f(100 * p1.amt_missed / p1.amt_illicit))
    g = pd.DataFrame(a["grid"])
    emit("TCellsBandCheaper", str(int((g.pi2_vs_pi1_est > 0).sum()))); emit("TCellsBandCheaperSig", str(int((g.pi2_vs_pi1_lo > 0).sum())))
    emit("TCellsCACheaperSig", str(int((g.cA_lo > 0).sum()))); emit("TCellsMadSig", str(int(((g.pi4_lo > 0) | (g.pi4_hi < 0)).sum())))
    emit("TCAMaxRel", f(100 * g.cA_rel.abs().max(), 1))
    for r in a["scorers"]:
        n = SCN[r["scorer"]]
        emit(f"TSc{n}Auprc", f(r["auprc"], 3)); emit(f"TSc{n}PiOne", f(r["cost_pi1"])); emit(f"TSc{n}PiTwo", f(r["cost_pi2"]))
    sc = pd.DataFrame(a["scorers"])
    emit("TScorersBandCheaper", str(int((sc.gain_pi2_vs_pi1 > 0).sum()))); emit("TScorersBandCheaperSig", str(int((sc.gain_pi2_vs_pi1_lo > 0).sum()))); emit("TScorersN", str(len(sc)))
    emit("TScorersCapNonzero", str(int(((sc.gain_pi3_lo > 0) | (sc.gain_pi3_hi < 0)).sum())))
    for s_ in ("lr", "rf", "xgb", "mlp"):
        emit(f"TDev{SCN[s_]}", f(yaml.safe_load((ROOT / "configs" / "study3" / "models" / f"{s_}.yaml").read_text())["dev_auprc"], 3))
    ba = pd.DataFrame(a["by_amount"])
    emit("TByAmtMaxRatio", f(float((ba.mean_calibrated_p / ba.fraud_rate).max()), 2)); emit("TByAmtMinRatio", f(float((ba.mean_calibrated_p / ba.fraud_rate).min()), 2))


def post_review():
    p = R / "ce_power.json"
    if p.exists():
        d = pd.DataFrame(json.loads(p.read_text())["cells"])
        null = d[d.gamma == 0]
        emit("RTypeTrendMax", f(100 * null.power_trend.max(), 1)); emit("RTypeTrendMean", f(100 * null.power_trend.mean(), 1))
        emit("RTypeDeltaMax", f(100 * null.power_delta.max(), 1)); emit("RTypeDeltaMean", f(100 * null.power_delta.mean(), 1))
        old = null.dropna(subset=["power_old"])
        emit("RTypeOldMax", f(100 * old.power_old.max(), 1)); emit("RTypeOldMean", f(100 * old.power_old.mean(), 1))
        emit("RReps", str(int(d.reps.max())))
        emit("RBoundSlackMin", f(float((d[d.gamma > 0].true_bound_per_1000 / d[d.gamma > 0].true_value_per_1000).min()), 1))
        for base, bn in (("0.2%", "Rare"), ("2%", "Mid"), ("10%", "Common")):
            for n, nn in ((2000, "TwoK"), (10000, "TenK"), (50000, "FiftyK"), (200000, "TwoHundredK")):
                s = d[(d.base == base) & (d.n == n) & (d.gamma > 0)].dropna(subset=["power_trend"]).sort_values("gamma")
                ok = s[s.power_trend >= 0.8]
                if len(ok):
                    r = ok.iloc[0]
                    emit(f"RMde{bn}{nn}Value", f(100 * r.true_value_rel, 1)); emit(f"RMde{bn}{nn}Gamma", f(r.gamma, 2)); emit(f"RMde{bn}{nn}Delta", f(1e4 * r.true_delta, 1))
                else:
                    emit(f"RMde{bn}{nn}Value", "n/a"); emit(f"RMde{bn}{nn}Gamma", "n/a"); emit(f"RMde{bn}{nn}Delta", "n/a")
        m = d[(d.base == "2%") & (d.n == 10000) & (d.gamma == 0.5)].iloc[0]
        emit("RPowTrendEx", f(100 * m.power_trend, 0)); emit("RPowDeltaEx", f(100 * m.power_delta, 0)); emit("RPowOldEx", f(100 * m.power_old, 0)); emit("RPowExValue", f(100 * m.true_value_rel, 1))
    p = R / "scorer_strength.json"
    if p.exists():
        st = json.loads(p.read_text())["streams"]
        for name, sn in (("elliptic_test", "El"), ("bitcoinheist_dev", "BhDev"), ("bitcoinheist_test", "BhTest")):
            rows = st[name]
            for r in rows:
                key = {"degrade": "Deg", "base": "Base", "sharpen": "Sharp"}[r["kind"]] + {0.0: "", 0.5: "Half", 1.0: "One", 2.0: "Two", 3.0: "Three", 4.0: "Four"}[r["level"]]
                emit(f"RS{sn}{key}Auprc", f(r["auprc"], 3)); cmp(f"RS{sn}{key}Band", r["band_vs_single"])
                if "cond_band_vs_single" in r:
                    cmp(f"RS{sn}{key}Cond", r["cond_band_vs_single"]); cmp(f"RS{sn}{key}CondVsBand", r["cond_band_vs_band"])
                    emit(f"RS{sn}{key}InfoZ", f(r["info_amount"]["z"], 1))
            emit(f"RS{sn}BandNeverWorse", "yes" if all(r["band_vs_single"]["hi"] >= 0 for r in rows) else "no")
            emit(f"RS{sn}LevelsBandWorse", str(sum(r["band_vs_single"]["hi"] < 0 for r in rows))); emit(f"RS{sn}Levels", str(len(rows)))
            emit(f"RS{sn}LevelsBandBetter", str(sum(r["band_vs_single"]["lo"] > 0 for r in rows)))
            if "cond_band_vs_single" in rows[0]:
                emit(f"RS{sn}LevelsCondWorse", str(sum(r["cond_band_vs_single"]["hi"] < 0 for r in rows)))
                emit(f"RS{sn}LevelsCondBeatsBand", str(sum(r["cond_band_vs_band"]["lo"] > 0 for r in rows)))
    p = R / "amount_calibration.json"
    if p.exists():
        for r in json.loads(p.read_text())["streams"]:
            n = {"bitcoinheist_dev": "BhDev", "bitcoinheist_test": "BhTest", "creditcard_test": "Card"}[r["stream"]]
            emit(f"RA{n}OverRel", f(100 * r["W_over_rel_pi1"], 1 if r["W_over_rel_pi1"] < 1 else 0)); emit(f"RA{n}UnderRel", f(100 * (r["W_rel_pi1"] - r["W_over_rel_pi1"]), 0))
            emit(f"RA{n}TopShare", f(100 * r["top_stratum_share_of_W"], 0)); emit(f"RA{n}TopP", f(100 * r["top_stratum_mean_p"], 2)); emit(f"RA{n}TopRate", f(100 * r["top_stratum_rate"], 2))
    p = R / "post_review_uq.json"
    if p.exists():
        u = json.loads(p.read_text())
        for name, sn in (("elliptic", "El"), ("bitcoinheist", "Bh")):
            if name not in u:
                continue
            o = u[name]
            emit(f"RU{sn}Seeds", str(o["seeds"]))
            for b, ob in o["blocks"].items():
                B = BN[b]
                cmp(f"RU{sn}{B}Ltd", ob["l2d_vs_pi2"]); cmp(f"RU{sn}{B}LtdVsOne", ob["l2d_vs_pi1"]); cmp(f"RU{sn}{B}BudValue", ob["budget_value_vs_pi1"])
                sg = ob["signals"]
                for tag, r in sg.items():
                    T = TG[tag]
                    cmp(f"RU{sn}{B}Cap{T}", r["cap_vs_pi2"], 2); cmp(f"RU{sn}{B}Cond{T}", r["cond_vs_pi2"], 2); cmp(f"RU{sn}{B}Bud{T}", r["budget_vs_value"])
                emit(f"RU{sn}{B}CapsCheaper", str(sum(r["cap_vs_pi2"]["lo"] > 0 for r in sg.values()))); emit(f"RU{sn}{B}CapsWorse", str(sum(r["cap_vs_pi2"]["hi"] < 0 for r in sg.values())))
                emit(f"RU{sn}{B}CondCheaper", str(sum(r["cond_vs_pi2"]["lo"] > 0 for r in sg.values()))); emit(f"RU{sn}{B}CondWorse", str(sum(r["cond_vs_pi2"]["hi"] < 0 for r in sg.values())))
                emit(f"RU{sn}{B}BudCheaper", str(sum(r["budget_vs_value"]["lo"] > 0 for r in sg.values()))); emit(f"RU{sn}{B}BudWorse", str(sum(r["budget_vs_value"]["hi"] < 0 for r in sg.values())))
                emit(f"RU{sn}{B}Signals", str(len(sg)))
                emit(f"RU{sn}{B}CondMaxRel", f(max(100 * r["cond_vs_pi2"]["rel"] for r in sg.values()), 1))
                emit(f"RU{sn}{B}CapMaxRel", f(max(100 * r["cap_vs_pi2"]["rel"] for r in sg.values()), 1))
            for tag, r in o["info"].items():
                emit(f"RU{sn}Info{TG[tag]}Z", f(r["z"], 1)); emit(f"RU{sn}Info{TG[tag]}Delta", f(1e4 * r["delta"], 1))
            emit(f"RU{sn}Informative", str(sum(r["p_trend_median"] < 0.05 for r in o["info"].values())))


if __name__ == "__main__":
    study3()
    post_review()
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", len(lines), "macros to", OUT)
