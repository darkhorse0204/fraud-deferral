"""Figures for Study 3 and the post-review analyses.
Palette: validated slots 1-3 (blue, orange, aqua) + neutrals; every series also differs by marker / line style.
python -m experiments.make_figures3
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.make_figures import AQUA, BLUE, INK, MUTED, ORANGE, save
from src.utils import ROOT

R = ROOT / "results"
NL = "\n"
SIG = [("ens", "ensemble variance"), ("mlp", "deep-ensemble variance"), ("mcd", "MC-dropout variance"), ("evi", "evidential vacuity"), ("energy", "free energy"),
       ("if", "isolation forest"), ("maha", "Mahalanobis"), ("knn", "kNN distance")]


def J(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def _pct(r):
    return tuple(100 * r[k] / r["cost_ctrl"] for k in ("est", "lo", "hi"))


def _bar(ax, y, e, lo, hi, color, fmt="s"):
    ax.errorbar(e, y, xerr=[[e - lo], [hi - e]], fmt=fmt, color=color, ms=3.2, capsize=2, lw=1)


# ------------------------------------------------------------------------------------------------ Study 3
def fig_s3_costs():
    a = J("analysis_study3.json")
    s = pd.DataFrame(a["series"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for p, (c, ls, mk, lab) in {"pi1": (MUTED, ":", "x", r"$\pi_1$ single threshold"), "pi2": (INK, "-", "o", r"$\pi_2$ Chow band"),
                                "l2d": (ORANGE, "--", "^", "learned deferral"), "pi7": (AQUA, "-.", "D", "oracle (bound)")}.items():
        d = s[s.policy == p]
        ax.plot(d.period - 24, d.cost_per_1000.clip(lower=1), color=c, ls=ls, marker=mk, ms=2.6, lw=1.1, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("hour of day 2", fontsize=7); ax.set_ylabel("cost per 1,000 transactions (EUR)", fontsize=7)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax = axes[1]
    c = a["confirmatory"]
    inv = lambda r: dict(est=-r["est"], lo=-r["hi"], hi=-r["lo"], cost_ctrl=r["cost_new"])  # noqa: E731  (pi1 expressed against pi2)
    rows = [(r"$\pi_1$ single threshold", inv(c["S3H1_pi2_vs_pi1"]), MUTED, "s")]
    rows += [(f"cap: {lab}", a["signals"][t]["cap_vs_pi2"], BLUE, "s") for t, lab in SIG]
    rows += [(r"$\pi_4$ MAD", c["S3H3_pi4_vs_pi2"], ORANGE, "s"), ("band on amount-conditional score", c["S3H4_cA_vs_pi2"], AQUA, "o"),
             ("band on variance-conditional score", a["signals"]["ens"]["cond_vs_pi2"], AQUA, "o"), ("learned deferral", c["S3H5_l2d_vs_pi2"], ORANGE, "^")]
    for i, (lab, r, col, fm) in enumerate(rows):
        _bar(ax, i, *_pct(r), col, fm)
    ax.axvline(0, color=INK, lw=0.7); ax.set_xscale("symlog", linthresh=2); ax.set_xticks([-100, -10, -2, 0, 2], ["−100", "−10", "−2", "0", "2"]); ax.minorticks_off()
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.2); ax.invert_yaxis(); ax.set_xlabel(r"gain over $\pi_2$ (% of its cost; negative = dearer)", fontsize=6.5)
    save(fig, "fig_s3_costs")


def fig_s3_budget():
    a = J("analysis_study3.json")
    b = a["budget"]["0.05"]
    keys = [("value", "expected review value (no uncertainty)")] + SIG + [("rand", "random")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, constrained_layout=True)
    cols = [INK] + [BLUE] * 5 + [ORANGE] * 3 + [MUTED]
    for ax, (k, lab) in zip(axes, (("cost_new", "cost per 1,000 transactions (EUR)"), ("missed_share_new", "fraud missed (% of cases)"), ("missed_amt_share_new", "fraud missed (% of amount)"))):
        v = [b[t]["vs_pi1"][k] * (1 if k == "cost_new" else 100) for t, _ in keys]
        ax.barh(range(len(keys)), v, color=cols, height=0.62)
        base = a["confirmatory"]["S3H1_pi2_vs_pi1"]
        ref = {"cost_new": base["cost_ctrl"], "missed_share_new": None, "missed_amt_share_new": None}[k]
        if ref is not None:
            ax.axvline(ref, color=MUTED, lw=0.8, ls=":"); ax.axvline(base["cost_new"], color=INK, lw=0.8, ls="--")
            ax.text(base["cost_new"], len(keys) - 0.35, r" $\pi_2$", fontsize=6, va="center"); ax.text(ref, len(keys) - 0.35, r" $\pi_1$", fontsize=6, va="center", color=MUTED)
            ax.set_ylim(len(keys) + 0.1, -0.6)
        ax.set_xlabel(lab, fontsize=7)
    axes[0].set_yticks(range(len(keys)), [l for _, l in keys], fontsize=6.3)
    save(fig, "fig_s3_budget")


# ------------------------------------------------------------------------------------------------ cross-study signals
def fig_signals_all():
    u, s3 = J("post_review_uq.json"), J("analysis_study3.json")
    panels = []
    if u and "elliptic" in u:
        panels.append(("Elliptic (Study 1, exploratory)", u["elliptic"]["blocks"]["ALL"]["signals"]))
    if u and "bitcoinheist" in u:
        panels.append(("BitcoinHeist (Study 2, exploratory)", u["bitcoinheist"]["blocks"]["ALL"]["signals"]))
    panels.append(("Card transactions (Study 3, pre-registered)", s3["signals"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
    for ax, (title, sg) in zip(np.atleast_1d(axes), panels):
        for i, (t, _) in enumerate(SIG):
            if t not in sg:
                continue
            _bar(ax, i - 0.16, *_pct(sg[t]["cap_vs_pi2"]), BLUE, "s")
            _bar(ax, i + 0.16, *_pct(sg[t]["cond_vs_pi2"]), ORANGE, "o")
        ax.axvline(0, color=INK, lw=0.7); ax.set_title(title, fontsize=7); ax.set_xlabel(r"gain over $\pi_2$ (% of its cost)", fontsize=6.5)
        ax.set_xscale("symlog", linthresh=2); ax.set_xticks([-10, -2, 0, 2, 10], ["−10", "−2", "0", "2", "10"]); ax.minorticks_off()
    a0 = np.atleast_1d(axes)[0]
    a0.set_yticks(range(len(SIG)), [l for _, l in SIG], fontsize=6.5); a0.invert_yaxis()
    a0.plot([], [], "s", color=BLUE, ms=3.2, label="review cap on the signal"); a0.plot([], [], "o", color=ORANGE, ms=3.2, label="band on the signal-conditional score")
    fig.legend(fontsize=6.3, ncol=2, loc="outside upper center")
    save(fig, "fig_signals_all")


# ------------------------------------------------------------------------------------------------ power
def fig_power():
    d = J("ce_power.json")
    if d is None:
        return
    d = pd.DataFrame(d["cells"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True, constrained_layout=True)
    sty = {2000: (MUTED, ":", "x"), 10000: (BLUE, "-", "s"), 50000: (ORANGE, "-", "^"), 200000: (INK, "-", "o")}
    for ax, base in zip(axes, ("0.2%", "2%", "10%")):
        for n, (c, ls, mk) in sty.items():
            s = d[(d.base == base) & (d.n == n)].dropna(subset=["power_trend"]).sort_values("gamma")
            if len(s):
                ax.plot(100 * s.true_value_rel, 100 * s.power_trend, color=c, ls=ls, marker=mk, ms=2.8, lw=1.1, label=f"n = {n:,}")
        s = d[(d.base == base) & (d.n == 10000)].dropna(subset=["power_old"]).sort_values("gamma")
        if len(s):
            ax.plot(100 * s.true_value_rel, 100 * s.power_old, color=BLUE, ls="--", marker="D", ms=2.4, lw=0.9, mfc="white", label=r"CE$_u$ (pre-registered), n = 10,000")
        ax.axhline(5, color=INK, lw=0.6, ls="--"); ax.axhline(80, color=MUTED, lw=0.6, ls=":")
        ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 3, 10, 30], ["0", "1", "3", "10", "30"]); ax.minorticks_off()
        ax.set_title(f"base rate {base}", fontsize=8); ax.set_xlabel("true decision value of the signal" + NL + "(% of the Bayes cost without it)", fontsize=6.5)
    axes[0].set_ylabel("rejection rate at the 5% level (%)", fontsize=7)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.3, ncol=5, loc="outside upper center")
    save(fig, "fig_power")


# ------------------------------------------------------------------------------------------------ scorer strength
def fig_strength():
    d = J("scorer_strength.json")
    if d is None:
        return
    names = [("elliptic_test", "Elliptic test era" + NL + "(uniform costs)"), ("bitcoinheist_dev", "BitcoinHeist dev periods" + NL + "(amount-based costs)"),
             ("bitcoinheist_test", "BitcoinHeist test era" + NL + "(amount-based costs)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=True)
    for ax, (k, title) in zip(axes, names):
        rows = sorted(d["streams"][k], key=lambda r: r["auprc"])
        x = [r["auprc"] for r in rows]
        for key, col, mk, lab in (("band_vs_single", INK, "o", "Chow band"),):
            if key not in rows[0]:
                continue
            e, lo, hi = (np.array([100 * r[key][q] / r[key]["cost_ctrl"] for r in rows]) for q in ("est", "lo", "hi"))
            ax.errorbar(x, e, yerr=[e - lo, hi - e], color=col, marker=mk, ms=3, lw=1.1, capsize=1.5, label=lab)
        b = [r for r in rows if r["kind"] == "base"][0]
        ax.axvline(b["auprc"], color=MUTED, lw=0.7, ls=":"); ax.axhline(0, color=INK, lw=0.7)
        ax.set_title(title, fontsize=7.5); ax.set_xlabel("AUPRC of the score", fontsize=7)
        ax.set_yscale("symlog", linthresh=10); ax.set_yticks([-100, -30, -10, 0, 10, 30, 100], ["−100", "−30", "−10", "0", "10", "30", "100"]); ax.minorticks_off()
    axes[0].set_ylabel("saving of the band over the" + NL + "single threshold (% of its cost)", fontsize=7)
    save(fig, "fig_strength")


if __name__ == "__main__":
    fig_s3_costs(); fig_s3_budget(); fig_signals_all(); fig_power(); fig_strength()
