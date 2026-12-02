"""Walk-forward driver for scorers that are not part of the frozen `walkforward._score_once` (added after peer feedback).
Same schedule and the same maturity guarantee as src/training/walkforward.py:
    cut = tau - D - 1 - Wc ; train on periods <= cut ; predict periods cut+1 .. tau+R-1.
`fit(rows_train, rows_predict, seed)` returns a dict of per-row output columns for the predicted rows.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.data.dataset import Dataset
from src.utils import seed_everything


def origins(era: tuple[int, int], R: int, explicit=None) -> list[int]:
    return list(explicit) if explicit is not None else list(range(era[0], era[1] + 1, R))


def run_extra(ds: Dataset, D: int, Wc: int, R: int, era: tuple[int, int], seeds, fit: Callable, explicit_origins=None,
              verbose: bool = True, tag: str = "") -> pd.DataFrame:
    pmin, frames = int(ds.period.min()), []
    for tau in origins(era, R, explicit_origins):
        cut = tau - D - 1 - Wc
        if cut < pmin:
            raise ValueError(f"origin {tau} leaves no training data (D={D}, Wc={Wc})")
        assert (np.arange(pmin, cut + 1) + D < tau).all()        # everything the model trains on has matured by tau
        pr_hi = min(tau + R - 1, era[1])
        rtr, rpr = ds.rows(pmin, cut), ds.rows(cut + 1, pr_hi)
        assert (ds.period[rtr] + D < tau).all() and (ds.period[rpr] > cut).all()
        for seed in seeds:
            seed_everything(seed)
            cols = fit(rtr, rpr, seed)
            frames.append(pd.DataFrame({"origin": np.int16(tau), "seed": np.int16(seed), "rid": rpr.astype(np.int32),
                                        "period": ds.period[rpr], "y": ds.y[rpr], **cols}))
            if verbose:
                print(f"  [{tag}] tau={tau} seed={seed} train<= {cut} predict {cut + 1}..{pr_hi} rows={len(rpr)}", flush=True)
    return pd.concat(frames, ignore_index=True)
