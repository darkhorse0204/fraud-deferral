"""Study 3 dataset: European card transactions, September 2013 (Worldline / ULB Machine Learning Group; Kaggle
`mlg-ulb/creditcardfraud`, Database Contents License 1.0).

One row = one card transaction: 28 anonymised principal components (V1..V28), the transaction amount in EUR, the seconds
elapsed since the first transaction, and a fraud label. 284,807 transactions over two days, 492 frauds.
Periods are hours: period = Time // 3600 (0..47). Day 1 (periods 0-23) is the development era, day 2 (24-47) the test era.
`Time` is the clock and is NEVER a feature.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src.data.dataset import Dataset
from src.features.featuresets import assert_no_clock
from src.utils import ROOT

RAW = ROOT / "data" / "raw" / "creditcard" / "creditcard.csv"
CFG = ROOT / "configs" / "study3"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

# Frozen BEFORE any model was fit on the test era. Eras by calendar day.
SPLIT = {"dev": [0, 23], "test": [24, 47], "D": 2, "Wc": 3, "R": 6, "period_seconds": 3600}


def period_of(time_s: np.ndarray) -> np.ndarray:
    return (np.asarray(time_s) // SPLIT["period_seconds"]).astype(np.int16)


def _read(dev_only: bool = False) -> pd.DataFrame:
    df = pd.read_csv(RAW)
    assert len(df) == 284_807 and df.isna().sum().sum() == 0
    df["period"] = period_of(df["Time"].to_numpy())
    df = df.sort_values(["period", "Time"], kind="stable").reset_index(drop=True)
    return df[df.period <= SPLIT["dev"][1]].reset_index(drop=True) if dev_only else df


def load_dataset(dev_only: bool = False) -> Dataset:
    """`dev_only=True` drops every day-2 row before anything is computed (used for all work done before the lock)."""
    df = _read(dev_only)
    names = [f"V{k}" for k in range(1, 29)] + ["Amount"]
    parts = [df[c].to_numpy(dtype=np.float32) for c in names]
    parts.append(np.log1p(df["Amount"].to_numpy(dtype=np.float64)).astype(np.float32)); names.append("log1p_Amount")
    assert_no_clock(names, "Class")
    assert not {"Time", "period", "Class"} & set(names)
    return Dataset("creditcard", np.stack(parts, axis=1), df["period"].to_numpy(), df["Class"].to_numpy(dtype=np.int8), names,
                   {"F_all": np.arange(len(names))}, extra={"amount": df["Amount"].to_numpy(dtype=np.float64)})


def verify_raw() -> str:
    h = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if h != SHA256:
        raise RuntimeError(f"creditcard.csv checksum mismatch: {h}")
    return h


def write_split() -> str:
    CFG.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(json.dumps(SPLIT, sort_keys=True).encode()).hexdigest()
    (CFG / "split.json").write_text(json.dumps(dict(SPLIT, sha256=h), indent=2, sort_keys=True), encoding="utf-8")
    return h


if __name__ == "__main__":
    print("raw sha256", verify_raw())
    ds = load_dataset(dev_only=True)
    print("dev", ds.X.shape, "periods", int(ds.period.min()), int(ds.period.max()), "pos", int(ds.y.sum()))
    print("split hash", write_split())
