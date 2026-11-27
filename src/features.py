"""Causal window features: every feature at minute t uses only data up to t.

Two kinds of features:
  * changes and variability over the last 5 to 60 minutes (in sensor units);
  * deviation from the well's own baseline, taken from the first WARMUP minutes
    of the record. Each well runs at its own pressures and temperatures, so a
    model that compares a well with itself transfers better to wells it has
    never seen than one that learns absolute levels.

Raw levels are left out on purpose, for the same reason.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Sensors present in at least ~40 % of the real wells (others are mostly empty).
VARS = ["P-MON-CKP", "P-TPT", "P-JUS-CKGL", "QGL", "T-TPT", "P-PDG", "T-PDG", "P-ANULAR",
        "ABER-CKP", "T-JUS-CKP", "ABER-CKGL"]
WARMUP = 30  # minutes of assumed normal operation used as the well's baseline; no alarms during it


def instance_features(d: pd.DataFrame) -> pd.DataFrame:
    feats = {}
    for v in VARS:
        x = d[v] if v in d else pd.Series(np.nan, index=d.index)
        for k in (5, 15, 60):
            feats[f"{v}|d{k}"] = x - x.shift(k)
        for k in (15, 60):
            feats[f"{v}|std{k}"] = x.rolling(k, min_periods=max(3, k // 3)).std()
        feats[f"{v}|dev60"] = x - x.rolling(60, min_periods=20).mean()
        base = x.iloc[:WARMUP]
        spread = base.std() + 0.01 * abs(base.median()) + 1e-6
        z = (x - base.median()) / spread
        feats[f"{v}|z"] = z
        feats[f"{v}|zmax15"] = z.abs().rolling(15, min_periods=5).max()
        feats[f"{v}|zd15"] = z - z.shift(15)
    f = pd.DataFrame(feats, index=d.index)
    zc = [c for c in f.columns if "|z" in c]
    f[zc] = f[zc].clip(-1e4, 1e4)
    return f.replace([np.inf, -np.inf], np.nan).astype("float32")


def build(minute_dir: Path) -> pd.DataFrame:
    ix = pd.read_csv(minute_dir / "index.csv")
    parts = []
    for i, r in ix.iterrows():
        d = pd.read_parquet(minute_dir / r.path)
        f = instance_features(d)
        f["class"] = d["class"].values
        f["minute"] = np.arange(len(d), dtype=np.int32)
        f["inst"] = i
        f["event"] = r.event
        f["well"] = r.well
        f["source"] = r.source
        parts.append(f.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--minute-dir", default="data/minute")
    ap.add_argument("--out", default="data/features.parquet")
    a = ap.parse_args()
    df = build(Path(a.minute_dir))
    df.to_parquet(a.out)
    print(df.shape, "->", a.out)
