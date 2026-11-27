"""Turn the 3W 2.0.0 Parquet files (1 Hz) into 1-minute instances.

Keeps process measurements (pressures, temperatures, flows, choke openings).
Valve state columns (ESTADO-*) and the operator 'state' column are dropped,
so alarms must come from process behaviour, not from a valve switch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROCESS_VARS = ["ABER-CKGL", "ABER-CKP", "P-ANULAR", "P-JUS-BS", "P-JUS-CKGL", "P-JUS-CKP", "P-MON-CKGL",
                "P-MON-CKP", "P-MON-SDV-P", "P-PDG", "PT-P", "P-TPT", "QBS", "QGL", "T-JUS-CKP", "T-MON-CKP",
                "T-PDG", "T-TPT"]


def source_of(name: str) -> str:
    return "real" if name.startswith("WELL") else ("simulated" if name.startswith("SIMULATED") else "drawn")


def label_minute(c: pd.Series) -> float:
    c = c.dropna()
    return float(c.mode().iloc[0]) if len(c) else np.nan


def one(path: Path):
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    cols = [c for c in PROCESS_VARS if c in df.columns]
    x = df[cols].astype("float64").resample("1min").mean()
    y = df["class"].astype("float64").resample("1min").agg(label_minute)
    out = x.copy()
    out["class"] = y
    meta = dict(file=path.name, event=int(path.parent.name), source=source_of(path.name),
                well=path.name.split("_")[0] if path.name.startswith("WELL") else "SIM",
                minutes=len(out), start=str(out.index[0]))
    return out, meta


def run(src: Path, dst: Path, sources: set[str]):
    files = sorted(p for d in range(10) for p in (src / str(d)).glob("*.parquet") if source_of(p.name) in sources)
    dst.mkdir(parents=True, exist_ok=True)
    metas = []
    with ProcessPoolExecutor(2) as ex:
        for out, meta in ex.map(one, files, chunksize=4):
            name = f"{meta['event']}_{meta['file']}"
            out.to_parquet(dst / name)
            meta["path"] = name
            metas.append(meta)
    pd.DataFrame(metas).to_csv(dst / "index.csv", index=False)
    print(len(metas), "instances written to", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../3W/dataset")
    ap.add_argument("--dst", default="data/minute")
    ap.add_argument("--sources", default="real,simulated")
    a = ap.parse_args()
    run(Path(a.src), Path(a.dst), set(a.sources.split(",")))
