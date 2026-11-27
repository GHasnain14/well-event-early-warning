"""Figures from the out-of-fold scores (every score comes from a model that never saw that well)."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alarms import alarm_state, event_timing, false_alarms

NAMES = {1: "BSW increase", 2: "DHSV closure", 5: "Productivity loss", 6: "PCK restriction",
         7: "Scaling in PCK", 8: "Hydrate, production", 9: "Hydrate, service"}


def tradeoff(oof, on_delay=3):
    rows = []
    nd = sum((c == 0).sum() for _, c, _ in oof.values()) / 1440
    for t in np.concatenate([np.linspace(0.3, 0.99, 70), 1 - np.logspace(-2.2, -5, 30)]):
        fa, det, n = 0, 0, 0
        for s, c, ev in oof.values():
            st = alarm_state(s, t, on_delay)
            fa += false_alarms(st, c)
            if ev:
                r = event_timing(st, c)
                if r:
                    n += 1
                    det += r["detected"]
        rows.append(dict(threshold=t, fa_per_day=fa / nd, detected=det / n))
    return pd.DataFrame(rows)


def main(res: Path, minute_dir: Path, fa_target: float):
    oof = pickle.load(open(res / "oof_scores.pkl", "rb"))
    tr = tradeoff(oof)
    tr.to_csv(res / "tradeoff.csv", index=False)
    rep = json.loads((res / f"report_fa{fa_target}.json").read_text())

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(tr.fa_per_day, tr.detected * 100, color="#2F80ED")
    op = rep["false_alarms"]["per_well_day"], rep["detection_overall"]["detected"] * 100
    ax.scatter(*op, color="#EB5757", zorder=3)
    ax.annotate("threshold set on training wells", op, xytext=(10, -14), textcoords="offset points", fontsize=8)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("False alarms per well per day (unseen wells)")
    ax.set_ylabel("Events detected (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.set_title("Early-warning trade-off on wells the model never saw")
    fig.tight_layout()
    fig.savefig(res / "tradeoff.png", dpi=150)
    plt.close(fig)

    # example: a detected DHSV closure
    timing = pd.read_csv(res / "event_timing.csv")
    ix = pd.read_csv(minute_dir / "index.csv")
    cand = timing[(timing.event == 2) & timing.detected].sort_values("warning_min", ascending=False)
    if len(cand):
        i = int(cand.inst.iloc[0])
        s, c, _ = oof[i]
        d = pd.read_parquet(minute_dir / ix.loc[i, "path"]).iloc[30:]  # evaluation skips the warm-up
        thr = [f["threshold"] for f in rep["false_alarms"]["folds"] if f["fold"] == int(cand.fold.iloc[0])][0]
        st = alarm_state(s, thr)
        t = np.arange(len(s))
        fig, ax = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True)
        for v, col in (("P-TPT", "#2F80ED"), ("P-PDG", "#27AE60")):
            if v in d and d[v].notna().any():
                x = d[v].to_numpy() / 1e5
                ax[0].plot(t, x, label=f"{v} (bar)", color=col)
        ax[0].legend(fontsize=8)
        ax[0].set_ylabel("Pressure (bar)")
        ax[1].plot(t, s, color="#333", lw=1, label="model score")
        ax[1].axhline(thr, color="#EB5757", ls="--", lw=1, label="alarm threshold")
        ax[1].fill_between(t, 0, 1, where=st, color="#EB5757", alpha=0.15, label="alarm on")
        ax[1].set_ylim(0, 1.02)
        ax[1].set_ylabel("Score")
        ax[1].set_xlabel("Minutes after warm-up")
        ax[1].legend(fontsize=8, loc="center left")
        for a in ax:
            tr0 = np.flatnonzero(c >= 100)
            st0 = np.flatnonzero((c > 0) & (c < 100))
            if len(tr0):
                a.axvline(tr0[0], color="orange", lw=1)
            if len(st0):
                a.axvline(st0[0], color="red", lw=1)
        ax[0].set_title(f"Spurious DHSV closure on an unseen well: orange = event starts, red = fully developed", fontsize=9)
        fig.tight_layout()
        fig.savefig(res / "example_dhsv.png", dpi=150)
        plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--minute-dir", default="data/minute")
    ap.add_argument("--fa-target", default="1.0")
    a = ap.parse_args()
    main(Path(a.results), Path(a.minute_dir), a.fa_target)
