"""Baselines and an ablation under the same leave-wells-out protocol as evaluate.py.

Compares the gradient-boosted trees with:
  rule_max_z       largest deviation of any sensor from the well's own baseline (no learning)
  rule_max_zd15    largest 15-minute change in baseline units (no learning)
  logreg_full      logistic regression on the same features
  gbt_no_baseline  the trees without the baseline-deviation features (ablation)

Every method uses the same outer folds (GroupKFold by well), the same inner 3-fold step to set
the threshold on training wells for at most `--max-fa-per-day` false alarms per well-day, and the
same 3-minute on-delay alarm. Writes two tables to --out:
  protocol_summary.csv      result of the protocol, with 95% intervals from resampling wells
  matched_false_alarm.csv   detection at equal false-alarm budgets, from a threshold sweep on the
                            pooled unseen-well scores (chosen after the fact, the same for every method)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import alarms
from evaluate import fit, labelled, normal_days
from features import VARS, WARMUP

GRID = np.concatenate([np.linspace(0.05, 0.99, 95), 1 - np.logspace(-2.2, -6, 40)])
BUDGETS = (0.38, 1.0, 2.0)


def fast_state(score, thr, on_delay=3):
    """Same alarm as alarms.alarm_state, without the Python loop."""
    above = np.nan_to_num(np.asarray(score, float), nan=-1.0) >= thr
    idx = np.arange(len(above))
    last_off = np.maximum.accumulate(np.where(~above, idx, -1))
    return above & ((idx - last_off) >= on_delay)


def check_fast_state(n=200, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s, t = rng.random(rng.integers(5, 400)), rng.random()
        assert np.array_equal(alarms.alarm_state(s, t, 3), fast_state(s, t, 3))


class LogReg:
    """Signed-log transform, standardise, logistic regression."""

    def __init__(self, cols):
        self.cols = cols

    @staticmethod
    def prep(X):
        X = np.asarray(X, "float64")
        return np.nan_to_num(np.sign(X) * np.log1p(np.abs(X)), nan=0.0)

    def fit(self, d):
        d = labelled(d)
        self.cols = [c for c in self.cols if d[c].notna().sum() > 1000 and d[c].nunique() > 2]
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=200))
        self.m.fit(self.prep(d[self.cols]), (d["class"] != 0).astype(int))
        return self

    def score(self, g):
        return self.m.predict_proba(self.prep(g[self.cols]))[:, 1]


def rule_score(g, kind):
    cols = [f"{v}|{kind}" for v in VARS if f"{v}|{kind}" in g]
    z = np.abs(g[cols].to_numpy("float64"))
    z = np.where(np.isnan(z), 0.0, z).max(axis=1)
    return z / (1.0 + z)  # monotone map of a deviation in baseline spreads into [0, 1)


def make_methods(feats):
    base = [c for c in feats if c.split("|")[1] in ("z", "zmax15", "zd15")]
    nobase = [c for c in feats if c not in base]
    gbt = lambda o, g: o.predict_proba(g[o.cols_])[:, 1]
    return {
        "rule_max_z": (lambda d: None, lambda o, g: rule_score(g, "z")),
        "rule_max_zd15": (lambda d: None, lambda o, g: rule_score(g, "zd15")),
        "logreg_full": (lambda d: LogReg(feats).fit(d), lambda o, g: o.score(g)),
        "gbt_full": (lambda d: fit(d, feats), gbt),
        "gbt_no_baseline": (lambda d: fit(d, nobase), gbt),
    }


def inst_scores(obj, d, scorer):
    return {i: (scorer(obj, g), g["class"].to_numpy(float)) for i, g in d.groupby("inst", sort=False)}


def run_method(df, name, ffit, fscore, max_fa, on_delay):
    fa_rows, tim_rows, oof = [], [], {}
    t0 = time.time()
    for k, (tr_i, te_i) in enumerate(GroupKFold(5).split(df, groups=df.well.to_numpy())):
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        S, C = [], []
        for a, b in GroupKFold(3).split(tr, groups=tr.well):
            sc = inst_scores(ffit(tr.iloc[a]), tr.iloc[b], fscore)
            S += [v[0] for v in sc.values()]
            C += [v[1] for v in sc.values()]
        thr = alarms.threshold_for_false_alarm_rate(S, C, normal_days(tr), max_fa, on_delay)
        sc = inst_scores(ffit(tr), te, fscore)
        meta = te.groupby("inst").agg(event=("event", "first"), well=("well", "first"))
        for i, (s, c) in sc.items():
            ev, wl = int(meta.loc[i, "event"]), meta.loc[i, "well"]
            oof[i] = (s, c, ev, wl)
            st = fast_state(s, thr, on_delay)
            fa_rows.append(dict(inst=i, well=wl, fold=k, fa=alarms.false_alarms(st, c), nd=float((c == 0).sum() / 1440.0)))
            if ev:
                t = alarms.event_timing(st, c)
                if t:
                    t.update(event=ev, inst=i, well=wl, fold=k)
                    tim_rows.append(t)
        print(f"{name} fold {k} threshold {thr:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return dict(fa=pd.DataFrame(fa_rows), tim=pd.DataFrame(tim_rows), oof=oof)


def per_well(res):
    fa = res["fa"].groupby("well").agg(fa=("fa", "sum"), nd=("nd", "sum"))
    t = res["tim"].assign(det=lambda x: x.detected.astype(float))
    return fa.join(t.groupby("well").agg(n=("det", "size"), d=("det", "sum")), how="outer").fillna(0.0)


def curve_matrices(res, wells, on_delay):
    """Per well and threshold: false alarms, and events detected."""
    W, T = len(wells), len(GRID)
    w_ix = {w: i for i, w in enumerate(wells)}
    FA, ND, D, N = np.zeros((W, T)), np.zeros(W), np.zeros((W, T)), np.zeros(W)
    for s, c, ev, w in res["oof"].values():
        ND[w_ix[w]] += (c == 0).sum() / 1440.0
        scorable = ev and alarms.event_timing(np.ones(len(s), bool), c) is not None
        if scorable:
            N[w_ix[w]] += 1
        for j, t in enumerate(GRID):
            st = fast_state(s, t, on_delay)
            FA[w_ix[w], j] += alarms.false_alarms(st, c)
            if scorable:
                D[w_ix[w], j] += bool(alarms.event_timing(st, c)["detected"])
    return FA, ND, D, N


def detection_at(FA, ND, D, N, budget, sel):
    rate = FA[sel].sum(1) / ND[sel].sum(1)[:, None]
    det = D[sel].sum(1) / N[sel].sum(1)[:, None]
    return np.where(rate <= budget, det, 0).max(1)


def main(features, out, max_fa, on_delay, boots, seed):
    check_fast_state()
    print("fast alarm logic matches alarms.alarm_state on 200 random cases")
    df = pd.read_parquet(features)
    df = df[(df.source == "real") & ~df.event.isin([3, 4])]
    df = df[df.minute >= WARMUP].reset_index(drop=True)
    feats = [c for c in df.columns if "|" in c]
    print(df.inst.nunique(), "instances,", df.well.nunique(), "wells,", len(feats), "features")

    methods = make_methods(feats)
    res = {n: run_method(df, n, *methods[n], max_fa, on_delay) for n in methods}

    wells = sorted(df.well.unique())
    rng = np.random.default_rng(seed)
    sel = rng.integers(0, len(wells), size=(boots, len(wells)))
    rows = []
    for n, r in res.items():
        pw = per_well(r).reindex(wells).fillna(0.0)
        fa, nd, d, ne = (pw[c].to_numpy() for c in ("fa", "nd", "d", "n"))
        bf, bd = fa[sel].sum(1) / nd[sel].sum(1), d[sel].sum(1) / ne[sel].sum(1)
        pf = r["fa"].groupby("fold").apply(lambda g: g.fa.sum() / g.nd.sum(), include_groups=False)
        rows.append(dict(method=n, fa_per_well_day=round(r["fa"].fa.sum() / r["fa"].nd.sum(), 3),
                         fa_ci=f"{np.percentile(bf, 2.5):.2f} to {np.percentile(bf, 97.5):.2f}",
                         detected=round(r["tim"].detected.mean(), 3),
                         det_ci=f"{np.percentile(bd, 2.5):.2f} to {np.percentile(bd, 97.5):.2f}",
                         folds_over_target=int((pf > max_fa).sum()), max_fold_fa=round(pf.max(), 2),
                         median_delay_min=r["tim"].delay_min.median()))
    out.mkdir(parents=True, exist_ok=True)
    prot = pd.DataFrame(rows)
    prot.to_csv(out / "protocol_summary.csv", index=False)
    print(prot.to_string(index=False))

    rows, boot = [], {}
    for n, r in res.items():
        mats = curve_matrices(r, wells, on_delay)
        for b in BUDGETS:
            pt = detection_at(*mats, b, np.arange(len(wells))[None, :])[0]
            bs = detection_at(*mats, b, sel)
            boot[(n, b)] = bs
            rows.append(dict(fa_budget=b, method=n, detected=round(pt, 3),
                             ci=f"{np.percentile(bs, 2.5):.2f} to {np.percentile(bs, 97.5):.2f}"))
    match = pd.DataFrame(rows)
    match.to_csv(out / "matched_false_alarm.csv", index=False)
    print(match.to_string(index=False))
    for b in BUDGETS:
        for other in ("rule_max_z", "logreg_full", "gbt_no_baseline"):
            d = boot[("gbt_full", b)] - boot[(other, b)]
            print(f"gbt_full minus {other} at {b} per well-day: {np.median(d):+.3f} "
                  f"(95% {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.parquet")
    ap.add_argument("--out", default="results/baselines")
    ap.add_argument("--max-fa-per-day", type=float, default=1.0)
    ap.add_argument("--on-delay", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(Path(a.features), Path(a.out), a.max_fa_per_day, a.on_delay, a.bootstrap, a.seed)
