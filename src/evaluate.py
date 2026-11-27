"""Leave-wells-out evaluation of the early-warning detector.

Outer loop: GroupKFold over wells, so every test well is unseen in training.
Inner step: inside the training wells, a quarter of the wells is held out to pick
the alarm threshold for a target false-alarm rate. The model is then refitted on
all training wells and the threshold is applied unchanged to the test wells.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from features import WARMUP
from alarms import alarm_state, event_timing, false_alarms, summarise, threshold_for_false_alarm_rate

EVENT_NAMES = {1: "Abrupt increase of BSW", 2: "Spurious closure of DHSV", 3: "Severe slugging",
               4: "Flow instability", 5: "Rapid productivity loss", 6: "Quick restriction in PCK",
               7: "Scaling in PCK", 8: "Hydrate in production line", 9: "Hydrate in service line"}


def model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def labelled(df):
    return df[df["class"].notna()]


def fit(df, feats):
    """Fit on labelled minutes; skip features that are empty in this training set."""
    d = labelled(df)
    cols = [c for c in feats if d[c].notna().sum() > 1000 and d[c].nunique() > 2]
    m = model().fit(d[cols], (d["class"] != 0).astype(int))
    m.cols_ = cols
    return m


def scores_per_instance(clf, df, feats):
    out = {}
    for i, g in df.groupby("inst", sort=False):
        s = clf.predict_proba(g[clf.cols_])[:, 1]
        out[i] = (s, g["class"].to_numpy(dtype=float))
    return out


def normal_days(df):
    return (df["class"] == 0).sum() / 1440.0


def run(features: Path, out: Path, max_fa_per_day: float, on_delay: int, folds: int):
    df = pd.read_parquet(features)
    df = df[df.source == "real"]
    # Severe slugging (3) and flow instability (4) are recorded only in steady state, with no
    # onset to warn about and no normal baseline at the start, so they are left out.
    df = df[~df.event.isin([3, 4])]
    # No alarms and no training during the warm-up that defines each well's baseline.
    df = df[df.minute >= WARMUP].reset_index(drop=True)
    feats = [c for c in df.columns if "|" in c]
    wells = df.well.to_numpy()
    out.mkdir(parents=True, exist_ok=True)

    timing_rows, fa_rows, oof = [], [], {}
    for k, (tr_idx, te_idx) in enumerate(GroupKFold(folds).split(df, groups=wells)):
        tr, te = df.iloc[tr_idx], df.iloc[te_idx]
        # Threshold from out-of-fold scores on ALL training wells (inner 3-fold by well),
        # so it is set on as many wells as possible without touching the test wells.
        inner_s, inner_c = [], []
        for itr_i, iva_i in GroupKFold(3).split(tr, groups=tr.well):
            m = fit(tr.iloc[itr_i], feats)
            for s, c in scores_per_instance(m, tr.iloc[iva_i], feats).values():
                inner_s.append(s)
                inner_c.append(c)
        thr = threshold_for_false_alarm_rate(inner_s, inner_c, normal_days(tr), max_fa_per_day, on_delay)
        # refit on all training wells, apply to unseen test wells
        m = fit(tr, feats)
        st = scores_per_instance(m, te, feats)
        for i, (s_, c_) in st.items():
            oof[i] = (s_, c_, int(te.loc[te.inst == i, "event"].iloc[0]))
        fa = 0
        for i, (s, c) in st.items():
            state = alarm_state(s, thr, on_delay)
            fa += false_alarms(state, c)
            ev = int(te.loc[te.inst == i, "event"].iloc[0])
            if ev:
                t = event_timing(state, c)
                if t:
                    t.update(event=ev, inst=i, well=te.loc[te.inst == i, "well"].iloc[0], fold=k)
                    timing_rows.append(t)
        nd = normal_days(te)
        fa_rows.append(dict(fold=k, threshold=round(thr, 3), test_wells=int(te.well.nunique()),
                            normal_well_days=round(nd, 1), false_alarms=fa, per_day=round(fa / nd, 3)))
        print(fa_rows[-1])

    import pickle
    with open(out / "oof_scores.pkl", "wb") as fh:
        pickle.dump(oof, fh)
    timing = pd.DataFrame(timing_rows)
    timing.to_csv(out / "event_timing.csv", index=False)
    by_event = timing.groupby("event").apply(lambda g: summarise(g.to_dict("records")), include_groups=False)
    by_event.index = [f"{e} {EVENT_NAMES[e]}" for e in by_event.index]
    overall = summarise(timing.to_dict("records"))
    fa = pd.DataFrame(fa_rows)
    report = {
        "setup": {"real_instances": int(df.inst.nunique()), "wells": int(df.well.nunique()), "folds": folds,
                  "target_false_alarms_per_well_day": max_fa_per_day, "alarm_on_delay_min": on_delay},
        "false_alarms": {"total": int(fa.false_alarms.sum()), "normal_well_days": round(fa.normal_well_days.sum(), 1),
                         "per_well_day": round(fa.false_alarms.sum() / fa.normal_well_days.sum(), 3),
                         "folds": fa.to_dict("records")},
        "detection_overall": overall.round(3).to_dict(),
        "detection_by_event": by_event.round(3).to_dict("index"),
    }
    (out / f"report_fa{max_fa_per_day}.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: report[k] for k in ("false_alarms", "detection_overall")}, indent=1, default=float))
    print(by_event.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-fa-per-day", type=float, default=1.0)
    ap.add_argument("--on-delay", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    run(Path(a.features), Path(a.out), a.max_fa_per_day, a.on_delay, a.folds)
