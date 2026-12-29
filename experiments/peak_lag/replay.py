"""Rebuild V2 scores and diagnose lag without moving any forecast dates."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ["outlet", "date"]
MODELS = ["v2", "omit_yesterday"]
LOW = 0.90  # descriptive boundary, relative to each outlet's historical P75
QUANTILE = 0.90  # optional review, calibrated only on forward training folds


def panel():
    d = pd.read_csv(ROOT / "data/processed/daily_features.csv", parse_dates=["date"])
    d = d.sort_values(KEY).reset_index(drop=True)
    raw = pd.read_csv(ROOT / "data/raw/Transactions.csv",
                      usecols=["Outlet", "Date", "Time", "NetSales"], parse_dates=["Date"])
    raw["paid"] = raw.NetSales.gt(0)
    raw["evening"] = raw.paid & raw.Time.str[:2].astype(int).between(17, 22)
    orders = raw.groupby(["Outlet", "Date"])[["NetSales", "paid", "evening"]].sum()
    np.testing.assert_array_equal(d.set_index(KEY).index.values, orders.index.values)
    np.testing.assert_allclose(d.daily_net_sales, orders.NetSales, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(d.paid_receipt_count, orders.paid)
    d["evening"] = orders.evening.to_numpy()
    if d.duplicated(KEY).any() or not d.groupby("outlet").date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected consecutive outlet days")
    if not d.groupby("date").split.nunique().eq(1).all():
        raise ValueError("Outlets must share split boundaries")
    return d


def features(d, q, skip):
    """skip=1 excludes yesterday from numerical predictors, keeping yesterday's route."""
    def past(name):
        g = d.groupby("outlet")[name]
        return pd.concat([g.shift(k) for k in range(1 + skip, 11)], axis=1)

    sales, paid, evening = map(past, ["daily_net_sales", "paid_receipt_count", "evening"])
    short = 3 - skip  # keep the same seven comparison days t-10 ... t-4
    week = sales.iloc[:, :7]
    avg = week.mean(axis=1).round(4)
    x = d[["outlet"]].copy()
    x["weekday"] = d.date.dt.weekday
    x["latest"] = sales.iloc[:, 0] / q
    x["mean"] = avg / q
    x["trend"] = (sales.iloc[:, :short].mean(axis=1) - avg) / q
    x["spread"] = week.std(axis=1).round(4) / q
    x["peaks_2_7"] = sales.iloc[:, 1-skip:7-skip].ge(q, axis=0).mean(axis=1)

    def sums(a):
        return a.iloc[:, :short].sum(axis=1), a.iloc[:, short:].sum(axis=1)

    p, p0 = sums(paid)
    e, e0 = sums(evening)
    s, s0 = sums(sales)
    x["paid_change"] = paid.iloc[:, 0] / paid.iloc[:, 1:8].mean(axis=1) - 1
    x["recent_paid"] = (p / short) / (p0 / 7) - 1
    x["recent_evening"] = (e / short) / (e0 / 7) - 1
    x["evening_share"] = (evening.iloc[:, 0] / paid.iloc[:, 0]
                          - evening.iloc[:, 1:8].sum(axis=1) / paid.iloc[:, 1:8].sum(axis=1))
    x["ticket"] = (s / p) / (s0 / p0) - 1
    return x


def replay(d, fit_end):
    fit = d.date.le(fit_end)
    if not d.loc[fit, "split"].eq("train").all():
        raise ValueError("Fitting outside train")
    levels = d[fit].groupby("outlet").daily_net_sales.quantile(.75)
    q = d.outlet.map(levels)
    sales = d.groupby("outlet").daily_net_sales
    prev = sales.shift(1)
    y = d.daily_net_sales.ge(q).astype(int)
    onset = prev.lt(q)
    ready = d.is_model_eligible & d.groupby("outlet").cumcount().ge(10)
    out = d.loc[~fit, KEY + ["split", "daily_net_sales"]].copy()
    if not ready[~fit].all():
        raise ValueError("Incomplete holdout history")
    out["p75"] = q
    out["label"] = y
    out["onset_route"] = onset
    out["recent_ratio"] = sales.transform(lambda a: a.shift(1).rolling(7).mean()) / q
    out["low"] = out.recent_ratio < LOW
    # Fixed at the validation F1 maximum for each route (10% to 90% in 5-point steps).
    out["cut"] = np.where(out.onset_route, .25, .50)
    for skip, name in enumerate(MODELS):
        x = features(d, q, skip)
        out[name] = np.nan if not skip else out["v2"].copy()
        # Keep V2's continuation predictions fixed for the comparison.
        for state in ([True] if skip else [True, False]):
            train = ready & fit & onset.eq(state)
            target = ~fit & onset.eq(state)
            if not target.any():
                continue
            prep = ColumnTransformer([
                ("cat", OneHotEncoder(drop="first", sparse_output=False), ["outlet", "weekday"]),
                ("num", StandardScaler(), list(x.columns[2:])),
            ])
            opts = {"alpha": 10.} if "alpha" in LogisticRegression().get_params() else {"C": .1}
            model = make_pipeline(prep, LogisticRegression(max_iter=2000, **opts))
            model.fit(x.loc[train], y[train])
            out.loc[target, name] = model.predict_proba(x.loc[target])[:, 1]
    return out


def training_folds(train):
    days = train.date.sort_values().unique()
    folds = []
    for i in range(5):
        start = len(days) - 105 + i * 21
        block = train[train.date <= days[start + 20]]
        folds.append(replay(block, days[start - 1]).assign(window=f"fold_{i+1}"))
    return pd.concat(folds, ignore_index=True)


def score(rows, model, alerts):
    y, p = rows.label, rows[model]
    hits = int(y[alerts].sum())
    fp = int(alerts.sum()) - hits
    both = y.nunique() == 2
    return dict(n=len(y), peaks=y.sum(), hits=hits, false_alarms=fp, misses=y.sum()-hits,
                precision=hits/alerts.sum() if alerts.any() else np.nan,
                recall=hits/y.sum() if y.sum() else np.nan,
                auc=roc_auc_score(y, p) if both else np.nan,
                ap=average_precision_score(y, p) if both else np.nan,
                brier=((p-y)**2).mean())


def main():
    d = panel()
    train = d[d.split == "train"]
    rolling = training_folds(train)
    calibration = rolling[rolling.onset_route & rolling.low]
    cuts = calibration[MODELS].quantile(QUANTILE)
    print("Training-fold low onset cases:", len(calibration), "review cutoffs:", cuts.to_dict())
    r = replay(d, train.date.max()).reset_index(drop=True)
    results = []
    for name in MODELS:
        r[name+"_alert"] = r[name] >= r.cut
        r[name+"_review"] = (r.onset_route & r.low & ~r[name+"_alert"] & (r[name] >= cuts[name]))
        for split, part in r.groupby("split"):
            for segment, rows in [("all", part), ("continuation", part[~part.onset_route]),
                                  ("onset", part[part.onset_route]),
                                  ("low_onset", part[part.onset_route & part.low]),
                                  ("other_onset", part[part.onset_route & ~part.low])]:
                for review in [False, True]:
                    alerts = rows[name+"_alert"] | (review & rows[name+"_review"])
                    results.append(dict(split=split, model=name, segment=segment, include_review=review,
                                        review_cut=cuts[name] if review else np.nan, **score(rows, name, alerts)))
    table = pd.DataFrame(results)
    print(table[table.segment.eq("all")].round(4).to_string(index=False))
    # Future values are used only for the retrospective event table.
    events = r[r.label.eq(1) & r.onset_route].copy()
    for offset, col in [(-1, "previous"), (1, "next")]:
        adjacent = r[KEY + ["split", "label", "v2", "cut", "v2_alert"]].copy()
        adjacent["date"] -= pd.Timedelta(days=offset)
        events = events.merge(adjacent, on=KEY+["split"], how="left", validate="1:1",
                              suffixes=("", "_"+col))
    events = events.sort_values(["date", "outlet"])
    for name, frame in [("results", table), ("events", events), ("predictions", r), ("folds", rolling)]:
        frame.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    main()
