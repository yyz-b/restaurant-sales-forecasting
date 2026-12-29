"""Leakage-free daily feature engineering utilities shared across A, B, C, and D.

Design guarantees:
1. All lag/rolling features align strictly by natural calendar days (reindexed
   onto a continuous daily calendar per outlet before shifting).
2. Target-day attributes (daily_net_sales, receipt_count, daily_tax, etc.) are
   NEVER used to compute same-day predictive features.
3. Global chronological train/valid/test boundaries are shared identically
   across all outlets.
4. `build_single_day_features` allows B, C, and D's Streamlit prototype to compute
   inference features with exact offline/online parity and strict cutoff checks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


DATA_VERSION = "v1.0.0"
CURRENCY_UNIT = "IDR"

KEY_COLS = ["outlet", "date"]
TARGET_COL = "daily_net_sales"

# Columns observed ONLY after target day closes -> NEVER use as advance predictors
TARGET_DAY_ONLY_COLS = [
    "receipt_count",
    "paid_receipt_count",
    "loyalty_redemption_count",
    "daily_tax",
    "daily_collected",
    "avg_ticket_size",
]

# Required core features aligned with team shared contract (Section 4)
CORE_CALENDAR_FEATURES = [
    "weekday",
    "month",
    "is_weekend",
]

CORE_PAST_FEATURES = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_mean_7_past",
    "receipts_lag_1",
    "receipts_lag_7",
]

CORE_FEATURE_COLS = CORE_CALENDAR_FEATURES + CORE_PAST_FEATURES

# Approved optional extended features (strictly calendar or past <= t-1)
EXTENDED_CALENDAR_FEATURES = [
    "day_of_month",
]

EXTENDED_PAST_FEATURES = [
    "sales_std_7_past",
    "sales_lag_14",
    "sales_mean_14_past",
    "receipts_mean_7_past",
    "valid_days_7_past",
]

EXTENDED_FEATURE_COLS = EXTENDED_CALENDAR_FEATURES + EXTENDED_PAST_FEATURES

ALL_SAFE_FEATURE_COLS = CORE_FEATURE_COLS + EXTENDED_FEATURE_COLS

META_COLS = [
    "day_status",
    "is_model_eligible",
    "is_extended_eligible",
    "split",
]

ORDERED_OUTPUT_COLS = (
    KEY_COLS
    + [TARGET_COL]
    + TARGET_DAY_ONLY_COLS
    + CORE_CALENDAR_FEATURES
    + EXTENDED_CALENDAR_FEATURES
    + CORE_PAST_FEATURES
    + EXTENDED_PAST_FEATURES
    + META_COLS
)


def compute_split_boundaries(
    dates: pd.Series | pd.DatetimeIndex,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
) -> dict[str, Any]:
    """Compute global chronological split boundaries shared across all outlets."""
    unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    n_days = len(unique_dates)
    if n_days < 20:
        raise ValueError(f"Too few unique dates ({n_days}) to construct train/valid/test splits.")

    n_train = int(round(n_days * train_ratio))
    n_valid = int(round(n_days * valid_ratio))
    n_test = n_days - n_train - n_valid
    if n_train <= 0 or n_valid <= 0 or n_test <= 0:
        raise ValueError(f"Invalid split counts: train={n_train}, valid={n_valid}, test={n_test}")

    train_start = unique_dates[0]
    train_end = unique_dates[n_train - 1]
    valid_start = unique_dates[n_train]
    valid_end = unique_dates[n_train + n_valid - 1]
    test_start = unique_dates[n_train + n_valid]
    test_end = unique_dates[-1]

    return {
        "data_version": DATA_VERSION,
        "currency_unit": CURRENCY_UNIT,
        "total_calendar_days": n_days,
        "ratios_target": {"train": train_ratio, "valid": valid_ratio, "test": round(1.0 - train_ratio - valid_ratio, 4)},
        "ratios_actual": {
            "train": round(n_train / n_days, 4),
            "valid": round(n_valid / n_days, 4),
            "test": round(n_test / n_days, 4),
        },
        "day_counts": {"train": n_train, "valid": n_valid, "test": n_test},
        "boundaries": {
            "train_start": train_start.strftime("%Y-%m-%d"),
            "train_end": train_end.strftime("%Y-%m-%d"),
            "valid_start": valid_start.strftime("%Y-%m-%d"),
            "valid_end": valid_end.strftime("%Y-%m-%d"),
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
        },
    }


def assign_split_label(date_series: pd.Series, boundaries: dict[str, str]) -> pd.Series:
    """Assign 'train' / 'valid' / 'test' strictly by global date boundaries."""
    dt = pd.to_datetime(date_series)
    train_end = pd.Timestamp(boundaries["train_end"])
    valid_end = pd.Timestamp(boundaries["valid_end"])
    return pd.Series(
        np.where(dt <= train_end, "train", np.where(dt <= valid_end, "valid", "test")),
        index=date_series.index,
        dtype="object",
    )


def _compute_outlet_features(outlet: str, grp: pd.DataFrame) -> pd.DataFrame:
    """Reindex a single outlet onto a continuous calendar grid and compute features."""
    g = grp.copy()
    g["_dt"] = pd.to_datetime(g["date"])
    full_idx = pd.date_range(g["_dt"].min(), g["_dt"].max(), freq="D")

    g = g.set_index("_dt").reindex(full_idx)
    g.index.name = "_dt"
    g["outlet"] = outlet
    g["date"] = g.index.strftime("%Y-%m-%d")

    observed_mask = g["receipt_count"].notna() & (g["receipt_count"] > 0)
    g["day_status"] = np.where(observed_mask, "observed_sales", "closed_or_missing")

    # Auxiliary target-day-only metric: average ticket size per paid receipt
    g["avg_ticket_size"] = np.where(
        g["paid_receipt_count"].fillna(0) > 0,
        g["daily_net_sales"] / g["paid_receipt_count"],
        np.nan,
    )

    # Calendar features known strictly ahead of target day t
    # Explicit convention: weekday 0=Monday .. 6=Sunday; is_weekend=1 for Sat(5) & Sun(6)
    g["weekday"] = g.index.day_of_week.astype(int)
    g["month"] = g.index.month.astype(int)
    g["is_weekend"] = g["weekday"].isin([5, 6]).astype(int)
    g["day_of_month"] = g.index.day.astype(int)

    # Strictly past-only features (shifted by >= 1 natural calendar day)
    sales_series = g["daily_net_sales"].astype(float)
    receipts_series = g["receipt_count"].astype(float)

    sales_prev = sales_series.shift(1)
    receipts_prev = receipts_series.shift(1)

    g["sales_lag_1"] = sales_series.shift(1)
    g["sales_lag_7"] = sales_series.shift(7)
    g["sales_mean_7_past"] = sales_prev.rolling(window=7, min_periods=7).mean()
    g["receipts_lag_1"] = receipts_series.shift(1)
    g["receipts_lag_7"] = receipts_series.shift(7)

    # Approved extended past-only features
    g["sales_std_7_past"] = sales_prev.rolling(window=7, min_periods=7).std(ddof=1)
    g["sales_lag_14"] = sales_series.shift(14)
    g["sales_mean_14_past"] = sales_prev.rolling(window=14, min_periods=14).mean()
    g["receipts_mean_7_past"] = receipts_prev.rolling(window=7, min_periods=7).mean()
    g["valid_days_7_past"] = (
        sales_prev.notna().astype(int).rolling(window=7, min_periods=1).sum().fillna(0).astype(int)
    )

    # Eligibility flags so B & C evaluate on identical aligned samples
    core_complete = g[CORE_FEATURE_COLS].notna().all(axis=1)
    ext_complete = g[ALL_SAFE_FEATURE_COLS].notna().all(axis=1)
    g["is_model_eligible"] = (g["day_status"] == "observed_sales") & core_complete
    g["is_extended_eligible"] = (g["day_status"] == "observed_sales") & ext_complete

    # Clean integer casting for observed count columns (nullable Int64 if gaps exist)
    for col in ["receipt_count", "paid_receipt_count", "loyalty_redemption_count"]:
        if g[col].isna().any():
            g[col] = g[col].astype("Int64")
        else:
            g[col] = g[col].astype(int)

    return g.reset_index(drop=True)


def build_daily_features(
    daily_panel: pd.DataFrame,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build full multi-outlet daily feature table and split metadata."""
    required = {
        "outlet",
        "date",
        "daily_net_sales",
        "receipt_count",
        "paid_receipt_count",
        "loyalty_redemption_count",
        "daily_tax",
        "daily_collected",
    }
    missing_cols = required - set(daily_panel.columns)
    if missing_cols:
        raise ValueError(f"daily_panel missing required columns: {sorted(missing_cols)}")

    frames = []
    for outlet, grp in daily_panel.groupby("outlet", sort=True):
        frames.append(_compute_outlet_features(str(outlet), grp))

    features_df = pd.concat(frames, ignore_index=True)
    features_df = features_df.sort_values(["outlet", "date"]).reset_index(drop=True)

    split_meta = compute_split_boundaries(
        features_df["date"],
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
    )
    features_df["split"] = assign_split_label(features_df["date"], split_meta["boundaries"])

    # Round float monetary/stat columns to 4 decimals for clean CSV serialization
    float_cols = [
        "daily_net_sales",
        "daily_tax",
        "daily_collected",
        "avg_ticket_size",
        "sales_lag_1",
        "sales_lag_7",
        "sales_mean_7_past",
        "sales_std_7_past",
        "sales_lag_14",
        "sales_mean_14_past",
        "receipts_mean_7_past",
    ]
    for c in float_cols:
        features_df[c] = features_df[c].round(4)

    # Collect per-outlet coverage stats for split_metadata.json
    per_outlet_meta: dict[str, Any] = {}
    for outlet, grp in features_df.groupby("outlet", sort=True):
        split_counts = grp["split"].value_counts().to_dict()
        eligible_counts = grp.loc[grp["is_model_eligible"], "split"].value_counts().to_dict()
        ext_eligible_counts = grp.loc[grp["is_extended_eligible"], "split"].value_counts().to_dict()
        train_sales = grp.loc[
            (grp["split"] == "train") & (grp["day_status"] == "observed_sales"),
            "daily_net_sales",
        ]
        per_outlet_meta[str(outlet)] = {
            "total_days": int(len(grp)),
            "observed_days": int((grp["day_status"] == "observed_sales").sum()),
            "missing_or_closed_days": int((grp["day_status"] != "observed_sales").sum()),
            "split_total_days": {k: int(split_counts.get(k, 0)) for k in ("train", "valid", "test")},
            "split_core_eligible_days": {k: int(eligible_counts.get(k, 0)) for k in ("train", "valid", "test")},
            "split_extended_eligible_days": {k: int(ext_eligible_counts.get(k, 0)) for k in ("train", "valid", "test")},
            "train_p75_reference_idr": round(float(train_sales.quantile(0.75)), 4),
        }
    split_meta["per_outlet"] = per_outlet_meta

    return features_df[ORDERED_OUTPUT_COLS], split_meta


def build_single_day_features(
    history_df: pd.DataFrame,
    outlet: str,
    target_date: str | pd.Timestamp,
    cutoff_date: str | pd.Timestamp | None = None,
    require_extended: bool = False,
) -> dict[str, Any]:
    """Compute advance prediction features for one (outlet, target_date) from history.

    Shared interface for B (regression), C (classification), and D (Streamlit UI).
    Strictly enforces `cutoff_date < target_date` and validates historical availability.
    """
    valid_outlets = sorted(history_df["outlet"].dropna().astype(str).unique().tolist())
    if outlet not in valid_outlets:
        raise ValueError(f"Unknown outlet '{outlet}'. Valid outlets: {valid_outlets}")

    target_dt = pd.Timestamp(target_date).normalize()
    cutoff_dt = (target_dt - pd.Timedelta(days=1)) if cutoff_date is None else pd.Timestamp(cutoff_date).normalize()

    if cutoff_dt >= target_dt:
        raise ValueError(
            f"Data leakage guard triggered: cutoff_date ({cutoff_dt.date()}) "
            f"must be strictly earlier than target_date ({target_dt.date()})."
        )

    sub = history_df.loc[history_df["outlet"] == outlet, ["date", "daily_net_sales", "receipt_count"]].copy()
    sub["_dt"] = pd.to_datetime(sub["date"]).dt.normalize()
    sub = sub.loc[sub["_dt"] <= cutoff_dt].drop_duplicates(subset=["_dt"]).set_index("_dt").sort_index()

    def _lookup(day_offset: int, col: str) -> float:
        d = target_dt - pd.Timedelta(days=day_offset)
        if d in sub.index and pd.notna(sub.loc[d, col]):
            return float(sub.loc[d, col])
        return float("nan")

    win7_dates = pd.date_range(target_dt - pd.Timedelta(days=7), target_dt - pd.Timedelta(days=1), freq="D")
    win14_dates = pd.date_range(target_dt - pd.Timedelta(days=14), target_dt - pd.Timedelta(days=1), freq="D")

    win7_sales = sub.reindex(win7_dates)["daily_net_sales"].astype(float)
    win7_receipts = sub.reindex(win7_dates)["receipt_count"].astype(float)
    win14_sales = sub.reindex(win14_dates)["daily_net_sales"].astype(float)

    valid_days_7 = int(win7_sales.notna().sum())
    sales_mean_7 = float(win7_sales.mean()) if valid_days_7 == 7 else float("nan")
    sales_std_7 = float(win7_sales.std(ddof=1)) if valid_days_7 == 7 else float("nan")
    receipts_mean_7 = float(win7_receipts.mean()) if int(win7_receipts.notna().sum()) == 7 else float("nan")
    sales_mean_14 = float(win14_sales.mean()) if int(win14_sales.notna().sum()) == 14 else float("nan")

    weekday = int(target_dt.day_of_week)
    features = {
        "outlet": outlet,
        "date": target_dt.strftime("%Y-%m-%d"),
        "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
        "weekday": weekday,
        "month": int(target_dt.month),
        "is_weekend": int(weekday in (5, 6)),
        "day_of_month": int(target_dt.day),
        "sales_lag_1": round(_lookup(1, "daily_net_sales"), 4),
        "sales_lag_7": round(_lookup(7, "daily_net_sales"), 4),
        "sales_mean_7_past": round(sales_mean_7, 4) if not np.isnan(sales_mean_7) else float("nan"),
        "receipts_lag_1": _lookup(1, "receipt_count"),
        "receipts_lag_7": _lookup(7, "receipt_count"),
        "sales_std_7_past": round(sales_std_7, 4) if not np.isnan(sales_std_7) else float("nan"),
        "sales_lag_14": round(_lookup(14, "daily_net_sales"), 4),
        "sales_mean_14_past": round(sales_mean_14, 4) if not np.isnan(sales_mean_14) else float("nan"),
        "receipts_mean_7_past": round(receipts_mean_7, 4) if not np.isnan(receipts_mean_7) else float("nan"),
        "valid_days_7_past": valid_days_7,
    }

    required_cols = ALL_SAFE_FEATURE_COLS if require_extended else CORE_FEATURE_COLS
    missing_feats = [c for c in required_cols if pd.isna(features[c])]
    features["is_ready_for_prediction"] = len(missing_feats) == 0
    features["missing_required_features"] = missing_feats
    return features
