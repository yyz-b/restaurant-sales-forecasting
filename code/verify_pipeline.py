"""Automated Verification & Anti-Leakage Test Suite for Role A Data Pipeline.

Exits with code 0 if and only if ALL 8 integrity, reconciliation, anti-leakage,
online/offline parity, and repository size checks pass.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from feature_utils import (  # noqa: E402
    ALL_SAFE_FEATURE_COLS,
    CORE_FEATURE_COLS,
    ORDERED_OUTPUT_COLS,
    TARGET_COL,
    build_daily_features,
    build_single_day_features,
)


ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
MANIFEST_PATH = DATA_DIR / "source_manifest.json"
RAW_TX_PATH = DATA_DIR / "raw" / "Transactions.csv"
DAILY_FEATURES_PATH = DATA_DIR / "processed" / "daily_features.csv"
HOURLY_SUMMARY_PATH = DATA_DIR / "processed" / "hourly_summary.csv"
SPLIT_META_PATH = ROOT_DIR / "outputs" / "split_metadata.json"
CLEANING_SUMMARY_PATH = ROOT_DIR / "outputs" / "cleaning_summary.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_raw_immutability() -> str:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        rel_path = entry.get("path") or entry.get("relative_path")
        expected_bytes = entry.get("bytes") if "bytes" in entry else entry.get("size_bytes")
        p = ROOT_DIR / rel_path
        assert p.exists(), f"Missing raw file: {p}"
        assert p.stat().st_size == expected_bytes, f"Size changed for {p.name}"
        actual_sha = sha256_file(p)
        assert actual_sha.lower() == entry["sha256"].lower(), f"SHA-256 mismatch for {p.name}"
    return "Raw CSV files untouched & SHA-256 verified against source_manifest.json"


def test_2_schema_and_primary_key(df: pd.DataFrame) -> str:
    assert list(df.columns) == ORDERED_OUTPUT_COLS, f"Column mismatch: {list(df.columns)}"
    assert not df[["outlet", "date"]].isna().any().any(), "Null values found in primary key"
    assert not df.duplicated(subset=["outlet", "date"]).any(), "Duplicate (outlet, date) rows found"

    for outlet, grp in df.groupby("outlet"):
        dates = pd.to_datetime(grp["date"])
        assert dates.is_monotonic_increasing, f"{outlet} dates are not strictly sorted"
        diffs = dates.diff().dropna().dt.days
        assert (diffs == 1).all(), f"{outlet} calendar index is not continuous 1-day steps"
    return f"Schema matches contract ({len(df.columns)} cols), ({len(df)} rows) unique & continuous per outlet"


def test_3_monetary_reconciliation(df: pd.DataFrame) -> str:
    raw_tx = pd.read_csv(RAW_TX_PATH)
    raw_sum = float(raw_tx["NetSales"].sum())
    daily_sum = float(df[TARGET_COL].sum())
    abs_err = abs(daily_sum - raw_sum)
    assert abs_err < 1e-2, f"Global NetSales reconciliation error too large: {abs_err}"

    # Also verify per-outlet reconciliation
    raw_by_outlet = raw_tx.groupby("Outlet")["NetSales"].sum()
    daily_by_outlet = df.groupby("outlet")[TARGET_COL].sum()
    for outlet in raw_by_outlet.index:
        err_o = abs(float(daily_by_outlet[outlet]) - float(raw_by_outlet[outlet]))
        assert err_o < 1e-2, f"Outlet {outlet} NetSales reconciliation error: {err_o}"

    # Verify receipt counts reconcile
    assert int(df["receipt_count"].sum()) == len(raw_tx), "Total receipt_count mismatch"
    assert int(df["paid_receipt_count"].sum() + df["loyalty_redemption_count"].sum()) == len(raw_tx), (
        "paid_receipt_count + loyalty_redemption_count != receipt_count"
    )
    return f"Exact reconciliation passed (global diff={abs_err:.6f} IDR, receipts={len(raw_tx):,})"


def test_4_exact_calendar_lag_alignment(df: pd.DataFrame) -> str:
    checked = 0
    for outlet, grp in df.groupby("outlet"):
        g = grp.copy()
        g["_dt"] = pd.to_datetime(g["date"])
        by_date = g.set_index("_dt")
        for dt, row in by_date.iterrows():
            d1 = dt - pd.Timedelta(days=1)
            d7 = dt - pd.Timedelta(days=7)
            d14 = dt - pd.Timedelta(days=14)
            if d1 in by_date.index:
                assert np.isclose(row["sales_lag_1"], by_date.loc[d1, TARGET_COL], atol=1e-4)
                assert np.isclose(row["receipts_lag_1"], by_date.loc[d1, "receipt_count"], atol=1e-4)
            else:
                assert pd.isna(row["sales_lag_1"])

            if d7 in by_date.index:
                assert np.isclose(row["sales_lag_7"], by_date.loc[d7, TARGET_COL], atol=1e-4)
                assert np.isclose(row["receipts_lag_7"], by_date.loc[d7, "receipt_count"], atol=1e-4)
                win7 = by_date.loc[pd.date_range(d7, d1, freq="D"), TARGET_COL]
                assert np.isclose(row["sales_mean_7_past"], win7.mean(), atol=1e-3)
                assert np.isclose(row["sales_std_7_past"], win7.std(ddof=1), atol=1e-3)
                checked += 1
            else:
                assert pd.isna(row["sales_lag_7"])
                assert pd.isna(row["sales_mean_7_past"])

            if d14 in by_date.index:
                assert np.isclose(row["sales_lag_14"], by_date.loc[d14, TARGET_COL], atol=1e-4)
            else:
                assert pd.isna(row["sales_lag_14"])
    return f"All {checked} calendar-aligned lag & rolling windows verified against exact date offsets"


def test_5_perturbation_anti_leakage(df: pd.DataFrame) -> str:
    """Gold-standard anti-leakage test: perturb future sales and prove <= t features are invariant."""
    base_panel = df[
        [
            "outlet",
            "date",
            "daily_net_sales",
            "receipt_count",
            "paid_receipt_count",
            "loyalty_redemption_count",
            "daily_tax",
            "daily_collected",
        ]
    ].copy()
    orig_feats, _ = build_daily_features(base_panel)

    perturb_date = "2025-08-25"  # inside test split
    perturbed_panel = base_panel.copy()
    mask = (perturbed_panel["outlet"] == "SHOP001") & (perturbed_panel["date"] == perturb_date)
    perturbed_panel.loc[mask, "daily_net_sales"] *= 100.0
    perturbed_panel.loc[mask, "receipt_count"] *= 100

    new_feats, _ = build_daily_features(perturbed_panel)

    # All rows with date <= perturb_date MUST have 100% identical safe features!
    same_or_earlier = orig_feats["date"] <= perturb_date
    for col in ALL_SAFE_FEATURE_COLS:
        a = orig_feats.loc[same_or_earlier, col].to_numpy(dtype=float)
        b = new_feats.loc[same_or_earlier, col].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, atol=1e-9), f"LEAKAGE DETECTED in feature '{col}'!"

    # Also verify other outlets are completely untouched for ALL dates
    other_outlets = orig_feats["outlet"] != "SHOP001"
    for col in ALL_SAFE_FEATURE_COLS:
        a = orig_feats.loc[other_outlets, col].to_numpy(dtype=float)
        b = new_feats.loc[other_outlets, col].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, atol=1e-9), f"Cross-outlet leakage in '{col}'!"

    # And verify t+1 for SHOP001 DOES reflect the perturbation in sales_lag_1
    next_day = (orig_feats["outlet"] == "SHOP001") & (orig_feats["date"] == "2025-08-26")
    assert not np.isclose(
        orig_feats.loc[next_day, "sales_lag_1"].iloc[0],
        new_feats.loc[next_day, "sales_lag_1"].iloc[0],
    ), "Expected t+1 sales_lag_1 to change after perturbing t"
    return f"Perturbation test passed: perturbing {perturb_date} causes ZERO leakage to <=t features or other outlets"


def test_6_split_boundaries_and_guard(df: pd.DataFrame) -> str:
    meta = json.loads(SPLIT_META_PATH.read_text(encoding="utf-8"))
    b = meta["boundaries"]
    assert b["train_start"] <= b["train_end"] < b["valid_start"] <= b["valid_end"] < b["test_start"] <= b["test_end"]

    # Every outlet must share identical date boundaries
    for outlet, grp in df.groupby("outlet"):
        tr = grp.loc[grp["split"] == "train", "date"]
        va = grp.loc[grp["split"] == "valid", "date"]
        te = grp.loc[grp["split"] == "test", "date"]
        assert tr.min() == b["train_start"] and tr.max() == b["train_end"], f"{outlet} train boundary mismatch"
        assert va.min() == b["valid_start"] and va.max() == b["valid_end"], f"{outlet} valid boundary mismatch"
        assert te.min() == b["test_start"] and te.max() == b["test_end"], f"{outlet} test boundary mismatch"
        # All valid and test rows must be 100% eligible for both core and extended models
        assert grp.loc[grp["split"].isin(["valid", "test"]), "is_model_eligible"].all()
        assert grp.loc[grp["split"].isin(["valid", "test"]), "is_extended_eligible"].all()

    # Verify leakage guard raises ValueError when cutoff_date >= target_date
    raised = False
    try:
        build_single_day_features(df, "SHOP001", target_date="2025-09-01", cutoff_date="2025-09-01")
    except ValueError:
        raised = True
    assert raised, "build_single_day_features failed to reject cutoff_date == target_date"

    # Verify unknown outlet guard
    raised_outlet = False
    try:
        build_single_day_features(df, "SHOP999", target_date="2025-09-01")
    except ValueError:
        raised_outlet = True
    assert raised_outlet, "build_single_day_features failed to reject unknown outlet"

    return (
        f"Global splits strictly isolated & shared across 3 outlets "
        f"(train={meta['day_counts']['train']}d, valid={meta['day_counts']['valid']}d, test={meta['day_counts']['test']}d)"
    )


def test_7_online_offline_parity(df: pd.DataFrame) -> str:
    """Confirm build_single_day_features() matches daily_features.csv exactly for D's UI."""
    sample_dates = ["2025-07-15", "2025-08-21", "2025-09-30"]
    checked = 0
    for outlet in ["SHOP001", "SHOP002", "SHOP003"]:
        for dt in sample_dates:
            offline = df.loc[(df["outlet"] == outlet) & (df["date"] == dt)].iloc[0]
            online = build_single_day_features(df, outlet=outlet, target_date=dt, require_extended=True)
            assert online["is_ready_for_prediction"] is True
            for col in ALL_SAFE_FEATURE_COLS:
                assert np.isclose(float(online[col]), float(offline[col]), atol=1e-4), (
                    f"Online/offline mismatch for {outlet} {dt} {col}: {online[col]} vs {offline[col]}"
                )
            checked += 1

    # Also test insufficient-history case (early date)
    early = build_single_day_features(df, outlet="SHOP001", target_date="2025-01-05")
    assert early["is_ready_for_prediction"] is False
    assert "sales_lag_7" in early["missing_required_features"]
    return f"Online/offline feature parity 100% verified across {checked} (outlet, date) cases + insufficient-history guard"


def test_8_data_directory_size() -> str:
    total_bytes = sum(p.stat().st_size for p in DATA_DIR.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    limit_bytes = 10 * 1000 * 1000  # strict 10 MB decimal limit
    assert total_bytes < limit_bytes, f"data/ size {total_bytes:,} exceeds 10 MB limit!"
    return f"data/ directory size = {total_bytes:,} bytes ({total_mb:.2f} MiB / {total_bytes/1e6:.2f} MB < 10 MB limit)"


def main() -> int:
    df = pd.read_csv(DAILY_FEATURES_PATH)
    tests = [
        ("T1 Raw Data Immutability", lambda: test_1_raw_immutability()),
        ("T2 Schema & Primary Key", lambda: test_2_schema_and_primary_key(df)),
        ("T3 Monetary & Receipt Reconciliation", lambda: test_3_monetary_reconciliation(df)),
        ("T4 Exact Calendar Lag Alignment", lambda: test_4_exact_calendar_lag_alignment(df)),
        ("T5 Perturbation Anti-Leakage Test", lambda: test_5_perturbation_anti_leakage(df)),
        ("T6 Split Boundaries & Guardrails", lambda: test_6_split_boundaries_and_guard(df)),
        ("T7 Online/Offline Inference Parity", lambda: test_7_online_offline_parity(df)),
        ("T8 Data Directory Size (<10 MB)", lambda: test_8_data_directory_size()),
    ]

    print("=" * 76)
    print("AUTOMATED DATA PIPELINE VERIFICATION SUITE")
    print("=" * 76)
    for name, fn in tests:
        msg = fn()
        print(f"[PASS] {name}: {msg}")
    print("=" * 76)
    print("ALL 8 VERIFICATION CHECKS PASSED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
