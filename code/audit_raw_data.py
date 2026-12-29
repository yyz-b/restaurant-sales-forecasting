"""Phase 1: Comprehensive Raw Data Verification & Profiling.

Audits data/raw/Transactions.csv and data/raw/Products.csv without modifying
raw bytes. Outputs structured diagnostics to outputs/data_audit_report.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
MANIFEST_PATH = ROOT_DIR / "data" / "source_manifest.json"
OUT_PATH = ROOT_DIR / "outputs" / "data_audit_report.json"

TX_PATH = RAW_DIR / "Transactions.csv"
PROD_PATH = RAW_DIR / "Products.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest() -> dict[str, object]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results = {}
    for entry in manifest.get("files", []):
        rel_path = entry.get("path") or entry.get("relative_path")
        expected_bytes = entry.get("bytes") if "bytes" in entry else entry.get("size_bytes")
        p = ROOT_DIR / rel_path
        actual_size = p.stat().st_size
        actual_sha = sha256_file(p)
        results[entry["filename"]] = {
            "exists": p.exists(),
            "size_bytes": actual_size,
            "size_matches_manifest": actual_size == expected_bytes,
            "sha256_matches_manifest": actual_sha.lower() == entry["sha256"].lower(),
        }
    return results


def audit_date_gaps(df: pd.DataFrame) -> dict[str, object]:
    parsed_dates = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    valid = df.loc[parsed_dates.notna()].copy()
    valid["_dt"] = parsed_dates.loc[parsed_dates.notna()]

    global_min = valid["_dt"].min()
    global_max = valid["_dt"].max()
    global_cal = pd.date_range(global_min, global_max, freq="D")

    per_outlet: dict[str, object] = {}
    missing_sets: dict[str, set[str]] = {}
    for outlet, grp in valid.groupby("Outlet"):
        omin = grp["_dt"].min()
        omax = grp["_dt"].max()
        ocal = pd.date_range(omin, omax, freq="D")
        present_dates = set(grp["_dt"].dt.strftime("%Y-%m-%d"))
        missing_in_own = sorted(set(ocal.strftime("%Y-%m-%d")) - present_dates)
        missing_in_global = sorted(set(global_cal.strftime("%Y-%m-%d")) - present_dates)
        missing_sets[str(outlet)] = set(missing_in_global)
        per_outlet[str(outlet)] = {
            "row_count": int(len(grp)),
            "min_date": omin.strftime("%Y-%m-%d"),
            "max_date": omax.strftime("%Y-%m-%d"),
            "own_calendar_days": int(len(ocal)),
            "observed_active_days": int(len(present_dates)),
            "missing_days_within_own_span": len(missing_in_own),
            "missing_dates_within_own_span": missing_in_own,
            "missing_days_within_global_span": len(missing_in_global),
            "missing_dates_within_global_span": missing_in_global,
        }

    all_outlets_missing = sorted(set.intersection(*missing_sets.values())) if missing_sets else []
    any_outlet_missing = sorted(set.union(*missing_sets.values())) if missing_sets else []
    return {
        "global_min_date": global_min.strftime("%Y-%m-%d"),
        "global_max_date": global_max.strftime("%Y-%m-%d"),
        "global_calendar_days": int(len(global_cal)),
        "all_outlets_simultaneously_missing_count": len(all_outlets_missing),
        "all_outlets_simultaneously_missing_dates": all_outlets_missing,
        "any_outlet_missing_count": len(any_outlet_missing),
        "per_outlet": per_outlet,
    }


def normalize_item_name(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def audit_products_match(tx: pd.DataFrame, prod: pd.DataFrame) -> dict[str, object]:
    # Build canonical product lookup names from Products.csv
    catalog_names: set[str] = set()
    for _, row in prod.iterrows():
        pname = str(row["ProductName"]).strip()
        var = str(row["Variant"]).strip()
        catalog_names.add(normalize_item_name(pname))
        if var and var != "-":
            catalog_names.add(normalize_item_name(f"{pname} ({var})"))

    # Parse comma-separated items (heuristic check only, non-blocking)
    total_tokens = 0
    matched_tokens = 0
    unmatched_counts: dict[str, int] = {}
    mismatch_item_count_rows = 0

    for items_str, total_item in zip(tx["Items"].fillna(""), tx["TotalItem"]):
        tokens = [t.strip() for t in str(items_str).split(",") if t.strip()]
        if pd.notna(total_item) and len(tokens) != int(total_item):
            mismatch_item_count_rows += 1
        for tok in tokens:
            total_tokens += 1
            norm = normalize_item_name(tok)
            if norm in catalog_names:
                matched_tokens += 1
            else:
                unmatched_counts[tok] = unmatched_counts.get(tok, 0) + 1

    top_unmatched = sorted(unmatched_counts.items(), key=lambda kv: kv[1], reverse=True)[:15]
    return {
        "products_rows": int(len(prod)),
        "unique_product_names": int(prod["ProductName"].nunique()),
        "categories": prod["Category"].value_counts(dropna=False).to_dict(),
        "zero_price_products": prod.loc[prod["Price"] <= 0, ["ProductId", "ProductName", "Category", "Price"]].to_dict(orient="records"),
        "total_parsed_item_tokens": total_tokens,
        "exact_normalized_matched_tokens": matched_tokens,
        "token_match_rate": round(matched_tokens / total_tokens, 4) if total_tokens else 0.0,
        "rows_where_comma_split_differs_from_TotalItem": mismatch_item_count_rows,
        "top_15_unmatched_tokens": [{"token": k, "count": v} for k, v in top_unmatched],
    }


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest_check = check_manifest()

    # Load raw CSVs preserving strings first for format audits
    tx_raw = pd.read_csv(TX_PATH, dtype=str, keep_default_na=True)
    tx = pd.read_csv(TX_PATH)
    prod = pd.read_csv(PROD_PATH)

    # 1. Basic schema & missingness
    tx_missing = tx.isna().sum().to_dict()
    prod_missing = prod.isna().sum().to_dict()

    # Whitespace anomalies on string columns
    whitespace_issues = {}
    for col in tx_raw.columns:
        s = tx_raw[col].dropna()
        has_ws = int((s != s.str.strip()).sum())
        if has_ws > 0:
            whitespace_issues[col] = has_ws

    # 2. Date & Time format compliance
    date_iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    time_hms_re = re.compile(r"^\d{2}:\d{2}:\d{2}$")
    bad_date_fmt = int((~tx_raw["Date"].fillna("").str.match(date_iso_re)).sum())
    bad_time_fmt = int((~tx_raw["Time"].fillna("").str.match(time_hms_re)).sum())
    parsed_dt = pd.to_datetime(tx["Date"] + " " + tx["Time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    invalid_datetime_rows = int(parsed_dt.isna().sum())

    # 3. Uniqueness on (Outlet, ReceiptNumber) and ReceiptNumber alone
    exact_dup_rows = int(tx.duplicated(keep=False).sum())
    exact_dup_excess = int(tx.duplicated(keep="first").sum())
    key_dup_mask = tx.duplicated(subset=["Outlet", "ReceiptNumber"], keep=False)
    key_dup_rows = int(key_dup_mask.sum())
    key_dup_unique_keys = int(tx.loc[key_dup_mask, ["Outlet", "ReceiptNumber"]].drop_duplicates().shape[0])
    receipt_only_dup_rows = int(tx.duplicated(subset=["ReceiptNumber"], keep=False).sum())

    dup_samples = (
        tx.loc[key_dup_mask]
        .sort_values(["Outlet", "ReceiptNumber", "Date", "Time"])
        .head(20)
        .to_dict(orient="records")
    )

    # 4. Monetary & accounting identity
    diff = (tx["NetSales"] + tx["Tax"]) - tx["TotalAmount"]
    abs_diff = diff.abs()
    accounting = {
        "net_sales_sum": round(float(tx["NetSales"].sum()), 4),
        "tax_sum": round(float(tx["Tax"].sum()), 4),
        "total_amount_sum": round(float(tx["TotalAmount"].sum()), 4),
        "max_abs_diff_net_plus_tax_minus_total": round(float(abs_diff.max()), 6),
        "rows_with_abs_diff_gt_0_01": int((abs_diff > 0.01).sum()),
        "rows_with_abs_diff_gt_1_00": int((abs_diff > 1.0).sum()),
        "tax_rate_quantiles": {
            str(q): round(float(v), 6)
            for q, v in (tx.loc[tx["NetSales"] > 0, "Tax"] / tx.loc[tx["NetSales"] > 0, "NetSales"])
            .quantile([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
            .items()
        },
        "diff_gt_1_samples": tx.loc[abs_diff > 1.0].head(10).to_dict(orient="records"),
    }

    # 5. Zero, negative, and extreme values
    numeric_cols = ["NetSales", "Tax", "TotalAmount", "TotalItem"]
    numeric_audit = {}
    for col in numeric_cols:
        s = tx[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        upper_iqr = q3 + 1.5 * iqr
        numeric_audit[col] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "p25": float(q1),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 4),
            "p75": float(q3),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "p995": float(s.quantile(0.995)),
            "max": float(s.max()),
            "count_lt_0": int((s < 0).sum()),
            "count_eq_0": int((s == 0).sum()),
            "count_gt_upper_iqr": int((s > upper_iqr).sum()),
            "upper_iqr_threshold": round(float(upper_iqr), 4),
        }

    zero_or_neg_samples = (
        tx.loc[(tx["NetSales"] <= 0) | (tx["TotalAmount"] <= 0) | (tx["Tax"] < 0) | (tx["TotalItem"] <= 0)]
        .head(25)
        .to_dict(orient="records")
    )
    top_sales_samples = (
        tx.sort_values("NetSales", ascending=False)
        .head(15)[["Outlet", "Date", "Time", "NetSales", "Tax", "TotalAmount", "ReceiptNumber", "TotalItem", "PaymentMethod"]]
        .to_dict(orient="records")
    )

    # 6. Date gaps
    date_gaps = audit_date_gaps(tx)

    # 7. Categorical distributions & business-rule diagnostics
    loyalty_zero_crosstab = {
        "net_sales_eq_0_and_loyalty_1": int(((tx["NetSales"] == 0) & (tx["UseLoyaltyCard"] == 1)).sum()),
        "net_sales_eq_0_and_loyalty_0": int(((tx["NetSales"] == 0) & (tx["UseLoyaltyCard"] == 0)).sum()),
        "net_sales_gt_0_and_loyalty_1": int(((tx["NetSales"] > 0) & (tx["UseLoyaltyCard"] == 1)).sum()),
        "net_sales_gt_0_and_loyalty_0": int(((tx["NetSales"] > 0) & (tx["UseLoyaltyCard"] == 0)).sum()),
        "zero_sales_payment_methods": tx.loc[tx["NetSales"] == 0, "PaymentMethod"].value_counts().to_dict(),
        "zero_sales_by_outlet": tx.loc[tx["NetSales"] == 0, "Outlet"].value_counts().to_dict(),
    }
    receipt_pattern_invalid = int((~tx["ReceiptNumber"].str.match(r"^SHOP00[123][A-Z]{3}25\d{5}$")).sum())
    non_thousand_total_amount = int(((tx["TotalAmount"] < 0) | (tx["TotalAmount"] % 1000 != 0)).sum())
    catalog_typo_count = int(tx["Items"].str.contains("Houesblend", na=False).sum())

    categorical = {
        "Outlet": tx["Outlet"].value_counts(dropna=False).to_dict(),
        "PaymentMethod": tx["PaymentMethod"].value_counts(dropna=False).to_dict(),
        "UseLoyaltyCard": tx["UseLoyaltyCard"].value_counts(dropna=False).to_dict(),
        "loyalty_zero_sales_crosstab": loyalty_zero_crosstab,
        "receipt_pattern_invalid_rows": receipt_pattern_invalid,
        "non_thousand_total_amount_rows": non_thousand_total_amount,
        "catalog_typo_houesblend_rows": catalog_typo_count,
        "hour_range": {
            "min_hour": int(parsed_dt.dt.hour.min()),
            "max_hour": int(parsed_dt.dt.hour.max()),
            "hourly_counts": {int(k): int(v) for k, v in parsed_dt.dt.hour.value_counts().sort_index().items()},
        },
    }

    # 8. Products match check
    products_audit = audit_products_match(tx, prod)

    report = {
        "manifest_verification": manifest_check,
        "transactions_shape": {"rows": int(tx.shape[0]), "cols": int(tx.shape[1]), "columns": list(tx.columns)},
        "products_shape": {"rows": int(prod.shape[0]), "cols": int(prod.shape[1]), "columns": list(prod.columns)},
        "missing_values": {"transactions": tx_missing, "products": prod_missing},
        "whitespace_issues": whitespace_issues,
        "datetime_format_audit": {
            "non_iso_date_rows": bad_date_fmt,
            "non_hms_time_rows": bad_time_fmt,
            "invalid_datetime_rows": invalid_datetime_rows,
        },
        "uniqueness_audit": {
            "exact_duplicate_rows_involved": exact_dup_rows,
            "exact_duplicate_excess_rows": exact_dup_excess,
            "outlet_receipt_dup_rows_involved": key_dup_rows,
            "outlet_receipt_dup_unique_keys": key_dup_unique_keys,
            "receipt_only_dup_rows_involved": receipt_only_dup_rows,
            "outlet_receipt_dup_samples": dup_samples,
        },
        "accounting_identity": accounting,
        "numeric_audit": numeric_audit,
        "zero_or_neg_samples": zero_or_neg_samples,
        "top_15_net_sales_transactions": top_sales_samples,
        "date_coverage_and_gaps": date_gaps,
        "categorical_distributions": categorical,
        "products_audit": products_audit,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print concise readable summary
    print("=" * 72)
    print("PHASE 1 RAW DATA AUDIT SUMMARY")
    print("=" * 72)
    print(f"Transactions: {tx.shape[0]:,} rows x {tx.shape[1]} cols | Missing total: {sum(tx_missing.values())}")
    print(f"Products:     {prod.shape[0]:,} rows x {prod.shape[1]} cols | Missing total: {sum(prod_missing.values())}")
    print(f"Outlets:      {categorical['Outlet']}")
    print(f"Date range:   {date_gaps['global_min_date']} -> {date_gaps['global_max_date']} ({date_gaps['global_calendar_days']} calendar days)")
    print(f"Datetime fmt: bad_date={bad_date_fmt}, bad_time={bad_time_fmt}, invalid_dt={invalid_datetime_rows}")
    print(f"Duplicates:   exact_excess={exact_dup_excess}, (Outlet,ReceiptNumber) dup_keys={key_dup_unique_keys} (rows={key_dup_rows})")
    print(f"Accounting:   max|NetSales+Tax-TotalAmount| = {accounting['max_abs_diff_net_plus_tax_minus_total']} | rows>0.01: {accounting['rows_with_abs_diff_gt_0_01']}")
    print(f"NetSales:     min={numeric_audit['NetSales']['min']}, eq0={numeric_audit['NetSales']['count_eq_0']}, lt0={numeric_audit['NetSales']['count_lt_0']}, max={numeric_audit['NetSales']['max']}")
    print(f"TotalAmount:  min={numeric_audit['TotalAmount']['min']}, eq0={numeric_audit['TotalAmount']['count_eq_0']}, lt0={numeric_audit['TotalAmount']['count_lt_0']}, max={numeric_audit['TotalAmount']['max']}")
    print(f"TotalItem:    min={numeric_audit['TotalItem']['min']}, eq0={numeric_audit['TotalItem']['count_eq_0']}, lt0={numeric_audit['TotalItem']['count_lt_0']}, max={numeric_audit['TotalItem']['max']}")
    print(f"All-outlet missing dates ({date_gaps['all_outlets_simultaneously_missing_count']}): {date_gaps['all_outlets_simultaneously_missing_dates']}")
    for o, info in date_gaps["per_outlet"].items():
        print(
            f"  {o}: {info['min_date']}..{info['max_date']} | active={info['observed_active_days']}/{info['own_calendar_days']} "
            f"| missing_in_own={info['missing_days_within_own_span']} | missing_in_global={info['missing_days_within_global_span']}"
        )
    print(f"Products text token match rate: {products_audit['token_match_rate']*100:.2f}% ({products_audit['exact_normalized_matched_tokens']}/{products_audit['total_parsed_item_tokens']})")
    print(f"Full JSON report written to: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
