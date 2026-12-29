"""Phase 2 & 3 Main Pipeline: Reproducible Cleaning, Daily Aggregation & Feature Generation.

Reads untouched raw CSV files from data/raw/, executes auditable cleaning rules,
aggregates to outlet x date, constructs strictly leakage-free features with a
unified chronological train/valid/test split, and exports handoff artifacts for
Roles B (regression), C (classification), and D (Streamlit prototype).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Allow running both as `python code/prepare_data.py` and imported as module
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from feature_utils import (  # noqa: E402
    CURRENCY_UNIT,
    DATA_VERSION,
    build_daily_features,
)


ROOT_DIR = CODE_DIR.parent
RAW_TX_PATH = ROOT_DIR / "data" / "raw" / "Transactions.csv"
RAW_PROD_PATH = ROOT_DIR / "data" / "raw" / "Products.csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DAILY_FEATURES_PATH = PROCESSED_DIR / "daily_features.csv"
HOURLY_SUMMARY_PATH = PROCESSED_DIR / "hourly_summary.csv"

OUTPUTS_DIR = ROOT_DIR / "outputs"
CLEANING_SUMMARY_PATH = OUTPUTS_DIR / "cleaning_summary.json"
SPLIT_METADATA_PATH = OUTPUTS_DIR / "split_metadata.json"
PRODUCT_SUMMARY_PATH = OUTPUTS_DIR / "eda" / "tables" / "product_category_summary.csv"


def _step_record(
    step_id: str,
    title: str,
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    rationale: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "step_id": step_id,
        "title": title,
        "rows_before": int(len(df_before)),
        "rows_after": int(len(df_after)),
        "delta_rows": int(len(df_after) - len(df_before)),
        "net_sales_before": round(float(df_before["NetSales"].sum()), 4),
        "net_sales_after": round(float(df_after["NetSales"].sum()), 4),
        "delta_net_sales": round(float(df_after["NetSales"].sum() - df_before["NetSales"].sum()), 4),
        "rationale": rationale,
    }
    if extra:
        rec["details"] = extra
    return rec


def clean_transactions(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute rule-based, fully auditable cleaning on raw Transactions."""
    steps: list[dict[str, Any]] = []
    df = raw_df.copy()

    # Step 1: Trim strings & enforce explicit datetime/numeric types
    before = df.copy()
    for col in ["Outlet", "Date", "Time", "ReceiptNumber", "Items", "PaymentMethod"]:
        df[col] = df[col].astype(str).str.strip()
    df["NetSales"] = pd.to_numeric(df["NetSales"], errors="coerce")
    df["Tax"] = pd.to_numeric(df["Tax"], errors="coerce")
    df["TotalAmount"] = pd.to_numeric(df["TotalAmount"], errors="coerce")
    df["TotalItem"] = pd.to_numeric(df["TotalItem"], errors="coerce")
    df["UseLoyaltyCard"] = pd.to_numeric(df["UseLoyaltyCard"], errors="coerce").astype("Int64")

    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    invalid_mask = (
        ts.isna()
        | df["NetSales"].isna()
        | df["Tax"].isna()
        | df["TotalAmount"].isna()
        | df["Outlet"].isna()
        | df["ReceiptNumber"].isna()
    )
    df = df.loc[~invalid_mask].copy()
    ts = ts.loc[~invalid_mask]
    df["timestamp"] = ts
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["weekday"] = ts.dt.day_of_week.astype(int)
    df["hour"] = ts.dt.hour.astype(int)
    steps.append(
        _step_record(
            "S1_schema_and_datetime",
            "字段规范化、显式时间解析与空值检查",
            before,
            df,
            "按显式格式 %Y-%m-%d %H:%M:%S 解析交易当地时间戳，校验核心数值与主键字段无缺失。",
            {"invalid_rows_dropped": int(invalid_mask.sum())},
        )
    )

    # Step 2: Enforce uniqueness on (Outlet, ReceiptNumber) to prevent double-counting
    before = df.copy()
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    key_dups = int(df.duplicated(subset=["Outlet", "ReceiptNumber"]).sum())
    df = df.drop_duplicates(subset=["Outlet", "ReceiptNumber"], keep="first").copy()
    steps.append(
        _step_record(
            "S2_uniqueness_check",
            "主键 (Outlet, ReceiptNumber) 唯一性核验与去重",
            before,
            df,
            "确保每笔 POS 小票仅计入一次，杜绝商品展开或重复导入导致的金额重复累加。",
            {"exact_duplicates_dropped": exact_dups, "key_duplicates_dropped": key_dups},
        )
    )

    # Step 3: Accounting identity & negative-value check
    before = df.copy()
    accounting_err = ((df["NetSales"] + df["Tax"]) - df["TotalAmount"]).abs()
    bad_accounting_mask = (accounting_err > 0.05) | (df["NetSales"] < 0) | (df["Tax"] < 0) | (df["TotalAmount"] < 0)
    df = df.loc[~bad_accounting_mask].copy()
    steps.append(
        _step_record(
            "S3_accounting_and_sign",
            "会计勾稽关系 (NetSales + Tax == TotalAmount) 与负值核查",
            before,
            df,
            "核验每笔交易满足印尼 11% 增值税勾稽关系且不存在未说明负值；实测最大绝对误差为 0.0 IDR，无负值记录。",
            {
                "max_abs_accounting_error_idr": round(float(accounting_err.max()), 6),
                "rows_flagged_and_dropped": int(bad_accounting_mask.sum()),
            },
        )
    )

    # Step 4: Zero-sales semantic classification (DO NOT blindly delete!)
    before = df.copy()
    df["is_loyalty_redemption"] = (df["UseLoyaltyCard"] == 1) & (df["NetSales"] == 0)
    df["is_paid_transaction"] = df["NetSales"] > 0
    unexplained_zero_mask = (df["NetSales"] == 0) & (~df["is_loyalty_redemption"])
    # Retain all genuine loyalty redemptions; only drop unexplained corrupt zero rows (0 in V2)
    df = df.loc[~unexplained_zero_mask].copy()
    steps.append(
        _step_record(
            "S4_zero_sales_loyalty_tagging",
            "零元交易业务语义甄别与标记（保留会员兑换单）",
            before,
            df,
            "核验确认全部 1,733 笔 NetSales=0 订单与 UseLoyaltyCard=1 呈 100% 一一对应，属真实会员积分兑换单；"
            "予以保留并拆分标注 paid_receipt_count 与 loyalty_redemption_count，不歪曲净销售额且保留完整客单量信息。",
            {
                "loyalty_redemption_rows_retained": int(df["is_loyalty_redemption"].sum()),
                "paid_transaction_rows": int(df["is_paid_transaction"].sum()),
                "unexplained_zero_rows_dropped": int(unexplained_zero_mask.sum()),
            },
        )
    )

    # Step 5: Extreme-value audit (non-destructive verification)
    before = df.copy()
    max_tx_net = float(df["NetSales"].max())
    max_tx_total = float(df["TotalAmount"].max())
    steps.append(
        _step_record(
            "S5_extreme_value_audit",
            "单笔与单日极端值审计（非破坏性核验）",
            before,
            df,
            "最高单笔净销售额为 54,054.054 IDR（含税 60,000 IDR，对应 2 杯 30,000 IDR 大杯饮品），完全符合正常咖啡门店定价，"
            "不存在传感器/录入级极端脏值，因此不执行盲目删行或截断以保留真实经营高峰信号。",
            {
                "max_tx_net_sales_idr": round(max_tx_net, 4),
                "max_tx_total_amount_idr": round(max_tx_total, 4),
                "rows_removed_as_outliers": 0,
            },
        )
    )

    # Per-outlet before/after summary for D's UI
    per_outlet_summary: dict[str, Any] = {}
    for outlet, grp in df.groupby("Outlet", sort=True):
        raw_grp = raw_df.loc[raw_df["Outlet"].astype(str).str.strip() == outlet]
        per_outlet_summary[str(outlet)] = {
            "raw_rows": int(len(raw_grp)),
            "clean_rows": int(len(grp)),
            "paid_rows": int(grp["is_paid_transaction"].sum()),
            "loyalty_redemption_rows": int(grp["is_loyalty_redemption"].sum()),
            "loyalty_share_pct": round(float(grp["is_loyalty_redemption"].mean() * 100), 2),
            "raw_net_sales_idr": round(float(pd.to_numeric(raw_grp["NetSales"]).sum()), 4),
            "clean_net_sales_idr": round(float(grp["NetSales"].sum()), 4),
            "clean_total_amount_idr": round(float(grp["TotalAmount"].sum()), 4),
        }

    summary = {
        "data_version": DATA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "currency_unit": CURRENCY_UNIT,
        "raw_total_rows": int(len(raw_df)),
        "clean_total_rows": int(len(df)),
        "total_rows_dropped": int(len(raw_df) - len(df)),
        "paid_transactions": int(df["is_paid_transaction"].sum()),
        "loyalty_redemption_transactions": int(df["is_loyalty_redemption"].sum()),
        "raw_net_sales_sum_idr": round(float(pd.to_numeric(raw_df["NetSales"]).sum()), 4),
        "clean_net_sales_sum_idr": round(float(df["NetSales"].sum()), 4),
        "clean_tax_sum_idr": round(float(df["Tax"].sum()), 4),
        "clean_total_amount_sum_idr": round(float(df["TotalAmount"].sum()), 4),
        "reconciliation_diff_idr": round(
            float(df["NetSales"].sum() - pd.to_numeric(raw_df["NetSales"]).sum()), 6
        ),
        "steps": steps,
        "per_outlet": per_outlet_summary,
    }
    return df, summary


def build_hourly_summary(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Build compact outlet x weekday x hour aggregation for EDA & D's heatmap."""
    # Count unique active dates per (Outlet, weekday) so we can compute exact average per weekday-hour
    active_days_per_ow = (
        clean_df.groupby(["Outlet", "weekday"])["date"]
        .nunique()
        .rename("active_weekday_count")
        .reset_index()
    )
    hourly = (
        clean_df.groupby(["Outlet", "weekday", "hour"], as_index=False)
        .agg(
            total_net_sales=("NetSales", "sum"),
            total_collected=("TotalAmount", "sum"),
            receipt_count=("ReceiptNumber", "count"),
            paid_receipt_count=("is_paid_transaction", "sum"),
            loyalty_redemption_count=("is_loyalty_redemption", "sum"),
        )
        .merge(active_days_per_ow, on=["Outlet", "weekday"], how="left")
    )
    hourly["avg_net_sales_per_day"] = (hourly["total_net_sales"] / hourly["active_weekday_count"]).round(4)
    hourly["avg_receipts_per_day"] = (hourly["receipt_count"] / hourly["active_weekday_count"]).round(4)
    hourly["total_net_sales"] = hourly["total_net_sales"].round(4)
    hourly["total_collected"] = hourly["total_collected"].round(4)
    hourly = hourly.rename(columns={"Outlet": "outlet"})
    return hourly.sort_values(["outlet", "weekday", "hour"]).reset_index(drop=True)


def build_product_category_summary(clean_df: pd.DataFrame, prod_df: pd.DataFrame) -> pd.DataFrame:
    """Non-blocking exploratory summary linking parsed transaction items to Products.csv."""
    lookup: dict[str, tuple[str, str, float]] = {}
    for _, row in prod_df.iterrows():
        pname = str(row["ProductName"]).strip()
        var = str(row["Variant"]).strip()
        cat = str(row["Category"]).strip()
        price = float(row["Price"])
        key_base = re.sub(r"\s+", " ", pname.lower())
        if var and var != "-":
            key_full = re.sub(r"\s+", " ", f"{pname} ({var})".lower())
            lookup[key_full] = (pname, cat, price)
        lookup.setdefault(key_base, (pname, cat, price))

    records: list[dict[str, Any]] = []
    for outlet, items_str, is_paid in zip(
        clean_df["Outlet"], clean_df["Items"], clean_df["is_paid_transaction"]
    ):
        for tok in str(items_str).split(","):
            tok_clean = tok.strip()
            if not tok_clean:
                continue
            norm = re.sub(r"\s+", " ", tok_clean.lower())
            pname, cat, price = lookup.get(norm, (tok_clean, "Unmatched", 0.0))
            records.append(
                {
                    "outlet": outlet,
                    "product_name": pname,
                    "category": cat,
                    "catalog_price_idr": price,
                    "is_paid_order": int(is_paid),
                }
            )
    item_df = pd.DataFrame(records)
    summary = (
        item_df.groupby(["category", "product_name"], as_index=False)
        .agg(
            total_units=("is_paid_order", "count"),
            paid_units=("is_paid_order", "sum"),
            est_gross_catalog_value_idr=("catalog_price_idr", lambda s: float(s.sum())),
            shop001_units=("outlet", lambda s: int((s == "SHOP001").sum())),
            shop002_units=("outlet", lambda s: int((s == "SHOP002").sum())),
            shop003_units=("outlet", lambda s: int((s == "SHOP003").sum())),
        )
        .sort_values("total_units", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PRODUCT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw data from {RAW_TX_PATH} ...")
    raw_tx = pd.read_csv(RAW_TX_PATH)
    raw_prod = pd.read_csv(RAW_PROD_PATH)

    # Phase 2: Cleaning
    clean_tx, cleaning_summary = clean_transactions(raw_tx)

    # Export lightweight hourly summary for EDA & D
    hourly_df = build_hourly_summary(clean_tx)
    hourly_df.to_csv(HOURLY_SUMMARY_PATH, index=False, encoding="utf-8")

    # Export exploratory product summary
    prod_summary = build_product_category_summary(clean_tx, raw_prod)
    prod_summary.to_csv(PRODUCT_SUMMARY_PATH, index=False, encoding="utf-8")

    # Phase 3: Daily aggregation
    daily_panel = (
        clean_tx.groupby(["Outlet", "date"], as_index=False)
        .agg(
            daily_net_sales=("NetSales", "sum"),
            receipt_count=("ReceiptNumber", "count"),
            paid_receipt_count=("is_paid_transaction", "sum"),
            loyalty_redemption_count=("is_loyalty_redemption", "sum"),
            daily_tax=("Tax", "sum"),
            daily_collected=("TotalAmount", "sum"),
        )
        .rename(columns={"Outlet": "outlet"})
    )

    # Leakage-free feature engineering & unified time split
    daily_features, split_meta = build_daily_features(daily_panel, train_ratio=0.70, valid_ratio=0.15)
    daily_features.to_csv(DAILY_FEATURES_PATH, index=False, encoding="utf-8")

    # Record daily reconciliation check inside cleaning_summary
    daily_sum = float(daily_features["daily_net_sales"].sum())
    tx_sum = float(clean_tx["NetSales"].sum())
    cleaning_summary["daily_aggregation_reconciliation"] = {
        "daily_rows": int(len(daily_features)),
        "clean_tx_net_sales_sum_idr": round(tx_sum, 4),
        "daily_net_sales_sum_idr": round(daily_sum, 4),
        "abs_diff_idr": round(abs(daily_sum - tx_sum), 6),
        "reconciled": abs(daily_sum - tx_sum) < 1e-2,
    }

    CLEANING_SUMMARY_PATH.write_text(
        json.dumps(cleaning_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    SPLIT_METADATA_PATH.write_text(
        json.dumps(split_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 72)
    print("PHASE 2 & 3 DATA PREPARATION COMPLETE")
    print("=" * 72)
    print(f"Clean transactions : {len(clean_tx):,} rows (paid={cleaning_summary['paid_transactions']:,}, loyalty={cleaning_summary['loyalty_redemption_transactions']:,})")
    print(f"Daily feature table: {len(daily_features):,} rows x {daily_features.shape[1]} cols -> {DAILY_FEATURES_PATH}")
    print(f"Hourly summary     : {len(hourly_df):,} rows -> {HOURLY_SUMMARY_PATH}")
    b = split_meta["boundaries"]
    print(
        f"Global time splits : train={b['train_start']}..{b['train_end']} ({split_meta['day_counts']['train']}d) | "
        f"valid={b['valid_start']}..{b['valid_end']} ({split_meta['day_counts']['valid']}d) | "
        f"test={b['test_start']}..{b['test_end']} ({split_meta['day_counts']['test']}d)"
    )
    print(f"Reconciliation diff: {abs(daily_sum - tx_sum):.6f} IDR")
    print(f"Core eligible rows : {int(daily_features['is_model_eligible'].sum())}/{len(daily_features)}")
    print(f"Ext  eligible rows : {int(daily_features['is_extended_eligible'].sum())}/{len(daily_features)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
