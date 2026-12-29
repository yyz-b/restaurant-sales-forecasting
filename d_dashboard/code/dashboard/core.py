"""Read-only source loading; no training, imputation, or in-place source edits."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = APP_ROOT.parent / "data"
DEFAULT_HANDOFF = APP_ROOT / "handoff"
WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


class InputError(ValueError):
    pass


def verified_raw_bytes(path, expected):
    """Accept Git's LF checkout only if restoring CRLF yields the published hash."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() == expected:
        return data
    if b"\r" not in data:
        original = data.replace(b"\n", b"\r\n")
        if sha256(original).hexdigest() == expected:
            return original
    raise InputError(f"{Path(path).name} 与交付版本不符，请检查原始数据。")


@dataclass
class Dataset:
    transactions: pd.DataFrame
    products: pd.DataFrame
    daily: pd.DataFrame
    quality: dict
    manifest: dict


def signature(directory):
    directory = Path(directory)
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                 for p in sorted(directory.rglob("*")) if p.is_file()
                 and p.suffix in {".csv", ".json"}) if directory.is_dir() else ()


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise InputError(f"{Path(path).name} 顶层必须为 JSON 对象。")
        return value
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise InputError(f"无法读取 {Path(path).name}：{error}") from error


def read_csv(path, required):
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, ValueError) as error:
        raise InputError(f"无法读取 {Path(path).name}：{error}") from error
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise InputError(f"{Path(path).name} 缺少字段：{', '.join(missing)}")
    if frame.empty:
        raise InputError(f"{Path(path).name} 没有数据记录。")
    return frame


def load_dataset(data_dir):
    root = Path(data_dir).expanduser().resolve()
    raw = root / "raw" if (root / "raw").is_dir() else root
    tx = read_csv(raw / "Transactions.csv", ["Outlet", "Date", "Time", "NetSales", "ReceiptNumber"])
    products = read_csv(raw / "Products.csv", ["ProductId", "ProductName", "Category", "Price"])
    quality = {
        "raw_rows": len(tx), "missing_cells": int(tx.isna().sum().sum()),
        "duplicate_receipts": int(tx.duplicated(["Outlet", "ReceiptNumber"]).sum()),
        "missing_by_column": {c: int(n) for c, n in tx.isna().sum().items()},
    }
    tx = tx.copy()
    tx["Date"] = pd.to_datetime(tx["Date"], format="%Y-%m-%d", errors="coerce").dt.normalize()
    tx["NetSales"] = pd.to_numeric(tx["NetSales"], errors="coerce")
    invalid = (tx["Date"].isna() | ~np.isfinite(tx["NetSales"]) | tx["Outlet"].isna())
    quality["unusable_rows"] = int(invalid.sum())
    quality["zero_sales_rows"] = int(tx["NetSales"].eq(0).sum())
    quality["negative_sales_rows"] = int(tx["NetSales"].lt(0).sum())
    tx = tx.loc[~invalid].copy()
    if tx.empty:
        raise InputError("没有可展示的有效日期、门店和销售金额记录。")
    tx["Outlet"] = tx["Outlet"].astype(str)
    tx["hour"] = pd.to_datetime(tx["Time"], format="%H:%M:%S", errors="coerce").dt.hour
    quality["invalid_times"] = int(tx["hour"].isna().sum())
    daily = tx.groupby(["Outlet", "Date"], as_index=False).agg(
        daily_net_sales=("NetSales", "sum"), receipt_count=("ReceiptNumber", "nunique"))
    daily = daily.rename(columns={"Outlet": "outlet", "Date": "date"}).sort_values(["date", "outlet"])
    manifest_path = root / "source_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    return Dataset(tx, products, daily, quality, manifest)


def load_daily(path):
    frame = read_csv(path, ["outlet", "date", "daily_net_sales"])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce").dt.normalize()
    frame["daily_net_sales"] = pd.to_numeric(frame["daily_net_sales"], errors="coerce")
    if frame["date"].isna().any() or not np.isfinite(frame["daily_net_sales"]).all() or frame["outlet"].isna().any():
        raise InputError("A 的日汇总包含无效日期、金额或门店。")
    frame["outlet"] = frame["outlet"].astype(str)
    if frame.duplicated(["outlet", "date"]).any():
        raise InputError("A 的日汇总中 outlet + date 必须唯一。")
    if "receipt_count" not in frame:
        frame["receipt_count"] = np.nan
    else:
        frame["receipt_count"] = pd.to_numeric(frame["receipt_count"], errors="coerce")
        count = frame["receipt_count"].dropna()
        if (count < 0).any() or not np.isfinite(count).all() or (count % 1 != 0).any():
            raise InputError("receipt_count 必须为非负整数或留空。")
    return frame.sort_values(["date", "outlet"])


def filter_daily(frame, outlets, start, end):
    return frame.loc[frame["outlet"].isin(outlets) & frame["date"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def amount(value):
    if value is None or pd.isna(value):
        return "—"
    absolute = abs(value)
    if absolute >= 1e9:
        return f"{value / 1e9:,.2f} B"
    if absolute >= 1e6:
        return f"{value / 1e6:,.2f} M"
    if absolute >= 1e3:
        return f"{value / 1e3:,.1f} K"
    return f"{value:,.0f}"
