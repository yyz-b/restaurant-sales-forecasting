"""回归建模共享数据与特征接口（B 成员：李佩金）。

设计目标
--------
1. 优先读取 A 的统一日汇总数据 ``data/processed/daily_features.csv``；
   该文件尚未产出时，从原始交易表构建**临时版**日汇总，字段口径与
   ``四人任务分工.md`` 第 4 节完全一致。A 的数据就绪后本模块会自动切换，
   B/C/D 无需改代码。
2. 严格防止数据泄漏：目标日的销售额、税额、收款、交易笔数、商品篮子
   都不作为预测输入；滞后与滚动特征按 outlet 分组、按实际日历天对齐。
3. 训练/验证/测试按日期切分，三家门店共用边界；所有编码规则只在训练期确定。

注意：本模块构建的临时数据仅用于让 B 的回归工作可独立运行与复现，
不替代 A 负责的统一数据交付与数据质量核查。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_TRANSACTIONS = PROJECT_ROOT / "data" / "raw" / "Transactions.csv"
CANONICAL_DAILY = PROJECT_ROOT / "data" / "processed" / "daily_features.csv"
PROVISIONAL_DAILY = PROJECT_ROOT / "data" / "processed" / "daily_features_provisional.csv"

SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / valid / test

REQUIRED_DAILY_COLUMNS = [
    "outlet",
    "date",
    "daily_net_sales",
    "receipt_count",
    "weekday",
    "month",
    "is_weekend",
    "sales_lag_1",
    "sales_lag_7",
    "sales_mean_7_past",
    "receipts_lag_1",
    "receipts_lag_7",
]

BASE_NUMERIC = ["sales_lag_7"]
FULL_NUMERIC = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_mean_7_past",
    "receipts_lag_1",
    "receipts_lag_7",
]

# 模型候选：课程基线 OLS + 少量有依据的改进 + 岭回归扩展
FEATURE_SETS = {
    "ols_core": {"numeric": BASE_NUMERIC, "weekday": True, "month": True, "outlet": True, "weekend_x_outlet": False},
    "ols_full": {"numeric": FULL_NUMERIC, "weekday": True, "month": True, "outlet": True, "weekend_x_outlet": False},
    "ols_interaction": {"numeric": FULL_NUMERIC, "weekday": True, "month": True, "outlet": True, "weekend_x_outlet": True},
    "ridge_full": {"numeric": FULL_NUMERIC, "weekday": True, "month": True, "outlet": True, "weekend_x_outlet": False},
}


def _to_number(series: pd.Series) -> pd.Series:
    """把可能带千分位的金额文本转为数值。"""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def build_daily_from_raw(raw_path: Path = RAW_TRANSACTIONS) -> pd.DataFrame:
    """从原始交易表构建临时的 outlet × date 日汇总与滞后特征。

    口径与 A 的约定一致：
    - daily_net_sales：同门店同日 NetSales 之和（净销售额，IDR）；
    - receipt_count：同门店同日不同 ReceiptNumber 的个数；
    - 无交易日期不自动填零，标记为 no_record 并在建模时排除；
    - 日历特征取目标日本身（营业前已知）；滞后特征只取目标日之前的数据。
    """
    raw = pd.read_csv(raw_path, dtype=str, encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    raw["date"] = pd.to_datetime(raw["Date"].str.strip(), errors="coerce").dt.normalize()
    raw["outlet"] = raw["Outlet"].str.strip()
    raw["net_sales"] = _to_number(raw["NetSales"])
    raw["receipt_number"] = raw["ReceiptNumber"].str.strip()

    bad = raw["date"].isna() | raw["outlet"].eq("") | raw["net_sales"].isna()
    if bad.any():
        print(f"[warn] 临时日汇总：跳过 {int(bad.sum())} 条日期/门店/金额异常的交易")

    # 分工文件要求以 Outlet + ReceiptNumber 核验交易唯一性；此处同笔收据只计一次
    raw = raw.loc[~bad].drop_duplicates(subset=["outlet", "receipt_number"], keep="first")

    daily = (
        raw.groupby(["outlet", "date"], as_index=False)
        .agg(
            daily_net_sales=("net_sales", "sum"),
            receipt_count=("receipt_number", "nunique"),
        )
        .sort_values(["outlet", "date"])
        .reset_index(drop=True)
    )

    # 补齐完整日历，区分“无记录日”与真实销售日，不直接填零
    full_index = pd.MultiIndex.from_product(
        [sorted(daily["outlet"].unique()), pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")],
        names=["outlet", "date"],
    )
    daily = daily.set_index(["outlet", "date"]).reindex(full_index).reset_index()
    daily["no_record"] = daily["daily_net_sales"].isna().astype(int)

    _attach_calendar_and_lags(daily, in_place=True)
    return daily[REQUIRED_DAILY_COLUMNS + ["no_record"]]


def _attach_calendar_and_lags(daily: pd.DataFrame, in_place: bool = False) -> pd.DataFrame | None:
    """按门店分组追加日历特征与仅依赖历史的滞后特征。"""
    df = daily if in_place else daily.copy()
    df["weekday"] = df["date"].dt.weekday  # 0=周一
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    g = df.groupby("outlet", sort=False)
    df["sales_lag_1"] = g["daily_net_sales"].shift(1)
    df["sales_lag_7"] = g["daily_net_sales"].shift(7)
    df["sales_mean_7_past"] = g["daily_net_sales"].transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())
    df["receipts_lag_1"] = g["receipt_count"].shift(1)
    df["receipts_lag_7"] = g["receipt_count"].shift(7)
    return None if in_place else df


def get_split_bounds(dates: pd.Series) -> dict:
    """按日期计算 70% / 15% / 15% 切分边界（所有门店共用）。"""
    unique = np.sort(pd.to_datetime(dates).unique())
    n = len(unique)
    n_train = int(round(n * SPLIT_RATIOS[0]))
    n_valid = int(round(n * SPLIT_RATIOS[1]))
    n_train = min(max(n_train, 8), n - 2)
    n_valid = min(max(n_valid, 1), n - n_train - 1)
    return {
        "n_days": n,
        "train_start": pd.Timestamp(unique[0]),
        "valid_start": pd.Timestamp(unique[n_train]),
        "test_start": pd.Timestamp(unique[n_train + n_valid]),
        "last_date": pd.Timestamp(unique[-1]),
        "n_train_days": n_train,
        "n_valid_days": n_valid,
        "n_test_days": n - n_train - n_valid,
    }


def _assign_split(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    date = df["date"]
    split = np.where(
        date >= bounds["test_start"], "test",
        np.where(date >= bounds["valid_start"], "valid", "train"),
    )
    out = df.copy()
    out["split"] = split
    return out


def load_daily_features() -> tuple[pd.DataFrame, str]:
    """读取统一日汇总数据；不可用时回退到临时构建的数据。

    返回 (DataFrame, source_tag)，source_tag 为 'canonical' 或 'provisional'。
    """
    if CANONICAL_DAILY.exists():
        df = pd.read_csv(CANONICAL_DAILY, parse_dates=["date"])
        missing = [c for c in REQUIRED_DAILY_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"A 的日汇总文件缺少字段 {missing}，请与 A 核对数据字典后再运行")
        if "split" not in df.columns:
            df = _assign_split(df, get_split_bounds(df["date"]))
        return df, "canonical"

    if not RAW_TRANSACTIONS.exists():
        raise FileNotFoundError(f"未找到原始交易文件：{RAW_TRANSACTIONS}")

    df = build_daily_from_raw()
    df = _assign_split(df, get_split_bounds(df["date"]))
    PROVISIONAL_DAILY.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROVISIONAL_DAILY, index=False, encoding="utf-8-sig")
    return df, "provisional"


def usable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """建模可用样本：滞后特征齐全且确有交易记录。"""
    cols = FULL_NUMERIC + ["daily_net_sales", "receipt_count"]
    mask = ~df[cols].isna().any(axis=1)
    if "no_record" in df.columns:
        mask &= df["no_record"].eq(0)
    return df.loc[mask].copy()


def fit_design_columns(train_df: pd.DataFrame, spec: dict) -> list[str]:
    """只在训练期确定哑编码列集合，避免把验证/测试的类别带入拟合。"""
    cols = [f"outlet_{v}" for v in sorted(train_df["outlet"].unique())[1:]] if spec["outlet"] else []
    if spec["weekday"]:
        cols += [f"wd_{v}" for v in sorted(train_df["weekday"].unique())[1:]]
    if spec["month"]:
        cols += [f"m_{v}" for v in sorted(train_df["month"].unique())[1:]]
    cols += list(spec["numeric"])
    if spec["weekend_x_outlet"]:
        for v in sorted(train_df["outlet"].unique())[1:]:
            cols.append(f"outlet_{v}_x_weekend")
    return cols


def transform_design(df: pd.DataFrame, columns: list[str], spec: dict) -> pd.DataFrame:
    """按已确定的列集合构造设计矩阵（不含截距项）。"""
    out = pd.DataFrame(index=df.index)
    for col in columns:
        if col in spec["numeric"]:
            out[col] = df[col].astype(float).values
        elif col.startswith("outlet_") and col.endswith("_x_weekend"):
            outlet = col[len("outlet_"):-len("_x_weekend")]
            out[col] = (df["outlet"].eq(outlet) & df["is_weekend"].eq(1)).astype(float).values
        else:
            base = col.split("_", 1)[1]
            if col.startswith("outlet_"):
                out[col] = df["outlet"].eq(base).astype(float).values
            elif col.startswith("wd_"):
                out[col] = df["weekday"].eq(int(base)).astype(float).values
            elif col.startswith("m_"):
                out[col] = df["month"].eq(int(base)).astype(float).values
            else:
                raise ValueError(f"无法识别的特征列：{col}")
    return out.astype(float)


def describe_feature_sets() -> str:
    lines = []
    for name, spec in FEATURE_SETS.items():
        parts = list(spec["numeric"])
        if spec["outlet"]:
            parts.append("门店哑变量(SHOP001 为参照)")
        if spec["weekday"]:
            parts.append("星期哑变量(周一为参照)")
        if spec["month"]:
            parts.append("月份哑变量(1 月为参照)")
        if spec["weekend_x_outlet"]:
            parts.append("门店×周末交互")
        lines.append(f"- {name}: " + " + ".join(parts))
    return "\n".join(lines)
