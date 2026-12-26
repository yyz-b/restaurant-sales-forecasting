"""B 成员（李佩金）：回归预测接口，供 D 的原型系统调用。

两种用法
--------
1. 作为模块导入：``from predict_regression import predict_one``，
   D 的 Streamlit 页面可直接调用，保证界面与离线评估同一套特征生成逻辑。
2. 命令行：``python code/predict_regression.py --outlet SHOP001 --date 2025-09-15``
   输出 JSON，可用 ``--output result.json`` 落盘。

约束：预测某目标日时只读取严格早于该日的历史；目标日销售额绝不进入特征。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regression_features import (  # noqa: E402
    PROJECT_ROOT,
    load_daily_features,
    transform_design,
)

MODEL_PATH = PROJECT_ROOT / "output" / "regression_model_bundle.joblib"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"未找到回归模型文件 {path}，请先运行 code/train_regression.py")
    return joblib.load(path)


def _history_features(hist: pd.DataFrame, target: pd.Timestamp) -> dict:
    """用严格早于目标日的历史构造特征；历史不足时抛出可理解的提示。"""
    as_of = hist["date"].max()
    lookback = hist.loc[hist["date"] >= as_of - pd.Timedelta(days=6)].sort_values("date")
    problems = []
    if len(lookback) != 7 or lookback["date"].nunique() != 7 or lookback["receipt_count"].isna().any():
        problems.append("目标日前 7 个日历天的历史记录不完整")
    if not (hist["date"].eq(as_of).any() and hist["date"].eq(as_of - pd.Timedelta(days=6)).any()):
        problems.append("缺少目标日前第 1 天或第 7 天的历史记录")
    if problems:
        raise ValueError("；".join(problems) + "，无法生成可靠的滞后特征")

    res = {
        "sales_lag_1": float(lookback.loc[lookback["date"].eq(as_of), "daily_net_sales"].iloc[0]),
        "sales_lag_7": float(lookback.loc[lookback["date"].eq(as_of - pd.Timedelta(days=6)), "daily_net_sales"].iloc[0]),
        "sales_mean_7_past": float(lookback["daily_net_sales"].mean()),
        "receipts_lag_1": float(lookback.loc[lookback["date"].eq(as_of), "receipt_count"].iloc[0]),
        "receipts_lag_7": float(lookback.loc[lookback["date"].eq(as_of - pd.Timedelta(days=6)), "receipt_count"].iloc[0]),
    }
    return res


def predict_one(
    outlet: str,
    target_date: str | pd.Timestamp,
    bundle: dict | None = None,
    daily: pd.DataFrame | None = None,
    history_end: str | pd.Timestamp | None = None,
) -> dict:
    """预测单个门店下一天的净销售额。

    Parameters
    ----------
    outlet : 门店标识，如 SHOP001
    target_date : 目标日（预测该日的净销售额）
    history_end : 可选，历史截止日；必须早于 target_date，默认目标日前一天
    """
    bundle = bundle or load_bundle()
    if daily is None:
        daily, source = load_daily_features()
        if source != bundle["data_source"]:
            raise ValueError("数据来源已变化，请重新训练回归模型")
    target = pd.Timestamp(target_date).normalize()

    if outlet not in set(daily["outlet"]):
        raise ValueError(f"未知门店 {outlet}；可用门店：{sorted(daily['outlet'].unique())}")

    as_of = pd.Timestamp(history_end).normalize() if history_end else target - pd.Timedelta(days=1)
    if as_of != target - pd.Timedelta(days=1):
        raise ValueError("历史截止日必须为目标日前一天")

    bounds = bundle["split_bounds"]
    warnings = []
    if not pd.Timestamp(bounds["test_start"]) <= target <= pd.Timestamp(bounds["last_date"]):
        raise ValueError("仅支持测试期内的逐日回测")
    if outlet not in bundle["outlets"]:
        raise ValueError("模型未学习该门店")
    hist = daily.loc[
        daily["outlet"].eq(outlet)
        & daily["date"].lt(target)
        & daily["date"].le(as_of)
        & daily["daily_net_sales"].notna()
    ].sort_values("date")
    if hist.empty:
        raise ValueError(f"门店 {outlet} 在 {as_of.date()} 之前没有可用的历史数据")
    as_of = hist["date"].max()
    gap_days = (target - as_of).days
    if gap_days != 1:
        raise ValueError("必须有目标日前一天的历史数据")

    spec = bundle.get("spec")
    if spec is None:  # 季节性朴素基线
        lag7 = hist.loc[hist["date"].eq(as_of - pd.Timedelta(days=6)), "daily_net_sales"]
        if lag7.empty:
            raise ValueError("目标日前第 7 天历史缺失，无法使用季节性朴素基线")
        pred = float(lag7.iloc[0])
        return {
            "outlet": outlet, "target_date": str(target.date()),
            "history_as_of": str(as_of.date()),
            "predicted_net_sales": pred, "unit": "IDR",
            "model": bundle["final_model"],
            "mean_ci_95": None, "prediction_interval_95": None,
            "interval_note": "朴素基线不提供统计区间",
            "warnings": warnings,
        }

    feature_values = _history_features(hist, target)
    row = pd.DataFrame([{
        "outlet": outlet,
        "date": target,
        "weekday": target.weekday(),
        "month": target.month,
        "is_weekend": int(target.weekday() >= 5),
        **feature_values,
    }])
    X = transform_design(row, bundle["columns"], spec)

    if bundle["kind"] == "ols":
        Xc = sm.add_constant(X.astype(float), has_constant="add")
        prediction = bundle["result"].get_prediction(Xc)
        pred = float(np.asarray(prediction.predicted_mean)[0])
        mean_ci = np.asarray(prediction.conf_int(obs=False))[0].tolist()
        obs_ci = np.asarray(prediction.conf_int(obs=True))[0].tolist()
        interval_note = "均值置信区间=平均销售额的95%区间；预测区间=单日实际销售额的95%区间，后者更宽"
    else:
        pred = float(bundle["model"].predict(X)[0])
        margin = bundle["valid_margin"]
        mean_ci = None
        obs_ci = [pred - margin, pred + margin]
        interval_note = "验证集绝对误差95%分位数构造的单日经验区间，覆盖率无保证"

    return {
        "outlet": outlet,
        "target_date": str(target.date()),
        "history_as_of": str(as_of.date()),
        "predicted_net_sales": pred,
        "unit": "IDR",
        "model": bundle["final_model"],
        "mean_ci_95": [round(v, 2) for v in mean_ci] if mean_ci is not None else None,
        "prediction_interval_95": [round(v, 2) for v in obs_ci],
        "interval_note": interval_note,
        "features_used": {k: round(v, 4) for k, v in feature_values.items()},
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="回归模型：预测门店下一天净销售额")
    parser.add_argument("--outlet", required=True, help="门店标识，如 SHOP001")
    parser.add_argument("--date", required=True, help="目标日期，格式 YYYY-MM-DD")
    parser.add_argument("--history-end", default=None, help="历史截止日，必须早于目标日")
    parser.add_argument("--output", default=None, help="结果 JSON 输出路径（可选）")
    args = parser.parse_args()

    try:
        result = predict_one(args.outlet, args.date, history_end=args.history_end)
    except (ValueError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        sys.exit(1)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
