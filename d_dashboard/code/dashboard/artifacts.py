"""Validated, read-only A/B/C handoff adapters. Missing artifacts are a normal state."""
from pathlib import Path
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from .core import InputError, read_csv, read_json


@dataclass
class ModelPackage:
    task: str
    report: dict | None = None
    predictions: pd.DataFrame | None = None
    coefficients: pd.DataFrame | None = None
    thresholds: dict | None = None
    error: str | None = None

    @property
    def ready(self):
        return self.report is not None and self.error is None


def number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise InputError(f"{name} 必须为有限数值。")
    if (low is not None and value < low) or (high is not None and value > high):
        raise InputError(f"{name} 超出有效范围。")
    return float(value)


def date(value, name):
    try:
        parsed = pd.Timestamp(value)
        if pd.isna(parsed) or parsed.tzinfo is not None:
            raise ValueError()
        return parsed.normalize()
    except (ValueError, TypeError):
        raise InputError(f"{name} 必须为 YYYY-MM-DD 日期。")


def validate_report(report, task):
    for key in ["model_name", "model_version", "training_end", "evaluation_start", "evaluation_end", "evaluation_split", "metrics"]:
        if key not in report:
            raise InputError(f"report.json 缺少 {key}。")
    if not report["model_name"] or not report["model_version"]:
        raise InputError("模型名称与版本不能为空。")
    train = date(report["training_end"], "training_end")
    start = date(report["evaluation_start"], "evaluation_start")
    end = date(report["evaluation_end"], "evaluation_end")
    if not train < start <= end:
        raise InputError("评估日期必须晚于训练截止日，且起止日期顺序正确。")
    if report["evaluation_split"] not in {"valid", "test"}:
        raise InputError("evaluation_split 应为 valid 或 test。")
    if not isinstance(report["metrics"], dict) or not report["metrics"]:
        raise InputError("metrics 必须包含实际评估数值。")
    if all(value is None for value in report["metrics"].values()):
        raise InputError("评估报告尚未填入实际指标；模板不能视为已完成评估。")
    for key, value in report["metrics"].items():
        if value is None:
            continue  # e.g. AUC undefined for a single-class slice
        if task == "classification" and key in {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}:
            number(value, key, 0, 1)
        else:
            number(value, key, 0 if key.lower() in {"mae", "rmse"} else None)
    return report


def validate_result(result, task, request):
    if not isinstance(result, dict):
        raise InputError("预测接口必须返回字典。")
    for key in ["model_version", "training_end"]:
        if not result.get(key):
            raise InputError(f"预测结果缺少 {key}。")
    if date(result["training_end"], "training_end") > date(request["history_end"], "history_end"):
        raise InputError("模型训练截止日晚于可用历史，不能用于该历史回测。")
    if task == "regression":
        number(result.get("prediction"), "prediction")
        lower, upper = result.get("lower"), result.get("upper")
        if lower is not None or upper is not None:
            number(lower, "lower")
            number(upper, "upper")
            if not lower <= result["prediction"] <= upper:
                raise InputError("预测区间须满足 lower ≤ prediction ≤ upper。")
            if not result.get("interval_label"):
                raise InputError("提供区间时须注明 interval_label，例如 95% 预测区间。")
    else:
        probability = number(result.get("probability"), "probability", 0, 1)
        threshold = number(result.get("probability_threshold"), "probability_threshold", 0, 1)
        number(result.get("sales_threshold"), "sales_threshold")
        result["is_peak"] = probability >= threshold
    return result


def load_package(handoff_dir, task):
    root = Path(handoff_dir) / ("b" if task == "regression" else "c")
    package = ModelPackage(task)
    if not (root / "report.json").exists():
        return package
    try:
        package.report = validate_report(read_json(root / "report.json"), task)
        if (root / "coefficients.csv").exists():
            package.coefficients = read_csv(root / "coefficients.csv", ["term", "estimate"])
            estimates = pd.to_numeric(package.coefficients["estimate"], errors="coerce")
            if not np.isfinite(estimates).all():
                raise InputError("系数 estimate 必须为有限数值。")
            package.coefficients["estimate"] = estimates
        if task == "classification" and (root / "peak_thresholds.json").exists():
            package.thresholds = read_json(root / "peak_thresholds.json")
            for outlet, item in package.thresholds.items():
                number(item["sales_threshold"], f"{outlet} sales_threshold")
                number(item["probability_threshold"], f"{outlet} probability_threshold", 0, 1)
        if (root / "predictions.csv").exists():
            value_col = "prediction" if task == "regression" else "probability"
            frame = read_csv(root / "predictions.csv", ["outlet", "date", "history_end", value_col])
            frame["outlet"] = frame["outlet"].astype(str)
            for field in ["date", "history_end"]:
                frame[field] = pd.to_datetime(frame[field], format="%Y-%m-%d", errors="coerce").dt.normalize()
                if frame[field].isna().any():
                    raise InputError(f"predictions.csv 的 {field} 包含无效日期。")
            if not (frame["date"] == frame["history_end"] + pd.Timedelta(days=1)).all():
                raise InputError("预测必须为历史截止日的下一天。")
            if frame.duplicated(["outlet", "date", "history_end"]).any():
                raise InputError("预测结果的门店、日期与历史截止日组合重复。")
            if (frame["history_end"] < date(package.report["training_end"], "training_end")).any():
                raise InputError("预测记录使用了训练截止日前的历史窗口。")
            frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
            if not np.isfinite(frame[value_col]).all():
                raise InputError(f"{value_col} 包含无效数值。")
            if task == "classification" and not frame[value_col].between(0, 1).all():
                raise InputError("高峰概率必须在 0 到 1 之间。")
            package.predictions = frame
    except (InputError, KeyError, TypeError) as error:
        package.error = str(error)
    return package


def make_request(outlet, target, history_end, daily):
    target, cutoff = date(target, "目标日期"), date(history_end, "历史截止日")
    if target != cutoff + pd.Timedelta(days=1):
        raise InputError("本项目为逐日一步预测：目标日期应为历史截止日的下一天。")
    if outlet not in daily["outlet"].unique():
        raise InputError("所选门店没有历史记录。")
    history = daily.loc[(daily["outlet"] == outlet) & (daily["date"] <= cutoff)].copy()
    if history.empty:
        raise InputError("历史截止日前没有该门店的数据，请调整日期。")
    request = {"outlet": outlet, "date": str(target.date()), "history_end": str(cutoff.date())}
    return request, history


def recorded_prediction(package, request):
    if package.error:
        raise InputError(package.error)
    if not package.ready or package.predictions is None:
        return None
    frame = package.predictions
    row = frame.loc[(frame["outlet"] == request["outlet"]) &
                    (frame["date"] == date(request["date"], "date")) &
                    (frame["history_end"] == date(request["history_end"], "history_end"))]
    if row.empty:
        return None
    result = row.iloc[0].to_dict()
    result = {k: v for k, v in result.items() if not pd.isna(v)}
    result.update(model_version=package.report["model_version"], training_end=package.report["training_end"], source="已交付回测记录")
    if package.task == "regression":
        result.setdefault("interval_label", package.report.get("interval_label"))
    else:
        thresholds = (package.thresholds or {}).get(request["outlet"])
        if not thresholds:
            raise InputError("缺少该门店的高峰销售额阈值与概率阈值。")
        result.update(thresholds)
        result["training_end"] = package.report["training_end"]
    return validate_result(result, package.task, request)
