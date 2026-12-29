"""D adapters for the pinned remote B and C interfaces. Only load locally rebuilt models."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from dashboard.core import APP_ROOT, InputError, read_json, verified_raw_bytes
from dashboard.artifacts import make_request, recorded_prediction, validate_result

UPSTREAM = APP_ROOT / "upstream"
SOURCE_DIR = APP_ROOT.parent / "code"
LOCAL = APP_ROOT / ".models"
MODEL_FILES = ("regression.joblib", "classifier.joblib")
DAY = pd.Timedelta(days=1)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_sources():
    source = read_json(UPSTREAM / "sources.json")
    for file, (_, expected) in source["files"].items():
        path = SOURCE_DIR / file
        if not path.is_file():
            raise InputError(f"缺少 {path}，请保留仓库根目录的 code 文件夹。")
        if digest(path) != expected:
            raise InputError(f"{file} 与已核对的远端版本不一致，请检查源码。")
    return source["commits"]


def check_snapshot(root, data_path):
    """Reject stale/mixed deliveries before any model output is displayed."""
    meta = read_json(root / "integration.json")
    raw = Path(data_path).expanduser()
    if (raw / "raw").is_dir():
        raw = raw / "raw"
    for name, expected in meta["raw"].items():
        verified_raw_bytes(raw / name, expected)
    for name, expected in meta["files"].items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise InputError(f"{name} 缺失或内容已变动，请运行 python code/build_handoff.py。")
    return meta


def local_available(meta):
    # Never load pickle/joblib from the configurable data or handoff directories.
    if not (LOCAL / "build.json").is_file():
        return False
    stamp = read_json(LOCAL / "build.json")
    return (stamp["files"] == meta["files"] and stamp["commits"] == meta["commits"]
            and all((LOCAL / f).is_file() and digest(LOCAL / f) == stamp["models"][f]
                    for f in MODEL_FILES) and validate_sources() == meta["commits"])


def checked_history(daily, outlet, target, cutoff, bounds):
    request, history = make_request(outlet, target, cutoff, daily)
    if not bounds["test_start"] <= request["date"] <= bounds["test_end"]:
        raise InputError(f"联合回测限于 {bounds['test_start']} 至 {bounds['test_end']}。")
    history = history[["outlet", "date", "daily_net_sales", "receipt_count"]].sort_values("date")
    recent = history[history.date > pd.Timestamp(cutoff) - 7 * DAY]
    if (len(recent) != 7 or history.date.duplicated().any()
            or not np.isfinite(recent[["daily_net_sales", "receipt_count"]]).all().all()):
        raise InputError("目标日前需有连续、无重复的 7 天销售额和交易笔数。")
    return request, history


def predict_pair(request, history, model_dir=LOCAL):
    """Called with the same store and truncated history both during build and in the UI."""
    path = str(SOURCE_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    from predict_classifier import predict_peak
    from predict_regression import predict_one, load_bundle

    store, date, cutoff = (request[k] for k in ("outlet", "date", "history_end"))
    bundle = load_bundle(model_dir / MODEL_FILES[0])
    if bundle["data_source"] != "canonical":
        raise InputError("回归模型未使用统一日表，不能联调。")
    b = predict_one(store, date, bundle=bundle, daily=history, history_end=cutoff)
    c = predict_peak(history, store, date, cutoff_date=cutoff, model_path=model_dir / MODEL_FILES[1])
    if (not c["within_evaluation_range"] or b["outlet"] != store or c["outlet"] != store
            or b["target_date"] != date or c["date"] != date
            or b["history_as_of"] != cutoff or c["cutoff_date"] != cutoff):
        raise InputError("预测接口返回的门店或日期与查询不一致。")
    return b, c


def lookup(request, history, regression, classification, live):
    b, c = [recorded_prediction(package, request) for package in (regression, classification)]
    if not b or not c:
        raise InputError("未找到两项完全匹配的回测记录，请检查数据版本和日期。")
    if live:
        sales, peak = predict_pair(request, history)
        low, high = sales["prediction_interval_95"]
        if (not np.allclose([sales["predicted_net_sales"], low, high],
                            [b["prediction"], b["lower"], b["upper"]], atol=.01, rtol=0)
                or abs(peak["peak_probability"] - c["probability"]) > 1e-10
                or peak["probability_threshold"] != c["probability_threshold"]
                or peak["sales_threshold_idr"] != c["sales_threshold"]
                or peak["is_peak_alert"] != c["is_peak"]
                or peak["threshold_version"] != c["threshold_version"]
                or peak["model_version"] != c["model_version"]):
            raise InputError("接口与离线记录不一致，请重新构建交付。")
        b.update(prediction=sales["predicted_net_sales"], lower=low, upper=high,
                 features=sales["features_used"], source="predict_one")
        c.update(probability=peak["peak_probability"], source="predict_peak")
    return validate_result(b, "regression", request), validate_result(c, "classification", request)
