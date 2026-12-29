"""Rebuild a checked D delivery from the remote source snapshot and original POS data."""
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from dashboard.core import DEFAULT_DATA, DEFAULT_HANDOFF, load_daily, read_json, verified_raw_bytes
from dashboard.artifacts import load_package
from team_models import (LOCAL, MODEL_FILES, SOURCE_DIR, UPSTREAM, checked_history, digest, predict_pair,
                         validate_sources)

KEY = ["outlet", "date"]


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train(root, data, sources):
    code = root / "code"
    code.mkdir()
    for name in sources:
        copyfile(SOURCE_DIR / name, code / name)
    raw = root / "data/raw"
    raw.mkdir(parents=True)
    copyfile(data / "source_manifest.json", root / "data/source_manifest.json")
    hashes = {item["filename"]: item["sha256"] for item in read_json(data / "source_manifest.json")["files"]}
    for name in ("Transactions.csv", "Products.csv"):
        (raw / name).write_bytes(verified_raw_bytes(data / "raw" / name, hashes[name]))
    for name in ("prepare_data", "verify_pipeline", "train_regression", "check_regression", "train_classifier"):
        subprocess.run([sys.executable, str(code / f"{name}.py")], cwd=root, check=True,
                       env={**os.environ, "PYTHONUTF8": "1", "MPLCONFIGDIR": str(root / "mpl")})
    return {p.name: digest(p) for p in raw.glob("*.csv")}


def replay(daily, bounds, out_b, out_c, models):
    b = pd.read_csv(out_b / "regression_predictions_test.csv", parse_dates=["date"])
    c = pd.read_csv(out_c / "classification_predictions.csv", parse_dates=["date"])
    test = daily[daily.split.eq("test") & daily.is_model_eligible].set_index(KEY).sort_index()
    b = b.set_index(KEY).sort_index()
    c = c[c.split.eq("test")].set_index(KEY).sort_index()
    for table in (b, c):
        pd.testing.assert_index_equal(test.index, table.index)
        np.testing.assert_allclose(test.daily_net_sales, table.daily_net_sales, rtol=0, atol=.001)
    diffs = []
    for (store, day), row in test.iterrows():
        req, history = checked_history(daily, store, day, day - pd.Timedelta(days=1), bounds)
        sale, peak = predict_pair(req, history, models)
        key = store, day
        b.loc[key, ["lower", "upper"]] = sale["prediction_interval_95"]
        diffs.append([abs(sale["predicted_net_sales"] - b.at[key, "pred_final"]),
                      abs(peak["peak_probability"] - c.at[key, "probability"])])
        if (peak["is_peak_alert"] != c.at[key, "prediction"]
                or (row.daily_net_sales >= peak["sales_threshold_idr"]) != c.at[key, "label"]):
            raise ValueError(f"分类决策或高峰标签不符 {key}")
    delta_b, delta_c = np.max(diffs, axis=0)
    if delta_b > .01 or delta_c > 1e-10:
        raise ValueError(f"接口误差超限 {delta_b}, {delta_c}")
    check = dict(rows=len(test), sales_max_error=float(delta_b), prob_max_error=float(delta_c),
                 interval_hits=int(b.daily_net_sales.between(b.lower, b.upper).sum()))
    print("D / B + C", check)
    return b.reset_index(), c.reset_index(), check


def export(root, dest, models):
    a, b, c = (dest / role for role in "abc")
    for path in (a, b, c, models):
        path.mkdir(parents=True)
    out_b, out_c = root / "output", root / "outputs"
    copyfile(root / "data/processed/daily_features.csv", a / "daily.csv")
    copyfile(out_c / "split_metadata.json", a / "split.json")
    qa = read_json(out_c / "cleaning_summary.json")
    qa.update(before_rows=qa["raw_total_rows"], after_rows=qa["clean_total_rows"])
    write(a / "quality.json", qa)
    bounds = read_json(a / "split.json")["boundaries"]
    daily = load_daily(a / "daily.csv")
    copyfile(out_b / "regression_model_bundle.joblib", models / MODEL_FILES[0])
    copyfile(out_c / "classifier/model.joblib", models / MODEL_FILES[1])
    reg, clf = [joblib.load(models / name) for name in MODEL_FILES]
    if reg["kind"] != "ridge" or reg["data_source"] != "canonical":
        raise ValueError("当前适配器需要 B 在正式日表上选出的岭回归。")
    if clf["peak_thresholds"]["source_sha256"] != digest(a / "daily.csv"):
        raise ValueError("C 使用了不同版本的日表。")
    rb, rc, check = replay(daily, bounds, out_b, out_c, models)
    common = dict(evaluation_start=bounds["test_start"], evaluation_end=bounds["test_end"],
                  evaluation_split="test")
    for table, folder in [(rb, b), (rc, c)]:
        table = table.rename(columns={"daily_net_sales": "actual", "pred_final": "prediction"})
        table["history_end"] = table.date - pd.Timedelta(days=1)
        table.to_csv(folder / "predictions.csv", index=False)
    for folder, orig, prefix in ((b, out_b, "regression"), (c, out_c, "classification")):
        copyfile(orig / f"{prefix}_metrics.csv", folder / "metrics.csv")
    scores = pd.read_csv(b / "metrics.csv")
    row = scores[(scores.split == "test") & (scores.outlet == "ALL") &
                 (scores.model == reg["final_model"])].iloc[0]
    write(b / "report.json", dict(**common, model_name="岭回归", model_version=reg["version"],
          training_end=bounds["valid_end"], method=reg["final_model"], alpha=reg["alpha"],
          interval_label="单日经验预测区间（验证期绝对误差 P95）",
          metrics=dict(mae=row.MAE, rmse=row.RMSE, r2=row.R2)))
    coef = pd.read_csv(out_b / "regression_coefficients.csv")
    coef.rename(columns={"coefficient_original_scale": "estimate"}).to_csv(b / "coefficients.csv", index=False)
    copyfile(out_b / "regression_diagnostics.json", b / "diagnostics.json")
    scores = pd.read_csv(c / "metrics.csv")
    row = scores.query("split == 'test' and outlet == 'ALL' and method == 'logistic_selected'").iloc[0]
    write(c / "report.json", dict(**common, model_name="Logistic 回归", model_version=clf["model_version"],
          training_end=clf["training_end"], validation_end=clf["validation_end"],
          metrics={k: float(row[k]) for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier")}))
    meta = clf["peak_thresholds"]
    write(c / "peak_thresholds.json", {
        shop: dict(sales_threshold=value, probability_threshold=clf["probability_threshold"],
                   threshold_version=meta["version"]) for shop, value in meta["thresholds"].items()})
    coef = pd.read_csv(out_c / "classification_odds_ratios.csv")
    coef.rename(columns={"feature": "term", "coefficient": "estimate"}).to_csv(c / "coefficients.csv", index=False)
    copyfile(out_c / "classification_threshold_sweep.csv", c / "sweep.csv")
    for task in ("regression", "classification"):
        pkg = load_package(dest, task)
        if not pkg.ready:
            raise ValueError(pkg.error)
    return check


def main():
    commits = validate_sources()
    data = Path(os.environ.get("RESTAURANT_DATA_DIR", DEFAULT_DATA))
    with TemporaryDirectory(prefix="table-signal-") as temp:
        root = Path(temp)
        dest, models = root / "delivery", root / "models"
        raw = train(root, data, read_json(UPSTREAM / "sources.json")["files"])
        check = export(root, dest, models)
        files = {p.relative_to(dest).as_posix(): digest(p) for p in dest.glob("*/*")}
        write(models / "build.json", dict(commits=commits, files=files,
              models={name: digest(models / name) for name in MODEL_FILES}))
        write(dest / "integration.json", dict(commits=commits, raw=raw, files=files, checks=check))
        # Publish only after all three pipelines and the per-day replay have passed.
        for source, target in [(models, LOCAL), (dest, DEFAULT_HANDOFF)]:
            for file in sorted(source.rglob("*"), key=lambda x: x.name == "integration.json"):
                if file.is_file():
                    path = target / file.relative_to(source)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(file, path)
    print("PASS", DEFAULT_HANDOFF)


if __name__ == "__main__":
    main()
