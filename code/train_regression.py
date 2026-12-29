"""B 成员（李佩金）：回归建模主脚本。

运行：python code/train_regression.py

流程
----
1. 读取共享日汇总（A 的统一数据优先，未就绪时用临时日汇总）；
2. 季节性朴素基线：以上一周同星期销售额作为下一天预测；
3. 课程多元线性回归：核心模型 → 全特征 → 交互项；岭回归作为扩展对照；
4. 验证期选模型（仅用验证期，不触碰测试期）；选中模型在 train+valid 上重训，
   测试期只评估一次；
5. 输出整体与各门店 MAE / RMSE / R²、残差诊断、参数表与模型文件。

所有评估样本对基线与模型完全一致；目标日信息不进入任何特征。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Windows 环境使用 SimHei 显示中文图表标题；其他系统自动回退到默认字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regression_features import (  # noqa: E402
    FEATURE_SETS,
    PROJECT_ROOT,
    describe_feature_sets,
    fit_design_columns,
    load_daily_features,
    transform_design,
    usable_rows,
)

OUTPUT_DIR = PROJECT_ROOT / "output"
MODEL_PATH = OUTPUT_DIR / "regression_model_bundle.joblib"
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return {
        "n": int(len(y_true)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def metrics_table(df: pd.DataFrame, y_col: str, pred_col: str, model: str, split: str) -> list[dict]:
    rows = []
    sub = df.loc[df["split"].eq(split)]
    rows.append({"model": model, "split": split, "outlet": "ALL", **compute_metrics(sub[y_col], sub[pred_col])})
    for outlet in sorted(sub["outlet"].unique()):
        s = sub.loc[sub["outlet"].eq(outlet)]
        rows.append({"model": model, "split": split, "outlet": outlet, **compute_metrics(s[y_col], s[pred_col])})
    return rows


def fit_ols(X: pd.DataFrame, y: pd.Series):
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    return sm.OLS(y.astype(float), Xc).fit()


def predict_ols(result, X: pd.DataFrame) -> np.ndarray:
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    return np.asarray(result.predict(Xc), dtype=float)


def fit_ridge(X: pd.DataFrame, y: pd.Series, alpha: float):
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=0))
    pipe.fit(X.astype(float), y.astype(float))
    return pipe


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    daily, source = load_daily_features()
    calendar = daily[["date", "split"]].drop_duplicates().sort_values("date")
    stages = ["train", "valid", "test"]
    if (calendar.date.duplicated().any() or calendar.split.drop_duplicates().tolist() != stages
            or not calendar.split.map(stages.index).is_monotonic_increasing
            or daily.duplicated(["outlet", "date"]).any()):
        raise ValueError("门店日期重复或日期切分不连续")
    bounds = {"n_days": len(calendar), "last_date": calendar.date.max()}
    for stage in stages:
        dates = calendar.loc[calendar.split.eq(stage), "date"]
        bounds[stage + "_start"] = dates.min()
        bounds[f"n_{stage}_days"] = len(dates)
    model_df = usable_rows(daily).copy()
    model_df["split"] = pd.Categorical(
        model_df["split"], categories=["train", "valid", "test"], ordered=True
    )

    print(f"日汇总数据来源：{source}（{'A 的统一数据' if source == 'canonical' else '临时构建，待 A 替换'}）")
    print(
        "日期边界：train %s ~ %s | valid %s ~ %s | test %s ~ %s"
        % (
            bounds["train_start"].date(), (bounds["valid_start"] - pd.Timedelta(days=1)).date(),
            bounds["valid_start"].date(), (bounds["test_start"] - pd.Timedelta(days=1)).date(),
            bounds["test_start"].date(), bounds["last_date"].date(),
        )
    )
    print("各切分可用样本：", model_df["split"].value_counts().reindex(["train", "valid", "test"]).to_dict())

    y = model_df["daily_net_sales"]
    all_metrics: list[dict] = []

    # ---------- 1. 季节性朴素基线 ----------
    model_df["pred_baseline"] = model_df["sales_lag_7"].astype(float)
    all_metrics += metrics_table(model_df, "daily_net_sales", "pred_baseline", "seasonal_naive_lag7", "valid")
    all_metrics += metrics_table(model_df, "daily_net_sales", "pred_baseline", "seasonal_naive_lag7", "test")

    # ---------- 2. 候选模型在训练期拟合、验证期比较 ----------
    train = model_df.loc[model_df["split"].eq("train")]
    valid = model_df.loc[model_df["split"].eq("valid")]
    candidates: dict[str, dict] = {}

    for name, spec in FEATURE_SETS.items():
        columns = fit_design_columns(train, spec)
        X_train = transform_design(train, columns, spec)
        X_valid = transform_design(valid, columns, spec)
        if name == "ridge_full":
            # 岭回归的 alpha 只在训练/验证阶段选择，测试期不参与调参
            scored = []
            for alpha in RIDGE_ALPHAS:
                pipe = fit_ridge(X_train, y.loc[train.index], alpha)
                pred = pipe.predict(X_valid)
                scored.append((compute_metrics(y.loc[valid.index], pred)["RMSE"], alpha, pipe))
            scored.sort(key=lambda t: (t[0], t[1]))
            best_rmse, best_alpha, pipe = scored[0]
            candidates[name] = {
                "kind": "ridge", "spec": spec, "columns": columns,
                "model": pipe, "alpha": best_alpha,
                "valid_pred": pipe.predict(X_valid), "valid_rmse": best_rmse,
            }
            print(f"[ridge] 验证期 alpha 选择：{best_alpha}（RMSE={best_rmse:,.0f}）")
        else:
            result = fit_ols(X_train, y.loc[train.index])
            pred = predict_ols(result, X_valid)
            candidates[name] = {
                "kind": "ols", "spec": spec, "columns": columns,
                "model": result, "alpha": None,
                "valid_pred": pred,
                "valid_rmse": compute_metrics(y.loc[valid.index], pred)["RMSE"],
            }

        model_df.loc[valid.index, f"pred_{name}"] = candidates[name]["valid_pred"]
        all_metrics += metrics_table(
            model_df.loc[valid.index], "daily_net_sales", f"pred_{name}", name, "valid"
        )

    baseline_valid_rmse = compute_metrics(y.loc[valid.index], model_df.loc[valid.index, "pred_baseline"])["RMSE"]
    print(f"[baseline] 验证期 RMSE={baseline_valid_rmse:,.0f}")

    # 按验证期 RMSE 选模型；与基线比不占优时保留基线作为最终模型
    ranked = sorted(candidates.items(), key=lambda kv: (kv[1]["valid_rmse"], kv[0]))
    best_name, best = ranked[0]
    use_baseline = best["valid_rmse"] >= baseline_valid_rmse
    if use_baseline:
        final_model_name = "seasonal_naive_lag7"
        print("验证期最优统计模型未超过朴素基线，最终采用朴素基线。")
    else:
        final_model_name = best_name
        print(f"验证期选中模型：{final_model_name}（RMSE={best['valid_rmse']:,.0f}）")

    # ---------- 3. 选中模型在 train+valid 重训，测试期只评估一次 ----------
    train_valid = model_df.loc[model_df["split"].isin(["train", "valid"])]
    test = model_df.loc[model_df["split"].eq("test")]
    bundle: dict = {
        "version": "0.2.0",
        "outlets": sorted(train["outlet"].unique()),
        "valid_margin": float(np.quantile(np.abs(y.loc[valid.index] - best["valid_pred"]), .95)),
        "owner": "B-李佩金",
        "data_source": source,
        "split_bounds": {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in bounds.items()},
        "final_model": final_model_name,
    }

    if use_baseline:
        model_df["pred_final"] = model_df["pred_baseline"]
        bundle.update({"kind": "baseline", "columns": [], "spec": None})
    else:
        columns = best["columns"]
        spec = best["spec"]
        X_tv = transform_design(train_valid, columns, spec)
        X_test = transform_design(test, columns, spec)
        if best["kind"] == "ridge":
            final = fit_ridge(X_tv, y.loc[train_valid.index], best["alpha"])
            tv_pred = final.predict(X_tv)
            test_pred = final.predict(X_test)
            bundle.update({"kind": "ridge", "model": final, "alpha": best["alpha"]})
        else:
            final = fit_ols(X_tv, y.loc[train_valid.index])
            tv_pred = predict_ols(final, X_tv)
            test_pred = predict_ols(final, X_test)
            bundle.update({"kind": "ols", "model": final, "result": final})
        model_df.loc[train_valid.index, "pred_final"] = tv_pred
        model_df.loc[test.index, "pred_final"] = test_pred
        bundle.update({"columns": columns, "spec": spec})

    all_metrics += metrics_table(model_df, "daily_net_sales", "pred_final", final_model_name, "test")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUTPUT_DIR / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n=== 验证期 / 测试期指标（整体）===")
    print(
        metrics_df.loc[metrics_df["outlet"].eq("ALL")]
        .assign(MAE=lambda d: d["MAE"].map(lambda x: f"{x:,.0f}"),
                RMSE=lambda d: d["RMSE"].map(lambda x: f"{x:,.0f}"),
                R2=lambda d: d["R2"].map(lambda x: f"{x:.3f}"))
        .to_string(index=False)
    )

    # ---------- 4. 残差诊断 ----------
    residual_diagnostics(model_df, bundle, final_model_name, train_valid, test, columns if not use_baseline else [])

    # ---------- 5. 产物 ----------
    pred_cols = ["outlet", "date", "split", "daily_net_sales", "pred_final", "pred_baseline"]
    model_df.loc[test.index, pred_cols].assign(residual=lambda d: d["daily_net_sales"] - d["pred_final"]).to_csv(
        OUTPUT_DIR / "regression_predictions_test.csv", index=False, encoding="utf-8-sig"
    )

    daily.to_csv(OUTPUT_DIR / "regression_daily_history.csv", index=False, encoding="utf-8-sig")

    if bundle["kind"] == "ols":
        result = bundle["result"]
        ci = result.conf_int()
        coef_df = pd.DataFrame({
            "term": result.params.index,
            "coefficient": result.params.values,
            "std_error": result.bse.values,
            "t_value": result.tvalues.values,
            "p_value": result.pvalues.values,
            "ci_lower": ci[0].values,
            "ci_upper": ci[1].values,
        })
        coef_df["unit_note"] = np.where(
            coef_df["term"].str.startswith(("sales_", "receipts_")),
            "每增加 1 IDR / 1 笔历史量的销售额变化（IDR）",
            "相对参照类别的销售额差异（IDR）",
        )
    elif bundle["kind"] == "ridge":
        pipe = bundle["model"]
        ridge = pipe.named_steps["ridge"]
        scaler = pipe.named_steps["standardscaler"]
        coef_df = pd.DataFrame({
            "term": bundle["columns"],
            "coefficient_original_scale": ridge.coef_ / scaler.scale_,
            "coefficient_standardized": ridge.coef_,
            "note": "岭回归扩展模型，不提供 OLS 显著性检验",
        })
    else:
        coef_df = pd.DataFrame({"term": ["baseline"], "note": ["预测值 = 上周同星期销售额"]})
    if bundle["kind"] == "ridge":
        coef_df.loc[len(coef_df)] = [
            "const", ridge.intercept_ - scaler.mean_ @ (ridge.coef_ / scaler.scale_),
            ridge.intercept_, "原始尺度及标准化尺度下的截距"]
    coef_df.to_csv(OUTPUT_DIR / "regression_coefficients.csv", index=False, encoding="utf-8-sig")

    import joblib
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n模型与结果已保存至 {OUTPUT_DIR}（模型文件：{MODEL_PATH.name}）")


def residual_diagnostics(
    model_df: pd.DataFrame, bundle: dict, final_model_name: str,
    train_valid: pd.DataFrame, test: pd.DataFrame, columns: list[str],
) -> None:
    """残差图、异方差/自相关检验、影响点与共线性诊断。"""
    diag: dict = {"final_model": final_model_name}
    model_df["residual_final"] = model_df["daily_net_sales"] - model_df["pred_final"]
    tv_resid = model_df.loc[train_valid.index, "residual_final"].astype(float)
    test_resid = model_df.loc[test.index, "residual_final"].astype(float)

    # 图 1：测试期四联诊断图
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    ax = axes[0]
    ax.scatter(model_df.loc[test.index, "pred_final"], model_df.loc[test.index, "daily_net_sales"], s=14, alpha=0.6)
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set(xlabel="预测净销售额 (IDR)", ylabel="实际净销售额 (IDR)", title="测试期：实际 vs 预测")

    ax = axes[1]
    ax.scatter(model_df.loc[test.index, "pred_final"], test_resid, s=14, alpha=0.6)
    ax.axhline(0, color="r", ls="--", lw=1)
    ax.set(xlabel="预测净销售额 (IDR)", ylabel="残差 (IDR)", title="测试期：残差 vs 拟合值")

    ax = axes[2]
    sm.qqplot(test_resid.to_numpy(), line="45", fit=True, ax=ax, markersize=3, alpha=0.6)
    ax.set(title="测试期：残差 Q-Q 图")

    ax = axes[3]
    std = test_resid.std(ddof=1)
    ax.scatter(model_df.loc[test.index, "pred_final"], np.sqrt(np.abs(test_resid / std)), s=14, alpha=0.6)
    ax.set(xlabel="预测净销售额 (IDR)", ylabel="√|标准化残差|", title="测试期：尺度-位置图")
    fig.suptitle(f"回归残差诊断（最终模型：{final_model_name}）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regression_diagnostics.png", dpi=150)
    plt.close(fig)

    # 图 2：残差时间线，观察时间相关性
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for outlet, sub in model_df.groupby("outlet"):
        sub = sub.sort_values("date")
        ax.plot(sub["date"], sub["residual_final"], lw=0.7, alpha=0.75, label=outlet)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(bounds_start := pd.Timestamp(bundle["split_bounds"]["test_start"]), color="red", ls="--", lw=1)
    ax.set(xlabel="日期", ylabel="残差 (IDR)", title="残差时间线（红线右侧为测试期）")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regression_residual_timeline.png", dpi=150)
    plt.close(fig)

    # 检验：异方差、自相关（按门店）、共线性
    if columns and bundle["kind"] in ("ols", "ridge"):
        spec = bundle["spec"]
        X_tv = transform_design(train_valid, columns, spec)
        X_const = sm.add_constant(X_tv.astype(float), has_constant="add")
        bp = het_breuschpagan(tv_resid.to_numpy(), X_const.to_numpy())
        diag["breusch_pagan"] = {"lm_stat": float(bp[0]), "lm_p": float(bp[1]), "f_stat": float(bp[2]), "f_p": float(bp[3])}
        diag["vif"] = {
            col: float(variance_inflation_factor(X_const.to_numpy(), i))
            for i, col in enumerate(X_const.columns) if col != "const"
        }
        if columns:
            # 用同一设计矩阵的 OLS 辅助诊断影响点
            infl = OLSInfluence(fit_ols(X_tv, train_valid["daily_net_sales"]))
            cooks = pd.Series(infl.cooks_distance[0], index=X_tv.index)
            top = cooks.nlargest(8)
            diag["top_cooks_distance"] = [
                {
                    "outlet": model_df.at[i, "outlet"],
                    "date": str(model_df.at[i, "date"].date()),
                    "cooks_d": float(v),
                }
                for i, v in top.items()
            ]

    diag["autocorrelation_by_outlet"] = {}
    for outlet, sub in model_df.loc[train_valid.index].groupby("outlet"):
        r = sub.sort_values("date")["residual_final"].to_numpy(dtype=float)
        diag["autocorrelation_by_outlet"][outlet] = {
            "durbin_watson": float(durbin_watson(r)),
            "acf_lag1": float(pd.Series(r).autocorr(1)),
            "acf_lag7": float(pd.Series(r).autocorr(7)),
        }
    diag["test_residual_mean"] = float(test_resid.mean())
    diag["test_residual_std"] = float(test_resid.std(ddof=1))
    (OUTPUT_DIR / "regression_diagnostics.json").write_text(
        json.dumps(diag, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
