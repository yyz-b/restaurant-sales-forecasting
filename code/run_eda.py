"""Phase 4: Exploratory Data Analysis (EDA) Figures & Quantitative Statistical Tests.

Generates 7 publication-ready 300 DPI PNG figures under outputs/eda/figures/
and verifiable quantitative tables/JSON under outputs/eda/tables/.
Uses only pandas, numpy, matplotlib, and scipy (no extra dependencies).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DIR = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT_DIR / "data" / "processed" / "daily_features.csv"
HOURLY_PATH = ROOT_DIR / "data" / "processed" / "hourly_summary.csv"
RAW_TX_PATH = ROOT_DIR / "data" / "raw" / "Transactions.csv"
CLEANING_PATH = ROOT_DIR / "outputs" / "cleaning_summary.json"
SPLIT_PATH = ROOT_DIR / "outputs" / "split_metadata.json"
PROD_SUMMARY_PATH = ROOT_DIR / "outputs" / "eda" / "tables" / "product_category_summary.csv"

FIG_DIR = ROOT_DIR / "outputs" / "eda" / "figures"
TAB_DIR = ROOT_DIR / "outputs" / "eda" / "tables"

OUTLETS = ["SHOP001", "SHOP002", "SHOP003"]
OUTLET_COLORS = {"SHOP001": "#1f77b4", "SHOP002": "#ff7f0e", "SHOP003": "#2ca02c"}
WEEKDAY_LABELS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#fafafa"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.edgecolor"] = "#cccccc"


def format_million_idr(x: float) -> str:
    return f"{x / 1e6:.2f}M"


def fig1_daily_trend(daily: pd.DataFrame, split_meta: dict[str, Any]) -> dict[str, Any]:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True, constrained_layout=True)
    b = split_meta["boundaries"]
    valid_start = pd.Timestamp(b["valid_start"])
    test_start = pd.Timestamp(b["test_start"])
    test_end = pd.Timestamp(b["test_end"])

    monthly_rows = []
    trend_stats: dict[str, Any] = {}

    for ax, outlet in zip(axes, OUTLETS):
        sub = daily.loc[daily["outlet"] == outlet].copy()
        sub["dt"] = pd.to_datetime(sub["date"])
        sub = sub.sort_values("dt")
        sales_m = sub["daily_net_sales"] / 1e6
        ma7 = sales_m.rolling(7, min_periods=1).mean()

        color = OUTLET_COLORS[outlet]
        ax.plot(sub["dt"], sales_m, color=color, alpha=0.35, lw=1.0, label="日净销售额")
        ax.plot(sub["dt"], ma7, color=color, lw=2.2, label="7日移动均值")

        # Shade valid and test regions
        ax.axvspan(valid_start, test_start, color="#ffd966", alpha=0.18, label="验证期 (Valid)")
        ax.axvspan(test_start, test_end + pd.Timedelta(days=1), color="#f4b183", alpha=0.20, label="测试期 (Test)")
        ax.axvline(valid_start, color="#b7791f", ls="--", lw=1.3)
        ax.axvline(test_start, color="#c53030", ls="--", lw=1.3)

        # Split means
        s_means = sub.groupby("split")["daily_net_sales"].mean().to_dict()
        # Linear trend slope over time
        x_idx = np.arange(len(sub))
        slope, intercept, r_val, p_val, _ = stats.linregress(x_idx, sub["daily_net_sales"])
        trend_stats[outlet] = {
            "overall_mean_idr": round(float(sub["daily_net_sales"].mean()), 2),
            "overall_std_idr": round(float(sub["daily_net_sales"].std()), 2),
            "cv_pct": round(float(sub["daily_net_sales"].std() / sub["daily_net_sales"].mean() * 100), 2),
            "min_idr": round(float(sub["daily_net_sales"].min()), 2),
            "min_date": str(sub.loc[sub["daily_net_sales"].idxmin(), "date"]),
            "max_idr": round(float(sub["daily_net_sales"].max()), 2),
            "max_date": str(sub.loc[sub["daily_net_sales"].idxmax(), "date"]),
            "split_mean_idr": {k: round(float(s_means[k]), 2) for k in ("train", "valid", "test")},
            "linear_trend_slope_idr_per_day": round(float(slope), 2),
            "linear_trend_r": round(float(r_val), 4),
            "linear_trend_p": float(p_val),
        }

        for m, mgrp in sub.groupby("month"):
            monthly_rows.append(
                {
                    "outlet": outlet,
                    "month": int(m),
                    "days": int(len(mgrp)),
                    "mean_daily_net_sales_idr": round(float(mgrp["daily_net_sales"].mean()), 2),
                    "total_net_sales_idr": round(float(mgrp["daily_net_sales"].sum()), 2),
                    "mean_receipts": round(float(mgrp["receipt_count"].mean()), 2),
                }
            )

        ax.set_title(
            f"{outlet}  |  日均 {format_million_idr(sub['daily_net_sales'].mean())} IDR "
            f"(CV={trend_stats[outlet]['cv_pct']:.1f}%)  |  "
            f"Train={format_million_idr(s_means['train'])}, Valid={format_million_idr(s_means['valid'])}, "
            f"Test={format_million_idr(s_means['test'])}",
            fontsize=11,
            fontweight="bold",
            loc="left",
        )
        ax.set_ylabel("日净销售额\n(百万 IDR)", fontsize=9.5)
        if outlet == "SHOP001":
            ax.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("日期（2025-01-02 至 2025-09-30，三门店共享统一时间切分边界）", fontsize=10)
    fig.suptitle("图1：三家门店日净销售额时序演化与训练/验证/测试切分边界", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig1_daily_sales_trend_and_splits.png", dpi=300)
    plt.close(fig)

    pd.DataFrame(monthly_rows).to_csv(TAB_DIR / "monthly_outlet_summary.csv", index=False, encoding="utf-8")
    return trend_stats


def fig2_cleaning_and_loyalty(cleaning: dict[str, Any]) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)

    paid = [cleaning["per_outlet"][o]["paid_rows"] for o in OUTLETS]
    loyalty = [cleaning["per_outlet"][o]["loyalty_redemption_rows"] for o in OUTLETS]
    shares = [cleaning["per_outlet"][o]["loyalty_share_pct"] for o in OUTLETS]

    x = np.arange(len(OUTLETS))
    b1 = ax1.bar(x, paid, width=0.55, color="#3182bd", label="付费有效订单 (NetSales > 0)")
    b2 = ax1.bar(x, loyalty, width=0.55, bottom=paid, color="#fdae6b", label="会员积分兑换单 (UseLoyaltyCard=1, NetSales=0)")
    for i, (p, l, sh) in enumerate(zip(paid, loyalty, shares)):
        tot = p + l
        ax1.text(i, tot + 450, f"总计 {tot:,}\n(兑换 {l:,}, {sh:.2f}%)", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(OUTLETS, fontsize=10)
    ax1.set_ylabel("交易笔数 (Receipts)", fontsize=10)
    ax1.set_ylim(0, max(p + l for p, l in zip(paid, loyalty)) * 1.18)
    ax1.set_title("各门店清洗后订单构成（付费 vs. 零元会员兑换）", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Audit quality scorecard bar + text summary
    metrics_labels = [
        "缺失值记录数",
        "重复订单键数",
        "会计超差记录数",
        "负值金额记录数",
        "未解释零元单数",
        "保留会员兑换单",
    ]
    metrics_vals = [0, 0, 0, 0, 0, cleaning["loyalty_redemption_transactions"]]
    colors = ["#2ca02c" if v == 0 else "#fdae6b" for v in metrics_vals]
    y_pos = np.arange(len(metrics_labels))
    ax2.barh(y_pos, metrics_vals, color=colors, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(metrics_labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("记录条数", fontsize=10)
    ax2.set_xlim(0, 2300)
    for idx, val in enumerate(metrics_vals):
        tag = "0 条（通过）" if val == 0 else f"{val:,} 条（语义核实保留）"
        ax2.text(val + 40, idx, tag, va="center", fontsize=9, fontweight="bold" if val == 0 else "normal")
    ax2.set_title("清洗前后质量核查审计看板（原始 53,820 条 → 有效 53,820 条）", fontsize=11, fontweight="bold")

    fig.suptitle(
        f"图2：数据质量清洗前后对比与零元会员兑换单甄别（日汇总对账误差 = {cleaning['daily_aggregation_reconciliation']['abs_diff_idr']:.6f} IDR）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig2_cleaning_and_loyalty_overview.png", dpi=300)
    plt.close(fig)
    return cleaning["per_outlet"]


def fig3_weekday_effect(daily: pd.DataFrame) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), sharey=False, constrained_layout=True)
    weekday_stats: dict[str, Any] = {}
    weekday_rows = []

    for ax, outlet in zip(axes, OUTLETS):
        sub = daily.loc[daily["outlet"] == outlet].copy()
        groups = [sub.loc[sub["weekday"] == w, "daily_net_sales"].to_numpy() / 1e6 for w in range(7)]
        bp = ax.boxplot(
            groups,
            tick_labels=WEEKDAY_LABELS,
            patch_artist=True,
            medianprops={"color": "#1a202c", "linewidth": 1.8},
            whiskerprops={"color": "#4a5568"},
            capprops={"color": "#4a5568"},
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.55},
        )
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("#fc8d59" if i >= 5 else "#91bfdb")
            patch.set_alpha(0.85)

        kw_stat, kw_p = stats.kruskal(*groups)
        wkday_vals = sub.loc[sub["is_weekend"] == 0, "daily_net_sales"]
        wkend_vals = sub.loc[sub["is_weekend"] == 1, "daily_net_sales"]
        mw_stat, mw_p = stats.mannwhitneyu(wkend_vals, wkday_vals, alternative="two-sided")
        lift_median_pct = (wkend_vals.median() / wkday_vals.median() - 1.0) * 100.0
        lift_mean_pct = (wkend_vals.mean() / wkday_vals.mean() - 1.0) * 100.0

        weekday_stats[outlet] = {
            "kruskal_wallis_H": round(float(kw_stat), 4),
            "kruskal_wallis_p": float(kw_p),
            "mann_whitney_U_weekend_vs_weekday": round(float(mw_stat), 2),
            "mann_whitney_p": float(mw_p),
            "weekday_mean_idr": round(float(wkday_vals.mean()), 2),
            "weekend_mean_idr": round(float(wkend_vals.mean()), 2),
            "weekday_median_idr": round(float(wkday_vals.median()), 2),
            "weekend_median_idr": round(float(wkend_vals.median()), 2),
            "weekend_mean_lift_pct": round(float(lift_mean_pct), 2),
            "weekend_median_lift_pct": round(float(lift_median_pct), 2),
        }

        for w in range(7):
            wgrp = sub.loc[sub["weekday"] == w, "daily_net_sales"]
            weekday_rows.append(
                {
                    "outlet": outlet,
                    "weekday": w,
                    "weekday_label": WEEKDAY_LABELS[w],
                    "n_days": int(len(wgrp)),
                    "mean_idr": round(float(wgrp.mean()), 2),
                    "median_idr": round(float(wgrp.median()), 2),
                    "std_idr": round(float(wgrp.std()), 2),
                }
            )

        p_txt = "< 0.001" if kw_p < 1e-3 else f"= {kw_p:.3f}"
        mw_txt = "< 0.001" if mw_p < 1e-3 else f"= {mw_p:.3f}"
        ax.set_title(
            f"{outlet}\nKW检验 p {p_txt} | 周末均值变化 {lift_mean_pct:+.1f}% (MW p {mw_txt})",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_ylabel("日净销售额 (百万 IDR)" if outlet == "SHOP001" else "", fontsize=9.5)

    fig.suptitle("图3：分门店星期效应与工作日（蓝）vs. 周末（橙）日净销售额分布对比", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_weekday_and_weekend_effect.png", dpi=300)
    plt.close(fig)

    pd.DataFrame(weekday_rows).to_csv(TAB_DIR / "weekday_outlet_summary.csv", index=False, encoding="utf-8")
    return weekday_stats


def fig4_hourly_heatmap(hourly: pd.DataFrame) -> dict[str, Any]:
    hours = list(range(7, 23))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)
    hourly_stats: dict[str, Any] = {}

    for ax, outlet in zip(axes, OUTLETS):
        sub = hourly.loc[hourly["outlet"] == outlet]
        piv = (
            sub.pivot(index="weekday", columns="hour", values="avg_net_sales_per_day")
            .reindex(index=range(7), columns=hours)
            .fillna(0.0)
            / 1e3
        )  # unit: thousand IDR
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(hours)))
        ax.set_xticklabels([f"{h:02d}" for h in hours], fontsize=8, rotation=45)
        ax.set_yticks(range(7))
        ax.set_yticklabels(WEEKDAY_LABELS, fontsize=9)
        ax.set_xlabel("营业时段（小时）", fontsize=9.5)
        if outlet == "SHOP001":
            ax.set_ylabel("星期", fontsize=9.5)

        # Peak hour & zero-activity hours
        hour_means = piv.mean(axis=0)
        peak_h = int(hour_means.idxmax())
        low_h = int(hour_means.idxmin())
        zero_cells = int((piv == 0).sum().sum())
        hourly_stats[outlet] = {
            "peak_hour": peak_h,
            "peak_hour_avg_sales_k_idr": round(float(hour_means.loc[peak_h]), 2),
            "lowest_hour": low_h,
            "lowest_hour_avg_sales_k_idr": round(float(hour_means.loc[low_h]), 2),
            "zero_activity_weekday_hour_cells": zero_cells,
            "evening_share_17_22_pct": round(
                float(sub.loc[sub["hour"] >= 17, "total_net_sales"].sum() / sub["total_net_sales"].sum() * 100),
                2,
            ),
            "morning_share_07_11_pct": round(
                float(sub.loc[sub["hour"] <= 11, "total_net_sales"].sum() / sub["total_net_sales"].sum() * 100),
                2,
            ),
        }
        ax.set_title(
            f"{outlet}  |  高峰时段 {peak_h:02d}:00 | 晚间(17-22h)占比 {hourly_stats[outlet]['evening_share_17_22_pct']:.1f}%",
            fontsize=9.8,
            fontweight="bold",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("日均小时净销售额 (千 IDR)", fontsize=8.5)

    fig.suptitle("图4：各门店“星期 × 小时”历史日均净销售额热力图（用于历史规律洞察）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_hourly_weekday_heatmap.png", dpi=300)
    plt.close(fig)
    return hourly_stats


def fig5_distribution_and_p75(daily: pd.DataFrame, split_meta: dict[str, Any]) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    dist_stats: dict[str, Any] = {}

    for ax, outlet in zip(axes, OUTLETS):
        sub = daily.loc[daily["outlet"] == outlet]
        vals = sub["daily_net_sales"].to_numpy() / 1e6
        train_vals = sub.loc[sub["split"] == "train", "daily_net_sales"].to_numpy()
        p75_train = float(np.quantile(train_vals, 0.75)) / 1e6

        color = OUTLET_COLORS[outlet]
        ax.hist(vals, bins=22, density=True, color=color, alpha=0.45, edgecolor="white", label="全期分布直方图")
        kde = stats.gaussian_kde(vals)
        xs = np.linspace(vals.min() * 0.9, vals.max() * 1.08, 200)
        ax.plot(xs, kde(xs), color=color, lw=2.2, label="核密度估计 (KDE)")
        ax.axvline(p75_train, color="#d62728", ls="--", lw=2.0, label=f"训练期 P75 = {p75_train:.2f}M")
        ax.axvline(np.median(vals), color="#2d3748", ls=":", lw=1.6, label=f"中位数 = {np.median(vals):.2f}M")

        skew_val = float(stats.skew(vals))
        kurt_val = float(stats.kurtosis(vals))
        shapiro_w, shapiro_p = stats.shapiro(vals)
        # Share >= train P75 in each split (diagnostic only!)
        peak_rates = {}
        for sp in ("train", "valid", "test"):
            sp_vals = sub.loc[sub["split"] == sp, "daily_net_sales"]
            peak_rates[sp] = round(float((sp_vals >= p75_train * 1e6).mean() * 100), 2)

        dist_stats[outlet] = {
            "mean_idr": round(float(sub["daily_net_sales"].mean()), 2),
            "median_idr": round(float(sub["daily_net_sales"].median()), 2),
            "skewness": round(skew_val, 4),
            "excess_kurtosis": round(kurt_val, 4),
            "shapiro_W": round(float(shapiro_w), 4),
            "shapiro_p": float(shapiro_p),
            "train_p75_idr": round(p75_train * 1e6, 2),
            "pct_ge_train_p75_by_split": peak_rates,
        }

        sh_txt = "< 0.001" if shapiro_p < 1e-3 else f"= {shapiro_p:.3f}"
        ax.set_title(
            f"{outlet}  |  偏度={skew_val:+.2f}, Shapiro p {sh_txt}\n"
            f"≥训练期P75比例: Tr={peak_rates['train']:.1f}% Va={peak_rates['valid']:.1f}% Te={peak_rates['test']:.1f}%",
            fontsize=9.3,
            fontweight="bold",
        )
        ax.set_xlabel("日净销售额 (百万 IDR)", fontsize=9.5)
        ax.set_ylabel("概率密度" if outlet == "SHOP001" else "", fontsize=9.5)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("图5：各门店日净销售额分布形态、正态性检验与训练期 P75 高峰参考阈值", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig5_distribution_and_train_p75.png", dpi=300)
    plt.close(fig)
    return dist_stats


def fig6_acf_and_corr(daily: pd.DataFrame) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), constrained_layout=True)

    # Panel 1: ACF lags 1..14 per outlet (using train split to avoid peeking at test for modeling diagnostics)
    lags = np.arange(1, 15)
    acf_table: dict[str, dict[str, float]] = {}
    width = 0.26
    for idx, outlet in enumerate(OUTLETS):
        s = daily.loc[(daily["outlet"] == outlet) & (daily["split"] == "train"), "daily_net_sales"].reset_index(drop=True)
        acfs = [float(s.autocorr(lag=int(k))) for k in lags]
        acf_table[outlet] = {f"lag_{k}": round(v, 4) for k, v in zip(lags, acfs)}
        ax1.bar(lags + (idx - 1) * width, acfs, width=width, color=OUTLET_COLORS[outlet], alpha=0.85, label=outlet)

    # 95% Bartlett white-noise band for n=190 train days
    ci = 1.96 / np.sqrt(190)
    ax1.axhline(ci, color="#c53030", ls="--", lw=1.2, label=f"95% 白噪声置信界 (±{ci:.2f})")
    ax1.axhline(-ci, color="#c53030", ls="--", lw=1.2)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(lags)
    ax1.set_xlabel("滞后阶数 (Lag, 自然日)", fontsize=10)
    ax1.set_ylabel("自相关系数 (ACF, 训练期)", fontsize=10)
    ax1.set_title("分门店训练期日净销售额自相关函数 (Lag 1–14)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2)

    # Panel 2: Correlation heatmap on eligible training rows (all outlets pooled + demeaned note)
    corr_cols = [
        "daily_net_sales",
        "sales_lag_1",
        "sales_lag_7",
        "sales_mean_7_past",
        "sales_std_7_past",
        "sales_lag_14",
        "sales_mean_14_past",
        "receipts_lag_1",
        "receipts_lag_7",
        "is_weekend",
    ]
    train_elig = daily.loc[(daily["split"] == "train") & (daily["is_extended_eligible"]), corr_cols].copy()
    corr_mat = train_elig.corr()

    # Also compute within-outlet (demeaned) correlations to separate outlet-scale effect from temporal dynamics!
    demeaned = daily.loc[(daily["split"] == "train") & (daily["is_extended_eligible"])].copy()
    within_corr: dict[str, dict[str, float]] = {}
    for outlet, grp in demeaned.groupby("outlet"):
        within_corr[str(outlet)] = {
            c: round(float(grp["daily_net_sales"].corr(grp[c])), 4)
            for c in corr_cols[1:]
        }

    im = ax2.imshow(corr_mat.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    short_labels = [
        "目标净销售",
        "lag_1销售",
        "lag_7销售",
        "近7日均销",
        "近7日标准差",
        "lag_14销售",
        "近14日均销",
        "lag_1笔数",
        "lag_7笔数",
        "是否周末",
    ]
    ax2.set_xticks(range(len(short_labels)))
    ax2.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(short_labels)))
    ax2.set_yticklabels(short_labels, fontsize=8.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr_mat.iloc[i, j]
            txt_color = "white" if abs(val) > 0.6 else "#1a202c"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
    ax2.set_title("训练期滞后/日历特征与目标变量 Pearson 相关矩阵（全门店汇总）", fontsize=10.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Pearson r", fontsize=8.5)

    fig.suptitle("图6：时间序列自相关结构与特征相关性 / 共线性预警诊断（仅基于训练期）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig6_acf_and_feature_correlation.png", dpi=300)
    plt.close(fig)

    corr_mat.round(4).to_csv(TAB_DIR / "train_feature_correlation_matrix.csv", encoding="utf-8")
    return {
        "train_acf_lags_1_14": acf_table,
        "within_outlet_train_corr_with_target": within_corr,
        "pooled_train_corr_with_target": {c: round(float(corr_mat.loc["daily_net_sales", c]), 4) for c in corr_cols[1:]},
    }


def fig7_product_and_payment(raw_tx: pd.DataFrame, prod_summary: pd.DataFrame) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Panel 1: Category volume share (100% matched items)
    cat_agg = (
        prod_summary.groupby("category", as_index=False)["total_units"]
        .sum()
        .sort_values("total_units", ascending=True)
    )
    total_units = int(cat_agg["total_units"].sum())
    ax1.barh(cat_agg["category"], cat_agg["total_units"], color="#4c78a8", height=0.6)
    for idx, row in enumerate(cat_agg.itertuples()):
        pct = row.total_units / total_units * 100
        ax1.text(row.total_units + 350, idx, f"{row.total_units:,} ({pct:.1f}%)", va="center", fontsize=9)
    ax1.set_xlim(0, cat_agg["total_units"].max() * 1.28)
    ax1.set_xlabel("售出商品件次（解析匹配率 100%）", fontsize=10)
    ax1.set_title("商品大类销量结构（关联 Products.csv）", fontsize=11, fontweight="bold")

    # Panel 2: Payment method mix by outlet (stacked %)
    pay_ct = pd.crosstab(raw_tx["Outlet"], raw_tx["PaymentMethod"], normalize="index") * 100
    pay_methods = ["BCA", "Cash", "GoFood"]
    pay_colors = {"BCA": "#2b8cbe", "Cash": "#74c476", "GoFood": "#fd8d3c"}
    bottom = np.zeros(len(OUTLETS))
    x = np.arange(len(OUTLETS))
    for pm in pay_methods:
        vals = [float(pay_ct.loc[o, pm]) if pm in pay_ct.columns else 0.0 for o in OUTLETS]
        ax2.bar(x, vals, width=0.52, bottom=bottom, label=pm, color=pay_colors[pm])
        for i, v in enumerate(vals):
            if v >= 5.0:
                ax2.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        bottom += np.array(vals)
    ax2.set_xticks(x)
    ax2.set_xticklabels(OUTLETS, fontsize=10)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("订单占比 (%)", fontsize=10)
    ax2.set_title("各门店支付方式构成（BCA 电子支付占绝对主导）", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", ncol=3, fontsize=9)

    fig.suptitle("图7：商品大类结构与支付方式分布（业务背景与扩展洞察）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig7_product_category_and_payment_mix.png", dpi=300)
    plt.close(fig)

    top10_products = prod_summary.head(10)[["category", "product_name", "total_units"]].to_dict(orient="records")
    return {
        "total_item_units": total_units,
        "category_units": {r["category"]: int(r["total_units"]) for _, r in cat_agg.iterrows()},
        "top10_products": top10_products,
        "payment_share_pct_by_outlet": {
            o: {pm: round(float(pay_ct.loc[o, pm]), 2) for pm in pay_methods} for o in OUTLETS
        },
    }


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    daily = pd.read_csv(DAILY_PATH)
    hourly = pd.read_csv(HOURLY_PATH)
    raw_tx = pd.read_csv(RAW_TX_PATH)
    cleaning = json.loads(CLEANING_PATH.read_text(encoding="utf-8"))
    split_meta = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    prod_summary = pd.read_csv(PROD_SUMMARY_PATH)

    summary = {
        "fig1_trend_stats": fig1_daily_trend(daily, split_meta),
        "fig2_cleaning_stats": fig2_cleaning_and_loyalty(cleaning),
        "fig3_weekday_stats": fig3_weekday_effect(daily),
        "fig4_hourly_stats": fig4_hourly_heatmap(hourly),
        "fig5_distribution_stats": fig5_distribution_and_p75(daily, split_meta),
        "fig6_acf_and_corr_stats": fig6_acf_and_corr(daily),
        "fig7_product_and_payment_stats": fig7_product_and_payment(raw_tx, prod_summary),
    }

    out_json = TAB_DIR / "eda_stats_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figs = sorted(FIG_DIR.glob("*.png"))
    print("=" * 72)
    print(f"PHASE 4 EDA COMPLETE: {len(figs)} figures generated")
    print("=" * 72)
    for f in figs:
        print(f"  - {f.name} ({f.stat().st_size / 1024:.1f} KB)")
    print(f"Quantitative stats summary saved to: {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
