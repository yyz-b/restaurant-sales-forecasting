"""Render the remote pipelines' outputs. No fitting or decision threshold tuning in the UI."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .core import read_csv, read_json, csv_bytes
from .presentation import chart, metric, note, heading, comparison, TEAL, BLUE, ORANGE

METHODS = {"seasonal_naive_lag7": "上周同日", "ridge_full": "岭回归", "ols_core": "OLS 核心",
           "ols_full": "OLS 全特征", "ols_interaction": "OLS 交互项",
           "majority": "多数类基线", "logistic_0.5": "Logistic · 50%", "logistic_selected":"Logistic · 验证期选线"}
LABELS = {"model":"模型", "method":"模型", "outlet":"门店", "n":"样本数", "R2":"R²",
          "precision":"精确率", "recall":"召回率", "f1":"F1", "roc_auc":"ROC-AUC",
          "pr_auc":"平均精确率", "brier":"Brier", "tp":"命中", "fp":"误报", "fn":"漏报",
          "term":"特征", "estimate":"原始系数", "coefficient_standardized":"标准化系数",
          "odds_ratio":"优势比", "or_lower_95_approx":"95% 下限", "or_upper_95_approx":"95% 上限"}
FEATURES = {"sales_lag_1":"昨日净销售额", "sales_lag_7":"上周同日净销售额",
            "sales_mean_7_past":"近 7 日平均销售额", "receipts_lag_1":"昨日交易笔数",
            "receipts_lag_7":"上周同日交易笔数", "const":"截距", "intercept":"截距"}


def table(frame, columns):
    show = frame[columns].copy()
    for code in ("model", "method"):
        if code in show:
            show[code] = show[code].replace(METHODS)
    if "term" in show:
        show["term"] = show.term.str.split("__").str[-1].replace(FEATURES)
    if "precision" in show:
        show.loc[(show.tp + show.fp) == 0, "precision"] = np.nan
    for key in show.select_dtypes(include="float"):
        show[key] = show[key].map(lambda x: "—" if pd.isna(x) else
                                  f"{x:,.0f}" if key in ("MAE","RMSE") else f"{x:,.3f}")
    st.dataframe(show.rename(columns=LABELS), hide_index=True, width="stretch")


def series_chart(part, fields, key, title):
    fig = go.Figure()
    for (field, name), dash, color in zip(fields,["solid","dash","dot"],[TEAL,BLUE,ORANGE]):
        fig.add_scatter(x=part.date, y=part[field], name=name, mode="lines",
                        line=dict(color=color,dash=dash,width=2.4),
                        hovertemplate="%{y:,.0f} IDR<extra>%{fullData.name}</extra>")
    if len(fields)==1:
        fig.add_hline(y=0, line_dash="dot", line_color=ORANGE)
    fig.update_xaxes(tickformat="%m/%d")
    fig.update_yaxes(title=title,tickformat="~s")
    fig.update_layout(hovermode="x unified")
    chart(fig, 300, key)


def regression(root, pkg, scores, store):
    report = pkg.report
    test = scores[scores.split.eq("test")]
    selected = test[test.outlet.eq(store)]
    base = selected[selected.model.eq("seasonal_naive_lag7")].iloc[0]
    best = selected[selected.model.eq(report["method"])].iloc[0]
    improvement = 1 - best.RMSE / base.RMSE
    cols = st.columns(4)
    metric(cols[0],"平均绝对误差 · IDR",f"{best.MAE:,.0f}",f"基线 {base.MAE:,.0f}")
    metric(cols[1],"均方根误差 · IDR",f"{best.RMSE:,.0f}",f"基线 {base.RMSE:,.0f}")
    metric(cols[2],"决定系数 R²",f"{best.R2:.3f}",f"基线 {base.R2:.3f}")
    metric(cols[3],"RMSE 降幅",f"{improvement:.1%}",f"对比上周同日 · {best.n} 条")
    rows = pkg.predictions
    if store != "ALL":
        rows = rows[rows.outlet.eq(store)]
    covered = rows.actual.between(rows.lower, rows.upper)
    note(f"单日经验预测区间覆盖 {covered.sum()} / {len(rows)} 条实绩（{covered.mean():.1%}）。"
         "整体 R² 会受到门店间销售水平差异影响，判断单店表现时请查看分店结果。")
    with st.container(border=True):
        st.subheader("测试期表现")
        table(test[test.model.eq(report["method"])], ["outlet","n","MAE","RMSE","R2"])
        st.caption("金额单位为 IDR。单店 R² 为负时，预测误差平方和高于直接使用该店测试期均值。")
    with st.container(border=True):
        shop = store if store != "ALL" else st.selectbox("逐日曲线门店", sorted(rows.outlet.unique()),key="curve_store")
        part = rows[rows.outlet.eq(shop)].sort_values("date")
        mode = st.segmented_control("曲线", ["预测与实际","残差"],default="预测与实际",key="reg_graph",
                                    label_visibility="collapsed",selection_mode="single")
        if mode == "残差":
            series_chart(part,[("residual","实际减预测")],"residual","残差 / IDR")
        else:
            series_chart(part,[("actual","实际"),("prediction","岭回归"),("pred_baseline","上周同日")],
                         "fits","净销售额 / IDR")
    with st.expander("验证期选模与参数解释"):
        table(scores[(scores.split=="valid") & (scores.outlet=="ALL")], ["model","n","MAE","RMSE","R2"])
        st.write(f"按整体验证 RMSE 选出岭回归，α = {report['alpha']:g}。训练与验证数据合并重训至 "
                 f"{report['training_end']}，单日区间半宽取验证期绝对误差 P95。")
        coef = pkg.coefficients
        beta = coef.set_index("term").at["sales_mean_7_past","estimate"]
        st.write(f"固定其他输入，近 7 日均值每增加 10,000 IDR，预测值变化约 {beta*10000:+,.0f} IDR。"
                 "这是模型中的条件关联。门店、星期和月份的参照为 SHOP001、周一和 1 月。")
        table(coef,["term","estimate","coefficient_standardized"])
        diag = read_json(root / "b/diagnostics.json")
        st.caption(f"训练与验证期 Breusch–Pagan 检验 p = {diag['breusch_pagan']['lm_p']:.4f}。"
                   "残差方差可能不恒定，未来区间覆盖率没有保证。")


def classification(root, pkg, scores, store):
    st.caption("工作台回放 V1 的分类结果。V2 为独立实验，高峰开始和延续的预警线分别为 25% 和 50%。")
    part = scores[scores.outlet.eq(store)]
    test = part[part.split.eq("test")]
    main = test[test.method.eq("logistic_selected")].iloc[0]
    valid = part[(part.split=="valid") & (part.method=="logistic_selected")].iloc[0]
    cols = st.columns(4)
    for col,k in zip(cols,["precision","recall","f1","roc_auc"]):
        fmt = ".1%" if k in ("precision","recall") else ".3f"
        undefined = (k=="precision" and main.tp+main.fp==0) or (k=="recall" and main.positives==0)
        value = "—" if pd.isna(main[k]) or undefined else format(main[k],fmt)
        metric(col,LABELS[k],value,"验证期 "+format(valid[k],fmt))
    note(f"验证期有 {valid.positives}/{valid.n} 个高销售日，测试期为 {main.positives}/{main.n}。"
         f"按 {main.threshold:.0%} 预警线，测试期命中 {main.tp} 次、误报 {main.fp} 次、漏报 {main.fn} 次。"
         "当前结果不支持实际预警。", True)
    l,r = st.columns([1.12,1])
    with l.container(border=True):
        st.subheader("混淆矩阵")
        fig = go.Figure(go.Heatmap(z=[[main.tn,main.fp],[main.fn,main.tp]],
            x=["未预警","预警"],y=["实际普通日","实际高销售日"],
            text=[["正确排除","误报"],["漏报","命中"]],texttemplate="%{text}<br>%{z}",
            textfont=dict(size=16),colorscale=[[0,"#f0f6f6"],[1,"#08796d"]],
            showscale=False,xgap=5,ygap=5,hovertemplate="%{y} · %{x} · %{z} 次<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        chart(fig,244,"confusion")
    with r.container(border=True):
        st.subheader("两条阈值如何使用")
        st.caption("实际净销售额达到本店训练期 P75，即为高销售日。")
        comparison([(shop, f"{item['sales_threshold']:,.2f} IDR") for shop,item in pkg.thresholds.items()])
        st.write(f"模型概率达到 {main.threshold:.0%} 即预警。该阈值按整体验证期 F1 选定。")
        st.caption("标签版本 "+next(iter(pkg.thresholds.values()))["threshold_version"])
    with st.container(border=True):
        st.subheader("同一测试样本下的基线对比")
        fields = ["n","tp","fp","fn","precision","recall","f1","roc_auc","pr_auc","brier"]
        table(test, ["method",*fields])
        st.caption("Brier 越低越好。未发出预警时精确率无定义，显示为 —。")
    with st.expander("分店结果与验证期阈值选择"):
        table(scores[(scores.split=="test") & (scores.method=="logistic_selected")], ["outlet",*fields])
        sweep = read_csv(root / "c/sweep.csv", ["threshold","precision","recall","f1"])
        fig = go.Figure()
        for k,dash in zip(["precision","recall","f1"],["solid","dash","dot"]):
            fig.add_scatter(x=sweep.threshold, y=sweep[k], name=LABELS[k], line=dict(dash=dash))
        fig.add_vline(x=main.threshold,line_dash="dash",line_color="#60747a")
        fig.update_xaxes(tickformat=".0%",title="验证期概率阈值")
        fig.update_yaxes(range=[0,1])
        chart(fig,270,"sweep")
        st.caption("阈值扫描仅使用整体验证集，图中竖线为固定预警线。")
    with st.expander("Logistic 参数与优势比"):
        coef = pkg.coefficients
        effect = coef.set_index("term").loc["numeric__sales_mean_7_past"]
        st.write(f"其他输入不变，近 7 日均值每提高一个训练期标准差，高销售日的优势变为原来的 "
                 f"{effect.odds_ratio:.2f} 倍，近似 95% 区间为 {effect.or_lower_95_approx:.2f} 至 "
                 f"{effect.or_upper_95_approx:.2f}。优势指概率与其补数之比，不能按概率倍数或因果效应解读。")
        st.caption("门店参照 SHOP001，星期参照周一。数值变量按训练期标准差计。")
        table(coef, ["term","odds_ratio","or_lower_95_approx","or_upper_95_approx"])


def evaluation(root, reg, clf):
    r = reg.report
    heading("模型评估", f"测试期 {r['evaluation_start']} 至 {r['evaluation_end']}。经营页的筛选不会改变评估样本。")
    one, two = st.columns([2,1])
    mode = one.segmented_control("评估任务",["销售额回归","高峰分类"],default="销售额回归",key="task")
    shops = ["ALL", *sorted(clf.thresholds)]
    store = two.selectbox("评估范围",shops,format_func=lambda s:"全部门店" if s=="ALL" else s,key="eval_shop")
    is_reg = mode != "高峰分类"
    folder, pkg, render = ("b",reg,regression) if is_reg else ("c",clf,classification)
    scores = read_csv(root / folder / "metrics.csv",["outlet","split","n"])
    render(root,pkg,scores,store)
    with st.expander("逐日回测记录与下载"):
        rows = pkg.predictions
        if store != "ALL":
            rows = rows[rows.outlet.eq(store)]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button("下载回测 CSV",csv_bytes(rows),f"{pkg.task}_{store}.csv","text/csv")
