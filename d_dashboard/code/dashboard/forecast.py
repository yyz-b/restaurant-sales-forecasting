"""Joint one-day replay with retrospective truth kept separate from model inputs."""
from datetime import timedelta
import json
import logging

import pandas as pd
import streamlit as st

import team_models
from .core import InputError, WEEKDAYS
from .presentation import comparison, heading, history_plot, metric, note

DAY = timedelta(days=1)


def sync_dates(changed):
    state = st.session_state
    if changed == "target_date":
        state.history_end = state.target_date - DAY
    else:
        state.target_date = state.history_end + DAY


def set_case(store, date):
    st.session_state.forecast_outlet = store
    st.session_state.target_date = date
    st.session_state.history_end = date - DAY


def workbench(daily, regression, classification, bounds, live):
    start, end = [pd.Timestamp(bounds[k]).date() for k in ("test_start", "test_end")]
    heading("预测工作台", f"联合回测期 {start} 至 {end}。每天打烊后，用当时可见的历史预测下一天。",
            "本地计算 · 历史回测" if live else "离线回放")
    records = classification.predictions
    misses = records[(records.label == 1) & (records.prediction == 0)]
    false = records[(records.label == 0) & (records.prediction == 1)]
    # Open a reproducible real case, without using its observed outcome for inference.
    example = misses.iloc[0] if len(misses) else records.iloc[0]
    shops = sorted(records.outlet.unique())
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        store = col1.selectbox("预测门店", shops, index=shops.index(example.outlet), key="forecast_outlet")
        target = col2.date_input("目标日期", example.date.date(), min_value=start, max_value=end,
                                format="YYYY-MM-DD", key="target_date", on_change=sync_dates, args=("target_date",))
        cutoff = col3.date_input("历史截止日", example.date.date()-DAY, min_value=start-DAY,
                                max_value=end-DAY, format="YYYY-MM-DD", key="history_end",
                                on_change=sync_dates, args=("history_end",))
    try:
        req, hist = team_models.checked_history(daily, store, target, cutoff, bounds)
        with st.spinner("正在核对两项预测…"):
            b, c = team_models.lookup(req, hist, regression, classification, live)
    except (InputError, ValueError, OSError, ImportError, KeyError, TypeError) as exc:
        st.error(f"无法完成本次回测，请检查日期、依赖和交付版本。{exc}")
        return
    except Exception:
        logging.exception("Joint replay failed")
        st.error("本地模型无法运行，请重新构建或使用离线回放。")
        return
    sales, p, line, cut = b["prediction"], c["probability"], c["sales_threshold"], c["probability_threshold"]
    cols = st.columns(3)
    metric(cols[0], "预计净销售额 · IDR", f"{sales:,.0f}", f"区间 {b['lower']:,.0f} – {b['upper']:,.0f}")
    metric(cols[1], "高销售日概率", f"{p:.2%}", f"概率预警线 {cut:.0%}", bar=(p,cut))
    metric(cols[2], "分类结果", "触发预警" if c["is_peak"] else "未触发预警", f"本店高峰线 {line:,.0f} IDR")
    left, right = st.columns([2.05,1])
    with left.container(border=True):
        st.subheader("近 14 天销售与次日预测")
        history_plot(hist, target, b, c)
        st.caption("单位为 IDR。区间取验证期绝对误差的第 95 百分位，不保证未来覆盖率。")
    with right.container(border=True):
        st.subheader("回测核对")
        st.caption(f"{store}　{target:%m/%d} · {WEEKDAYS[target.weekday()]}")
        actual = float(b["actual"])
        gap = sales - actual
        verdict = {(True,True):"命中", (False,False):"正确排除", (True,False):"误报", (False,True):"漏报"}
        comparison([("实际销售额",f"{actual:,.0f} IDR"),
                    ("预测减实际",f"{gap:+,.0f} IDR"),
                    ("落入区间","是" if b["lower"] <= actual <= b["upper"] else "否"),
                    ("实际标签","高销售日" if c["label"] else "普通日"),
                    ("分类核对",verdict[c["is_peak"],bool(c["label"])])])
        st.caption("目标日实绩仅用于事后核对。")
    note(f"测试期内共 {int(records.label.sum())} 个高销售日，漏报 {len(misses)} 次，误报 {len(false)} 次。"
         "分类结果仅供回测，不宜作为排班或备货依据。", True)
    with st.container(horizontal=True):
        for name, rows in [("查看漏报案例",misses),("查看误报案例",false)]:
            if not rows.empty:
                ex = rows.iloc[0]
                st.button(name, on_click=set_case, args=(ex.outlet, ex.date.date()))
        export = {"request":req, "mode":"live" if live else "replay",
                  "regression":{k:b[k] for k in ("prediction","lower","upper","interval_label","model_version","training_end","source")},
                  "classification":{k:c[k] for k in ("probability","is_peak","probability_threshold","sales_threshold","threshold_version","model_version","training_end","source")},
                  "observed":{"net_sales":actual,"peak":bool(c["label"])}}
        st.download_button("下载本次回测",json.dumps(export,ensure_ascii=False,indent=2).encode(),
                           f"{store}_{target}.json","application/json",icon=":material/download:")
    with st.expander("查看输入历史与模型版本"):
        st.write(f"岭回归 {b['model_version']} 在训练和验证期重训至 {b['training_end']}。"
                 f"分类模型 {c['model_version']} 拟合至 {c['training_end']}，"
                 f"概率线由截至 {classification.report['validation_end']} 的验证集确定。")
        st.write(f"标签版本 {c['threshold_version']}。实际净销售额达到本店训练期 P75 即为高销售日，"
                 "分类概率达到预警线才会触发预警。两项预测使用各自的模型。")
        st.dataframe(hist.tail(7).rename(columns={"outlet":"门店","date":"日期","daily_net_sales":"净销售额 / IDR",
            "receipt_count":"交易笔数"}),hide_index=True,width="stretch")
