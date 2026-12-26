"""TABLE / SIGNAL · D 部分本地原型入口。"""
from pathlib import Path
from datetime import timedelta
import html
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.core import (APP_ROOT, DEFAULT_DATA, DEFAULT_HANDOFF, WEEKDAYS,
                            InputError, amount, csv_bytes, filter_daily, load_daily,
                            load_dataset, read_csv, read_json, signature)
from dashboard.artifacts import load_package, make_request, recorded_prediction
import team_models

from dashboard.presentation import COLORS, chart, heading
from dashboard.forecast import workbench
from dashboard.evaluation import evaluation

st.set_page_config(page_title="TABLE / SIGNAL · 门店经营观察台", layout="wide", initial_sidebar_state="auto")
st.html(APP_ROOT / "code/dashboard/styles.css")
PAGES = {"预测工作台":"query_stats", "经营总览":"dashboard", "销售洞察":"bar_chart",
         "模型评估":"analytics", "交付与运行":"folder_open"}

@st.cache_data(show_spinner=False)
def cached_data(path, stamp):
    return load_dataset(path)


def trend(frame, frequency="每日"):
    pieces = []
    for outlet, group in frame.groupby("outlet"):
        series = group.set_index("date")["daily_net_sales"].sort_index()
        series = series.reindex(pd.date_range(frame.date.min(), frame.date.max(), freq="D"))
        if frequency == "每周":
            series = series.resample("W-SUN").sum(min_count=1)
        part = series.rename("净销售额").rename_axis("日期").reset_index()
        part["门店"] = outlet
        pieces.append(part)
    fig = px.line(pd.concat(pieces),x="日期",y="净销售额",color="门店",line_dash="门店",color_discrete_map=dict(zip(sorted(daily.outlet.unique()), COLORS)))
    fig.update_traces(connectgaps=False, line_width=2.2, hovertemplate="%{x|%Y-%m-%d}<br>IDR %{y:,.0f}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(tickformat="%m/%d",title="周日日期（首尾周可能不完整）" if frequency=="每周" else "日期")
    fig.update_yaxes(title="净销售额 / IDR")
    return fig


with st.sidebar:
    st.html("""<div class="brand"><div class="brand-symbol" aria-hidden="true"></div><div><div class="brand-title">TABLE / SIGNAL</div>
        <div class="brand-sub">门店经营观察台</div></div></div>""")
    st.html('<div class="nav-title">工作区</div>')
    page = st.radio("工作区", list(PAGES), index=1 if os.environ.get("RESTAURANT_HANDOFF_DIR") else 0, key="navigation", label_visibility="collapsed", width="stretch",
                    format_func=lambda name: f":material/{PAGES[name]}:　{name}")
    st.divider()
    status = st.empty()
    with st.expander("数据连接"):
        data_path = st.text_input("原始数据目录", os.environ.get("RESTAURANT_DATA_DIR", str(DEFAULT_DATA)), key="data_dir")
        handoff_path = st.text_input("交付目录", os.environ.get("RESTAURANT_HANDOFF_DIR", str(DEFAULT_HANDOFF)), key="handoff_dir")
        if st.button("重新读取文件", width="stretch"):
            st.cache_data.clear()
    st.caption("泗水当地时间 · 金额单位 IDR")

try:
    with st.spinner("正在读取交易记录…"):
        dataset = cached_data(data_path, signature(Path(data_path)))
except (InputError, ValueError, OSError) as error:
    heading("连接项目数据", "指定数据目录后即可查看经营情况。")
    st.error(str(error))
    st.info("在左侧“数据连接”中选择包含 raw/Transactions.csv 与 raw/Products.csv 的 data 文件夹。")
    st.stop()

handoff = Path(handoff_path).expanduser()
meta = None
live = False
is_default = handoff.resolve() == DEFAULT_HANDOFF.resolve()
if is_default or (handoff / "integration.json").exists():
    try:
        meta = team_models.check_snapshot(handoff, data_path)
    except (InputError, KeyError, OSError, TypeError) as exc:
        st.error(f"未能核对交付文件。{exc}")
        st.code("python code/build_handoff.py", language="bash")
        st.stop()
    if is_default:
        try:
            live = team_models.local_available(meta)
        except (InputError, KeyError, OSError, TypeError):
            live = False

daily, a_error, a_ready = dataset.daily, None, False
if (handoff / "a/daily.csv").exists():
    try:
        daily = load_daily(handoff / "a/daily.csv")
        a_ready = True
    except InputError as error:
        a_error = str(error)
regression = load_package(handoff, "regression")
classification = load_package(handoff, "classification")

# Changing the data source must not retain dates/outlets outside its new range.
scope_identity = (str(Path(data_path)), str(handoff), a_ready, bool(meta),
                  tuple(sorted(daily.outlet.unique())), str(daily.date.min()), str(daily.date.max()))
if st.session_state.get("scope_identity") != scope_identity:
    for key in ["scope_outlets", "scope_dates", "forecast_outlet", "target_date", "history_end"]:
        st.session_state.pop(key, None)
    st.session_state["scope_identity"] = scope_identity

if meta and (not a_ready or not regression.ready or not classification.ready):
    st.error(a_error or regression.error or classification.error or "交付不完整，请重新构建。")
    st.stop()

with status.container():
    st.html('<div class="nav-title">数据与模型</div>')
    rows = [("日汇总", f"{len(daily)} 条" if a_ready else "原始记录"),
            ("销售额回归", "岭回归" if meta else "已接入" if regression.ready else "未接入"),
            ("高峰分类", "Logistic" if meta else "已接入" if classification.ready else "未接入")]
    st.html('<div class="status">' + "".join(f'<div>{label}<span>{value}</span></div>' for label,value in rows) + "</div>")
    if meta and live:
        live = st.toggle("调用 B、C 接口", value=True, key="use_live", help="关闭后按门店和日期回放已核对的离线结果。")
    elif meta:
        st.caption("当前使用已核对的离线结果。")

source_name = "清洗后日汇总" if a_ready else "原始交易记录汇总"
if a_error:
    st.warning(f"A 的交付数据未通过检查，当前展示原始记录汇总：{a_error}")


def empty(title, description):
    st.info(f"{title}。{description}")


def select_scope():
    with st.container(border=True):
        one, two = st.columns([1.3,1.7])
        with one:
            outlets = st.multiselect("门店", sorted(daily.outlet.unique()), default=sorted(daily.outlet.unique()), key="scope_outlets")
        with two:
            dates = st.date_input("日期区间", value=(daily.date.min().date(), daily.date.max().date()),
                min_value=daily.date.min().date(), max_value=daily.date.max().date(), key="scope_dates")
    if not outlets:
        st.info("请至少选择一家门店。")
        return None
    if len(dates) != 2:
        st.info("请选择完整的起止日期。")
        return None
    selected = filter_daily(daily, outlets, *dates)
    if selected.empty:
        st.info("所选门店在此区间没有记录，请调整筛选。空缺日期尚未判定为零销售或闭店。")
        return None
    return selected


def overview():
    heading("经营总览", "选择门店和日期，比较净销售额、交易笔数与各店销售占比。", source_name)
    selected = select_scope()
    if selected is None:
        return
    total = selected.daily_net_sales.sum()
    complete_counts = selected.receipt_count.notna().all()
    receipts = selected.receipt_count.sum() if complete_counts else None
    values = [("净销售额 · IDR",amount(total),f"精确值：{total:,.2f} IDR"),
              ("交易笔数",f"{int(receipts):,}" if receipts is not None else "未提供","按门店、日期汇总的有效交易笔数"),
              ("平均每笔 · IDR",amount(total/receipts) if receipts else "—","净销售额 / 交易笔数；非人均消费"),
              ("有记录门店日",f"{len(selected):,}","一家门店的一天计为一个门店日")]
    for column, (label,value,help_text) in zip(st.columns(4),values):
        with column.container(border=True):
            st.metric(label,value,help=help_text)
    st.caption("K = 千，M = 百万，B = 十亿。笔均金额按全部交易计算，包含零元兑换单。")
    left,right = st.columns([2.1,1])
    with left.container(border=True):
        st.subheader("销售走势")
        frequency = st.segmented_control("汇总粒度",["每日","每周"],default="每周",key="trend_frequency",label_visibility="collapsed")
        chart(trend(selected,frequency),key="overview_trend")
    with right.container(border=True):
        st.subheader("门店销售构成")
        st.caption("所选期间累计净销售额")
        store = selected.groupby("outlet",as_index=False).daily_net_sales.sum().sort_values("daily_net_sales")
        store_chart=px.bar(store,x="daily_net_sales",y="outlet",orientation="h",color="outlet",color_discrete_map=dict(zip(sorted(daily.outlet.unique()), COLORS)),
            labels={"outlet":"门店","daily_net_sales":"净销售额 / IDR"})
        store_chart.update_layout(showlegend=False)
        chart(store_chart,height=333,key="overview_share")
    winner = store.iloc[-1]
    share = winner.daily_net_sales/total*100 if total > 0 else None
    text = f"当前筛选中，{winner.outlet} 的净销售额最高，为 {winner.daily_net_sales:,.0f} IDR"
    if share is not None:
        text += f"，占当前合计的 {share:.1f}%"
    st.markdown(f'<div class="insight">{html.escape(text)}。</div>',unsafe_allow_html=True)
    with st.expander("查看日汇总与导出"):
        st.dataframe(selected,width="stretch",hide_index=True)
        st.download_button("下载当前日汇总 CSV",csv_bytes(selected),"daily_selection.csv","text/csv")


def insights():
    heading("销售洞察", "按门店和日期查看星期规律与营业时段。清洗报告和数据来源覆盖全样本。", source_name)
    selected = select_scope()
    if selected is None:
        return
    rhythm, quality, detail = st.tabs(["销售节奏","数据质量与预处理","明细与来源"])
    with rhythm:
        weekdays = selected.assign(weekday=selected.date.dt.day_of_week).groupby(["outlet","weekday"],as_index=False).daily_net_sales.mean()
        weekdays["星期"] = weekdays.weekday.map(dict(enumerate(WEEKDAYS)))
        st.subheader("一周内的销售节奏")
        chart(px.bar(weekdays,x="星期",y="daily_net_sales",color="outlet",barmode="group",category_orders={"星期":WEEKDAYS},
            color_discrete_map=dict(zip(sorted(daily.outlet.unique()), COLORS)), labels={"daily_net_sales":"平均日净销售额 / IDR","outlet":"门店"}),key="weekdays")
        st.caption("按有记录的门店日计算均值；各星期样本量可能不同。")
        st.subheader("营业时段热力图")
        st.caption("按原始交易的当地时间统计，时段颜色表示所选区间内的累计值。")
        raw = dataset.transactions
        raw = raw.loc[raw.Outlet.isin(selected.outlet.unique()) & raw.Date.between(selected.date.min(),selected.date.max())]
        mode = st.radio("热力图指标",["交易记录数","净销售额"],horizontal=True,key="heat_metric")
        if raw.empty or raw.hour.notna().sum() == 0:
            st.info("当前区间没有可解析时间的交易。")
        else:
            grouped = raw.assign(weekday=raw.Date.dt.day_of_week).groupby(["weekday","hour"])
            heat = (grouped.size() if mode == "交易记录数" else grouped.NetSales.sum()).unstack()
            # Missing cells remain gaps: no inference that an unobserved hour was open.
            heat = heat.reindex(index=range(7),columns=range(24))
            fig = go.Figure(go.Heatmap(z=heat.values,x=[f"{h:02d}:00" for h in range(24)],y=WEEKDAYS,
                colorscale=[[0,"#eaf7f4"],[.5,"#60b6ad"],[1,"#08796d"]],colorbar=dict(title="笔数" if mode=="交易记录数" else "IDR"),
                hovertemplate="%{y} %{x}<br>%{z:,.0f}<extra></extra>",hoverongaps=False))
            chart(fig,310,key="hour_heatmap")
            st.caption("空白表示没有对应记录。时段分布仅描述历史。")
    with quality:
        q=dataset.quality
        st.subheader("原始记录检查")
        entries=[("原始行数",q["raw_rows"]),("缺失单元格",q["missing_cells"]),("重复收据组合",q["duplicate_receipts"]),("不可汇总记录",q["unusable_rows"]),
                 ("零销售记录",q["zero_sales_rows"]),("负销售记录",q["negative_sales_rows"]),("不可解析时间",q["invalid_times"])]
        st.dataframe(pd.DataFrame(entries,columns=["检查项","数量"]),width="stretch",hide_index=True)
        st.caption("重复组合为 Outlet + ReceiptNumber。D 层不自动去重、删除零/负值或填补日期；只有无效门店、日期或非有限金额不进入展示汇总。")
        st.subheader("清洗前后对比")
        qa_path=handoff/"a/quality.json"
        if qa_path.exists():
            try:
                qa=read_json(qa_path)
                before,after=qa["before_rows"],qa["after_rows"]
                if isinstance(before,bool) or isinstance(after,bool) or not isinstance(before,int) or not isinstance(after,int) or not 0 <= after <= before:
                    raise InputError("before_rows、after_rows 须为非负整数，且处理后不大于处理前。")
                st.dataframe(pd.DataFrame({"阶段":["处理前交易记录","处理后交易记录"],"行数":[before,after]}),hide_index=True,width="stretch")
                if "steps" in qa:
                    st.write(f"保留 {qa['loyalty_redemption_transactions']:,} 笔零元会员兑换单，另有 "
                             f"{qa['paid_transactions']:,} 笔付费交易。清洗前后净销售额差额为 "
                             f"{qa['clean_net_sales_sum_idr'] - qa['raw_net_sales_sum_idr']:,.2f} IDR。")
                    for step in qa["steps"]:
                        with st.expander(step["title"]):
                            st.write(step["rationale"])
                else:
                    st.write(qa.get("notes","未提供处理说明。"))
            except (InputError,KeyError) as error:
                st.error(f"预处理说明需检查：{error}")
        else:
            empty("清洗前后对比 · 待 A 交付","原始数据检查已可查看。A 提供清洗报告后，这里展示实际处理数量与依据。")
    with detail:
        st.write("筛选后的交易预览（前 100 条）")
        st.dataframe(raw.head(100),hide_index=True,width="stretch")
        st.write("商品目录")
        st.dataframe(dataset.products,hide_index=True,width="stretch")
        st.markdown("来源：[Mendeley Data V2](https://doi.org/10.17632/kcgf45y24m.2) · 原始数据许可：CC BY 4.0")
        with st.expander("查看来源记录"):
            st.json(dataset.manifest)


def model_panel(package):
    reg=package.task=="regression"
    if package.error:
        st.error("交付文件未通过检查："+package.error)
        return
    if not package.ready:
        empty("销售回归 · 待 B 交付" if reg else "高峰分类 · 待 C 交付",
              "模型评估、参数解释与预测记录将在交付后显示。当前没有填入任何示例分数。")
        st.markdown("请在“交付与运行”页面查看字段契约和接入位置。")
        return
    report=package.report
    st.subheader(report["model_name"])
    st.caption(f"版本 {report['model_version']} · {report['evaluation_split']} 集 · {report['evaluation_start']} 至 {report['evaluation_end']} · 训练截至 {report['training_end']}")
    metrics=report["metrics"]
    keys=["mae","rmse","r2"] if reg else ["precision","recall","f1","roc_auc"]
    for col,key in zip(st.columns(len(keys)),keys):
        value=metrics.get(key,metrics.get(key.upper()))
        with col.container(border=True):
            st.metric(key.upper(), "—" if value is None else f"{value:,.3f}")
    st.caption("这里展示交付报告定义的评估样本，经营页筛选不会改变模型测试集或重新训练模型。未定义的指标显示为 —。")
    if report.get("notes"):
        st.write(report["notes"])
    if package.coefficients is not None:
        st.subheader("参数与解释")
        coeff=package.coefficients
        top=coeff.loc[coeff.estimate.abs().nlargest(12).index].sort_values("estimate")
        chart(px.bar(top,x="estimate",y="term",orientation="h",color_discrete_sequence=COLORS,
            labels={"estimate":"系数估计","term":"变量"}),key=f"{package.task}_coef")
        st.dataframe(coeff,hide_index=True,width="stretch")
        st.caption("不同变量的单位和参照类别影响系数大小，不能仅按绝对值作因果或重要性排序。")
    if package.predictions is not None:
        predictions=package.predictions
        if reg and "actual" in predictions:
            st.subheader("预测与实际")
            graph=go.Figure()
            for outlet,group in predictions.sort_values("date").groupby("outlet"):
                graph.add_scatter(x=group.date,y=group["actual"],name=f"{outlet} 实际",mode="lines")
                graph.add_scatter(x=group.date,y=group.prediction,name=f"{outlet} 预测",mode="lines",line=dict(dash="dash"))
            chart(graph,key="regression_predictions")
        with st.expander("查看交付的逐日预测"):
            st.dataframe(predictions,hide_index=True,width="stretch")
            st.download_button("下载预测记录",csv_bytes(predictions),f"{package.task}_predictions.csv","text/csv")
    root=handoff/("b" if reg else "c")
    if not reg:
        for name,required in [("roc.csv",["fpr","tpr"]),("confusion.csv",["actual","predicted","count"])]:
            if not (root/name).exists():
                continue
            try:
                frame=read_csv(root/name,required)
                if name=="roc.csv":
                    for field in required:
                        frame[field]=pd.to_numeric(frame[field],errors="coerce")
                        if not frame[field].between(0,1).all():
                            raise InputError("ROC 坐标必须位于 0 到 1 之间。")
                    chart(px.line(frame.sort_values("fpr"),x="fpr",y="tpr",labels={"fpr":"假阳性率","tpr":"真阳性率"},color_discrete_sequence=COLORS),key="roc")
                else:
                    frame["count"]=pd.to_numeric(frame["count"],errors="coerce")
                    if (frame["count"].isna() | (frame["count"]<0) | (frame["count"]%1!=0)).any():
                        raise InputError("混淆矩阵 count 必须为非负整数。")
                    st.subheader("混淆矩阵记录")
                    st.dataframe(frame,hide_index=True,width="stretch")
            except InputError as error:
                st.error(str(error))


def external_evaluation():
    heading("模型评估", "用真实的评估结果，判断模型的效果与适用范围。")
    one,two=st.tabs(["销售额回归","高峰分类"])
    with one:
        model_panel(regression)
    with two:
        model_panel(classification)


def external_forecast():
    heading("预测工作台", "选择门店与历史信息范围，查询下一天的模型结果。")
    st.info("外部交付目录仅支持精确匹配离线回测记录。")
    with st.form("forecast_form"):
        a,b,c=st.columns(3)
        with a:
            outlet=st.selectbox("预测门店",sorted(daily.outlet.unique()),key="forecast_outlet")
        with b:
            target=st.date_input("目标日期",daily.date.max().date(),min_value=daily.date.min().date(),max_value=daily.date.max().date()+timedelta(days=1),key="target_date")
        with c:
            cutoff=st.date_input("历史截止日",daily.date.max().date()-timedelta(days=1),min_value=daily.date.min().date()-timedelta(days=1),max_value=daily.date.max().date(),key="history_end")
        st.caption("本项目为逐日一步预测：目标日期必须是历史截止日的下一天。")
        submitted=st.form_submit_button("查询预测结果",type="primary",width="stretch")
    if not submitted:
        empty("准备一组预测条件","选择门店与日期后查询。系统会先核对历史信息和模型训练时间。")
        return
    try:
        request,history=make_request(outlet,target,cutoff,daily)
    except InputError as error:
        st.error(str(error))
        return
    st.caption(f"可用历史共 {len(history)} 个门店日，最近记录为 {history.date.max():%Y-%m-%d}。")
    responses={}
    for column,package,label in zip(st.columns(2),[regression,classification],["净销售额预测","高销售日识别"]):
        with column.container(border=True):
            st.subheader(label)
            try:
                result=recorded_prediction(package,request)
                if result is None:
                    st.info("该门店与日期的回测记录尚未交付。")
                    continue
                responses[package.task]=result
                if package.task=="regression":
                    st.metric("预计净销售额 / IDR",f"{result['prediction']:,.2f}")
                    if result.get("lower") is not None:
                        st.write(f"{result['interval_label']}：{result['lower']:,.2f} — {result['upper']:,.2f} IDR")
                else:
                    st.metric("高销售日概率",f"{result['probability']:.1%}")
                    st.write("预警结果："+("达到预警阈值" if result["is_peak"] else "未达到预警阈值"))
                    st.caption(f"销售额标签阈值：{result['sales_threshold']:,.0f} IDR；概率预警阈值：{result['probability_threshold']:.0%}")
                st.caption(f"{result['source']} · 版本 {result['model_version']} · 训练截至 {result['training_end']}")
            except (InputError,ValueError,KeyError,TypeError) as error:
                st.error(f"预测未通过检查：{error}")
    st.subheader("用于本次预测的历史信息")
    chart(trend(history.tail(35)),height=260,key="forecast_history")
    if responses:
        st.download_button("下载本次预测结果 JSON",json.dumps({"request":request,"results":responses},ensure_ascii=False,default=str,indent=2).encode("utf-8"),"forecast_result.json","application/json")


def delivery():
    heading("交付与运行", "核对源码版本、测试范围与本次运行使用的数据。")
    if meta:
        commits = meta["commits"]
        checks = meta["checks"]
        cols = st.columns(3)
        cols[0].metric("逐日接口核对", f"{checks['rows']} 条")
        cols[1].metric("销售额最大差异 · IDR", f"{checks['sales_max_error']:.6f}")
        cols[2].metric("高峰概率最大差异", f"{checks['prob_max_error']:.2e}")
        st.subheader("远端源码")
        repo = "https://github.com/yyz-b/restaurant-sales-forecasting"
        for role, label in [("B","销售额回归"),("C","高峰分类")]:
            sha = commits[role]
            st.markdown(f"{role} · {label}　[{sha[:7]}]({repo}/tree/{sha})")
        st.caption("本地重新训练并核对预测。离线回放只按门店、目标日和历史截止日查找同一条记录。")
        st.subheader("统一时间切分")
        split = read_json(handoff / "a/split.json")
        table = [{"阶段":label, "开始日期":split["boundaries"][f"{code}_start"],
                  "结束日期":split["boundaries"][f"{code}_end"],"自然日":split["day_counts"][code],
                  "可建模门店日":int((daily.split.eq(code) & daily.is_model_eligible).sum())}
                 for code,label in [("train","训练"),("valid","验证"),("test","测试")]]
        st.dataframe(pd.DataFrame(table),hide_index=True,width="stretch")
        st.download_button("下载联调记录", (handoff/"integration.json").read_bytes(), "integration.json","application/json")
    else:
        st.info("已选择外部交付目录。模型结果由该目录内的报告和回测文件提供。")
    st.subheader("运行说明")
    st.code("python -m pip install -r requirements.txt\npython code/build_handoff.py\npython -m streamlit run code/app.py",language="bash")
    st.caption("在 d_dashboard 目录执行。已有配套交付文件时，可直接执行最后一行进行离线回放。")
    st.markdown("数据来自 Engel 等人的 [Anonymous Transactional Dataset V2](https://doi.org/10.17632/kcgf45y24m.2)，"
                "采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。小组已清洗记录、按日汇总并生成历史特征。")
    for name in ("ABC接口约定","演示与验收","系统设计说明"):
        doc=APP_ROOT / "docs" / f"{name}.md"
        if doc.exists():
            st.download_button(f"下载{name}",doc.read_bytes(),doc.name,"text/markdown")


if page == "预测工作台":
    if meta:
        workbench(daily,regression,classification,read_json(handoff / "a/split.json")["boundaries"],live)
    else:
        external_forecast()
elif page == "模型评估":
    if meta:
        evaluation(handoff,regression,classification)
    else:
        external_evaluation()
else:
    {"经营总览":overview,"销售洞察":insights,"交付与运行":delivery}[page]()
st.html('<div class="footer">TABLE / SIGNAL　·　统计分析与建模课程项目　·　高销售日按门店净销售额定义，不能直接推断客流。</div>')
