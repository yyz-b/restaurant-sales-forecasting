"""Shared display primitives for the local Streamlit dashboard."""
from html import escape
import plotly.graph_objects as go
import streamlit as st

COLORS = ["#08796d", "#365fc2", "#bd6517"]
TEAL, BLUE, ORANGE = COLORS


def heading(title, subtitle, tag=""):
    badge = f'<div class="tag">{escape(tag)}</div>' if tag else ""
    st.html(f'<div class="page-head"><h1>{escape(title)}</h1>{badge}</div>'
            f'<div class="page-sub">{escape(subtitle)}</div>')


def note(text, warn=False):
    st.html(f'<div class="{"caution" if warn else "insight"}">{escape(text)}</div>')


def chart(fig, height=320, key=None):
    fig.update_layout(template="plotly_white", height=height, colorway=COLORS,
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=13, color="#506876"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6,r=12,t=14,b=6), legend=dict(orientation="h",y=1.05,x=0,yanchor="bottom"),
        hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e6edef", zeroline=False, automargin=True)
    st.plotly_chart(fig, width="stretch", key=key, theme=None,
                    config={"displaylogo":False,"scrollZoom":False,"responsive":True})


def metric(column, label, value, detail="", bar=None):
    with column.container(border=True):
        st.metric(label, value)
        meter = ""
        if bar is not None:
            value, cut = bar
            meter = (f'<div class="bar" aria-hidden="true"><i style="width:{value:.3%}"></i>'
                    f'<b style="left:{cut:.3%}"></b></div>')
        if detail:
            st.html(f'<div class="metric-note">{escape(detail)}{meter}</div>')


def comparison(pairs):
    st.html("<div>" + "".join(f'<div class="compare">{escape(k)}<b>{escape(v)}</b></div>'
                               for k, v in pairs) + "</div>")


def history_plot(history, target, b, c):
    days = history.tail(14)
    fig = go.Figure()
    fig.add_scatter(x=days.date, y=days.daily_net_sales, mode="lines+markers", name="历史净销售额",
                    line=dict(color=TEAL,width=2.7), marker=dict(size=6),
                    hovertemplate="%{x|%m-%d} · %{y:,.0f} IDR<extra></extra>")
    fig.add_scatter(x=[days.date.iloc[-1],target],y=[days.daily_net_sales.iloc[-1],b["prediction"]],
                    mode="lines", line=dict(color=BLUE,dash="dot"),showlegend=False,hoverinfo="skip")
    fig.add_scatter(x=[target],y=[b["prediction"]],mode="markers",name="预测值与区间",
                    marker=dict(size=12,color=BLUE,symbol="diamond"),
                    error_y=dict(type="data",symmetric=False,array=[b["upper"]-b["prediction"]],
                                 arrayminus=[b["prediction"]-b["lower"]],color=BLUE,thickness=2,width=7),
                    hovertemplate="预测 %{y:,.0f} IDR<extra></extra>")
    fig.add_scatter(x=[days.date.iloc[0],target],y=[c["sales_threshold"]]*2,
                    mode="lines",line=dict(color=ORANGE,width=1.6,dash="dash"),
                    name="高峰线 P75",hovertemplate="高峰线 %{y:,.0f} IDR<extra></extra>")
    fig.update_xaxes(tickformat="%m/%d",tickmode="array",tickvals=[*days.date.iloc[::3],target])
    fig.update_yaxes(tickformat="~s",nticks=6)
    chart(fig,265,"forecast_history")
