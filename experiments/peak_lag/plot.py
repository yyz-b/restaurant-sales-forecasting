"""Plot forecast-time information and retrospective event pairs separately."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE / "predictions.csv")
events = pd.read_csv(HERE / "events.csv", parse_dates=["date"])
test = events[events.split.eq("test")].reset_index(drop=True)
ink, muted, line = "#192F48", "#52677B", "#D7E1E9"
orange, teal = "#BB4919", "#007A75"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                     "text.color": ink, "axes.labelcolor": muted, "axes.titlecolor": ink,
                     "xtick.color": muted, "ytick.color": muted, "font.size": 11})
fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.9), gridspec_kw={"width_ratios": [1.1, 1]})
fig.subplots_adjust(left=.072, right=.96, top=.765, bottom=.20, wspace=.42)
fig.text(.037, .91, "V2 为何漏掉测试期全部 8 个高峰", fontsize=21, weight="bold")
fig.text(.037, .84, "左图仅看昨日为普通日的样本。右图将同店高峰当天与次日配对，每个点都代表前一晚做出的预测。", color=muted)
for ax in (a, b):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=line, linewidth=.65)

a.set_title("近期销量偏低时，新高峰得分很低", loc="left", pad=13, weight="bold")
a.grid(axis="y", color=line, linewidth=.65)
a.axhline(.25, color=ink, ls="--", lw=1.2)
a.axvline(.90, color=muted, ls=":", lw=1.3)
for period, name, color, marker in [("valid", "验证", teal, "o"), ("test", "测试", orange, "D")]:
    rows = data[data.onset_route & data.split.eq(period)]
    plain, peaks = rows[rows.label.eq(0)], rows[rows.label.eq(1)]
    a.scatter(plain.recent_ratio, plain.v2, color=color, s=18, alpha=.18, marker=marker, edgecolors="none")
    a.scatter(peaks.recent_ratio, peaks.v2, color=color, s=50, marker=marker, edgecolors="white",
              linewidth=.7, label=f"{name}期新高峰（{len(peaks)}）")
a.set(xlim=(.65, 1.23), ylim=(0, .70), xlabel="过去 7 天日均销售额 / 本店训练期 P75", ylabel="新高峰得分")
a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
a.text(.66, .263, "开始预警线 25%", fontsize=10)
a.legend(loc="upper left", frameon=False, fontsize=10, handletextpad=.3)
b.set_title("每次都在次日升分，但未触发预警", loc="left", pad=13, weight="bold")
b.hlines(test.index, test.v2, test.v2_next, lw=2.5, color=line)
for col, color, label in [("v2", orange, "高峰当天"), ("v2_next", teal, "回落次日")]:
    b.scatter(test[col], test.index, s=50, color=color, zorder=3, label=label)
    for i, score in test[col].items():
        left = col == "v2"
        b.text(score + (-.013 if left else .013), i, f"{score:.1%}", color=color, fontsize=10,
               va="center", ha="right" if left else "left")
b.set_yticks(test.index, test.date.dt.strftime("%m/%d") + "   " + test.outlet)
b.set(xlim=(-.035, .505), ylim=(len(test)-.5, -1.45), xticks=[0, .1, .2, .3, .4, .5],
      xlabel="模型得分（开始预警线 25%，延续预警线 50%）")
b.legend(loc="upper center", frameon=False, ncol=2, fontsize=10, handletextpad=.3)
fig.text(.037, .043, "浅色点为普通日。90% 虚线仅用于事后分组。测试期为 2025 年 8 月 21 日至 9 月 30 日，结果用于诊断。", fontsize=10, color=muted)
fig.savefig(HERE / "lag.png", dpi=155)
