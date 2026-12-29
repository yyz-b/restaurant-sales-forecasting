# 多门店餐饮销售预测与经营高峰识别

每天打烊后，门店需要判断次日能卖多少，以及是否可能出现高销售日。我们用印度尼西亚泗水三家门店的 POS 交易记录进行逐日回测。每次预测只使用前一天打烊时已经掌握的信息。

**测试期共 123 个门店日。** 岭回归相对上周同日基线将 RMSE 降低了 **26.4%**。分类模型 V1 和双分支实验 V2 都漏掉了全部 8 个高峰。工作台适合回顾预测误差，现阶段不宜据此自动安排备货或排班。

[启动与演示](d_dashboard/README.md) · [数据字典](docs/data_dictionary.md) · [回归报告](docs/regression_report.md) · [分类评估](docs/report_section_C_draft.md) · [V2 实验](experiments/peak_lag/README.md) · [联调验收](d_dashboard/docs/演示与验收.md)

## 快速启动

完整克隆仓库后，在仓库根目录用 Python 3.12 和 PowerShell 运行以下命令。仓库已包含原始数据和核验过的回测记录，首次查看无需训练。

```powershell
py -3.12 -m venv d_dashboard/.venv
$python = (Resolve-Path .\d_dashboard\.venv\Scripts\python.exe).Path
& $python -m pip install -r requirements.txt
.\d_dashboard\启动系统.cmd
```

启动脚本会切换到工作台目录，加载本地配置并打开浏览器。在[本地工作台](http://127.0.0.1:8501)选择门店及 2025 年 8 月 21 日至 9 月 30 日之间的日期。可对照实际销售额、预测区间、分类概率和前七天历史。按 `Ctrl+C` 停止服务。完成安装后也可以双击 [启动系统.cmd](d_dashboard/启动系统.cmd)。

![预测工作台，可切换门店和日期，核对预测与实际销售额](d_dashboard/docs/screenshots/forecast.png)

## 四个模块

| 成员 | 负责内容 | 代码与结果 |
| --- | --- | --- |
| A · 佘 | 数据预处理、特征构造、探索性分析 | [清洗脚本](code/prepare_data.py) · [日表](data/processed/daily_features.csv) · [数据核验](docs/README.md) · [探索图表](outputs/eda/figures/) |
| B · 李 | 回归模型、参数选择、区间和诊断 | [训练脚本](code/train_regression.py) · [测试指标](output/regression_metrics.csv) · [回归系数](output/regression_coefficients.csv) · [残差图](output/regression_diagnostics.png) |
| C · 张 | 分类模型、高峰定义、阈值选择和 V2 对照实验 | [V1 训练](code/train_classifier.py) · [优势比](outputs/classification_odds_ratios.csv) · [分类评估图](outputs/classification_evaluation.png) · [V2 复算](experiments/peak_lag/replay.py) |
| D · 姚 | 原型设计、接口联调与改进尝试的展示 | [工作台](d_dashboard/code/app.py) · [接口约定](d_dashboard/docs/ABC接口约定.md) · [设计说明](d_dashboard/docs/系统设计说明.md) · [高峰漏报分析](docs/peak_lag_diagnosis.md) |

[原始分工方案](四人任务分工.md)记录项目起始安排。运行入口和结果目录以本页为准。

### 数据预处理

[原始交易](data/raw/Transactions.csv)共 53,820 笔，包含 52,087 笔付费交易和 1,733 笔零元会员兑换。保留兑换记录，分别统计全部小票和付费小票。清洗前后净销售额差额为 0 IDR。三家门店各覆盖 272 个自然日，共 816 条门店日记录。详见[清洗摘要](outputs/cleaning_summary.json)和[数据质量报告](docs/data_quality.md)。

| 阶段 | 日期范围（2025 年） | 回归与 V1 | V2 |
| --- | --- | ---: | ---: |
| 训练 | 01-02 至 07-10 | 549 | 540 |
| 验证 | 07-11 至 08-20 | 123 | 123 |
| 测试 | 08-21 至 09-30 | 123 | 123 |

各店使用相同的日期边界。回归和 V1 预留最初 7 天构造历史特征，V2 预留 10 天。验证和测试按日向前推进，目标日的销售额和小票数只在当天结束后才可进入下一次预测。

### 回归模型

以门店、星期、月份、历史销售额与小票数为输入，在验证期比较上周同日基线、三个普通最小二乘模型和岭回归。岭回归用 L2 惩罚限制相关特征的系数幅度。按验证集 RMSE 选定 **α = 1** 后，用训练集和验证集合并重拟合标准化器及模型。

| 测试结果 | MAE（IDR） | RMSE（IDR） | R² |
| --- | ---: | ---: | ---: |
| 上周同日 | 217,293 | 281,741 | 0.732 |
| 岭回归 | 161,396 | 207,357 | 0.855 |

三家门店各自的 R² 为 −0.108、−0.100 和 0.030。整体得分很大程度上来自门店之间的销售规模差异，单店每日波动仍难预测。以验证期绝对误差的第 95 百分位构造单日经验区间，测试期覆盖 116/123 条记录。详见[逐日预测](output/regression_predictions_test.csv)。

### 分类模型

**高峰标签按金额定义。** 取每店训练期全部 190 天净销售额的第 75 百分位（P75），达到该金额即为高峰。SHOP001、SHOP002、SHOP003 的[固定金额线](outputs/peak_thresholds.json)分别约为 232.97、102.34、163.90 万印尼盾。

**预警按模型概率触发。** 工作台使用 V1 的 Logistic 回归，概率达到 25% 即预警。V2 是独立的双分支实验，按昨日实绩选择模型，加入近期趋势、晚间付费订单和客单价等信息。两条预警线分别按验证期分支 F1 选取。

| V2 分支 | 昨日净销售额 | 预警条件 |
| --- | --- | --- |
| 高峰开始 | 低于本店 P75 | 预测概率 ≥ **25%** |
| 高峰延续 | 达到或超过本店 P75 | 预测概率 ≥ **50%** |

| 阶段 | 方案 | 命中 | 误报 | 漏报 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| 验证 | V1 | 37 | 36 | 6 | 0.758 |
| 验证 | V2 | 37 | 27 | 6 | 0.809 |
| 测试 | V1 | 0 | 12 | 8 | 0.375 |
| 测试 | V2 | 0 | 0 | 8 | 0.518 |

[V1 指标](outputs/classification_metrics.csv)取 `logistic_selected` 的汇总行。[V2 指标](experiments/peak_lag/results.csv)取 `v2`、`all`、`include_review=False`，不计额外人工复核提示。V2 在测试期没有发出任何预警，无法据此认定识别能力已经改善。该时段没有真实的连续高峰，延续召回率无法估计。

### 原型设计与改进尝试

在工作台选 SHOP001，对照 8 月 31 日和 9 月 1 日。8 月 31 日实际达到高峰时，V1 只给出 12.63% 的概率。次日实际销售回落，V1 却升至 52.19%。[V2 逐日记录](experiments/peak_lag/predictions.csv)中对应概率为 8.62% 和 40.30%，后者低于 50% 延续线。两种模型都在高峰发生后才提高评分。

![V2 在八次测试高峰当日及次日的得分与预警线](experiments/peak_lag/lag.png)

下一轮可采集打烊前已确认的次日团单、预订和促销信息，保留确认时间，在新日期上按相同误报预算比较新高峰命中数。

## 复现与测试

以下命令在仓库根目录运行。新开 PowerShell 窗口时先重新设置 `$python`。如需使用本机模型，停止工作台后执行以下命令。

```powershell
$python = (Resolve-Path .\d_dashboard\.venv\Scripts\python.exe).Path
& $python d_dashboard/code/build_handoff.py
& $python -m unittest discover -s d_dashboard/tests -v
```

构建脚本按[源码清单](d_dashboard/upstream/sources.json)校验根目录 `code/` 的 9 个文件，在临时目录完成清洗、回归与 V1 训练，并逐条比对 123 个门店日的接口预测。核验通过后写入 `d_dashboard/handoff/` 和本机 `.models/`。重新启动工作台，开启“调用 B、C 接口”即可使用本机模型。如需只检查离线回放，可在首次构建前直接运行上述测试命令。

如需逐步生成各模块结果，依次执行以下命令。脚本会刷新对应的结果文件，V2 可独立复算。

```powershell
& $python code/prepare_data.py
& $python code/verify_pipeline.py
& $python code/run_eda.py
& $python code/train_regression.py
& $python code/check_regression.py
& $python code/train_classifier.py
& $python experiments/peak_lag/replay.py
& $python experiments/peak_lag/plot.py
& $python -m unittest discover -s experiments/peak_lag -v
```

- [data/processed/](data/processed/) 存放统一日表和小时汇总，回归与分类共用这份日表。
- [output/](output/) 存放 B 的回归结果。[outputs/](outputs/) 存放 A 的数据核验、探索分析和 C 的 V1 分类结果。目录名沿用各模块脚本的约定。
- [experiments/peak_lag/](experiments/peak_lag/) 独立保存 V2 逐日得分、滚动验证、对照实验和图表。
- [d_dashboard/handoff/](d_dashboard/handoff/) 是经过摘要校验的离线回放快照。更新时运行构建脚本，避免手动改写其中的 CSV 或 JSON。

### 核验标准

| 检查项 | 预期结果 |
| --- | --- |
| 数据处理 | 8 项检查全部通过，含金额对账、时间切分、历史窗口和防泄漏测试 |
| 回归预测 | 123 条逐日预测与离线结果一致，6 项异常输入检查通过 |
| 工作台 | 离线回放和本机重训后均应通过同一组 21 项测试 |
| V2 | 3 项测试核对前一日分支选择、25% 与 50% 两条预警线，以及逐日决策与汇总结果 |

## 数据来源与许可

Mychael Maoeretz Engel、Ford Lumban Gaol、Aditya Kurniawan、Widodo Budiharto（2026），[Anonymous Transactional Dataset, Version 2](https://doi.org/10.17632/kcgf45y24m.2)，Mendeley Data。[数据说明论文](https://doi.org/10.1016/j.dib.2026.112519)

原始数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权，来源和 SHA-256 见[下载清单](data/source_manifest.json)。项目保留原始文件，另行生成清洗标记、日与小时汇总、衍生特征及分析图表。
