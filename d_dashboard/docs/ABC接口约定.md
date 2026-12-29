# D 原型与 B/C 模型的接口约定

## 版本

下表列出 2026-12-26 核对的 B/C 模型版本，代码来自 [restaurant-sales-forecasting](https://github.com/yyz-b/restaurant-sales-forecasting)。集成后两套模型直接使用仓库根目录的 [code/](../../code/)，构建前校验 9 份源码。V1 训练与预测脚本沿用原始交付版本，提交号和文件摘要保存在 [sources.json](../upstream/sources.json)。

| 来源 | 提交 | 使用文件 |
| --- | --- | --- |
| feat/b-regression | [0f5524c](https://github.com/yyz-b/restaurant-sales-forecasting/tree/0f5524c8c8891e3545b89410c6ea883e83411bac) | regression_features、train_regression、predict_regression、check_regression |
| feat/role-c-peak-classification | [81c8b9e](https://github.com/yyz-b/restaurant-sales-forecasting/tree/81c8b9e817d0dfc342a21f971394b29b650ab6d9) | train_classifier、predict_classifier 和随分支提供的 A 组 prepare_data、feature_utils、verify_pipeline |

C 分支后续提交 [3349379](https://github.com/yyz-b/restaurant-sales-forecasting/commit/3349379f6bd052fdc655e10f26c763de9a2e4504) 更新了 [V2 双分支实验](../../experiments/peak_lag/README.md)和诊断文档。高峰开始用 25%，延续用 50%。工作台仍回放 V1，单一预警线为 25%，原始交付清单保留实际使用的 V1 提交号。

## 联调方式

- `code/build_handoff.py` 在临时目录运行固定源码。B 写入 `output/`，C 写入 `outputs/`。原始文件由上一级 `data/raw/` 提供，并按 `data/source_manifest.json` 核对。B 模型来源必须是 canonical，C 保存的日表摘要必须与 A 一致。
- `code/team_models.py` 将所选店截至目标日前一天的记录限定为 `outlet, date, daily_net_sales, receipt_count`，核对最近 7 个日历日完整后，分别调用 `predict_one` 和 `predict_peak`。接口必须返回相同店、目标日和截止日。
- B 的 `predicted_net_sales` 对应 `prediction`，`prediction_interval_95` 拆成 `lower, upper`。C 的 `peak_probability` 对应 `probability`，按 `probability_threshold` 复核预警。销售额标签阈值、概率线和版本保存在 `c/peak_thresholds.json`。
- 回放按门店、目标日和历史截止日精确匹配。真实销售额与高峰标签在两项预测之后用于对照。缺失历史、未知门店、越界、键重复或者接口结果超差，均阻止联合回测。
- `handoff/integration.json` 记录版本、原始数据及交付文件摘要、核对样本数和最大偏差。默认交付文件缺失或被改变时先重新构建。仅本机构建的模型可供接口计算。其他电脑无模型时使用离线回放。

## 目录

| 位置 | 内容 |
| --- | --- |
| handoff/a | daily.csv、quality.json 和 split.json，分别为清洗日表、交易质量和时间切分 |
| handoff/b | 测试预测、验证与测试指标、原尺度及标准化系数、残差诊断、报告 |
| handoff/c | 测试预测、分阶段指标、优势比、门店阈值、验证期阈值扫描、报告 |
| .models | 本机重训生成的模型和构建记录，排除在压缩包之外 |

为兼容原有交付格式，左侧“数据连接”可以指定外部交付目录。无 integration.json 的外部目录沿用 templates 约定，只读取表格和报告，不会调用该目录的 Python 或模型文件。环境变量 RESTAURANT_DATA_DIR 和 RESTAURANT_HANDOFF_DIR 可指定读取位置。构建命令始终输出到本原型目录。
