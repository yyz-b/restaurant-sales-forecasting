# 团队协作与过程管理记录（Process Log）

> **维护说明**：由角色 A 负责汇总维护，仅记录真实发生的工作节点、数据版本、交付物链接与成员交叉复核结果，**不编造工时或虚构贡献比例**。本文件直接为课程报告“团队合作及过程管理（提供数据支撑）”章节提供事实依据。

---

## 1. 数据版本控制日志

| 版本号 | 发布日期 | 变更内容 | 核心产物 | 校验状态 |
| --- | --- | --- | --- | --- |
| `raw-v2` | 2026-12-08 | 从 Mendeley Data 官方接口下载 V2 原始文件（`Transactions.csv` + `Products.csv`，合计 5,427,018 字节）并生成哈希清单 | `data/raw/*.csv`, `data/source_manifest.json` | SHA-256 100% 通过 |
| `v1.0.0` | 2026-12-08 | 完成全量摸底、五步审计清洗、日汇总（816 行×27 列）、小时汇总（322 行）、统一时间切分与防泄漏特征构造 | `data/processed/daily_features.csv`, `data/processed/hourly_summary.csv`, `outputs/split_metadata.json`, `outputs/cleaning_summary.json` | `verify_pipeline.py` 8/8 通过（`data/` 共 5.61 MB） |

---

## 2. 阶段任务台账

| 任务编号 | 阶段 | 负责人 | 任务内容 | 状态 | 完成日期 | 核心交付物 | 复核人 |
| --- | --- | :---: | --- | :---: | :---: | --- | :---: |
| `A-01` | 环境与拉取 | A | 创建 `.venv`、下载并校验 Mendeley V2 原始数据 | 已完成 | 2026-12-08 | `code/download_raw_data.py`, `data/source_manifest.json` | D（待复核） |
| `A-02` | 摸底核验 | A | 7 维度原始数据审计（缺失、唯一性、会计勾稽、零元会员单、缺日、商品匹配） | 已完成 | 2026-12-08 | `code/audit_raw_data.py`, `outputs/data_audit_report.json` | D（待复核） |
| `A-03` | 清洗与特征 | A | 编写可复现清洗流水线与防泄漏共享特征引擎，冻结时间边界 | 已完成 | 2026-12-08 | `code/prepare_data.py`, `code/feature_utils.py`, `data/processed/daily_features.csv` | B / C（待复核） |
| `A-04` | 自动化验收 | A | 8 项自动化数据完整性、金额对账、扰动防泄漏与在线同源测试 | 已完成 | 2026-12-08 | `code/verify_pipeline.py`（8/8 PASS） | B / C / D |
| `A-05` | 探索分析与文档 | A | 输出 7 张 300 DPI 图表、假设检验与数据字典/质量/EDA 文档 | 已完成 | 2026-12-08 | `code/run_eda.py`, `outputs/eda/`, `docs/*.md` | D（待复核） |
| `A-06` | 报告章节 | A | 撰写 A 主笔报告初稿并与全组整合定稿 | 初稿完成 | 2026-12-08 | `docs/report_section_A_draft.md` | D（待复核） |
| `B-01` | 回归建模 | B | 季节性朴素基线、OLS、多重共线性/VIF 诊断与改进实验 | 待开始 | — | `code/train_regression.py` 等 | C |
| `C-01` | 分类建模 | C | 基于训练期冻结各门店 P75 阈值、Logistic 回归、阈值与校准评估 | 待开始 | — | `code/train_classifier.py`, `outputs/peak_thresholds.json` 等 | B |
| `D-01` | 系统集成 | D | Streamlit 原型页面开发、接入 A/B/C 产物、录制 ≤5 分钟视频与打包 | 待开始 | — | `code/app.py`, `README.md` 等 | A |

---

## 3. 关键协作交接与交叉复核清单

### A → B / C 数据交接确认项
- [ ] B、C 已基于同一份 `data/processed/daily_features.csv`（`v1.0.0`）开展实验，未另建口径不同的日汇总表；
- [ ] B、C 已确认 `is_model_eligible == True` 作为核心模型统一评估过滤条件，并禁用 `TARGET_DAY_ONLY_COLS`；
- [ ] B 已获悉 `sales_lag_1` 与 `receipts_lag_1` 相关系数 `0.99` 的共线性预警，将在回归阶段做 VIF 检查；
- [ ] C 已获悉测试期三门店高峰占比骤降（9.8% / 4.9% / 4.9%）的类别漂移风险，且仅用 `split == "train"` 冻结 P75 阈值。

### A ↔ D 系统与展示交接确认项
- [ ] D 的“数据概览”与“清洗前后对比”页面直接读取 `outputs/cleaning_summary.json`、`outputs/split_metadata.json` 及 `outputs/eda/figures/*.png`；
- [ ] D 的交互预测模块直接调用 `code/feature_utils.py::build_single_day_features()`，并处理 `is_ready_for_prediction == False` 场景；
- [ ] D 已复核 `docs/data_quality.md` 与 `docs/report_section_A_draft.md` 的文字表述与数据一致性。

---

## 4. 会议与同步纪要（按实际发生追加）

| 日期 | 参会成员 | 讨论议题与决议 |
| --- | --- | --- |
| 2026-12-06 | A, B, C, D | 确定选题《多门店餐饮销售预测与经营高峰识别》、V2 数据集来源及四人职责边界（见 `四人任务分工.md`）。 |
| 2026-12-08 | A | 完成 V2 原始数据下载校验、全量摸底、清洗特征流水线（`v1.0.0`）、8 项防泄漏自动化测试、7 张 EDA 图表与交付文档，准备同步移交 B/C/D。 |
