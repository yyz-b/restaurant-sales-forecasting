# 数据准备、特征工程与探索性分析模块说明（角色 A）

本说明面向项目协作成员（B 回归建模、C 高峰分类、D 原型系统）及仓库审阅者，概述 **数据核验 → 清洗对账 → 日汇总与防泄漏特征构造 → 自动化验收 → 探索性分析（EDA）** 的完整架构、文件清单与复现方式。

- **数据版本**：`v1.0.0`
- **数据来源**：Anonymous Transactional Dataset, Version 2（Mendeley Data，DOI: [10.17632/kcgf45y24m.2](https://doi.org/10.17632/kcgf45y24m.2)，许可：**CC BY 4.0**）
- **分析粒度与范围**：3 家门店（`SHOP001`、`SHOP002`、`SHOP003`）× 272 连续自然日（`2025-01-02` 至 `2025-09-30`）= **816 条**门店日级样本；原始交易 53,820 笔，货币单位为**印尼盾（IDR）全额**。

---

## 1. 模块流水线总览

```mermaid
flowchart LR
    R["data/raw/<br/>Transactions.csv & Products.csv<br/>(5.43 MB, 只读)"] --> A["code/audit_raw_data.py<br/>7维度原始摸底"]
    R --> P["code/prepare_data.py<br/>+ code/feature_utils.py<br/>清洗 / 日汇总 / 切分 / 特征"]
    P --> D["data/processed/<br/>daily_features.csv (816×27)<br/>hourly_summary.csv (322×11)"]
    P --> M["outputs/*.json<br/>清洗账本 & 切分边界"]
    D --> V["code/verify_pipeline.py<br/>8项自动化质量与防泄漏校验"]
    D --> E["code/run_eda.py<br/>7张高清图 + 假设检验表"]
```

---

## 2. 脚本清单（`code/`）

| 脚本 | 职责定位 | 主要产物 |
| --- | --- | --- |
| [`download_raw_data.py`](../code/download_raw_data.py) | 从 Mendeley 官方接口拉取 V2 原始文件，校验字节数与 SHA-256 | `data/raw/*.csv`, `data/source_manifest.json` |
| [`audit_raw_data.py`](../code/audit_raw_data.py) | 只读全量摸底：缺失、格式、主键唯一性、会计勾稽、零元单、缺日、商品匹配 | `outputs/data_audit_report.json` |
| [`feature_utils.py`](../code/feature_utils.py) | **离线/在线同源防泄漏特征引擎**；提供 `build_daily_features()` 与供 D 调用的 `build_single_day_features()` | 被 `prepare_data.py`、B/C/D 导入 |
| [`prepare_data.py`](../code/prepare_data.py) | 一键执行五步可审计清洗、小时/日汇总、全局时间切分与特征导出 | `data/processed/*.csv`, `outputs/cleaning_summary.json`, `outputs/split_metadata.json` |
| [`verify_pipeline.py`](../code/verify_pipeline.py) | 8 项自动化验收：哈希不可变、主键连续、金额零误差对账、自然日滞后对齐、扰动防泄漏测试、切分隔离、在线同源、体积 $<10\text{ MB}$ | 终端 8/8 PASS 校验报告 |
| [`run_eda.py`](../code/run_eda.py) | 生成 7 张 300 DPI 可视化图表与 Kruskal-Wallis / Mann-Whitney / Shapiro-Wilk / ACF 统计表 | `outputs/eda/figures/*.png`, `outputs/eda/tables/*` |

---

## 3. 核心数据与输出说明（`data/` & `outputs/`）

> **体积合规**：整个 `data/` 目录合计 **5.61 MB**（远低于 10 MB 限制）。`data/raw/` 为原始只读文件，**切勿使用 Excel 打开后保存覆盖**。

### 3.1 `data/processed/daily_features.csv`（816 行 × 27 列，主交付表）
每行代表一家门店在某一天的经营记录，字段按防泄漏角色分为 5 组（完整定义见 [data_dictionary.md](./data_dictionary.md)）：
1. **主键**：`outlet`, `date`（联合唯一、按自然日连续升序）。
2. **预测目标**：`daily_net_sales`（目标日净销售额，回归目标与高峰阈值依据）。
3. **目标日诊断列（⛔ 严禁作为预测特征）**：`receipt_count`, `paid_receipt_count`, `loyalty_redemption_count`, `daily_tax`, `daily_collected`, `avg_ticket_size`。
4. **安全可用特征（仅含目标日日历 + $\le t-1$ 历史）**：
   - 日历：`weekday`（`0=周一..6=周日`）, `month`, `is_weekend`, `day_of_month`；
   - 核心历史：`sales_lag_1`, `sales_lag_7`, `sales_mean_7_past`, `receipts_lag_1`, `receipts_lag_7`；
   - 扩展历史：`sales_std_7_past`, `sales_lag_14`, `sales_mean_14_past`, `receipts_mean_7_past`, `valid_days_7_past`。
5. **切分与过滤标记**：`day_status`, `is_model_eligible`（去除前 7 天热身期后 795/816 可用；验证与测试期 100% 可用）, `is_extended_eligible`（774/816）, `split`（全局统一：`train` `01-02..07-10` 190天 / `valid` `07-11..08-20` 41天 / `test` `08-21..09-30` 41天）。

### 3.2 其他交付文件
- [`data/processed/hourly_summary.csv`](../data/processed/hourly_summary.csv)：`outlet × weekday × hour` 轻量汇总表（322 行），支撑小时热力图与 D 网页展示。
- [`outputs/cleaning_summary.json`](../outputs/cleaning_summary.json) & [`outputs/split_metadata.json`](../outputs/split_metadata.json)：清洗前后定量对比与切分边界元数据，供 D 页面直接读取（禁止手填指标）。
- `outputs/eda/figures/` & `outputs/eda/tables/`：7 张高清分析图与配套统计汇总表。

---

## 4. 关键数据发现与下游建模提醒（B / C / D 必读）

1. **零元交易语义核实（不误删）**：全部 1,733 笔 `NetSales = 0` 交易与 `UseLoyaltyCard = 1` 呈 **100% 一一对应**，属真实会员积点免费兑换单；已保留并在日汇总中透明拆分为付费单与兑换单，且全量净销售额对账误差为 **`0.000000 IDR`**。
2. **时序状态切换与测试期高峰漂移（给 C 的重点预警）**：三门店在 6–7 月冲高、8–9 月回落（`SHOP003` 在 4 月出现低谷），固定训练期 P75 阈值后测试期高峰日比例骤降至 **9.8% / 4.9% / 4.9%**（合计仅 8 天），分类评估须重点报告 Precision、Recall、F1、ROC-AUC 与 PR-AUC，不可仅看准确率。
3. **星期效应不显著与夜间高峰**：三门店星期/周末差异均不显著（Kruskal-Wallis $p \in [0.50, 0.91]$）；营收高度集中于晚间 17:00–22:59（占 42.1%–46.6%），且 `SHOP003` 实际开门时间为 **09:00**（07:00–08:59 全年零交易）。
4. **强自相关与多重共线性预警（给 B/C 的重点预警）**：训练期 `sales_mean_7_past`（店内 $r = 0.60\text{–}0.74$）与 `sales_lag_1` 是最强预测信号，但 `sales_lag_1` 与 `receipts_lag_1`、`sales_mean_7_past` 与 `sales_mean_14_past` 相关系数均达 **`0.99`**，建模时务必进行 VIF 诊断、特征精简或正则化。
5. **给 D 的同源接口**：交互预测页请直接调用 `code/feature_utils.py::build_single_day_features()`，内置防泄漏拦截（`cutoff_date < target_date`）与历史不足校验，确保线上界面与离线评估 100% 一致。

---

## 5. 一键复现与验收命令

在项目根目录创建独立虚拟环境并安装基础依赖后，依次执行：

```powershell
# 创建虚拟环境并安装依赖（仅首次需要）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. 原始数据摸底体检
.\.venv\Scripts\python.exe code/audit_raw_data.py

# 2. 清洗、日汇总、时间切分与特征构造
.\.venv\Scripts\python.exe code/prepare_data.py

# 3. 运行 8 项自动化质量与防泄漏校验（期望输出：ALL 8 VERIFICATION CHECKS PASSED）
.\.venv\Scripts\python.exe code/verify_pipeline.py

# 4. 生成 7 张 EDA 高清图与统计检验汇总表
.\.venv\Scripts\python.exe code/run_eda.py
```

---

## 6. 详细文档导航

- [data_dictionary.md](./data_dictionary.md)：完整字段契约、防泄漏角色表与 D 在线预测调用示例
- [data_quality.md](./data_quality.md)：原始核验、与关联论文差异说明、清洗审计与 8 项验收记录
- [eda_findings.md](./eda_findings.md)：7 张图表定量结论、统计假设检验与建模启示
- [report_section_A_draft.md](./report_section_A_draft.md)：角色 A 主笔期末报告章节初稿
- [process_log.md](./process_log.md) & [ai_usage_log.md](./ai_usage_log.md)：团队过程管理台账与 AI 工具使用核验表
