# 数据字典与下游接口契约（Data Dictionary & Handoff Contract）

- **数据版本**：`v1.0.0`
- **维护负责人**：角色 A（数据与分析负责人）
- **核心交付表**：[daily_features.csv](file:///F:/大学/大三/统计与建模/期末/data/processed/daily_features.csv)（816 行 × 27 列，约 155 KB）
- **辅助展示表**：[hourly_summary.csv](file:///F:/大学/大三/统计与建模/期末/data/processed/hourly_summary.csv)（322 行 × 10 列，约 21 KB）
- **结构化元数据**：[split_metadata.json](file:///F:/大学/大三/统计与建模/期末/outputs/split_metadata.json)、[cleaning_summary.json](file:///F:/大学/大三/统计与建模/期末/outputs/cleaning_summary.json)、[source_manifest.json](file:///F:/大学/大三/统计与建模/期末/data/source_manifest.json)
- **复现命令**：`.\.venv\Scripts\python.exe code/prepare_data.py`（验收：`.\.venv\Scripts\python.exe code/verify_pipeline.py`）

---

## 1. 统一口径约定

| 口径项 | 约定内容 |
| --- | --- |
| 分析主粒度 | `outlet × date`（3 家门店 × 272 连续自然日 = **816 条**样本，联合唯一） |
| 实际覆盖期 | `2025-01-02` 至 `2025-09-30`（`2025-01-01` 全门店无记录，未人为补零） |
| 货币单位 | **印尼盾（IDR）全额**（非千元单位；单杯咖啡含税定价约 20,000–30,000 IDR） |
| 税率与金额关系 | 严格满足 `NetSales + Tax = TotalAmount`，且付费订单均满足 `Tax / NetSales = 11%`（印尼增值税 PPN） |
| 时间切分边界 | 全体门店统一：`train` (`2025-01-02`–`2025-07-10`, 190天) / `valid` (`2025-07-11`–`2025-08-20`, 41天) / `test` (`2025-08-21`–`2025-09-30`, 41天) |
| 周末定义 | `weekday` 采用 `0=周一 ... 6=周日`；`is_weekend = 1` 表示周六（5）与周日（6），其余为 0 |
| 防泄漏铁律 | 任何标为 `target_day_only` 的字段均仅在目标日营业结束后可知，**严禁**进入 B/C 的提前预测特征矩阵 |

---

## 2. 核心表字段字典：`data/processed/daily_features.csv`

### 2.1 主键与目标变量

| 字段名 | 类型 | 单位 | 层级 | 角色标签 | 定义与说明 |
| --- | --- | --- | --- | --- | --- |
| `outlet` | string | — | 必选核心 | `key` | 门店编号：`SHOP001`、`SHOP002`、`SHOP003` |
| `date` | string | `YYYY-MM-DD` | 必选核心 | `key` | 目标预测日期（当地日期），与 `outlet` 联合唯一且严格升序 |
| `daily_net_sales` | float | IDR | 必选核心 | `target` | 目标日所有有效交易的 `NetSales` 汇总值，**回归预测目标**（C 据此在训练期计算 P75 高峰阈值） |

### 2.2 目标日观测诊断字段（严禁作为预测输入！）

| 字段名 | 类型 | 单位 | 层级 | 角色标签 | 定义与说明 |
| --- | --- | --- | --- | --- | --- |
| `receipt_count` | int | 笔 | 必选核心 | `target_day_only` | 目标日全部有效小票数（含付费单与会员积分兑换单，合计 53,820 笔）；**禁止作为预测特征** |
| `paid_receipt_count` | int | 笔 | 扩展诊断 | `target_day_only` | 目标日付费交易笔数（`NetSales > 0`，合计 52,087 笔）；**禁止作为预测特征** |
| `loyalty_redemption_count` | int | 笔 | 扩展诊断 | `target_day_only` | 目标日会员积点兑换笔数（`UseLoyaltyCard = 1` 且 `NetSales = 0`，合计 1,733 笔）；**禁止作为预测特征** |
| `daily_tax` | float | IDR | 扩展诊断 | `target_day_only` | 目标日增值税 `Tax` 汇总；**禁止作为预测特征** |
| `daily_collected` | float | IDR | 扩展诊断 | `target_day_only` | 目标日含税收款总额 `TotalAmount` 汇总（`daily_net_sales + daily_tax`）；**禁止作为预测特征** |
| `avg_ticket_size` | float | IDR/笔 | 扩展诊断 | `target_day_only` | 目标日付费单客单价：`daily_net_sales / paid_receipt_count`；**禁止作为预测特征** |

### 2.3 安全可用特征：目标日日历属性（可提前确定）

| 字段名 | 类型 | 单位/取值 | 层级 | 角色标签 | 定义与说明 |
| --- | --- | --- | --- | --- | --- |
| `weekday` | int | `0–6` | 必选核心 | `feature_calendar` | 目标日星期（`0=周一, 1=周二, ..., 5=周六, 6=周日`） |
| `month` | int | `1–9` | 必选核心 | `feature_calendar` | 目标日月份 |
| `is_weekend` | int | `0 / 1` | 必选核心 | `feature_calendar` | 目标日是否为周末（`weekday in {5, 6}` 为 1，否则为 0） |
| `day_of_month` | int | `1–31` | 可选扩展 | `feature_calendar` | 目标日当月号数（供检验发薪日效应） |

### 2.4 安全可用特征：严格历史滞后与滚动特征（仅依赖 $\le t-1$ 自然日）

> **自然日对齐保证**：所有滞后与滚动特征均先按完整连续自然日历重索引后再移位，确保偏移量严格对应自然天数而非行号。

| 字段名 | 类型 | 单位 | 层级 | 角色标签 | 计算公式与缺失热身期 |
| --- | --- | --- | --- | --- | --- |
| `sales_lag_1` | float | IDR | 必选核心 | `feature_past` | 同门店 $t-1$ 自然日 `daily_net_sales`（首日 `2025-01-02` 为空） |
| `sales_lag_7` | float | IDR | 必选核心 | `feature_past` | 同门店 $t-7$ 自然日 `daily_net_sales`（前 7 天为空） |
| `sales_mean_7_past` | float | IDR | 必选核心 | `feature_past` | 同门店 $[t-7, t-1]$ 共 7 个自然日的日净销售额均值（`min_periods=7`，前 7 天为空） |
| `receipts_lag_1` | float | 笔 | 必选核心 | `feature_past` | 同门店 $t-1$ 自然日 `receipt_count`（首日为空） |
| `receipts_lag_7` | float | 笔 | 必选核心 | `feature_past` | 同门店 $t-7$ 自然日 `receipt_count`（前 7 天为空） |
| `sales_std_7_past` | float | IDR | 可选扩展 | `feature_past` | 同门店 $[t-7, t-1]$ 净销售额样本标准差（`ddof=1, min_periods=7`，前 7 天为空） |
| `sales_lag_14` | float | IDR | 可选扩展 | `feature_past` | 同门店 $t-14$ 自然日 `daily_net_sales`（前 14 天为空） |
| `sales_mean_14_past` | float | IDR | 可选扩展 | `feature_past` | 同门店 $[t-14, t-1]$ 共 14 天净销售额均值（`min_periods=14`，前 14 天为空） |
| `receipts_mean_7_past` | float | 笔 | 可选扩展 | `feature_past` | 同门店 $[t-7, t-1]$ 共 7 天日均交易笔数（`min_periods=7`，前 7 天为空） |
| `valid_days_7_past` | int | 天 (`0–7`) | 可选扩展 | `feature_past` | $[t-7, t-1]$ 窗口内实际观测到有效营业的天数（2025-01-09 起恒为 7） |

### 2.5 状态标记与时间切分字段

| 字段名 | 类型 | 取值 | 层级 | 角色标签 | 定义与说明 |
| --- | --- | --- | --- | --- | --- |
| `day_status` | string | `observed_sales` / `closed_or_missing` | 元数据 | `meta` | 目标日营业状态；V2 实际覆盖期内 816/816 均为 `observed_sales` |
| `is_model_eligible` | bool | `True / False` | 元数据 | `meta` | 核心特征全非空且目标日有效营业（共 **795/816** 条；`valid` 与 `test` 为 100% `True`）。**B 与 C 评估核心模型时须统一按此列过滤，确保评估样本完全一致** |
| `is_extended_eligible` | bool | `True / False` | 元数据 | `meta` | 核心 + 14 日扩展特征全非空且有效营业（共 **774/816** 条；`valid` 与 `test` 为 100% `True`） |
| `split` | string | `train` / `valid` / `test` | 必选核心 | `split` | 全局统一时间切片标签 |

---

## 3. 辅助小时汇总表：`data/processed/hourly_summary.csv`

用于探索分析及 D 原型系统的历史小时热力图展示（按 `outlet × weekday × hour` 聚合，共 322 行，因为 `SHOP003` 每天 `07:00` 与 `08:00` 均无交易，共少 14 个时段格）：

| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `outlet` | string | 门店编号 |
| `weekday` | int | 星期（`0=周一 .. 6=周日`） |
| `hour` | int | 营业小时（`7–22`） |
| `total_net_sales` | float | 该门店该星期该小时累计净销售额（IDR） |
| `total_collected` | float | 累计含税收款额（IDR） |
| `receipt_count` | int | 累计有效小票笔数 |
| `paid_receipt_count` | int | 累计付费笔数 |
| `loyalty_redemption_count` | int | 累计会员兑换笔数 |
| `active_weekday_count` | int | 全期该门店在该星期上的有效营业天数（38 或 39 天） |
| `avg_net_sales_per_day` | float | 单日该时段平均净销售额：`total_net_sales / active_weekday_count` |
| `avg_receipts_per_day` | float | 单日该时段平均订单数：`receipt_count / active_weekday_count` |

---

## 4. 面向 B / C / D 的协作对接指引

### 4.1 给 B（回归建模）与 C（高峰分类）
- **统一数据入口**：直接读取 `data/processed/daily_features.csv`，不再各自做日汇总。
- **统一特征名常量**：可直接从 [feature_utils.py](file:///F:/大学/大三/统计与建模/期末/code/feature_utils.py) 导入 `CORE_FEATURE_COLS`、`EXTENDED_FEATURE_COLS`、`TARGET_COL`、`TARGET_DAY_ONLY_COLS`。
- **给 C 的高峰阈值提醒**：训练期（`split == "train"`，每门店 190 天）各门店的 `daily_net_sales` 第 75 百分位参考值已记录于 [split_metadata.json](file:///F:/大学/大三/统计与建模/期末/outputs/split_metadata.json)（`SHOP001: 2,329,729.74 IDR`、`SHOP002: 1,023,423.43 IDR`、`SHOP003: 1,638,963.98 IDR`），供 C 在生成 `outputs/peak_thresholds.json` 时交叉复核（验证与测试期**严禁**重新计算阈值）。

### 4.2 给 D（Streamlit 原型系统）
1. **数据概览与清洗前后对比页**：直接读取 `outputs/cleaning_summary.json`、`outputs/split_metadata.json`、`outputs/data_audit_report.json` 与 `outputs/eda/figures/*.png`，禁止手填指标数字。
2. **交互预测同源特征调用**：调用 `code/feature_utils.py` 中的 `build_single_day_features()`，自动保证与离线回测 100% 同源，并内置防泄漏与历史不足校验：

```python
import pandas as pd
from code.feature_utils import build_single_day_features

history_df = pd.read_csv("data/processed/daily_features.csv")
feat = build_single_day_features(
    history_df=history_df,
    outlet="SHOP001",
    target_date="2025-09-15",
    cutoff_date="2025-09-14",  # 必须严格早于 target_date，否则抛出 ValueError
)
if not feat["is_ready_for_prediction"]:
    # 按分工 D.4 向用户展示友好提示（如历史不足 7 天或截止日距目标日过远）
    print("无法预测，缺失必需历史特征：", feat["missing_required_features"])
```
