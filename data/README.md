# 数据目录说明（`data/`）

本目录存放项目原始只读数据、官方溯源清单及角色 A 加工交付的统一建模/分析派生表（全目录总体积约 **5.61 MB**，严格控制在课程 10 MB 限制内）。

## 1. 数据来源与许可（CC BY 4.0）

- **数据集名称**：Anonymous Transactional Dataset（Version 2）
- **作者**：Mychael Maoeretz Engel, Ford Lumban Gaol, Aditya Kurniawan, Widodo Budiharto
- **官方页面**：<https://data.mendeley.com/datasets/kcgf45y24m/2>
- **DOI**：<https://doi.org/10.17632/kcgf45y24m.2>
- **许可协议**：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（公开与派生均保留原始来源署名，并明确说明小组的清洗、日汇总与特征构造处理）
- **完整性校验清单**：[`source_manifest.json`](./source_manifest.json)

## 2. 目录结构与文件说明

| 路径 | 状态 | 规模 | 说明 |
| --- | --- | --- | --- |
| `data/raw/Transactions.csv` | 只读原件 | 53,820 行 × 11 列（5.41 MB） | 原始 POS 逐笔交易记录（**切勿用 Excel 覆盖保存**） |
| `data/raw/Products.csv` | 只读原件 | 96 行 × 6 列（15 KB） | 原始商品目录与标价信息 |
| `data/source_manifest.json` | 溯源清单 | — | 官方版本、SHA-256 哈希与基础统计校验记录 |
| `data/processed/daily_features.csv` | 统一建模表 (`v1.0.0`) | 816 行 × 27 列（~155 KB） | 3 门店 × 272 连续自然日（`2025-01-02..2025-09-30`）汇总表，含严格防泄漏历史特征与统一 `train/valid/test` 切分 |
| `data/processed/hourly_summary.csv` | 辅助展示表 (`v1.0.0`) | 322 行 × 11 列（~21 KB） | `outlet × weekday × hour` 历史汇总，供小时热力图与原型系统展示 |

## 3. 清洗与派生处理摘要

由 [`code/prepare_data.py`](../code/prepare_data.py) 与 [`code/feature_utils.py`](../code/feature_utils.py) 一键生成，并通过 [`code/verify_pipeline.py`](../code/verify_pipeline.py) 全部 8 项自动化验证：
- **零缺失、零重复、零会计误差**：全量 53,820 笔交易严格满足 `NetSales + Tax == TotalAmount`（11% 印尼增值税），日汇总与明细对账误差为 `0.000000 IDR`。
- **零元会员兑换单甄别保留**：1,733 笔 `NetSales = 0` 交易与 `UseLoyaltyCard = 1` 呈 100% 一一对应，属真实会员积分兑换单，未盲删而是在日汇总拆分为 `paid_receipt_count` 与 `loyalty_redemption_count`。
- **防泄漏保障**：所有滞后/滚动特征仅使用 $\le t-1$ 自然日信息，目标日衍生指标标为 `target_day_only` 严禁入模，全体门店共享统一时间切分边界（`train`: `01-02..07-10` / `valid`: `07-11..08-20` / `test`: `08-21..09-30`）。

详细字段定义与质量报告请查阅：
- [数据字典与接口契约（`docs/data_dictionary.md`）](../docs/data_dictionary.md)
- [数据质量审计与清洗说明（`docs/data_quality.md`）](../docs/data_quality.md)
- [角色 A 模块总览说明（`docs/README.md`）](../docs/README.md)
