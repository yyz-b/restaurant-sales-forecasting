# TABLE / SIGNAL · 多门店餐饮销售回测

D 原型接入 B/C 模型，分别使用 [B 的岭回归模型 · 0f5524c](https://github.com/yyz-b/restaurant-sales-forecasting/tree/0f5524c8c8891e3545b89410c6ea883e83411bac) 和 [C 的 Logistic 回归模型 · 81c8b9e](https://github.com/yyz-b/restaurant-sales-forecasting/tree/81c8b9e817d0dfc342a21f971394b29b650ab6d9)。建模输入为 A 的正式日表。只开放 2025-08-21 至 09-30 三家门店共 123 条逐日回测，分类回放使用 V1 的 25% 预警线。另见 [V2 双分支实验](../experiments/peak_lag/README.md)，高峰开始和延续的预警线分别为 25% 和 50%。V2 仅用于历史诊断。

![工作台](docs/screenshots/forecast.png)

## 启动

在本机已有环境中，双击 `启动系统.cmd`，或在 `d_dashboard` 目录执行以下命令。服务运行时打开 [本地工作台](http://127.0.0.1:8501)。停止服务可在运行窗口按 Ctrl+C。

```powershell
.\.venv\Scripts\python.exe -m streamlit run code/app.py
```

在其他电脑上，完整克隆或解压仓库，保留根目录的依赖清单以及同级的 `code`、`data`、`d_dashboard`。使用 Python 3.12 和 PowerShell，在仓库根目录执行以下命令。

```powershell
Set-Location .\d_dashboard
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run code/app.py
```

仓库带有已核对的 CSV 与 JSON，可直接做离线回放。若要调用两套模型接口，先停止服务，按下节在本机重新训练。模型只保存在本机的 `.models`。不要把来源不明的 joblib 文件放入该目录。

若 Git 将原始 CSV 的换行转换为 LF，程序会在内存中还原 CRLF 后按发布方 SHA-256 再次核对。只有摘要一致的数据可以通过校验，工作区原始 CSV 保持不变。

## 从原始交易重新构建

```powershell
.\.venv\Scripts\python.exe code/build_handoff.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run code/app.py
```

构建脚本先校验仓库根目录 `code/` 中的 9 份共享源码，再在临时目录依次执行 A 的清洗和校验、B 的回归训练和自检、C 的分类训练，再调用两个预测接口逐日核对。核对通过后更新 `handoff/` 和 `.models/`。无需访问 GitHub，亦不需要已有的 B、C 分支目录。启动后，左侧“调用 B、C 接口”开关支持切换计算和回放。

## 演示路径

| 工作区 | 可以查看或操作的内容 |
| --- | --- |
| [预测工作台](docs/screenshots/forecast.png) | 联动目标日和历史截止日，查看区间、概率、预警、实绩与输入历史，切换误报及漏报案例，下载 JSON |
| [经营总览](docs/screenshots/overview.png) | 筛选门店和日期，比较日或周趋势，导出日表 |
| [销售洞察](docs/screenshots/insights.png) | 星期规律、时段热力图、[清洗前后对比](docs/screenshots/quality.png)和原始记录 |
| 模型评估 | [回归基线与残差](docs/screenshots/regression.png)、[分类混淆矩阵与阈值](docs/screenshots/classification.png)、分店指标与参数说明 |
| [交付与运行](docs/screenshots/delivery.png) | 源码版本、数据切分、接口偏差、运行命令、联调记录 |

**使用边界**　测试期内 C 的 12 次预警全部误报，8 个实际高销售日全部漏报。该结果仅用于历史诊断。高销售日按净销售额定义，不能用来直接推断客流或得出排班建议。

[接口与目录](docs/ABC接口约定.md) · [演示与验收](docs/演示与验收.md) · [系统设计](docs/系统设计说明.md)

## 数据来源

Mychael Maoeretz Engel、Ford Lumban Gaol、Aditya Kurniawan、Widodo Budiharto 于 2026 年发布的 [Anonymous Transactional Dataset V2](https://doi.org/10.17632/kcgf45y24m.2)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。小组在保留原始 CSV 的基础上做了交易核验、零元兑换标注、时间汇总、特征构造及建模。金额使用印度尼西亚盾（IDR），以泗水当地营业日期统计。
