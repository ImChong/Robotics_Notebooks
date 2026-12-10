---
type: entity
status: complete
project_id: repo-yangwohenmai-timeseriesforecasting
updated: '2026-12-10'
tags:
- repo
- github
summary: yangwohenmai/TimeSeriesForecasting 的独立仓库级详情；基于统计学（AR、ARIMA）的 Python 时间序列预测教学脚本与样例数据集仓库。
code: https://github.com/yangwohenmai/TimeSeriesForecasting
repository_owner: yangwohenmai
original:
- ../../sources/repos/repo-yangwohenmai-timeseriesforecasting.md
sources:
- ../../sources/repos/repo-yangwohenmai-timeseriesforecasting.md
related:
- ../methods/spatiotemporal-graph-forecasting.md
- ../methods/ai-benchmark-evaluation.md
---

# TimeSeriesForecasting 仓库详情 | yangwohenmai/TimeSeriesForecasting

## 一句话定义

`yangwohenmai/TimeSeriesForecasting` 是聚焦经典统计学时间序列分析的 Python 教学代码仓库，通过分专题的独立脚本演示数据可视化、监督学习窗口构造、自回归（AR）及差分整合移动平均自回归（ARIMA）建模与前向滚动预测。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| AR | AutoRegressive | `AR自回归模型/` 中基于历史滞后值线性回归的预测模型 |
| ARIMA | AutoRegressive Integrated Moving Average | `ARIMA自回归/` 与超参数网格搜索中使用的差分自回归移动平均模型 |
| ACF | Autocorrelation Function | `自相关图_*.py` 计算并绘制的序列自相关函数 |
| MSE | Mean Squared Error | 各预测脚本通过 `sklearn.metrics.mean_squared_error` 评测的误差指标 |

## 为什么重要

在机器人传感信号预测、能耗估算或基准对照中，轻量统计学模型（持久性基线、AR、ARIMA）常作为深度学习时序模型之前的 sanity check。该仓库以中文目录与脚本注释完整拆解了标准时序工程的每一步基础操作——包括滞后特征构造、防止未来数据泄漏的时序切分、残差自相关诊断与前向滚动验证（walk-forward validation）。

## 核心机制与资料入口

仓库没有统一的主程序框架或模块包封装，而是按 7 个教学主题以独立 `.py` 脚本与同目录 `.csv` 组织：

1. **数据准备与特征工程（`数据准备/`、`数据可视化/`）**：演示均值/最大最小标准化与归一化、单变量/多变量多步监督学习序列转换、滚动/扩展窗口统计、箱须图/散点/直方图可视化以及按时间顺序的训练-测试集切分。
2. **基线、AR 与 ARIMA 建模（`时间序列预测的基线预测/`、`AR自回归模型/`、`ARIMA自回归/`）**：以持久性模型（`t+1 = t`）作为基准；利用 `corr()`、`lag_plot()` 与 `autocorrelation_plot()` 检查滞后相关性；分别演示 `statsmodels.tsa.ar_model.AR` 一次性多步预测与手写滑窗预测，以及 `statsmodels.tsa.arima_model.ARIMA`（`order=(5,1,0)`）逐点滚动拟合与 MSE 评估。
3. **综合实战与超参搜索（`法国香槟的月销售额/`、`网格搜索ARIMA模型超参数/`）**：针对香槟月销量与女性出生/洗发水数据演示差分平稳化、手动与网格搜索 $(p,d,q)$ 参数、残差偏差修正（`model_bias.npy`）与最终模型保存（`model.pkl`）。

### 学习与建模流程

```mermaid
flowchart LR
    A["CSV 时序数据读取与线图/分布可视化"] --> B["平稳性检验、差分与标准化处理"]
    B --> C["自相关分析 (corr / lag_plot / ACF)"]
    C --> D["持久性基线 vs AR / ARIMA 拟合"]
    D --> E["前向滚动预测 (Walk-forward) 与 MSE / 残差检验"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Script as "ARIMA移动预测模型.py"
    participant Pandas as "pandas.read_csv"
    participant Model as "statsmodels ARIMA"
    participant Eval as "sklearn MSE / matplotlib"

    Script->>Pandas: "读取 shampoo-sales.csv 并按日期解析索引"
    Script->>Script: "按 66% 比例顺序切分为 train(history) 与 test"
    loop "遍历测试集每个时间步 t"
        Script->>Model: "构建 ARIMA(history, order=(5,1,0)) 并 fit(disp=0)"
        Model-->>Script: "forecast() 返回单步预测值 yhat"
        Script->>Script: "记录 yhat 并将真实观测 test[t] 追加回 history"
    end
    Script->>Eval: "计算 mean_squared_error(test, predictions) 并绘图对比"
```

> 图依据：`ARIMA自回归/ARIMA移动预测模型.py` 与 `AR自回归模型/自回归模型.py`（仓库由独立教学脚本组成，无统一项目主入口）。

## 工程实践

- **API 与历史版本差异**：已读源码中仍使用旧版接口（如 `from pandas import datetime`、`Series.from_csv`、`pandas.tools.plotting.autocorrelation_plot`、`statsmodels.tsa.ar_model.AR` 与 `statsmodels.tsa.arima_model.ARIMA`），在现代 `pandas` / `statsmodels >= 0.12` 环境下直接运行会报废弃或导入错误，需改用 `AutoReg`、`statsmodels.tsa.arima.model.ARIMA` 与 `pd.read_csv`。
- **相对路径与工作目录**：脚本直接以相对路径读取同目录 CSV 文件，运行时须切换到对应子目录；仓库也未提供 `requirements.txt`。
- **无许可证声明**：仓库未包含 `LICENSE` 文件。

## 局限

本文档仅在固定提交 `2104cf5` 对 README 目录、`AR自回归模型/` 与 `ARIMA自回归/` 源码进行静态核对，未安装旧版 Python 依赖或运行各目录脚本与验证 `法国香槟的月销售额/model.pkl` 等二进制文件；纯单变量统计模型示例不可直接外推为机器人多模态闭环预测结论。

## 关联页面

- [spatiotemporal-graph-forecasting](../methods/spatiotemporal-graph-forecasting.md)
- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [上游 GitHub](https://github.com/yangwohenmai/TimeSeriesForecasting)
- [核对的 README](https://github.com/yangwohenmai/TimeSeriesForecasting/blob/2104cf5eee5a31ee594c46841429a4ff2830683e/README.md)
- [ARIMA 滚动预测示例](https://github.com/yangwohenmai/TimeSeriesForecasting/blob/2104cf5eee5a31ee594c46841429a4ff2830683e/ARIMA%E8%87%AA%E5%9B%9E%E5%BD%92/ARIMA%E7%A7%BB%E5%8A%A8%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B.py)
- [AR 自回归示例](https://github.com/yangwohenmai/TimeSeriesForecasting/blob/2104cf5eee5a31ee594c46841429a4ff2830683e/AR%E8%87%AA%E5%9B%9E%E5%BD%92%E6%A8%A1%E5%9E%8B/%E8%87%AA%E5%9B%9E%E5%BD%92%E6%A8%A1%E5%9E%8B.py)
- [档案与版本信息](../../sources/repos/repo-yangwohenmai-timeseriesforecasting.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
